//! ICoord methods from GSM/icoord.cpp, optic.cpp (union_ic, copy_ic), mem.cpp (alloc_mem, freemem),
//! print.cpp (print_ic, print_xyz, print_bonds, print_xyz_save) and mm_grad.cpp (mm_init only). See icoord.rs for
//! the port conventions.
//!
//! Every function keeps the C++ control flow, constants (3.14159, not PI), loop orders and printf text. Where the
//! C++ reads uninitialized memory or indexes out of bounds, the port does the sensible thing and says so in a
//! `// C++:` note.

#![allow(non_snake_case, clippy::needless_range_loop, clippy::collapsible_if, clippy::collapsible_else_if)]

use crate::icoord::ICoord;
use crate::ptable;
use crate::run::{gsm_exit, read_file, write_file};

/// C `atof`: the longest leading decimal-number prefix (after leading whitespace), 0.0 if there is none.
pub fn c_atof(s: &str) -> f64 {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let mut nd = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        nd += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            nd += 1;
        }
    }
    if nd == 0 {
        return 0.0;
    }
    let mut end = i;
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let ds = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > ds {
            end = j;
        }
    }
    let t = &s[start..end];
    let t = if t.ends_with('.') { &t[..t.len() - 1] } else { t };
    let t = if t == "-" || t == "+" || t.is_empty() { "0" } else { t };
    // "-.5" / ".5" parse fine in Rust; "5." was trimmed above
    t.parse::<f64>().unwrap_or(0.0)
}

/// C `atoi`: leading whitespace, optional sign, digits; 0 if none.
pub fn c_atoi(s: &str) -> i32 {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = v.saturating_mul(10).saturating_add((b[i] - b'0') as i64);
        i += 1;
    }
    let v = if neg { -v } else { v };
    v as i32
}

/// `StringTools::cleanstring`: drop leading " \t,.;" and everything from the first '#'.
pub fn cleanstring(line: &mut String) -> i32 {
    let length = line.len();
    if length == 0 {
        return 0;
    }
    let delims = [' ', '\t', ',', '.', ';'];
    let istart = line.find(|c: char| !delims.contains(&c)).unwrap_or(usize::MAX);
    let iend = line.find('#').unwrap_or(length);
    if istart >= iend {
        line.clear();
    } else {
        *line = line[istart..iend].to_string();
    }
    length as i32
}

/// `StringTools::tokenize(str, delims)`
pub fn tokenize(s: &str, delims: &str) -> Vec<String> {
    s.split(|c: char| delims.contains(c)).filter(|t| !t.is_empty()).map(|t| t.to_string()).collect()
}

/// `print_xyz_gen(int natoms, string* anames, double* coords)` (free function in print.cpp; gstring.cpp calls it).
pub fn print_xyz_gen(natoms: i32, anames: &[String], coords: &[f64]) {
    gprint!(" {} \n", natoms);
    gprint!("\n");
    for i in 0..natoms as usize {
        gprint!("  {}", anames[i]);
        gprint!(" {:.6} {:.6} {:.6} \n", coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]);
    }
}

impl ICoord {
    /// The C++ constructor `ICoord::ICoord()`.
    pub fn construct(&mut self) {
        // C++: the constructor sets only these; every other member is uninitialized (here: Default, zeros).
        self.use_xyz = 0;
        self.isOpt = 0;
        self.nxyzic = 0;
        self.xyzic = Vec::new(); // NULL
        self.nwater = 0;
    }

    /// `int ICoord::init(string xyzfile)`
    pub fn init_file(&mut self, xyzfile: &str) -> i32 {
        gprint!("\n");
        gprint!(" xyzfile: {}\n", xyzfile);
        self.structure_read(xyzfile);
        self.print_xyz();
        self.alloc_mem();
        let _done = self.ic_create();
        gprint!(" initializing MM parameters \n");
        self.mm_init();
        1
    }

    /// `int ICoord::init(int nat, string* anam, int* anum, double* xyz)`
    pub fn init(&mut self, natoms: i32, anames: &[String], anumbers: &[i32], xyz: &[f64]) -> i32 {
        self.natoms = natoms;
        let n = natoms as usize;
        self.anumbers = vec![0; 1 + n];
        self.amasses = vec![0.0; 1 + n];
        self.amasses3 = vec![0.0; 1 + 3 * n];
        self.anames = vec![String::new(); 1 + n];
        self.coords = vec![0.0; n * 3];
        self.coordsts = vec![0.0; n * 3];
        self.coords0 = vec![0.0; n * 3];
        for i in 0..n {
            self.anumbers[i] = anumbers[i];
        }
        for i in 0..n {
            self.anames[i] = anames[i].clone();
        }
        for i in 0..n {
            self.amasses[i] = ptable::atom_mass(self.anumbers[i]);
        }
        for i in 0..n {
            let m = self.amasses[i];
            self.amasses3[3 * i] = m;
            self.amasses3[3 * i + 1] = m;
            self.amasses3[3 * i + 2] = m;
        }
        for i in 0..3 * n {
            self.coords[i] = xyz[i];
        }
        for i in 0..3 * n {
            self.coords0[i] = xyz[i];
        }
        self.alloc_mem();
        let _done = self.ic_create();
        self.mm_init();
        1
    }

    /// `int ICoord::alloc(int size)`: memory only.
    pub fn alloc(&mut self, size: i32) -> i32 {
        self.natoms = size;
        let n = size as usize;
        // C++: new[] without (): uninitialized; zeros here.
        self.anumbers = vec![0; 1 + n];
        self.amasses = vec![0.0; 1 + n];
        self.amasses3 = vec![0.0; 1 + 3 * n];
        self.anames = vec![String::new(); 1 + n];
        self.coords = vec![0.0; n * 3];
        self.coordsts = vec![0.0; n * 3];
        self.coords0 = vec![0.0; n * 3];
        self.alloc_mem();
        1
    }

    /// `int ICoord::reset(double* xyz)`
    pub fn reset_xyz(&mut self, xyz: &[f64]) -> i32 {
        let n3 = 3 * self.natoms as usize;
        for i in 0..n3 {
            self.coords[i] = xyz[i];
        }
        for i in 0..n3 {
            self.coords0[i] = xyz[i];
        }
        1
    }

    /// `int ICoord::reset(int nat, string* anam, int* anum, double* xyz)`
    pub fn reset(&mut self, natoms: i32, anames: &[String], anumbers: &[i32], xyz: &[f64]) -> i32 {
        self.natoms = natoms;
        let n = natoms as usize;
        for i in 0..n {
            self.anumbers[i] = anumbers[i];
        }
        for i in 0..n {
            self.anames[i] = anames[i].clone();
        }
        for i in 0..n {
            self.amasses[i] = ptable::atom_mass(self.anumbers[i]);
        }
        for i in 0..n {
            let m = self.amasses[i];
            self.amasses3[3 * i] = m;
            self.amasses3[3 * i + 1] = m;
            self.amasses3[3 * i + 2] = m;
        }
        for i in 0..3 * n {
            self.coords[i] = xyz[i];
        }
        for i in 0..3 * n {
            self.coords0[i] = xyz[i];
        }
        1
    }

    pub fn update_ic(&mut self) {
        self.update_bonds();
        self.update_angles();
        self.update_torsion();
        self.update_imptor();
        self.update_nonbond();
    }

    /// Creates the internal coordinates.
    pub fn ic_create(&mut self) -> i32 {
        self.make_bonds();
        if self.use_xyz == 2 {
            self.setup_water();
        }
        if self.isOpt != 0 {
            gprint!(" isOpt: {} use_xyz: {} \n", self.isOpt, self.use_xyz);
            if self.isOpt == 2 {
                self.hbond_frags();
            }
            self.make_frags();
            if self.use_xyz == 2 {
                self.bond_frags_xyz();
            } else {
                self.bond_frags();
            }
        }
        self.coord_num();
        if self.use_xyz != 0 {
            self.get_xyzic();
        }
        self.make_angles();
        self.make_torsions();
        self.make_imptor();
        // (the C++ `if (isOpt==2 && 0)` imptor-to-torsion block is dead code)
        if self.isOpt == 1 && self.use_xyz == 0 {
            self.linear_ties();
        }
        if self.isOpt == 2 {
            self.h2o_torsions();
        }
        self.n_nonbond = self.make_nonbond();
        0
    }

    pub fn ic_create_nobonds(&mut self) -> i32 {
        if self.isOpt != 0 {
            gprint!(" isOpt: {} \n", self.isOpt);
            if self.isOpt == 2 {
                self.hbond_frags();
            }
            self.make_frags();
            if self.use_xyz == 2 {
                self.bond_frags_xyz();
            } else {
                self.bond_frags();
            }
        }
        self.coord_num();
        self.make_angles();
        self.make_torsions();
        self.make_imptor();
        if self.isOpt == 1 && self.use_xyz == 0 {
            self.linear_ties();
        }
        if self.isOpt == 2 {
            self.h2o_torsions();
        }
        self.n_nonbond = self.make_nonbond();
        0
    }

    /// Finds the waters (O with two H bonded) as in hbond_frags/h2o_torsions (local `water` list there).
    fn find_waters_local(&self) -> (i32, Vec<i32>) {
        let mut maxsize = 1usize;
        for i in 0..self.natoms as usize {
            if self.anumbers[i] == 8 {
                maxsize += 1;
            }
        }
        let mut nwater = 0usize;
        let mut water = vec![0i32; 3 * maxsize]; // C++: new int[] uninitialized
        for i in 0..self.natoms as usize {
            if self.anumbers[i] == 8 {
                let a1 = i as i32;
                let mut a2 = -1;
                let mut a3 = -1;
                for j in 0..self.nbonds as usize {
                    let b1 = self.bonds[j][0];
                    let b2 = self.bonds[j][1];
                    if a2 == -1 {
                        if b1 == a1 && self.anumbers[b2 as usize] == 1 {
                            a2 = b2;
                        }
                        if b2 == a1 && self.anumbers[b1 as usize] == 1 {
                            a2 = b1;
                        }
                    } else if a2 > -1 {
                        if b1 == a1 && self.anumbers[b2 as usize] == 1 {
                            a3 = b2;
                        }
                        if b2 == a1 && self.anumbers[b1 as usize] == 1 {
                            a3 = b1;
                        }
                        if a3 > -1 {
                            water[3 * nwater] = a1;
                            water[3 * nwater + 1] = a2;
                            water[3 * nwater + 2] = a3;
                            nwater += 1;
                            break;
                        }
                    }
                }
            }
        }
        (nwater as i32, water)
    }

    pub fn hbond_frags(&mut self) {
        gprint!(" doing hbond_frags for water! \n");
        let (nwater, water) = self.find_waters_local();
        let nw = nwater as usize;
        gprint!("  found {:2} water molecules \n", nwater);
        for i in 0..nw {
            gprint!("   OHH: {:2} {:2} {:2} \n", water[3 * i] + 1, water[3 * i + 1] + 1, water[3 * i + 2] + 1);
        }
        let mut addw = vec![0i32; nw];
        for i in 0..nw {
            for j in 0..nw {
                if i != j {
                    if self.distance(water[3 * i], water[3 * j + 1]) < 2.0
                        && self.bond_exists(water[3 * i], water[3 * j + 1]) == 0
                    {
                        gprint!("   adding H-bond as bond: {} {} \n", water[3 * i] + 1, water[3 * j + 1] + 1);
                        let nb = self.nbonds as usize;
                        self.bonds[nb][0] = water[3 * i];
                        self.bonds[nb][1] = water[3 * j + 1];
                        self.nbonds += 1;
                        addw[i] += 1;
                        addw[j] += 1;
                    }
                    if self.distance(water[3 * i], water[3 * j + 2]) < 2.0
                        && self.bond_exists(water[3 * i], water[3 * j + 2]) == 0
                    {
                        gprint!("   adding H-bond as bond: {} {} \n", water[3 * i] + 1, water[3 * j + 2] + 1);
                        let nb = self.nbonds as usize;
                        self.bonds[nb][0] = water[3 * i];
                        self.bonds[nb][1] = water[3 * j + 2];
                        self.nbonds += 1;
                        addw[i] = 1;
                        addw[j] += 1;
                    }
                }
            }
        }
        gprint!("\n addw:");
        for i in 0..nw {
            gprint!(" {}", addw[i]);
        }
        gprint!("\n");
        for i in 0..nw {
            if addw[i] < 2 {
                gprint!("   need water bond for {:2} \n", i + 1);
                for j in 0..nw {
                    if i != j {
                        if self.distance(water[3 * i], water[3 * j + 1]) < 3.0
                            && self.bond_exists(water[3 * i], water[3 * j + 1]) == 0
                        {
                            gprint!("   adding H-bond as bond: {} {} \n", water[3 * i] + 1, water[3 * j + 1] + 1);
                            let nb = self.nbonds as usize;
                            self.bonds[nb][0] = water[3 * i];
                            self.bonds[nb][1] = water[3 * j + 1];
                            self.nbonds += 1;
                            addw[i] = 1;
                            addw[j] += 1;
                        }
                        if self.distance(water[3 * i], water[3 * j + 2]) < 3.0
                            && self.bond_exists(water[3 * i], water[3 * j + 2]) == 0
                        {
                            gprint!("   adding H-bond as bond: {} {} \n", water[3 * i] + 1, water[3 * j + 2] + 1);
                            let nb = self.nbonds as usize;
                            self.bonds[nb][0] = water[3 * i];
                            self.bonds[nb][1] = water[3 * j + 2];
                            self.nbonds += 1;
                            addw[i] = 1;
                            addw[j] += 1;
                        }
                    }
                }
            }
        }
    }

    pub fn h2o_torsions(&mut self) {
        gprint!(" adding H2O torsions! \n");
        let (nwater, water) = self.find_waters_local();
        let nw = nwater as usize;
        gprint!("  found {:2} water molecules \n", nwater);
        for i in 0..nw {
            gprint!("   OHH: {:2} {:2} {:2} \n", water[3 * i] + 1, water[3 * i + 1] + 1, water[3 * i + 2] + 1);
        }
        for i in 0..nw {
            for j in 0..nw {
                if i != j {
                    if self.bond_exists(water[3 * i], water[3 * j + 1]) != 0 {
                        gprint!(
                            "   adding torsion: {:2} {:2} {:2} {:2} \n",
                            water[3 * i + 1] + 1,
                            water[3 * i] + 1,
                            water[3 * j] + 1,
                            water[3 * j + 2] + 1
                        );
                        let nt = self.ntor as usize;
                        self.torsions[nt] = [water[3 * i + 1], water[3 * i], water[3 * j], water[3 * j + 2]];
                        self.ntor += 1;
                    }
                    if self.bond_exists(water[3 * i], water[3 * j + 2]) != 0 {
                        gprint!(
                            "   adding torsion: {:2} {:2} {:2} {:2} \n",
                            water[3 * i + 1] + 1,
                            water[3 * i] + 1,
                            water[3 * j] + 1,
                            water[3 * j + 1] + 1
                        );
                        let nt = self.ntor as usize;
                        self.torsions[nt] = [water[3 * i + 1], water[3 * i], water[3 * j], water[3 * j + 1]];
                        self.ntor += 1;
                    }
                }
            }
        }
        gprint!("\n");
    }

    pub fn linear_ties(&mut self) {
        // Note: this works well for TM type multiple linear at same center
        self.update_ic();
        let mut maxsize = 0;
        for i in 0..self.nangles as usize {
            if self.anglev[i] > 160. {
                maxsize += 1;
            }
        }
        // list of linear angles
        let mut blist = vec![-1i32; 3 * maxsize + 1];
        let mut n = 0usize;
        for i in 0..self.nangles as usize {
            if self.anglev[i] > 160. {
                blist[3 * n] = self.angles[i][0];
                blist[3 * n + 1] = self.angles[i][2];
                blist[3 * n + 2] = self.angles[i][1];
                gprint!(
                    " linear angle ({} of {}): {} {} {} ({:4.2}) \n",
                    n + 1,
                    maxsize,
                    blist[3 * n],
                    blist[3 * n + 2],
                    blist[3 * n + 1],
                    self.anglev[i]
                );
                n += 1;
            }
        }
        // atoms attached to linear angle atoms
        // C++: clist[i] is a fixed int[24]; more than 24 entries overflowed it. Here it grows.
        let mut clist: Vec<Vec<i32>> = vec![Vec::new(); n];
        for i in 0..n {
            for k in 0..self.nbonds as usize {
                let (bk0, bk1) = (self.bonds[k][0], self.bonds[k][1]);
                if bk0 == blist[3 * i] && bk1 != blist[3 * i + 2] {
                    clist[i].push(bk1);
                } else if bk1 == blist[3 * i] && bk0 != blist[3 * i + 2] {
                    clist[i].push(bk0);
                }
                if bk0 == blist[3 * i + 1] && bk1 != blist[3 * i + 2] {
                    clist[i].push(bk1);
                } else if bk1 == blist[3 * i + 1] && bk0 != blist[3 * i + 2] {
                    clist[i].push(bk0);
                }
            }
        }
        // C++: c1/c2 are left unset when no attached atom bonds to a1 (a2); they then hold whatever the stack slot
        // held. Here they keep the value of the previous torsion (-1 at first), and a torsion with an unset end is
        // not added (the C++ would index coords out of bounds).
        let mut c1: i32 = -1;
        let mut c2: i32 = -1;
        // cross linking (torsion type)
        for i in 0..n {
            gprint!(" linear angle: {} {} {} \n", blist[3 * i], blist[3 * i + 2], blist[3 * i + 1]);
            let a1 = blist[3 * i];
            let a2 = blist[3 * i + 1];
            if self.bond_exists(a1, a2) == 0 {
                gprint!(" adding bond via linear_ties(t): {} {} \n", a1, a2);
                let nb = self.nbonds as usize;
                self.bonds[nb][0] = a1;
                self.bonds[nb][1] = a2;
                self.nbonds += 1;
            }
            let m = clist[i].len();
            for j in 0..m {
                for k in 0..j {
                    let b1 = clist[i][j];
                    let b2 = clist[i][k];
                    let mut found = 0;
                    for l in 0..self.nangles as usize {
                        if b1 == self.angles[l][0] && b2 == self.angles[l][2] {
                            found = 1;
                        } else if b2 == self.angles[l][0] && b1 == self.angles[l][2] {
                            found = 1;
                        }
                    }
                    if found == 0 {
                        if self.bond_exists(b1, a1) != 0 {
                            c1 = b1;
                        }
                        if self.bond_exists(b2, a1) != 0 {
                            c1 = b2;
                        }
                        if self.bond_exists(b1, a2) != 0 {
                            c2 = b1;
                        }
                        if self.bond_exists(b2, a2) != 0 {
                            c2 = b2;
                        }
                        gprint!(" adding torsion via linear_ties(t): {:2} {:2} {:2} {:2} \n", c1, a1, a2, c2);
                        if c1 >= 0 && c2 >= 0 {
                            let nt = self.ntor as usize;
                            self.torsions[nt] = [c1, a1, a2, c2];
                            self.ntor += 1;
                        }
                    }
                }
            }
        }
        gprint!(" linear ties complete \n");
    }

    pub fn make_frags(&mut self) {
        gprint!(" in make_frags() \n");
        let na = self.natoms as usize;
        self.frags = vec![-1; na];
        self.nfrags = 0;
        gprint!("  merging:");
        let mut merged = 0;
        for i in 0..self.nbonds as usize {
            let b0 = self.bonds[i][0] as usize;
            let b1 = self.bonds[i][1] as usize;
            if self.frags[b0] == -1 && self.frags[b1] == -1 {
                let mut isW = 0;
                if self.nwater > 0 {
                    for j in 0..self.nwater as usize {
                        let (bi0, bi1) = (self.bonds[i][0], self.bonds[i][1]);
                        if bi0 == self.water[3 * j] || bi1 == self.water[3 * j] {
                            isW += 1;
                        }
                        if bi0 == self.water[3 * j + 1] || bi1 == self.water[3 * j + 1] {
                            isW += 1;
                        }
                        if bi0 == self.water[3 * j + 2] || bi1 == self.water[3 * j + 2] {
                            isW += 1;
                        }
                    }
                }
                if isW < 2 {
                    self.frags[b0] = self.nfrags;
                    self.frags[b1] = self.nfrags;
                    self.nfrags += 1;
                }
            } else if self.frags[b0] == -1 && self.frags[b1] > -1 {
                self.frags[b0] = self.frags[b1];
            } else if self.frags[b0] > -1 && self.frags[b1] == -1 {
                self.frags[b1] = self.frags[b0];
            } else if self.frags[b0] > -1 && self.frags[b1] > -1 {
                // both frags assigned already
                if self.frags[b0] != self.frags[b1] {
                    let f1 = self.frags[b0].min(self.frags[b1]);
                    let f2 = self.frags[b0].max(self.frags[b1]);
                    gprint!(" {}/{}", f1, f2);
                    for j in 0..na {
                        if self.frags[j] == f2 {
                            self.frags[j] = f1;
                        }
                    }
                    if f2 == self.nfrags - 1 {
                        self.nfrags -= 1;
                    }
                    merged += 1;
                }
            }
        }
        gprint!("\n");
        if merged != 0 {
            // for (int n=nfrags-1;n>0;n--) with `n = nfrags` inside: a while loop
            let mut n = self.nfrags - 1;
            while n > 0 {
                let mut found = 0;
                for i in 0..na {
                    if self.frags[i] == n {
                        found += 1;
                    }
                }
                let mut found2 = 0;
                for i in 0..na {
                    if self.frags[i] == n - 1 {
                        found2 += 1;
                    }
                }
                if found == 0 {
                    self.nfrags -= 1;
                } else if found2 == 0 {
                    for j in 0..na {
                        if self.frags[j] == n {
                            self.frags[j] -= 1;
                        }
                    }
                    n = self.nfrags; // after moving down, reset loop
                }
                n -= 1;
            }
        }
        if self.use_xyz == 2 {
            let mut water_frag_exists = 0;
            for i in 0..na {
                if self.frags[i] == -1 {
                    water_frag_exists += 1;
                }
            }
            for i in 0..na {
                if self.frags[i] == -1 {
                    self.frags[i] = self.nfrags;
                }
            }
            if water_frag_exists != 0 {
                self.nfrags += 1;
            }
        } else {
            for i in 0..na {
                if self.frags[i] == -1 {
                    self.frags[i] = self.nfrags;
                    self.nfrags += 1;
                }
            }
        }
        for i in 0..na {
            gprint!(" atom[{}] frag: {} \n", i, self.frags[i]);
        }
        gprint!(" nfrags: {:2} \n", self.nfrags);
    }

    fn add_bond_d(&mut self, a: i32, b: i32, d: f64) {
        let nb = self.nbonds as usize;
        self.bonds[nb][0] = a;
        self.bonds[nb][1] = b;
        self.bondd[nb] = d;
        self.nbonds += 1;
    }

    fn add_bond(&mut self, a: i32, b: i32) {
        let nb = self.nbonds as usize;
        self.bonds[nb][0] = a;
        self.bonds[nb][1] = b;
        self.nbonds += 1;
    }

    pub fn bond_frags(&mut self) {
        gprint!(" in bond_frags() \n");
        if self.nfrags < 2 {
            return;
        }
        let na = self.natoms as usize;
        let mut found;
        let mut found2;
        let mut found3;
        let mut found4;
        // C++: a1,a2 are declared before the fragment loops and never initialized: they are garbage until the first
        // pair closer than 12 A is found, and keep the previous pair's values after that. -1 at first here.
        let mut a1: i32 = -1;
        let mut a2: i32 = -1;
        let mut b1: i32;
        let mut b2: i32;
        let mut c1: i32;
        let mut c2: i32;
        let mut d1: i32;
        let mut d2: i32;
        let mut mclose: f64;
        let mut mclose2: f64;
        let mut mclose3: f64;
        let mut mclose4: f64;
        for n1 in 0..self.nfrags {
            for n2 in 0..n1 {
                gprint!(" connecting frag {} to frag {}: ", n1, n2);
                found = 0;
                found2 = 0;
                found3 = 0;
                found4 = 0;
                let mut close: f64;
                mclose = 1000.;
                for i in 0..na {
                    for j in 0..na {
                        if self.frags[i] == n1 && self.frags[j] == n2 {
                            close = self.distance(i as i32, j as i32);
                            if close < mclose && close < 12.0 {
                                mclose = close;
                                a1 = i as i32;
                                a2 = j as i32;
                                found = 1;
                            }
                        }
                    }
                }
                // connect second pair, heavies or H-bond only, away from 1st pair
                b1 = -1;
                b2 = -1;
                mclose2 = 1000.;
                if a1 > -1 && a2 > -1 {
                    for i in 0..na {
                        for j in 0..na {
                            if self.frags[i] == n1 && self.frags[j] == n2 {
                                let (ii, jj) = (i as i32, j as i32);
                                close = self.distance(ii, jj);
                                let dia1 = self.distance(ii, a1);
                                let dja1 = self.distance(jj, a1);
                                let dia2 = self.distance(ii, a2);
                                let dja2 = self.distance(jj, a2);
                                let dist21 = (dia1 + dja1) / 2.;
                                let dist22 = (dia2 + dja2) / 2.;
                                if self.anumbers[i] > 1 || self.anumbers[j] > 1 {
                                    if dist21 > 4.5 && dist22 > 4.5 {
                                        if close < mclose2 && close < 12.0 {
                                            mclose2 = close;
                                            b1 = ii;
                                            b2 = jj;
                                            found2 = 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // connect third pair, heavies or H-bond only, away from 1st pair
                c1 = -1;
                c2 = -1;
                mclose3 = 1000.;
                if a1 > -1 && a2 > -1 && b1 > -1 && b2 > -1 {
                    for i in 0..na {
                        for j in 0..na {
                            if self.frags[i] == n1 && self.frags[j] == n2 {
                                let (ii, jj) = (i as i32, j as i32);
                                close = self.distance(ii, jj);
                                let dia1 = self.distance(ii, a1);
                                let dja1 = self.distance(jj, a1);
                                let dia2 = self.distance(ii, a2);
                                let dja2 = self.distance(jj, a2);
                                let dib1 = self.distance(ii, b1);
                                let djb1 = self.distance(jj, b1);
                                let dib2 = self.distance(ii, b2);
                                let djb2 = self.distance(jj, b2);
                                let dist31 = (dia1 + dja1) / 2.;
                                let dist32 = (dia2 + dja2) / 2.;
                                let dist33 = (dib1 + djb1) / 2.;
                                let dist34 = (dib2 + djb2) / 2.;
                                if self.anumbers[i] > 1 || self.anumbers[j] > 1 {
                                    if dist31 > 4.5 && dist32 > 4.5 && dist33 > 4.5 && dist34 > 4.5 {
                                        if close < mclose3 && close < 12.0 {
                                            mclose3 = close;
                                            c1 = ii;
                                            c2 = jj;
                                            found3 = 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // connect fourth pair, TM only, away from 1st pair
                d1 = -1;
                d2 = -1;
                mclose4 = 1000.;
                if self.isOpt == 2 {
                    for i in 0..na {
                        for j in 0..na {
                            let (ii, jj) = (i as i32, j as i32);
                            if self.frags[i] == n1 && self.frags[j] == n2 {
                                if c1 != ii && c2 != ii && c1 != jj && c2 != jj {
                                    if self.isTM(ii) != 0 || self.isTM(jj) != 0 {
                                        close = self.distance(ii, jj);
                                        if close < mclose4 && close < 12.0 {
                                            mclose4 = close;
                                            d1 = ii;
                                            d2 = jj;
                                            found4 = 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if found != 0 && self.bond_exists(a1, a2) == 0 {
                    gprint!(" bond pair1 added : {} {} ", a1 + 1, a2 + 1);
                    self.add_bond_d(a1, a2, mclose);
                }
                if found2 != 0 && self.bond_exists(b1, b2) == 0 {
                    gprint!(" bond pair2 added : {} {} ", b1 + 1, b2 + 1);
                    self.add_bond_d(b1, b2, mclose2);
                }
                if found3 != 0 && self.bond_exists(c1, c2) == 0 {
                    gprint!(" bond pair3 added : {} {} ", c1 + 1, c2 + 1);
                    self.add_bond_d(c1, c2, mclose3);
                }
                // isOpt==2 only
                if found4 != 0 && self.bond_exists(d1, d2) == 0 {
                    gprint!(" bond pair4 added : {} {} ", d1 + 1, d2 + 1);
                    self.add_bond_d(d1, d2, mclose4);
                }
                if self.isOpt == 2 {
                    gprint!("\n checking for linear angles in newly added bonds \n");
                    let mut na0 = 0usize;
                    // C++: new int[6] uninitialized; unset entries print garbage. Zeros here.
                    let mut a0 = [0i32; 6];
                    if found != 0 {
                        a0[0] = a1;
                        a0[1] = a2;
                        na0 += 2;
                    }
                    if found2 != 0 {
                        a0[na0] = b1;
                        a0[na0 + 1] = b2;
                        na0 += 2;
                    }
                    if found3 != 0 {
                        a0[na0] = c1;
                        a0[na0 + 1] = c2;
                        na0 += 2;
                    }
                    gprint!(
                        "  a0: {:2}-{:2} {:2}-{:2} {:2}-{:2}  na0: {} \n",
                        a0[0] + 1,
                        a0[1] + 1,
                        a0[2] + 1,
                        a0[3] + 1,
                        a0[4] + 1,
                        a0[5] + 1,
                        na0
                    );
                    let nbonds1 = self.nbonds as usize;
                    for a in 0..na0 / 2 {
                        for i in 0..nbonds1 {
                            let aa1 = a0[2 * a];
                            let aa2 = a0[2 * a + 1];
                            if self.bonds[i][0] == aa1 {
                                if self.angle_val(aa2, aa1, self.bonds[i][1]) > 160. {
                                    gprint!("  linear frag angle: {:2} {:2} {:2} \n", aa2 + 1, aa1 + 1, self.bonds[i][1] + 1);
                                    let b = self.bonds[i][1];
                                    self.add_bond(aa2, b);
                                }
                            }
                            if self.bonds[i][1] == aa1 {
                                if self.angle_val(aa2, aa1, self.bonds[i][0]) > 160. {
                                    gprint!("  linear frag angle: {:2} {:2} {:2} \n", aa2 + 1, aa1 + 1, self.bonds[i][0] + 1);
                                    let b = self.bonds[i][0];
                                    self.add_bond(aa2, b);
                                }
                            }
                            if self.bonds[i][0] == aa2 {
                                if self.angle_val(aa1, aa2, self.bonds[i][1]) > 160. {
                                    gprint!("  linear frag angle: {:2} {:2} {:2} \n", aa1 + 1, aa2 + 1, self.bonds[i][1] + 1);
                                    let b = self.bonds[i][1];
                                    self.add_bond(aa1, b);
                                }
                            }
                            if self.bonds[i][1] == aa2 {
                                if self.angle_val(aa1, aa2, self.bonds[i][0]) > 160. {
                                    gprint!("  linear frag angle: {:2} {:2} {:2} \n", aa1 + 1, aa2 + 1, self.bonds[i][0] + 1);
                                    let b = self.bonds[i][0];
                                    self.add_bond(aa1, b);
                                }
                            }
                        }
                    }
                }
                if found != 0 || self.natoms < 50 {
                    gprint!("\n");
                }
            }
        }
    }

    pub fn bond_frags_xyz(&mut self) {
        gprint!(" in bond_frags_xyz() \n");
        if self.nfrags < 2 {
            return;
        }
        let na = self.natoms as usize;
        // C++: a1,a2,b1,b2 uninitialized and carried over between fragment pairs; -1 at first here.
        let mut a1: i32 = -1;
        let mut a2: i32 = -1;
        let mut b1: i32 = -1;
        let mut b2: i32 = -1;
        for n1 in 0..self.nfrags {
            for n2 in 0..n1 {
                if self.natoms < 150 {
                    gprint!(" connecting frag {} to frag {}: ", n1 + 1, n2 + 1);
                }
                let mut found = 0;
                let mut found2 = 0;
                let mut close: f64;
                let mut mclose = 1000.;
                for i in 0..na {
                    for j in 0..na {
                        let (ii, jj) = (i as i32, j as i32);
                        if self.frags[i] == n1 && self.frags[j] == n2 {
                            if self.isTM(ii) == 0 && self.isTM(jj) == 0 {
                                close = self.distance(ii, jj);
                                if close < mclose {
                                    mclose = close;
                                    a1 = ii;
                                    a2 = jj;
                                    found = 1;
                                }
                            }
                        }
                    }
                }
                // now connect a1 to next nearest
                let mut mclose2 = 1000.;
                // C++: with a1 never set this read coords[3*garbage]; skipped here while a1 < 0.
                if a1 >= 0 {
                    for i in 0..na {
                        let ii = i as i32;
                        if self.frags[i] == n1 && ii != a1 && ii != a2 {
                            if self.isTM(ii) == 0 {
                                close = self.distance(ii, a1);
                                if close < mclose2 {
                                    mclose2 = close;
                                    b1 = a1;
                                    b2 = ii;
                                    found2 = 1;
                                }
                            }
                        }
                    }
                }
                if found != 0 && self.bond_exists(a1, a2) == 0 {
                    gprint!(" bond pair1 added : {} {} ", a1 + 1, a2 + 1);
                    self.add_bond_d(a1, a2, mclose);
                }
                if found2 != 0 && self.bond_exists(b1, b2) == 0 {
                    gprint!(" bond pair2 added : {} {} ", b1 + 1, b2 + 1);
                    self.add_bond_d(b1, b2, mclose2);
                }
            }
        }
    }

    pub fn setup_water(&mut self) {
        let mut maxsize = 1usize;
        for i in 0..self.natoms as usize {
            if self.anumbers[i] == 8 {
                maxsize += 1;
            }
        }
        self.nwater = 0;
        self.water = vec![0; 3 * maxsize];
        if self.use_xyz > 1 {
            for i in 0..self.natoms as usize {
                if self.anumbers[i] == 8 {
                    let a1 = i as i32;
                    let mut a2 = -1;
                    let mut a3 = -1;
                    for j in 0..self.nbonds as usize {
                        let b1 = self.bonds[j][0];
                        let b2 = self.bonds[j][1];
                        if a2 == -1 && self.distance(b1, b2) < 1.2 {
                            if b1 == a1 && self.anumbers[b2 as usize] == 1 {
                                a2 = b2;
                            }
                            if b2 == a1 && self.anumbers[b1 as usize] == 1 {
                                a2 = b1;
                            }
                        } else if a2 > -1 {
                            if b1 == a1 && self.anumbers[b2 as usize] == 1 {
                                a3 = b2;
                            }
                            if b2 == a1 && self.anumbers[b1 as usize] == 1 {
                                a3 = b1;
                            }
                            if a3 > -1 {
                                let nw = self.nwater as usize;
                                self.water[3 * nw] = a1;
                                self.water[3 * nw + 1] = a2;
                                self.water[3 * nw + 2] = a3;
                                self.nwater += 1;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn get_xyzic(&mut self) {
        if self.use_xyz == 2 {
            // for (i=0;i<nbonds;i++) with nbonds-- / i-- inside: a while loop
            let mut i: i32 = 0;
            while i < self.nbonds {
                let iu = i as usize;
                let a1 = self.bonds[iu][0];
                let a2 = self.bonds[iu][1];
                let mut frzpair = 0;
                if let Some(fr) = &self.frozen {
                    if fr[a1 as usize] != 0 && fr[a2 as usize] != 0 {
                        frzpair = 1;
                    }
                }
                // check for water
                let mut isWater = 0;
                if self.anumbers[a1 as usize] == 8 || self.anumbers[a2 as usize] == 8 {
                    for j in 0..self.nwater as usize {
                        let b1 = self.water[3 * j];
                        let b2 = self.water[3 * j + 1];
                        let b3 = self.water[3 * j + 2];
                        let mut a1h = a1;
                        let mut a2h = a2;
                        if self.anumbers[a1 as usize] != 8 {
                            a1h = a2;
                            a2h = a1;
                        }
                        if a1h == b1 {
                            if a2h == b2 || a2h == b3 {
                                isWater = 1;
                                break;
                            }
                        }
                    }
                }
                if (self.isTM(a1) != 0 && self.isTM(a2) != 0) || frzpair != 0 || isWater != 0 {
                    for j in iu..(self.nbonds - 1).max(0) as usize {
                        self.bonds[j] = self.bonds[j + 1];
                        self.bondd[j] = self.bondd[j + 1];
                    }
                    self.nbonds -= 1;
                    i -= 1;
                }
                i += 1;
            }
        }
        // do the waters in XYZ coordinates
        self.nxyzic = 0;
        self.xyzic = vec![0; self.natoms as usize];
        for i in 0..self.nwater as usize {
            let (w0, w1, w2) = (self.water[3 * i] as usize, self.water[3 * i + 1] as usize, self.water[3 * i + 2] as usize);
            self.xyzic[w0] = 1;
            self.xyzic[w1] = 1;
            self.xyzic[w2] = 1;
            self.nxyzic += 3;
        }
        if self.isOpt != 0 {
            gprint!("\n XYZ vs. IC geometry \n");
            gprint!(" {} \n\n", self.natoms);
            for i in 0..self.natoms as usize {
                if self.xyzic[i] != 0 {
                    gprint!(" X {:7.5} {:7.5} {:7.5} \n", self.coords[3 * i], self.coords[3 * i + 1], self.coords[3 * i + 2]);
                } else {
                    gprint!(
                        " {} {:7.5} {:7.5} {:7.5} \n",
                        self.anames[i],
                        self.coords[3 * i],
                        self.coords[3 * i + 1],
                        self.coords[3 * i + 2]
                    );
                }
            }
            gprint!("\n");
        }
        gprint!(" nxyzic: {:3} \n", self.nxyzic);
    }

    pub fn update_bonds(&mut self) {
        for i in 0..self.nbonds as usize {
            self.bondd[i] = self.distance(self.bonds[i][0], self.bonds[i][1]);
        }
    }

    pub fn update_angles(&mut self) {
        for i in 0..self.nangles as usize {
            self.anglev[i] = self.angle_val(self.angles[i][0], self.angles[i][1], self.angles[i][2]);
        }
    }

    pub fn update_torsion(&mut self) {
        for i in 0..self.ntor as usize {
            let t = self.torsions[i];
            self.torv[i] = self.torsion_val(t[0], t[1], t[2], t[3]);
        }
    }

    pub fn update_imptor(&mut self) {
        for i in 0..self.nimptor as usize {
            let t = self.imptor[i];
            self.imptorv[i] = self.torsion_val(t[0], t[1], t[2], t[3]);
        }
    }

    pub fn update_nonbond(&mut self) {
        for i in 0..self.n_nonbond as usize {
            self.nonbondd[i] = self.distance(self.nonbond[i][0], self.nonbond[i][1]);
        }
    }

    pub fn make_bonds(&mut self) {
        let mut MAX_BOND_DIST: f64;
        self.nbonds = 0;
        for i in 0..self.natoms {
            for j in 0..i {
                MAX_BOND_DIST = (self.getR(i) + self.getR(j)) / 2.;
                if self.farBond > 1.0 {
                    MAX_BOND_DIST *= self.farBond;
                }
                let d = self.distance(i, j);
                if d < MAX_BOND_DIST {
                    let nb = self.nbonds as usize;
                    self.bonds[nb][0] = i;
                    self.bonds[nb][1] = j;
                    self.bondd[nb] = d;
                    self.nbonds += 1;
                }
            }
        }
    }

    pub fn coord_num(&mut self) {
        for i in 0..self.natoms as usize {
            self.coordn[i] = 0;
        }
        for i in 0..self.nbonds as usize {
            let (b0, b1) = (self.bonds[i][0] as usize, self.bonds[i][1] as usize);
            self.coordn[b0] += 1;
            self.coordn[b1] += 1;
        }
    }

    pub fn make_angles(&mut self) {
        // include all consecutive connections
        self.nangles = 0;
        for i in 0..self.nbonds as usize {
            for j in 0..i {
                let bi = self.bonds[i];
                let bj = self.bonds[j];
                let na = self.nangles as usize;
                if bi[0] == bj[0] {
                    self.angles[na] = [bi[1], bi[0], bj[1]];
                    self.nangles += 1;
                } else if bi[0] == bj[1] {
                    self.angles[na] = [bi[1], bi[0], bj[0]];
                    self.nangles += 1;
                } else if bi[1] == bj[0] {
                    self.angles[na] = [bi[0], bi[1], bj[1]];
                    self.nangles += 1;
                } else if bi[1] == bj[1] {
                    self.angles[na] = [bi[0], bi[1], bj[0]];
                    self.nangles += 1;
                }
                // (runs for every (i,j), also when no angle was added: it re-checks the last angle)
                let mut angv1 = 0.;
                if self.nangles > 0 {
                    let a = self.angles[self.nangles as usize - 1];
                    angv1 = self.angle_val(a[0], a[1], a[2]);
                    self.anglev[self.nangles as usize - 1] = angv1;
                }
                if self.nangles > 0 && angv1 < 30. {
                    let a = self.angles[self.nangles as usize - 1];
                    gprint!("  deleting angle < 30 degrees: {:2}-{:2}-{:2} \n", a[0] + 1, a[1] + 1, a[2] + 1);
                    self.nangles -= 1;
                }
            }
        }
    }

    pub fn make_torsions(&mut self) {
        let mut found: bool;
        self.ntor = 0;
        for i in 0..self.nangles as usize {
            for j in 0..i {
                found = false;
                let a1 = self.angles[i][0];
                let b1 = self.angles[i][1];
                let c1 = self.angles[i][2];
                let a2 = self.angles[j][0];
                let b2 = self.angles[j][1];
                let c2 = self.angles[j][2];
                let nt = self.ntor as usize;
                if b1 == c2 && b2 == c1 {
                    self.torsions[nt] = [a1, b1, b2, a2];
                    self.ntor += 1;
                    found = true;
                } else if b1 == a2 && b2 == c1 {
                    self.torsions[nt] = [a1, b1, b2, c2];
                    self.ntor += 1;
                    found = true;
                } else if b1 == c2 && b2 == a1 {
                    self.torsions[nt] = [c1, b1, b2, a2];
                    self.ntor += 1;
                    found = true;
                } else if b1 == a2 && b2 == a1 {
                    self.torsions[nt] = [c1, b1, b2, c2];
                    self.ntor += 1;
                    found = true;
                }
                if found && self.torsions[self.ntor as usize - 1][0] == self.torsions[self.ntor as usize - 1][2] {
                    found = false;
                    self.ntor -= 1;
                }
                if found && self.torsions[self.ntor as usize - 1][0] == self.torsions[self.ntor as usize - 1][3] {
                    found = false;
                    self.ntor -= 1;
                }
                if found {
                    let t = self.torsions[self.ntor as usize - 1];
                    self.torv[self.ntor as usize - 1] = self.torsion_val(t[0], t[1], t[2], t[3]);
                }
            }
        }
    }

    pub fn make_imptor(&mut self) {
        let mut found: bool;
        self.nimptor = 0;
        let mut imptorvt: f64 = 0.;
        for i in 0..self.nangles as usize {
            for j in 0..i {
                found = false;
                let a1 = self.angles[i][0];
                let m1 = self.angles[i][1];
                let c1 = self.angles[i][2];
                let a2 = self.angles[j][0];
                let m2 = self.angles[j][1];
                let c2 = self.angles[j][2];
                let ni = self.nimptor as usize;
                if m1 == m2 {
                    if a1 == a2 {
                        self.imptor[ni] = [c1, a1, m1, c2];
                        self.nimptor += 1;
                        found = true;
                    } else if a1 == c2 {
                        self.imptor[ni] = [c1, a1, m1, a2];
                        self.nimptor += 1;
                        found = true;
                    } else if c1 == c2 {
                        self.imptor[ni] = [c1, a1, m1, a2];
                        self.nimptor += 1;
                        found = true;
                    } else if c1 == a2 {
                        self.imptor[ni] = [c1, a1, m1, c2];
                        self.nimptor += 1;
                        found = true;
                    }
                }
                if found {
                    // FIX ME (C++): the following only works when center is 3 coordinate.
                    // for (k=0;k<nimptor-1;k++) with nimptor-- inside: the bound shrinks, so a while loop
                    let mut k = 0;
                    while k < self.nimptor - 1 {
                        if self.imptor[k as usize][2] == m1 {
                            found = false;
                            self.nimptor -= 1;
                        }
                        k += 1;
                    }
                }
                if found {
                    let t = self.imptor[self.nimptor as usize - 1];
                    imptorvt = self.torsion_val(t[0], t[1], t[2], t[3]);
                    if imptorvt.abs() > 12.0 && (imptorvt - 180.).abs() > 12.0 {
                        found = false;
                        self.nimptor -= 1;
                    }
                }
                if found {
                    self.imptorv[self.nimptor as usize - 1] = imptorvt;
                }
            }
        }
    }

    pub fn torsion_val(&self, i: i32, j: i32, k: i32, l: i32) -> f64 {
        let c = &self.coords;
        let (i, j, k, l) = (i as usize, j as usize, k as usize, l as usize);
        let mut tval: f64;
        let x1 = c[3 * j] - c[3 * i];
        let y1 = c[3 * j + 1] - c[3 * i + 1];
        let z1 = c[3 * j + 2] - c[3 * i + 2];
        let x2 = c[3 * k] - c[3 * j];
        let y2 = c[3 * k + 1] - c[3 * j + 1];
        let z2 = c[3 * k + 2] - c[3 * j + 2];
        let ux1 = y1 * z2 - z1 * y2;
        let uy1 = z1 * x2 - x1 * z2;
        let uz1 = x1 * y2 - y1 * x2;
        let x3 = c[3 * l] - c[3 * k];
        let y3 = c[3 * l + 1] - c[3 * k + 1];
        let z3 = c[3 * l + 2] - c[3 * k + 2];
        let ux2 = z3 * y2 - y3 * z2;
        let uy2 = x3 * z2 - z3 * x2;
        let uz2 = y3 * x2 - x3 * y2;
        let u = (ux1 * ux1 + uy1 * uy1 + uz1 * uz1) * (ux2 * ux2 + uy2 * uy2 + uz2 * uz2);
        if u != 0.0 {
            let mut a = (ux1 * ux2 + uy1 * uy2 + uz1 * uz2) / u.sqrt();
            if a > 1. {
                a = 1.;
            } else if a < -1. {
                a = -1.;
            }
            tval = a.acos();
            if ux1 * (uy2 * z2 - uz2 * y2) + uy1 * (uz2 * x2 - ux2 * z2) + uz1 * (ux2 * y2 - uy2 * x2) < 0.0 {
                tval *= -1.;
            }
        } else {
            tval = 0.;
        }
        if tval > 3.14159 {
            tval -= 2. * 3.14159;
        }
        if tval < -3.14159 {
            tval += 2. * 3.14159;
        }
        tval * 180. / 3.14159
    }

    pub fn angle_val(&self, i: i32, j: i32, k: i32) -> f64 {
        let D1 = self.distance(i, j);
        let D2 = self.distance(j, k);
        let D3 = self.distance(i, k);
        let mut cos = (D1 * D1 + D2 * D2 - D3 * D3) / (2. * D1 * D2);
        if cos > 1. {
            cos = 1.;
        }
        if cos < -1. {
            cos = -1.;
        }
        cos.acos() * 180. / 3.14159
    }

    pub fn make_nonbond(&mut self) -> i32 {
        let mut n = 0usize;
        for i in 0..self.natoms {
            for j in 0..i {
                let mut found = false;
                for k in 0..self.nbonds as usize {
                    if found {
                        break;
                    }
                    let b = self.bonds[k];
                    if (b[0] == i && b[1] == j) || (b[0] == j && b[1] == i) {
                        found = true;
                    }
                }
                for k in 0..self.nangles as usize {
                    if found {
                        break;
                    }
                    let a = self.angles[k];
                    if a[0] == i {
                        if a[1] == j {
                            found = true;
                        } else if a[2] == j {
                            found = true;
                        }
                    } else if a[1] == i {
                        if a[0] == j {
                            found = true;
                        } else if a[2] == j {
                            found = true;
                        }
                    } else if a[2] == i {
                        if a[0] == j {
                            found = true;
                        } else if a[1] == j {
                            found = true;
                        }
                    }
                }
                if !found {
                    self.nonbondd[n] = self.distance(i, j);
                    self.nonbond[n] = [i, j];
                    n += 1;
                }
            }
        }
        n as i32
    }

    pub fn isTM(&self, a: i32) -> i32 {
        // may later be extended to all 5+ coord types
        let anum;
        if a > -1 {
            anum = self.anumbers[a as usize];
        } else {
            return 0;
        }
        let mut TM = 0;
        if anum > 1000 {
            TM = 2;
        } else if anum > 20 {
            if anum < 31 {
                TM = 1;
            } else if 38 < anum && anum < 49 {
                TM = 1;
            } else if 71 < anum && anum < 81 {
                TM = 1;
            }
        }
        TM
    }

    pub fn getR(&self, i: i32) -> f64 {
        let an = self.anumbers[i as usize];
        match an {
            1 => 1.3,
            3 => 2.65,
            4 => 2.0,
            5 => 1.75,
            6 => 1.67,
            7 => 1.66,
            8 => 1.65,
            9 => 1.6,
            11 => 3.3,
            12 => 3.1,
            13 => 2.6,
            14 => 2.6,
            15 => 2.5,
            16 => 2.45,
            17 => 2.1,
            19 => 4.0,
            20 => 3.5,
            21 => 4.5,
            22 => 4.2,
            23 => 4.0,
            24 => 3.5,
            25 => 3.4,
            26 => 3.3,
            27 => 3.0,
            28 => 3.0,
            29 => 3.0,
            30 => 3.0,
            31 => 2.8,
            32 => 2.8,
            33 => 2.7,
            34 => 2.55,
            35 => 2.7,
            37 => 4.0,
            38 => 3.5,
            39 => 4.5,
            40 => 3.35,
            41 => 3.3,
            42 => 3.3,
            43 => 3.3,
            44 => 3.2,
            45 => 3.15,
            46 => 3.15,
            47 => 3.25,
            48 => 3.27,
            49 => 3.0,
            50 => 3.0,
            51 => 2.9,
            52 => 2.9,
            53 => 2.8,
            55 => 4.2,
            72 => 3.3,
            73 => 3.3,
            74 => 3.3,
            75 => 3.3,
            76 => 3.3,
            77 => 3.35,
            78 => 3.35,
            79 => 3.45,
            80 => 3.25,
            81 => 3.25,
            82 => 3.25,
            83 => 3.25,
            84 => 3.25,
            85 => 3.25,
            _ => {
                gprint!(" Need to add atomic number {} (of atom {}) to getR! \n", an, i + 1);
                gsm_exit(1, "Need to add atomic number to getR");
            }
        }
    }

    pub fn distance(&self, i: i32, j: i32) -> f64 {
        let c = &self.coords;
        let (i, j) = (i as usize, j as usize);
        ((c[3 * i] - c[3 * j]) * (c[3 * i] - c[3 * j])
            + (c[3 * i + 1] - c[3 * j + 1]) * (c[3 * i + 1] - c[3 * j + 1])
            + (c[3 * i + 2] - c[3 * j + 2]) * (c[3 * i + 2] - c[3 * j + 2]))
            .sqrt()
    }

    pub fn bond_exists(&self, b1: i32, b2: i32) -> i32 {
        let mut found = 0;
        if self.bond_num(b1, b2) > -1 {
            found = 1;
        }
        found
    }

    pub fn bond_num(&self, b1: i32, b2: i32) -> i32 {
        let mut found = -1;
        for k1 in 0..self.nbonds as usize {
            let b = self.bonds[k1];
            if (b[0] == b1 && b[1] == b2) || (b[1] == b1 && b[0] == b2) {
                found = k1 as i32;
                break;
            }
        }
        found
    }

    pub fn angle_num(&self, b1: i32, b2: i32, b3: i32) -> i32 {
        let mut found = -1;
        for k1 in 0..self.nangles as usize {
            let a = self.angles[k1];
            if a[1] == b2 {
                if a[0] == b1 && a[2] == b3 {
                    found = k1 as i32;
                    break;
                } else if a[2] == b1 && a[0] == b3 {
                    found = k1 as i32;
                    break;
                }
            }
        }
        found
    }

    pub fn tor_num(&self, b1: i32, b2: i32, b3: i32, b4: i32) -> i32 {
        let mut found = -1;
        for k1 in 0..self.ntor as usize {
            let t = self.torsions[k1];
            if t[1] == b2 && t[2] == b3 {
                if t[0] == b1 && t[3] == b4 {
                    found = k1 as i32;
                    break;
                }
            }
            if t[2] == b2 && t[1] == b3 {
                if t[3] == b1 && t[0] == b4 {
                    found = k1 as i32;
                    break;
                }
            }
        }
        found
    }

    pub fn close_bond(&self, i: i32) -> f64 {
        let A = 0.2;
        let mut val: f64;
        let a1 = self.bonds[i as usize][0];
        let a2 = self.bonds[i as usize][1];
        let d = self.distance(a1, a2);
        let dr = (self.getR(a1) + self.getR(a2)) / 2.;
        val = (-A * (d - dr)).exp();
        if val > 1. {
            val = 1.;
        }
        val
    }

    pub fn close_angle(&self, i: i32) -> f64 {
        let A = 0.1;
        let a = self.angles[i as usize];
        let d1 = self.distance(a[0], a[1]);
        let d2 = self.distance(a[1], a[2]);
        let dr1 = (self.getR(a[0]) + self.getR(a[1])) / 2.;
        let dr2 = (self.getR(a[1]) + self.getR(a[2])) / 2.;
        let mut val1 = (-A * (d1 - dr1)).exp();
        let mut val2 = (-A * (d2 - dr2)).exp();
        if val1 > 1. {
            val1 = 1.;
        }
        if val2 > 1. {
            val2 = 1.;
        }
        val1 * val2
    }

    pub fn close_tor(&self, i: i32) -> f64 {
        let A = 0.01;
        let t = self.torsions[i as usize];
        let d1 = self.distance(t[0], t[1]);
        let d2 = self.distance(t[1], t[2]);
        let d3 = self.distance(t[2], t[3]);
        let dr1 = (self.getR(t[0]) + self.getR(t[1])) / 2.;
        let dr2 = (self.getR(t[1]) + self.getR(t[2])) / 2.;
        let dr3 = (self.getR(t[2]) + self.getR(t[3])) / 2.;
        let mut val1 = (-A * (d1 - dr1)).exp();
        let mut val2 = (-A * (d2 - dr2)).exp();
        let mut val3 = (-A * (d3 - dr3)).exp();
        if val1 > 1. {
            val1 = 1.;
        }
        if val2 > 1. {
            val2 = 1.;
        }
        if val3 > 1. {
            val3 = 1.;
        }
        val1 * val2 * val3
    }

    /// `void ICoord::structure_read(string xyzfile)` (from the run's in-memory files).
    pub fn structure_read(&mut self, xyzfile: &str) {
        let content = match read_file(xyzfile) {
            Some(c) => c,
            None => {
                gprint!("!!!!Error opening xyz file!!!!\n");
                gsm_exit(-1, "Error opening xyz file");
            }
        };
        let lines: Vec<&str> = content.lines().collect();
        let mut li = 0usize;
        let mut getline = || -> Option<String> {
            let r = lines.get(li).map(|s| s.to_string());
            li += 1;
            r
        };
        if let Some(mut line) = getline() {
            cleanstring(&mut line);
            self.natoms = c_atoi(&line);
        }
        gprint!("  natoms: {}\n", self.natoms);
        let _ = getline();
        let n = self.natoms as usize;
        self.anumbers = vec![0; 1 + n];
        self.amasses = vec![0.0; 1 + n];
        self.amasses3 = vec![0.0; 1 + 3 * n];
        self.anames = vec![String::new(); 1 + n];
        let mut atom_lines = Vec::with_capacity(n);
        for i in 0..n {
            let mut line = getline().unwrap_or_default();
            cleanstring(&mut line);
            let tok_line = tokenize(&line, " \t");
            self.anames[i] = tok_line[0].clone();
            self.anumbers[i] = ptable::atom_number(&self.anames[i]);
            self.amasses[i] = ptable::atom_mass(self.anumbers[i]);
            let m = self.amasses[i];
            self.amasses3[3 * i] = m;
            self.amasses3[3 * i + 1] = m;
            self.amasses3[3 * i + 2] = m;
            atom_lines.push(tok_line);
        }
        // (the C++ reopens the file and reads it again for the coordinates: same lines)
        self.coords = vec![0.0; n * 3];
        self.coords0 = vec![0.0; n * 3];
        for j in 0..n {
            let tok_line = &atom_lines[j];
            self.coords[3 * j] = c_atof(&tok_line[1]);
            self.coords[3 * j + 1] = c_atof(&tok_line[2]);
            self.coords[3 * j + 2] = c_atof(&tok_line[3]);
        }
        for i in 0..3 * n {
            self.coords0[i] = self.coords[i];
        }
    }

    /// `void ICoord::write_ic(string filename)`
    pub fn write_ic(&self, filename: &str) {
        let mut s = String::new();
        s += &format!(" natoms: {}\n", self.natoms);
        s += &format!(" bonds: {}\n", self.nbonds);
        for i in 0..self.nbonds as usize {
            s += &format!(" {} {}\n", self.bonds[i][0], self.bonds[i][1]);
        }
        s += &format!(" angles: {}\n", self.nangles);
        for i in 0..self.nangles as usize {
            s += &format!(" {} {} {}\n", self.angles[i][0], self.angles[i][1], self.angles[i][2]);
        }
        s += &format!(" torsions: {}\n", self.ntor);
        for i in 0..self.ntor as usize {
            let t = self.torsions[i];
            s += &format!(" {} {} {} {}\n", t[0], t[1], t[2], t[3]);
        }
        write_file(filename, &s);
    }

    // ---------------- optic.cpp ----------------

    /// `union_ic(ICoord ic1, ICoord ic2)`: by value in the C++, but it only reads ic1/ic2 (no writes into their
    /// arrays), so `&ICoord` is exact. A caller doing `x.union_ic(x, y)` must pass a clone of x as ic1.
    pub fn union_ic(&mut self, ic1: &ICoord, ic2: &ICoord) -> i32 {
        let maxbonds = (ic1.nbonds + ic2.nbonds) as usize;
        let maxangles = (ic1.nangles + ic2.nangles) as usize;
        let maxtor = (ic1.ntor + ic2.ntor) as usize;
        let mut bond_list = vec![[0i32; 2]; maxbonds];
        let mut angle_list = vec![[0i32; 3]; maxangles];
        let mut tor_list = vec![[0i32; 4]; maxtor];
        let mut bond_miss = vec![-1i32; maxbonds];
        let mut angle_miss = vec![-1i32; maxangles];
        let mut tor_miss = vec![-1i32; maxtor];
        let mut nbond_miss = 0usize;
        let mut nangle_miss = 0usize;
        let mut ntor_miss = 0usize;
        self.nbonds = 0;
        self.nangles = 0;
        self.ntor = 0;
        let mut nbonds0 = 0usize;
        let mut nangles0 = 0usize;
        let mut ntor0 = 0usize;
        gprint!(" ic1.nbonds: {} ic2.nbonds: {} \n", ic1.nbonds, ic2.nbonds);
        // go through first struct, add bonds to list and id missing bonds in second struct
        for i in 0..ic2.nbonds as usize {
            let mut found = 0;
            for j in 0..ic1.nbonds as usize {
                let (b2, b1) = (ic2.bonds[i], ic1.bonds[j]);
                if b2[0] == b1[0] && b2[1] == b1[1] {
                    found = 1;
                } else if b2[1] == b1[0] && b2[0] == b1[1] {
                    found = 1;
                } else if b2[0] == b1[1] && b2[1] == b1[0] {
                    found = 1;
                }
                if found != 0 {
                    break;
                }
            }
            if found == 0 {
                bond_miss[nbond_miss] = i as i32;
                nbond_miss += 1;
            }
        }
        for j in 0..ic1.nbonds as usize {
            bond_list[nbonds0] = ic1.bonds[j];
            nbonds0 += 1;
        }
        for i in 0..nbond_miss {
            bond_list[nbonds0] = ic2.bonds[bond_miss[i] as usize];
            nbonds0 += 1;
        }
        for i in 0..ic2.nangles as usize {
            let mut found = 0;
            for j in 0..ic1.nangles as usize {
                let (a2, a1) = (ic2.angles[i], ic1.angles[j]);
                if a2[1] == a1[1] {
                    if a2[0] == a1[0] && a2[2] == a1[2] {
                        found = 1;
                    }
                    if a2[0] == a1[2] && a2[2] == a1[0] {
                        found = 1;
                    }
                }
                if found != 0 {
                    break;
                }
            }
            if found == 0 {
                angle_miss[nangle_miss] = i as i32;
                nangle_miss += 1;
            }
        }
        for j in 0..ic1.nangles as usize {
            angle_list[nangles0] = ic1.angles[j];
            nangles0 += 1;
        }
        for i in 0..nangle_miss {
            angle_list[nangles0] = ic2.angles[angle_miss[i] as usize];
            nangles0 += 1;
        }
        for i in 0..ic2.ntor as usize {
            let mut found = 0;
            for j in 0..ic1.ntor as usize {
                let (t2, t1) = (ic2.torsions[i], ic1.torsions[j]);
                if t2[1] == t1[1] && t2[2] == t1[2] {
                    if t2[0] == t1[0] && t2[3] == t1[3] {
                        found = 1;
                    }
                }
                // (sic: the C++ tests t2[2]==t1[1] twice, never t2[1]==t1[2])
                if t2[2] == t1[1] && t2[2] == t1[1] {
                    if t2[0] == t1[3] && t2[3] == t1[0] {
                        found = 1;
                    }
                }
                if found != 0 {
                    break;
                }
            }
            if found == 0 {
                tor_miss[ntor_miss] = i as i32;
                ntor_miss += 1;
            }
        }
        for j in 0..ic1.ntor as usize {
            tor_list[ntor0] = ic1.torsions[j];
            ntor0 += 1;
        }
        for i in 0..ntor_miss {
            tor_list[ntor0] = ic2.torsions[tor_miss[i] as usize];
            ntor0 += 1;
        }
        gprint!(" saving bond union: {} ", nbonds0);
        for i in 0..ic1.nbonds as usize {
            self.bonds[i] = bond_list[i];
        }
        self.nbonds = ic1.nbonds;
        for i in ic1.nbonds as usize..nbonds0 {
            self.bonds[i] = bond_list[i];
        }
        self.nbonds = nbonds0 as i32;
        gprint!(" saving angle union: {} ", nangles0);
        for i in 0..ic1.nangles as usize {
            self.angles[i] = angle_list[i];
        }
        self.nangles = ic1.nangles;
        for i in ic1.nangles as usize..nangles0 {
            self.angles[i] = angle_list[i];
        }
        self.nangles = nangles0 as i32;
        gprint!(" saving torsion union: {} ", ntor0);
        for i in 0..ic1.ntor as usize {
            self.torsions[i] = tor_list[i];
        }
        self.ntor = ic1.ntor;
        for i in ic1.ntor as usize..ntor0 {
            self.torsions[i] = tor_list[i];
        }
        self.ntor = ntor0 as i32;
        gprint!(" total number of coordinates: {:3} \n", self.nbonds + self.nangles + self.ntor);
        gprint!("\n");
        self.update_ic();
        0
    }

    /// `copy_ic(ICoord ic1)`: by value in the C++; only reads ic1.
    pub fn copy_ic(&mut self, ic1: &ICoord) -> i32 {
        for i in 0..ic1.nbonds as usize {
            self.bonds[i] = ic1.bonds[i];
        }
        for i in 0..ic1.nangles as usize {
            self.angles[i] = ic1.angles[i];
        }
        for i in 0..ic1.ntor as usize {
            self.torsions[i] = ic1.torsions[i];
        }
        self.nbonds = ic1.nbonds;
        self.nangles = ic1.nangles;
        self.ntor = ic1.ntor;
        0
    }

    // ---------------- print.cpp ----------------

    pub fn print_xyz(&self) {
        gprint!(" {} \n", self.natoms);
        gprint!("\n");
        for i in 0..self.natoms as usize {
            gprint!("  {}", self.anames[i]);
            gprint!(" {:.6} {:.6} {:.6} \n", self.coords[3 * i], self.coords[3 * i + 1], self.coords[3 * i + 2]);
        }
    }

    pub fn print_ic(&self) {
        gprint!("\n printing internals \n");
        gprint!(" number of bonds: {}\n", self.nbonds);
        for i in 0..self.nbonds as usize {
            gprint!(
                " bond {:2}: {:2} to {:2}: {:5.2} \n",
                i + 1,
                self.bonds[i][0] + 1,
                self.bonds[i][1] + 1,
                self.bondd[i]
            );
        }
        gprint!("\n");
        gprint!(" number of angles: {}\n", self.nangles);
        for i in 0..self.nangles as usize {
            let a = self.angles[i];
            gprint!(" angle {:3}: {:2} {:2} {:2}: {:6.1} \n", i + 1, a[0] + 1, a[1] + 1, a[2] + 1, self.anglev[i]);
        }
        gprint!("\n");
        gprint!(" number of torsions: {}\n", self.ntor);
        for i in 0..self.ntor as usize {
            let t = self.torsions[i];
            gprint!(
                " torsion {:3}: {:2} {:2} {:2} {:2}: {:6.1} \n",
                i + 1,
                t[0] + 1,
                t[1] + 1,
                t[2] + 1,
                t[3] + 1,
                self.torv[i]
            );
        }
        gprint!("\n");
        gprint!(" number of improper torsions: {}\n", self.nimptor);
        for i in 0..self.nimptor as usize {
            let t = self.imptor[i];
            gprint!(
                " imptor {:2}: {:2} {:2} {:2} {:2}: {:.1} \n",
                i + 1,
                t[0] + 1,
                t[1] + 1,
                t[2] + 1,
                t[3] + 1,
                self.imptorv[i]
            );
        }
        gprint!("\n");
        gprint!(" number of nonbonds: {}\n", self.n_nonbond);
        gprint!("\n");
    }

    pub fn print_bonds(&self) {
        gprint!("\n printing internals \n");
        gprint!(" number of bonds: {}\n", self.nbonds);
        for i in 0..self.nbonds as usize {
            gprint!(" bond {}: {} to {}: {:.4} \n", i + 1, self.bonds[i][0] + 1, self.bonds[i][1] + 1, self.bondd[i]);
        }
        gprint!("\n");
    }

    fn xyz_save_text(&self, comment: &str) -> String {
        let mut s = String::new();
        s += &format!(" {}\n", self.natoms);
        s += &format!(" {}\n", comment);
        for i in 0..self.natoms as usize {
            s += &format!("  {}", self.anames[i]);
            s += &format!(" {:.6} {:.6} {:.6}\n", self.coords[3 * i], self.coords[3 * i + 1], self.coords[3 * i + 2]);
        }
        s
    }

    /// `print_xyz_save(string xyzfile_string)`
    pub fn print_xyz_save(&self, xyzfile_string: &str) {
        // xyzfile << " " << " " << endl;
        let s = self.xyz_save_text(" ");
        write_file(xyzfile_string, &s);
    }

    /// `print_xyz_save(string xyzfile_string, double energy)`
    pub fn print_xyz_save_e(&self, xyzfile_string: &str, energy: f64) {
        let s = self.xyz_save_text(&format!("{:.6}", energy));
        write_file(xyzfile_string, &s);
    }

    // ---------------- mem.cpp ----------------

    pub fn alloc_mem(&mut self) {
        let n = self.natoms as usize;
        self.farBond = 1.0;
        self.grad = vec![0.0; 3 * n];
        self.nbonds = 0;
        self.max_bonds = (n * n + 8) as i32;
        // C++: bondd/anglev/torv/imptorv/nonbondd/ffR/ffeps are new double[] (uninitialized; in practice fresh
        // zero pages, e.g. gsm.out prints bondd 0.00 for bonds added by linear_ties). Zeros here.
        self.bonds = vec![[0; 2]; self.max_bonds as usize];
        self.bondd = vec![0.0; self.max_bonds as usize];
        self.nangles = 0;
        self.max_angles = (n * 24) as i32;
        self.angles = vec![[0; 3]; self.max_angles as usize];
        self.anglev = vec![0.0; self.max_angles as usize];
        self.ntor = 0;
        self.max_torsions = (n * 60) as i32;
        self.torsions = vec![[0; 4]; self.max_torsions as usize];
        self.torv = vec![0.0; self.max_torsions as usize];
        self.nimptor = 0;
        self.max_imptor = (n * 10) as i32;
        self.imptor = vec![[0; 4]; self.max_imptor as usize];
        self.imptorv = vec![0.0; self.max_imptor as usize];
        self.n_nonbond = 0;
        self.max_nonbond = (n * n) as i32;
        self.nonbond = vec![[0; 2]; self.max_nonbond as usize];
        self.nonbondd = vec![0.0; self.max_nonbond as usize];
        self.coordn = vec![0; n];
        self.ffR = vec![0.0; n];
        self.ffeps = vec![0.0; n];
        self.frozen = None;
    }

    /// `freemem()`: the C++ deletes these arrays (the bonds/angles/nonbond rows, not the row tables); cleared here.
    pub fn freemem(&mut self) {
        self.grad = Vec::new();
        self.bonds = Vec::new();
        self.angles = Vec::new();
        self.nonbond = Vec::new();
        self.anumbers = Vec::new();
        self.amasses = Vec::new();
        self.amasses3 = Vec::new();
        self.anames = Vec::new();
        self.coords0 = Vec::new();
        self.coordsts = Vec::new();
        self.coords = Vec::new();
    }

    // ---------------- mm_grad.cpp (mm_init only; init/init_file and bmat.cpp's opt_a/create_prima call it) ------

    pub fn mm_init(&mut self) {
        for i in 0..self.natoms as usize {
            let (r, e) = match self.anumbers[i] {
                1 => (1.2, 0.002),
                2 => (1.4, 0.002),
                5 => (1.7, 0.005),
                6 => (1.7, 0.005),
                7 => (1.55, 0.005),
                8 => (1.52, 0.005),
                9 => (1.6, 0.0005),
                13 => (2.8, 0.002),
                14 => (2.1, 0.002),
                15 => (1.8, 0.002),
                16 => (1.8, 0.002),
                17 => (1.8, 0.002),
                27 => (2.0, 0.005),
                40 => (3.5, 0.005),
                _ => {
                    gprint!(" Problem with mm_init() \n");
                    continue;
                }
            };
            self.ffR[i] = r;
            self.ffeps[i] = e;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::{with_ctx, Engine, EvalResult, RunCtx};
    use std::collections::HashMap;
    use std::sync::Arc;

    struct NoEngine;
    impl Engine for NoEngine {
        fn eval(&self, _ids: &[i32], coords: &[Vec<f64>]) -> Vec<EvalResult> {
            vec![Err("no engine in tests".into()); coords.len()]
        }
    }

    fn ctx() -> Arc<RunCtx> {
        RunCtx::new(Arc::new(NoEngine), HashMap::new(), true)
    }

    fn data_dir(case: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(case)
    }

    /// natoms, names, atomic numbers, coordinates of scratch/initial0000.xyz (line 2 is a comment).
    fn read_xyz(text: &str) -> (i32, Vec<String>, Vec<i32>, Vec<f64>) {
        let lines: Vec<&str> = text.lines().collect();
        let n = c_atoi(lines[0].trim());
        let mut names = Vec::new();
        let mut anum = Vec::new();
        let mut xyz = Vec::new();
        for l in &lines[2..2 + n as usize] {
            let t = tokenize(l, " \t");
            names.push(t[0].clone());
            anum.push(ptable::atom_number(&t[0]));
            for k in 1..4 {
                xyz.push(c_atof(&t[k]));
            }
        }
        (n, names, anum, xyz)
    }

    /// ADD and BREAK pairs (0-based) of an ISOMERS file, as GString::isomer_init reads them.
    fn read_isomers(text: &str) -> (Vec<[i32; 2]>, Vec<[i32; 2]>) {
        let mut add = Vec::new();
        let mut brk = Vec::new();
        for line in text.lines() {
            if line.contains("ADD") {
                let t = tokenize(line, " \t");
                add.push([c_atoi(&t[1]) - 1, c_atoi(&t[2]) - 1]);
            }
            if line.contains("BREAK") {
                let t = tokenize(line, " \t");
                brk.push([c_atoi(&t[1]) - 1, c_atoi(&t[2]) - 1]);
            }
        }
        (add, brk)
    }

    /// Test-only copy of GString::set_ssm_bonds for SSM with BOND_FRAGMENTS=1 (no BOND/ANGLE/TORSION lines).
    fn set_ssm_bonds(ic1: &mut ICoord, add: &[[i32; 2]], brk: &[[i32; 2]]) {
        gprint!("\n setting SSM bonds \n");
        gprint!(" nbonds: {:2} nangles: {:2} ntor: {:2} \n", ic1.nbonds, ic1.nangles, ic1.ntor);
        ic1.isOpt = 0;
        for p in add {
            if ic1.bond_exists(p[0], p[1]) == 0 {
                let nb = ic1.nbonds as usize;
                ic1.bonds[nb] = *p;
                ic1.nbonds += 1;
                gprint!(" added add bond: {} {} \n", p[0] + 1, p[1] + 1);
            }
        }
        for p in brk {
            if ic1.bond_exists(p[0], p[1]) == 0 {
                let nb = ic1.nbonds as usize;
                ic1.bonds[nb] = *p;
                ic1.nbonds += 1;
                gprint!(" added brk bond: {} {} \n", p[0] + 1, p[1] + 1);
            }
        }
        ic1.ic_create_nobonds();
    }

    /// Replays GString::String_Method_Optimization (SSM, BOND_FRAGMENTS 1) from ic1/ic2 creation through the
    /// bondsic union and returns the log.
    fn replay(xyz: &str, iso: &str) -> String {
        let (n, names, anum, coords) = read_xyz(xyz);
        let (add, brk) = read_isomers(iso);
        let c = ctx();
        with_ctx(&c, || {
            let mut ic1 = ICoord::new();
            let mut ic2 = ICoord::new();
            ic1.alloc(n);
            ic2.alloc(n);
            ic1.isOpt = 1;
            ic1.farBond = 1.;
            ic2.isOpt = 1;
            ic2.farBond = 1.;
            ic1.reset(n, &names, &anum, &coords);
            // SSM: the string's last node starts as a copy of the first
            ic2.reset(n, &names, &anum, &coords);
            ic1.ic_create();
            ic2.ic_create();
            gprint!("  not using break_planes \n");
            set_ssm_bonds(&mut ic1, &add, &brk);
            gprint!(" printing ic1 ic's \n");
            ic1.print_ic();
            let mut newic = ICoord::new();
            newic.alloc(n);
            newic.reset(n, &names, &anum, &coords);
            newic.union_ic(&ic1, &ic2);
            let mut intic = ICoord::new();
            intic.alloc(n);
            intic.reset(n, &names, &anum, &coords);
            intic.copy_ic(&newic);
            assert_eq!((intic.nbonds, intic.nangles, intic.ntor), (newic.nbonds, newic.nangles, newic.ntor));
            assert_eq!(intic.torsions[..intic.ntor as usize], newic.torsions[..newic.ntor as usize]);
            gprint!("\n actual IC's \n");
            newic.print_ic();
            gprint!("\n");
            ic1.isOpt = 0;
            ic2.isOpt = 0;
            ic1.ic_create();
            ic2.ic_create();
            let mut bondsic = ICoord::new();
            bondsic.alloc(n);
            bondsic.reset(n, &names, &anum, &coords);
            bondsic.union_ic(&ic1, &ic2);
        });
        c.log_text()
    }

    fn check_case(case: &str) {
        check_dir(&data_dir(case), case);
    }

    /// `dir` holds initial0000.xyz, ISOMERS0000 and expected.txt (the gsm.out lines from the first
    /// " isOpt: 1 use_xyz: 0" up to " Number of OpenMP threads").
    fn check_dir(dir: &std::path::Path, case: &str) {
        let xyz = std::fs::read_to_string(dir.join("initial0000.xyz")).unwrap();
        let iso = std::fs::read_to_string(dir.join("ISOMERS0000")).unwrap();
        let want = std::fs::read_to_string(dir.join("expected.txt")).unwrap();
        check_texts(&xyz, &iso, &want, case);
    }

    fn check_texts(xyz: &str, iso: &str, want: &str, case: &str) {
        let got = replay(xyz, iso);
        if got != want {
            let g: Vec<&str> = got.lines().collect();
            let w: Vec<&str> = want.lines().collect();
            for k in 0..g.len().max(w.len()) {
                let (a, b) = (g.get(k).copied().unwrap_or("<EOF>"), w.get(k).copied().unwrap_or("<EOF>"));
                if a != b {
                    panic!("{case}: first difference at line {}:\n got:  {a:?}\n want: {b:?}", k + 1);
                }
            }
            panic!("{case}: texts differ only in trailing newlines");
        }
    }

    /// Every run directory listed (whitespace separated) in $GSM_REF_DIRS: each needs scratch/initial0000.xyz,
    /// scratch/ISOMERS0000 and gsm.out. `GSM_REF_DIRS="..." cargo test --offline -- --ignored all_ref_dirs`
    #[test]
    #[ignore]
    fn all_ref_dirs() {
        let dirs = std::env::var("GSM_REF_DIRS").unwrap_or_default();
        let mut n = 0;
        for d in dirs.split_whitespace() {
            let d = std::path::Path::new(d);
            let out = std::fs::read_to_string(d.join("gsm.out")).unwrap();
            let mut keep = false;
            let mut exp = String::new();
            for l in out.split_inclusive('\n') {
                if !keep && l == " isOpt: 1 use_xyz: 0 \n" {
                    keep = true;
                }
                if l.starts_with(" Number of OpenMP threads") {
                    break;
                }
                if keep {
                    exp.push_str(l);
                }
            }
            let xyz = std::fs::read_to_string(d.join("scratch/initial0000.xyz")).unwrap();
            let iso = std::fs::read_to_string(d.join("scratch/ISOMERS0000")).unwrap();
            check_texts(&xyz, &iso, &exp, &d.display().to_string());
            n += 1;
        }
        eprintln!("checked {n} run directories");
    }

    #[test]
    fn gsm_out_segsm9() {
        check_case("segsm9");
    }
    #[test]
    fn gsm_out_segsm14() {
        check_case("segsm14");
    }
    #[test]
    fn gsm_out_segsm16a() {
        check_case("segsm16a");
    }
    #[test]
    fn gsm_out_segsm16b() {
        check_case("segsm16b");
    }
    #[test]
    fn gsm_out_segsm22a() {
        check_case("segsm22a");
    }
    #[test]
    fn gsm_out_segsm22b() {
        check_case("segsm22b");
    }
    #[test]
    fn gsm_out_ugi44a() {
        check_case("ugi44a");
    }
    #[test]
    fn gsm_out_ugi44b() {
        check_case("ugi44b");
    }
    #[test]
    fn gsm_out_ugi44c() {
        check_case("ugi44c");
    }
    #[test]
    fn gsm_out_ugi44d() {
        check_case("ugi44d");
    }

    fn geom(xyz: &[f64]) -> ICoord {
        let n = (xyz.len() / 3) as i32;
        let mut ic = ICoord::new();
        ic.alloc(n);
        ic.coords.copy_from_slice(xyz);
        ic
    }

    #[test]
    fn distance_angle_torsion_values() {
        // 0:(0,0,0) 1:(1,0,0) 2:(1,1,0) 3:(1,1,1) 4:(2,0,0) 5:(3,4,0)
        let ic = geom(&[0., 0., 0., 1., 0., 0., 1., 1., 0., 1., 1., 1., 2., 0., 0., 3., 4., 0.]);
        assert_eq!(ic.distance(0, 5), 5.0);
        assert_eq!(ic.distance(0, 1), 1.0);
        assert!((ic.distance(0, 3) - 3f64.sqrt()).abs() < 1e-15);
        // right angle: acos(0)*180/3.14159 = 90.0000765...
        let a90 = ic.angle_val(0, 1, 2);
        assert!((a90 - (std::f64::consts::FRAC_PI_2 * 180. / 3.14159)).abs() < 1e-12);
        assert!((a90 - 90.0).abs() < 1e-3);
        // linear angle: cos clamps at -1, acos = pi
        let a180 = ic.angle_val(0, 1, 4);
        assert!((a180 - std::f64::consts::PI * 180. / 3.14159).abs() < 1e-12);
        // 45 degrees: 0-1-(2,1,0)? use atoms 2-0-1: angle at 0 between (1,1,0) and (1,0,0)
        assert!((ic.angle_val(2, 0, 1) - 45.0 * std::f64::consts::PI / 3.14159).abs() < 1e-9);
        // torsion 0-1-2-3: (0,0,0)-(1,0,0)-(1,1,0)-(1,1,1): +/-90 degrees
        let t = ic.torsion_val(0, 1, 2, 3);
        assert!((t.abs() - 90.0).abs() < 1e-3, "{t}");
        // sign by hand: u1 = b1 x b2 = (0,0,1), u2 = b2 x b3 = (1,0,0), u1.(u2 x b2) = +1 > 0: +90
        assert!(t > 0.0, "{t}");
        assert!((ic.torsion_val(3, 2, 1, 0) - t).abs() < 1e-12);
        // cis (0) and trans (180) torsions
        let cis = geom(&[0., 1., 0., 0., 0., 0., 1., 0., 0., 1., 1., 0.]);
        assert_eq!(cis.torsion_val(0, 1, 2, 3), 0.0);
        let trans = geom(&[0., 1., 0., 0., 0., 0., 1., 0., 0., 1., -1., 0.]);
        let tt = trans.torsion_val(0, 1, 2, 3);
        // acos(-1) = pi > 3.14159, so the C++ wraps it to pi - 2*3.14159 = -180.0001...
        assert!((tt - (std::f64::consts::PI - 2. * 3.14159) * 180. / 3.14159).abs() < 1e-12, "{tt}");
        // collinear: u == 0 gives 0
        let lin = geom(&[0., 0., 0., 1., 0., 0., 2., 0., 0., 3., 1., 0.]);
        assert_eq!(lin.torsion_val(0, 1, 2, 3), 0.0);
        // 60 degree dihedral by hand: a=(1,0,0) b=(0,0,0) c=(0,0,1) d=(cos60, sin60, 1)
        let h = 3f64.sqrt() / 2.;
        let d60 = geom(&[1., 0., 0., 0., 0., 0., 0., 0., 1., 0.5, h, 1.]);
        let v = d60.torsion_val(0, 1, 2, 3);
        assert!((v.abs() - 60.0 * std::f64::consts::PI / 3.14159).abs() < 1e-9, "{v}");
    }

    #[test]
    fn c_parsers() {
        assert_eq!(c_atof("1.5abc"), 1.5);
        assert_eq!(c_atof("  -2.25e1x"), -22.5);
        assert_eq!(c_atof("abc"), 0.0);
        assert_eq!(c_atof("1e"), 1.0);
        assert_eq!(c_atoi(" 44 "), 44);
        assert_eq!(c_atoi("-3x"), -3);
        let mut s = String::from(" ,.C 1 2 3 # comment");
        cleanstring(&mut s);
        assert_eq!(s, "C 1 2 3 ");
        assert_eq!(tokenize("  a \tb  c", " \t"), vec!["a", "b", "c"]);
    }

    #[test]
    fn init_file_reads_structure() {
        let c = ctx();
        c.files.lock().unwrap().insert("s.xyz".into(), "3\ncomment\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n".into());
        with_ctx(&c, || {
            let mut ic = ICoord::new();
            ic.init_file("s.xyz");
            assert_eq!(ic.natoms, 3);
            assert_eq!(ic.anumbers[..3], [8, 1, 1]);
            assert_eq!(ic.nbonds, 2);
            assert_eq!(ic.nangles, 1);
            assert_eq!(ic.ffR[..3], [1.52, 1.2, 1.2]);
        });
        assert!(c.log_text().contains(" initializing MM parameters \n"));
    }
}
