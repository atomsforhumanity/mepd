//! molecularGSM's GString (GSM/gstring.cpp, reference commit cd668e0, with the mepd fork's parallel `opt_steps`
//! of afb8c83): the string driver of DE-GSM and SE-GSM/SSM -- string growth, optimization iterations,
//! reparametrization, climbing image / exact TS node, SSM driving coordinates.
//!
//! Ported function by function with the C++ names, control flow, constants, printf text and file names. Where the
//! port departs from the C++ (undefined behavior, by-value ICoord copies, signatures) the place is marked `C++:`.
//!
//! Notes that apply to the whole file:
//! * `allcoords[n]` of the C++ is a pointer to `icoords[n].coords`; it is read as `icoords[n].coords` here.
//!   `GString::coords` is separate storage (the input structures), as in the C++.
//! * `ICoord::opt_constraint(double* C)` normalizes C in place, and `opt_c` passes its C to it; both take
//!   `&mut [f64]`, so callers see what the C++ left there (addNode copies ictan0 after the normalization).
//! * The driving-coordinate lists (ADD/BREAK/BOND/ANGLE/TORSION) are Vecs without the C++'s 10-entry limit.
//! * The small helpers the driver needs from StringTools, PTable, Utils and Eckart are private items below.

#![allow(non_snake_case, unused_assignments, unused_variables, clippy::all)]


use crate::grad::Gradient;
use crate::icoord::ICoord;
use crate::run::{self, gsm_exit};
use crate::utils::{check_array, close_val, sign};

type M = Vec<Vec<f64>>;

#[inline]
fn u(i: i32) -> usize {
    debug_assert!(i >= 0, "negative index {i}");
    i as usize
}

// ------------------------------------------------------------------------------------------------------------
// C library and StringTools helpers
// ------------------------------------------------------------------------------------------------------------

/// C `atoi`: leading whitespace, optional sign, digits; 0 when there are none.
fn c_atoi(s: &str) -> i32 {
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
    v.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// C `atof` (strtod on the longest valid prefix; decimal, inf, nan); 0 when there is none.
fn c_atof(s: &str) -> f64 {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let rest = &s[i..].to_ascii_lowercase();
    if rest.starts_with("inf") || rest.starts_with("nan") {
        let neg = start < b.len() && b[start] == b'-';
        let v = if rest.starts_with("inf") { f64::INFINITY } else { f64::NAN };
        return if neg { -v } else { v };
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
    let mant_end = i;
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
            i = j;
        }
    }
    let txt = &s[start..i];
    txt.parse::<f64>()
        .unwrap_or_else(|_| s[start..mant_end].parse::<f64>().unwrap_or(0.0))
}

/// `StringTools::tokenize`
fn tokenize(s: &str, delims: &str) -> Vec<String> {
    s.split(|c: char| delims.contains(c)).filter(|t| !t.is_empty()).map(|t| t.to_string()).collect()
}

/// `StringTools::cleanstring` / `newCleanString`: drop leading " \t,.;" characters and everything from '#'.
fn clean_string(line: &str) -> String {
    let delims = " \t,.;";
    let istart = line.find(|c: char| !delims.contains(c)).unwrap_or(line.len());
    let iend = line.find('#').unwrap_or(line.len());
    let s = &line[..iend];
    // line.erase(0, istart): erases min(istart, size) characters
    if istart >= s.len() {
        String::new()
    } else {
        s[istart..].to_string()
    }
}

/// `StringTools::trimRight`
fn trim_right(s: &str) -> String {
    s.trim_end_matches(|c| c == ' ' || c == '\t').to_string()
}

/// `StringTools::int2str(integer, size, "0")` (non-negative integers)
fn int2str(i: i32, size: usize) -> String {
    format!("{:0width$}", i, width = size)
}

/// `cout << x` for a double with the default stream flags (%g, precision 6).
fn fmt_g(x: f64) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let prec = 6i32;
    let e_repr = format!("{:.*e}", (prec - 1) as usize, x);
    let (mant, exp) = e_repr.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if exp < -4 || exp >= prec {
        let m = strip(mant);
        let sgn = if exp < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", m, sgn, exp.abs())
    } else {
        let decimals = (prec - 1 - exp).max(0) as usize;
        strip(&format!("{:.*}", decimals, x))
    }
}

/// `std::getline` on an `ifstream` over an in-memory file, with its eof/fail flags.
struct LineReader {
    s: Vec<u8>,
    pos: usize,
    eof: bool,
    fail: bool,
}

impl LineReader {
    fn new(s: &str) -> LineReader {
        LineReader { s: s.as_bytes().to_vec(), pos: 0, eof: false, fail: false }
    }
    /// Returns the stream state after the call (true: good). `line` is left unchanged when the stream was not
    /// good before the call, as libstdc++ does.
    fn getline(&mut self, line: &mut String) -> bool {
        if self.eof || self.fail {
            self.fail = true;
            return false;
        }
        line.clear();
        let mut extracted = 0usize;
        let mut buf = Vec::new();
        loop {
            if self.pos >= self.s.len() {
                self.eof = true;
                break;
            }
            let c = self.s[self.pos];
            self.pos += 1;
            extracted += 1;
            if c == b'\n' {
                break;
            }
            buf.push(c);
        }
        *line = String::from_utf8_lossy(&buf).into_owned();
        if extracted == 0 {
            self.fail = true;
        }
        !self.fail
    }
}

// ------------------------------------------------------------------------------------------------------------
// PTable (GSM/pTable.cpp)
// ------------------------------------------------------------------------------------------------------------

const ATOM_SYMBOL: [&str; 103] = [
    "00", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K",
    "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La",
    "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os",
    "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am",
    "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No",
];

const ATOM_MASSES: [f64; 103] = [
    -1.00, 1.0079, 4.0026, 6.941, 9.0121, 10.811, 12.010, 14.006, 15.999, 18.998, 20.179, 22.989, 24.305, 26.981,
    28.085, 30.973, 32.065, 35.453, 39.948, 39.098, 40.078, 44.955, 47.867, 50.941, 51.996, 54.00, 55.845, 58.933,
    58.693, 63.546, 65.409, 69.723, 72.64, 74.921, 78.96, 79.904, 83.798, 85.467, 87.62, 88.905, 91.224, 92.906,
    95.94, 98.00, 101.07, 102.90, 106.42, 107.86, 112.41, 114.81, 118.71, 121.76, 127.60, 126.90, 131.29, 132.90,
    137.32, 138.90, 140.11, 140.90, 144.24, 145.00, 150.36, 151.96, 157.25, 158.92, 162.50, 164.93, 167.25, 168.93,
    173.04, 174.96, 178.49, 180.94, 183.84, 186.20, 190.23, 192.21, 195.07, 196.96, 200.59, 204.38, 207.2, 208.98,
    209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.0, 231.0, 238.0, 237.0, 244.0, 243.0, 247.0, 247.0, 251.0, 252.0,
    257.0, 258.0, 259.0,
];

fn ptable_atom_number(aname: &str) -> i32 {
    for a in 1..103 {
        if aname == ATOM_SYMBOL[a] {
            return a as i32;
        }
    }
    gprint!("\nNow in file: :pTable.cpp at line: 103\n");
    gprint!("Failed to find atom named : {}\n", aname);
    gsm_exit(-1, &format!("Failed to find atom named : {aname}"));
}

fn ptable_atom_mass(anumber: i32) -> f64 {
    if anumber > 0 && anumber < 103 {
        ATOM_MASSES[anumber as usize]
    } else {
        gprint!("\nNow in file: :pTable.cpp at line: 86\n");
        gprint!("Failed to find mass of atom: {}\n", anumber);
        gsm_exit(-1, &format!("Failed to find mass of atom: {anumber}"));
    }
}

// ------------------------------------------------------------------------------------------------------------
// Eckart::Eckart_align(xyzreact, xyzprod, masses, natoms, rfrac) and the Utils functions it uses (GSM/eckart.cpp,
// GSM/utils.cpp; diagonalize3x3 with the mepd fix of 29a3e44: x[(k+1)%3], not x[(k-2)%3] = x[-1] at k = 1).
// ------------------------------------------------------------------------------------------------------------

mod eckart {
    const BOHR_TO_ANG: f64 = 0.52917720859;
    const ANG_TO_BOHR: f64 = 1.0000000 / BOHR_TO_ANG;

    type M3 = [[f64; 3]; 3];

    fn dot_prod(v: &[f64], u: &[f64], len: usize) -> f64 {
        let mut dp = 0.0;
        for j in 0..len {
            dp = dp + v[j] * u[j];
        }
        dp
    }

    fn vec_mag(u: &[f64], len: usize) -> f64 {
        dot_prod(u, u, len).sqrt()
    }

    fn normalize(u: &mut [f64], len: usize) {
        let dp = dot_prod(u, u, len);
        let vm = dp.sqrt();
        for i in 0..len {
            u[i] = u[i] / vm;
        }
    }

    fn project_from_matrix_3x3(vector: &[f64; 3], hmwc: &mut M3) {
        let mut p = [[0.0; 3]; 3];
        let mut k = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    p[i][j] = 1.0 - vector[i] * vector[j];
                } else {
                    p[i][j] = -vector[i] * vector[j];
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                k[i][j] = 0.0;
                for l in 0..3 {
                    k[i][j] = k[i][j] + hmwc[i][l] * p[l][j];
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                hmwc[i][j] = 0.0;
                for l in 0..3 {
                    hmwc[i][j] = hmwc[i][j] + p[i][l] * k[l][j];
                }
            }
        }
    }

    fn diagonalize_3x3(hmwc: &M3, smwc: &mut M3, w2: &mut [f64; 3], ndiag: i32) {
        let mut x = [[0.0f64; 4]; 3];
        let mut kk = *hmwc;
        let tolerance = 0.000001;
        for i in 0..3 {
            for j in 0..3 {
                x[0][j] = 0.5;
                x[1][j] = 0.0;
                x[2][j] = 0.0;
            }
            normalize(&mut x[0], 3);
            let mut test = 0;
            let mut k: i32 = 1;
            while test == 0 {
                let ku = (k % 3) as usize;
                let km1 = ((k - 1) % 3) as usize;
                let mut nx = [0.0; 3];
                for j in 0..3 {
                    nx[j] = dot_prod(&kk[j], &x[km1], 3);
                }
                x[ku][..3].copy_from_slice(&nx);
                normalize(&mut x[ku], 3);
                let mut relerror = 0.0;
                let kp1 = ((k + 1) % 3) as usize; // mepd patch: (k-2)%3 is -1 at k=1
                for j in 0..3 {
                    let diff = x[ku][j] - x[kp1][j];
                    relerror = relerror + diff.abs();
                }
                if (relerror < tolerance && k > 100) || (k == ndiag) {
                    let mut nx = [0.0; 3];
                    for j in 0..3 {
                        nx[j] = dot_prod(&kk[j], &x[ku], 3);
                    }
                    x[kp1][..3].copy_from_slice(&nx);
                    w2[i] = dot_prod(&x[ku], &x[kp1], 3);
                    for j in 0..3 {
                        smwc[i][j] = x[ku][j];
                    }
                    let v = smwc[i];
                    project_from_matrix_3x3(&v, &mut kk);
                    test = 1;
                }
                k += 1;
            }
        }
    }

    fn d2grad(grad: &mut [f64; 3], initial: &[f64], fin: &[f64], natoms: usize) -> f64 {
        grad[0] = 0.0;
        grad[1] = 0.0;
        grad[2] = 0.0;
        for i in 0..natoms {
            grad[0] += 2.0 * (initial[3 * i + 1] * fin[3 * i + 2] - initial[3 * i + 2] * fin[3 * i + 1]);
            grad[1] += 2.0 * (initial[3 * i + 2] * fin[3 * i + 0] - initial[3 * i + 0] * fin[3 * i + 2]);
            grad[2] += 2.0 * (initial[3 * i + 0] * fin[3 * i + 1] - initial[3 * i + 1] * fin[3 * i + 0]);
        }
        vec_mag(grad, 3)
    }

    fn d2hessian(hess: &mut M3, initial: &[f64], fin: &[f64], natoms: usize) {
        for i in 0..3 {
            for j in 0..3 {
                hess[i][j] = 0.0;
            }
        }
        let mut dot = 0.0;
        for i in 0..natoms {
            for j in 0..3 {
                dot += initial[3 * i + j] * fin[3 * i + j];
            }
        }
        let mut xd = [[0.0; 3]; 3];
        for i in 0..natoms {
            xd[0][0] += initial[3 * i + 0] * fin[3 * i + 0];
            xd[1][1] += initial[3 * i + 1] * fin[3 * i + 1];
            xd[2][2] += initial[3 * i + 2] * fin[3 * i + 2];
            xd[1][0] += initial[3 * i + 1] * fin[3 * i + 0];
            xd[2][0] += initial[3 * i + 2] * fin[3 * i + 0];
            xd[2][1] += initial[3 * i + 2] * fin[3 * i + 1];
        }
        xd[0][1] = xd[1][0];
        xd[0][2] = xd[2][0];
        xd[1][2] = xd[2][1];
        hess[0][0] = 2.0 * (dot - xd[0][0]);
        hess[1][1] = 2.0 * (dot - xd[1][1]);
        hess[2][2] = 2.0 * (dot - xd[2][2]);
        hess[1][0] = -2.0 * xd[1][0];
        hess[2][0] = -2.0 * xd[2][0];
        hess[2][1] = -2.0 * xd[2][1];
        hess[0][1] = hess[1][0];
        hess[0][2] = hess[2][0];
        hess[1][2] = hess[2][1];
    }

    fn rotate_structure(rot: &M3, structure: &mut [f64], natoms: usize) {
        let mut temp = vec![0.0; natoms * 3];
        for i in 0..natoms {
            for j in 0..3 {
                for k in 0..3 {
                    temp[3 * i + j] += rot[j][k] * structure[3 * i + k];
                }
            }
        }
        structure[..natoms * 3].copy_from_slice(&temp);
    }

    fn rot_around_vec(vec: &[f64; 3], structure: &mut [f64], natoms: usize) {
        let mut r = [[0.0; 3]; 3];
        r[0][0] = 2.0 * vec[0] * vec[0] - 1.0;
        r[1][1] = 2.0 * vec[1] * vec[1] - 1.0;
        r[2][2] = 2.0 * vec[2] * vec[2] - 1.0;
        r[1][0] = 2.0 * vec[0] * vec[1];
        r[2][0] = 2.0 * vec[0] * vec[2];
        r[2][1] = 2.0 * vec[1] * vec[2];
        r[0][1] = r[1][0];
        r[0][2] = r[2][0];
        r[1][2] = r[2][1];
        rotate_structure(&r, structure, natoms);
    }

    fn get_rotation_matrix(rot: &mut M3, thetas: &[f64]) {
        let (x, y, z) = (thetas[0], thetas[1], thetas[2]);
        rot[0][0] = y.cos() * z.cos();
        rot[0][1] = -y.cos() * z.sin();
        rot[0][2] = y.sin();
        rot[1][0] = x.sin() * y.sin() * z.cos() + x.cos() * z.sin();
        rot[1][1] = -x.sin() * y.sin() * z.sin() + x.cos() * z.cos();
        rot[1][2] = -x.sin() * y.cos();
        rot[2][0] = -x.cos() * y.sin() * z.cos() + x.sin() * z.sin();
        rot[2][1] = x.cos() * y.sin() * z.sin() + x.sin() * z.cos();
        rot[2][2] = x.cos() * y.cos();
    }

    fn ang_to_mwc(mwc: &mut [f64], ang: &[f64], natoms: usize, amasses: &[f64]) {
        for j in 0..natoms {
            for k in 0..3 {
                mwc[3 * j + k] = ang[3 * j + k] * (ANG_TO_BOHR) * (amasses[j].sqrt());
            }
        }
    }

    fn mwc_to_ang(angs: &mut [f64], mwc: &[f64], natoms: usize, amasses: &[f64]) {
        for j in 0..natoms {
            for k in 0..3 {
                angs[3 * j + k] = mwc[3 * j + k] * (1.0 / ANG_TO_BOHR) * (1.0 / amasses[j].sqrt());
            }
        }
    }

    /// `Eckart::Eckart_align(xyzreact, xyzprod, masses, natoms, rfrac)` (tol 0.001, max_iter 200).
    pub fn eckart_align(xyzreact: &mut [f64], xyzprod: &mut [f64], masses: &[f64], natoms: usize, rfrac: f64) {
        let tol = 0.001;
        let mut max_iter = 200;
        let mut total_thetas = [0.0f64; 3];
        let mut grad = [0.0f64; 3];
        let mut hess_evals = [0.0f64; 3];
        let mut hess = [[0.0; 3]; 3];
        let mut hess_evecs = [[0.0; 3]; 3];
        let mut hess_inverse = [[0.0; 3]; 3];
        let mut rot_mat = [[0.0; 3]; 3];
        let mut total_mass = 0.0;
        for i in 0..natoms {
            total_mass += masses[i];
        }
        let mut com_react = [0.0f64; 3];
        let mut com_prod = [0.0f64; 3];
        for i in 0..natoms {
            for j in 0..3 {
                com_react[j] += xyzreact[3 * i + j] * masses[i];
                com_prod[j] += xyzprod[3 * i + j] * masses[i];
            }
        }
        for i in 0..3 {
            com_react[i] /= total_mass;
            com_prod[i] /= total_mass;
        }
        for i in 0..natoms {
            for j in 0..3 {
                xyzreact[3 * i + j] -= com_react[j];
                xyzprod[3 * i + j] -= com_prod[j];
            }
        }
        let mut mwcreact = vec![0.0; natoms * 3];
        let mut mwcprod = vec![0.0; natoms * 3];
        ang_to_mwc(&mut mwcreact, xyzreact, natoms, masses);
        ang_to_mwc(&mut mwcprod, xyzprod, natoms, masses);
        let mut thetas = [0.0f64; 4];
        if rfrac < 1.0 {
            max_iter = 1;
        }
        for _i in 0..max_iter {
            let gradmag = d2grad(&mut grad, &mwcreact, &mwcprod, natoms);
            d2hessian(&mut hess, &mwcreact, &mwcprod, natoms);
            diagonalize_3x3(&hess, &mut hess_evecs, &mut hess_evals, 250);
            if (gradmag < tol) && (hess_evals[0] >= 0.0) && (hess_evals[1] >= 0.0) && (hess_evals[2] >= 0.0) {
                break;
            }
            let mut temp = 0.0;
            let mut vec_index = 0;
            for j in 0..3 {
                if hess_evals[j] < temp && hess_evals[j].abs() > 0.01 {
                    temp = hess_evals[j];
                    vec_index = j;
                }
            }
            if vec_index != 0 {
                let v = hess_evecs[vec_index];
                rot_around_vec(&v, &mut mwcprod, natoms);
            }
            diagonalize_3x3(&hess, &mut hess_evecs, &mut hess_evals, 250);
            for j in 0..3 {
                if hess_evals[j] > 0.01 || hess_evals[j] < -0.01 {
                    hess_evals[j] = 1.0 / hess_evals[j];
                }
            }
            for j in 0..3 {
                for k in 0..3 {
                    hess_inverse[j][k] = 0.0;
                    for m in 0..3 {
                        hess_inverse[j][k] += hess_evecs[m][j] * hess_evals[m] * hess_evecs[m][k];
                    }
                }
            }
            // Utils::Mat_times_vec(hess_inverse, grad, thetas, 3)
            for i in 0..3 {
                thetas[i] = 0.0;
                for j in 0..3 {
                    thetas[i] += hess_inverse[i][j] * grad[j];
                }
            }
            for j in 0..3 {
                thetas[j] *= -rfrac;
            }
            for j in 0..3 {
                total_thetas[j] += thetas[j];
            }
            get_rotation_matrix(&mut rot_mat, &thetas);
            rotate_structure(&rot_mat, &mut mwcprod, natoms);
        }
        mwc_to_ang(xyzreact, &mwcreact, natoms, masses);
        mwc_to_ang(xyzprod, &mwcprod, natoms, masses);
        if rfrac < 1.0 {
            for i in 0..natoms {
                for j in 0..3 {
                    xyzreact[3 * i + j] += com_react[j];
                    xyzprod[3 * i + j] += com_prod[j];
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn diag3x3_eigenpairs() {
            let h = [[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 1.0]];
            let mut v = [[0.0; 3]; 3];
            let mut w = [0.0; 3];
            diagonalize_3x3(&h, &mut v, &mut w, 250);
            for i in 0..3 {
                for r in 0..3 {
                    let hv: f64 = (0..3).map(|c| h[r][c] * v[i][c]).sum();
                    assert!((hv - w[i] * v[i][r]).abs() < 1e-6, "pair {i}: {hv} vs {}", w[i] * v[i][r]);
                }
            }
        }
    }
}

/// `ic.bonds[ic.nbonds][0..2] = (a1, a2); ic.nbonds++` -- the C++ writes past max_bonds without a check
/// (C++: undefined behavior when full); here the list grows.
fn push_bond(ic: &mut ICoord, a1: i32, a2: i32) {
    let k = u(ic.nbonds);
    if k >= ic.bonds.len() {
        ic.bonds.resize(k + 1, [0, 0]);
    }
    ic.bonds[k] = [a1, a2];
    ic.nbonds += 1;
}

fn push_angle(ic: &mut ICoord, a1: i32, a2: i32, a3: i32) {
    let k = u(ic.nangles);
    if k >= ic.angles.len() {
        ic.angles.resize(k + 1, [0, 0, 0]);
    }
    ic.angles[k] = [a1, a2, a3];
}

fn ic_size(ic: &ICoord) -> i32 {
    ic.nbonds + ic.nangles + ic.ntor + ic.nxyzic
}

// ------------------------------------------------------------------------------------------------------------
// GString
// ------------------------------------------------------------------------------------------------------------

/// One node's share of a parallel `opt_steps` batch: the node and its V_profile entry.
struct NodeJob<'a> {
    n: i32,
    ic: &'a mut ICoord,
    v: &'a mut f64,
    /// active[n]>0 && n!=nnmax-1: an opt_c step
    opt_active: bool,
    exsteps: i32,
    /// optlastnode && n==nnmax-1: an opt_b step
    opt_last: bool,
}

#[derive(Default)]
pub struct GString {
    isRestart: i32,
    killcounter: i32,
    ngrowth: i32,
    growing: i32,
    oi: i32,
    endearly: i32,
    bondfrags: i32,

    isSSM: i32,
    hessSSM: i32,
    isFSM: i32,
    use_exact_climb: i32,

    ptsn: i32,
    newclimbscale: f64,

    nfound: i32,
    nbond: i32,
    nadd: i32,
    nbrk: i32,
    nangle: i32,
    ntors: i32,
    /// C++: fixed arrays of 10 entries (maxab); unbounded here.
    bond: Vec<i32>,
    add: Vec<i32>,
    brk: Vec<i32>,
    angles: Vec<i32>,
    anglet: Vec<f64>,
    tors: Vec<i32>,
    tort: Vec<f64>,
    n0: i32,
    using_break_planes: i32,

    natoms: i32,
    ncpu: i32,
    runNum: i32,
    runend: i32,
    runends: String,
    infile0: String,

    coords: M,
    icoords: Vec<ICoord>,
    tangents: M,
    grads: M,
    perp_grads: M,

    climb: i32,
    find: i32,
    TSnode0: i32,
    cTSnode: i32,
    lastdispr: f64,

    xdist: f64,

    bondsic: ICoord,
    newic: ICoord,
    intic: ICoord,
    int2ic: ICoord,
    ic_reparam_steps: i32,

    nsplit: i32,

    V_profile: Vec<f64>,
    V0: f64,

    active: Vec<i32>,
    frozen: Vec<i32>,

    nn: i32,
    nnR: i32,
    nnP: i32,
    nnmax: i32,
    nnmax0: i32,

    SCALING: f64,
    GROWD: i32,

    anames: Vec<String>,
    anumbers: Vec<i32>,
    amasses: Vec<f64>,

    STEP_OPT_ITERS: i32,
    MAX_OPT_ITERS: i32,
    CONV_TOL: f64,
    GRAD_MAX_TOL: f64,
    TS_CONV_TOL: f64,
    TS_GRAD_MAX_TOL: f64,
    do_post_ts: i32,
    ADD_NODE_TOL: f64,
    CHARGE: i32,
    DQMAG_SSM_MAX: f64,
    DQMAG_SSM_MIN: f64,
    QDISTMAX: f64,
    PEAK4_EDIFF: f64,
    tstype: i32,
    prodelim: f64,
    lastOpt: i32,
    initialOpt: i32,
    ts_opt_steps: i32,

    gradJobCount: i32,
    gradFailCount: i32,

    grad1: Gradient,
}

impl GString {
    /// The C++ default constructor. Member ICoords are `ICoord::default()`, which is what `ICoord::ICoord()` leaves
    /// (use_xyz, isOpt, nxyzic, nwater 0, xyzic NULL). Members the C++ leaves uninitialized are 0 here (C++: e.g.
    /// MAX_OPT_ITERS, STEP_OPT_ITERS, ADD_NODE_TOL and SCALING when inpfileq lacks them; TSnode0 on the RESTART
    /// path).
    pub fn new() -> GString {
        GString::default()
    }
}

// ------------------------------------------------------------------------------------------------------------
// Initialization
// ------------------------------------------------------------------------------------------------------------

impl GString {
    /// `GString::init(string infilename, int run, int nprocs)`
    pub fn init(&mut self, infilename: &str, run: i32, nprocs: i32) {
        gprint!("***** Starting Initialization *****\n");
        self.runend = 1;
        gprint!(" runend {}\n", self.runend);
        let nstr = int2str(run, 4);
        let xyzfile = format!("scratch/initial{}.xyz", nstr);
        self.ncpu = nprocs;
        self.runNum = run;
        self.runends = nstr.clone();
        self.cTSnode = 0;
        self.ptsn = 0;
        self.newclimbscale = 2.;
        self.GROWD = 0;
        self.endearly = 0;
        self.using_break_planes = 0;
        self.bondfrags = 1;
        self.do_post_ts = 0;
        self.ts_opt_steps = 0;
        gprint!("  -structure filename from input: {} \n", xyzfile);
        self.parameter_init(infilename);
        if self.isRestart != 0 {
            if self.isFSM != 0 {
                gprint!("\n\n ERROR: cannot restart FSM runs \n");
                gsm_exit(1, "cannot restart FSM runs");
            }
            if self.isRestart < 0 {
                gprint!("\n\n ERROR: isRestart must be 0, 1, or 2 \n");
                gsm_exit(1, "isRestart must be 0, 1, or 2");
            }
        }
        self.newic.grad1.seed_type = 1;
        self.grad1.seed_type = 1;
        if self.isRestart != 0 {
            self.newic.grad1.seed_type = 3;
            self.grad1.seed_type = 3;
        }
        let mut isomerfile = format!("ISOMERS{}", nstr);
        if run::file_exists(&isomerfile) {
            gprint!(" using ISOMERS file: {} \n", isomerfile);
        } else {
            isomerfile = format!("scratch/ISOMERS{}", nstr);
        }
        let nfound = self.isomer_init(&isomerfile);
        if self.isSSM > 0 {
            if nfound != 1 {
                gprint!("\n didn't find any isomers, exiting \n");
                gsm_exit(1, "didn't find any isomers");
            }
        }
        self.structure_init(&xyzfile);
        self.infile0 = infilename.to_string();
        self.active = vec![0; u(1 + self.nnmax)];
        self.killcounter = 0;
        self.ngrowth = 0;
        gprint!("\n");
    }

    /// `GString::parameter_init(string infilename)`: reads the "String Info" section of inpfileq.
    fn parameter_init(&mut self, infilename: &str) {
        self.nnmax = 9;
        self.hessSSM = 0;
        self.tstype = 0;
        self.prodelim = 1000.;
        self.lastOpt = 0;
        self.initialOpt = 0;
        self.DQMAG_SSM_MAX = 0.8;
        self.DQMAG_SSM_MIN = 0.2;
        self.QDISTMAX = 5.0;
        self.PEAK4_EDIFF = 2.0;
        self.isRestart = 0;
        self.isSSM = 0;
        self.isFSM = 0;
        self.use_exact_climb = 2;
        self.CONV_TOL = 0.001;
        self.TS_CONV_TOL = 0.0005;
        self.GRAD_MAX_TOL = 0.15;
        self.TS_GRAD_MAX_TOL = 0.02;
        gprint!("Initializing Tolerances and Parameters... \n");
        gprint!("  -Opening {} \n", infilename);
        let content = match run::read_file(infilename) {
            Some(c) => c,
            None => {
                gprint!("\n Error opening {} \n", infilename);
                gsm_exit(-1, &format!("Error opening {infilename}"));
            }
        };
        gprint!("  -reading file... \n");
        let mut infile = LineReader::new(&content);
        let tag = "String Info";
        // StringTools::findstr
        let mut found = false;
        let mut line = String::new();
        while infile.getline(&mut line) {
            found = line.contains(tag);
            if found {
                break;
            }
        }
        if !found {
            gprint!("Could not find tag for Default Info\n");
            gsm_exit(-1, "Could not find tag for Default Info");
        }
        let mut stillreading = true;
        while stillreading {
            stillreading = false;
            infile.getline(&mut line);
            let tok_line = tokenize(&line, " ,\t");
            // C++: tok_line[0] of an empty (or missing) line is undefined behavior; here it ends the section.
            if tok_line.is_empty() {
                break;
            }
            let tok1 = tok_line.get(1).cloned().unwrap_or_default(); // C++: missing value is UB; "" here
            let templine = clean_string(&tok_line[0]);
            let tagname = trim_right(&templine);
            if tagname == "MAX_OPT_ITERS" {
                self.MAX_OPT_ITERS = c_atoi(&tok1);
                stillreading = true;
                gprint!("  -MAX_OPT_ITERS: {}\n", self.MAX_OPT_ITERS);
            }
            if tagname == "STEP_OPT_ITERS" {
                self.STEP_OPT_ITERS = c_atoi(&tok1);
                stillreading = true;
                gprint!("  -STEP_OPT_ITERS: {}\n", self.STEP_OPT_ITERS);
            }
            if tagname == "RESTART" {
                self.isRestart = c_atoi(&tok1);
                stillreading = true;
                gprint!("  -RESTART: {}\n", self.isRestart);
            }
            if tagname == "TS_FINAL_TYPE" {
                self.tstype = c_atoi(&tok1);
                stillreading = true;
                gprint!("  -TS_FINAL_TYPE: {}\n", self.tstype);
                if self.tstype != 0 && self.tstype != 1 && self.tstype != 2 {
                    gprint!("  TS_FINAL_TYPE must be 0, 1 or 2 \n");
                    gsm_exit(1, "TS_FINAL_TYPE must be 0, 1 or 2");
                }
            }
            if tagname == "TS_CONV_TOL" {
                self.TS_CONV_TOL = c_atof(&tok1);
                stillreading = true;
                gprint!("  -TS_CONV_TOL = {}\n", fmt_g(self.TS_CONV_TOL));
                self.do_post_ts = 1;
                if self.ts_opt_steps == 0 {
                    self.ts_opt_steps = 50;
                }
            }
            if tagname == "TS_GRAD_MAX_TOL" {
                self.TS_GRAD_MAX_TOL = c_atof(&tok1);
                stillreading = true;
                gprint!("  -TS_GRAD_MAX_TOL = {}\n", fmt_g(self.TS_GRAD_MAX_TOL));
                self.do_post_ts = 1;
            }
            if tagname == "TS_FINAL_OPT" {
                self.ts_opt_steps = c_atoi(&tok1);
                stillreading = true;
                gprint!("  -TS_FINAL_OPT = {}\n", self.ts_opt_steps);
                self.do_post_ts = 1;
                if self.TS_CONV_TOL == 0.0 {
                    self.TS_CONV_TOL = self.CONV_TOL;
                }
            }
            if tagname == "PRODUCT_LIMIT" {
                self.prodelim = c_atof(&tok1);
                stillreading = true;
                gprint!("  -PRODUCT_LIMIT: {}\n", fmt_g(self.prodelim));
            }
            if tagname == "FINAL_OPT" {
                self.lastOpt = c_atoi(&tok1);
                stillreading = true;
                gprint!("  -FINAL_OPT: {}\n", self.lastOpt);
            }
            if tagname == "INITIAL_OPT" {
                self.initialOpt = c_atoi(&tok1);
                stillreading = true;
                gprint!("  -INITIAL_OPT: {}\n", self.initialOpt);
            }
            if tagname == "SSM_DQMAX" {
                self.DQMAG_SSM_MAX = c_atof(&tok1);
                self.DQMAG_SSM_MIN = self.DQMAG_SSM_MAX / 4.;
                stillreading = true;
                gprint!("  -SSM_DQMAX: {}\n", fmt_g(self.DQMAG_SSM_MAX));
                gprint!("  -SSM_DQMIN: {}\n", fmt_g(self.DQMAG_SSM_MIN));
            }
            if tagname == "MIN_SPACING" {
                self.QDISTMAX = c_atof(&tok1);
                stillreading = true;
                gprint!("  -SSM_MIN_SPACING: {}\n", fmt_g(self.QDISTMAX));
            }
            if tagname == "INT_THRESH" {
                self.PEAK4_EDIFF = c_atof(&tok1);
                stillreading = true;
                gprint!("  -INT_THRESH: {}\n", fmt_g(self.PEAK4_EDIFF));
            }
            if tagname == "SM_TYPE" {
                if tok1 == "SSM" {
                    gprint!("  -using SSM \n");
                    self.isFSM = 0;
                    self.isSSM = 1;
                } else if tok1 == "SSMFR" {
                    gprint!("  -using SSM with initial Hessian \n");
                    self.isFSM = 0;
                    self.isSSM = 1;
                    self.hessSSM = 1;
                } else if tok1 == "FSM" {
                    gprint!("  -using FSM \n");
                    self.isFSM = 1;
                    self.isSSM = 0;
                } else if tok1 == "OPT" {
                    gprint!("  -using OPT \n");
                    self.isFSM = -1;
                    self.isSSM = -1;
                } else {
                    gprint!("  -using GSM \n");
                    self.isFSM = 0;
                    self.isSSM = 0;
                }
                stillreading = true;
            }
            if tagname == "CONV_TOL" {
                self.CONV_TOL = c_atof(&tok1);
                stillreading = true;
                gprint!("  -CONV_TOL = {}\n", fmt_g(self.CONV_TOL));
            }
            if tagname == "GRAD_MAX_TOL" {
                self.GRAD_MAX_TOL = c_atof(&tok1);
                stillreading = true;
                gprint!("  -GRAD_MAX_TOL = {}\n", fmt_g(self.GRAD_MAX_TOL));
            }
            if tagname == "ADD_NODE_TOL" {
                self.ADD_NODE_TOL = c_atof(&tok1);
                stillreading = true;
                gprint!("  -ADD_NODE_TOL = {}\n", fmt_g(self.ADD_NODE_TOL));
            }
            if tagname == "SCALING" {
                self.SCALING = c_atof(&tok1);
                stillreading = true;
                gprint!("  -SCALING = {}\n", fmt_g(self.SCALING));
            }
            if tagname == "BOND_FRAGMENTS" {
                self.bondfrags = c_atoi(&tok1);
                stillreading = true;
                gprint!("  -BOND_FRAGMENTS = {}\n", self.bondfrags);
            }
            if tagname == "GROWTH_DIRECTION" {
                self.GROWD = c_atoi(&tok1);
                stillreading = true;
                gprint!("  -GROWTH_DIRECTION = {}\n", self.GROWD);
            }
            if tagname == "CLIMB_TS" {
                self.use_exact_climb = c_atoi(&tok1);
                stillreading = true;
                gprint!("  -CLIMB_TS = {}\n", self.use_exact_climb);
            }
            if tagname == "nnodes" || tagname == "NNODES" {
                self.nnmax = c_atoi(&tok1);
                stillreading = true;
                gprint!("  -NNODES = {}\n", self.nnmax);
                if self.nnmax < 3 {
                    gprint!("\n\n ERROR: NNODES cannot be less than 3 \n");
                    gsm_exit(1, "NNODES cannot be less than 3");
                }
            }
        }
        if self.tstype == 2 {
            gprint!("  TS_FINAL_TYPE == 2, turning off climbing image and TS search \n");
            self.use_exact_climb = 0;
        }
        self.nnmax0 = self.nnmax;
        gprint!(" Done reading inpfileq \n\n");
    }

    /// `GString::isomer_init(string isofilename)`: the driving coordinates. C++: at most 10 (maxab) of each kind,
    /// with the 11th written past the arrays; here the lists are unbounded.
    fn isomer_init(&mut self, isofilename: &str) -> i32 {
        gprint!(" reading isomers \n");
        if self.bondfrags == 1 {
            gprint!("  WARNING: ignoring BONDS in ISOMERS file because BOND_FRAGMENTS == 0 or 1 \n");
        }
        self.nfound = 0;
        self.nbond = 0;
        self.nadd = 0;
        self.nbrk = 0;
        self.nangle = 0;
        self.ntors = 0;
        self.bond.clear();
        self.add.clear();
        self.brk.clear();
        self.angles.clear();
        self.anglet.clear();
        self.tors.clear();
        self.tort.clear();
        let content = match run::read_file(isofilename) {
            Some(c) => c,
            None => {
                gprint!(" couldn't find ISOMERS file: {} \n", isofilename);
                return 0;
            }
        };
        // while (!eof) getline: every line, plus an empty one after a final newline (matches nothing)
        for line in content.split('\n') {
            // C++: a missing field is UB (tok_line[k] out of range); "" here, so atoi gives 0
            let tok = |t: &Vec<String>, k: usize| -> String { t.get(k).cloned().unwrap_or_default() };
            if line.contains("BOND") && self.bondfrags == 0 {
                let t = tokenize(line, " \t");
                self.bond.push(c_atoi(&tok(&t, 1)) - 1);
                self.bond.push(c_atoi(&tok(&t, 2)) - 1);
                let k = u(self.nbond);
                gprint!(" bond for coordinate system: {} {} \n", self.bond[2 * k] + 1, self.bond[2 * k + 1] + 1);
                self.nbond += 1;
            }
            if line.contains("ADD") {
                let t = tokenize(line, " \t");
                self.add.push(c_atoi(&tok(&t, 1)) - 1);
                self.add.push(c_atoi(&tok(&t, 2)) - 1);
                let k = u(self.nadd);
                gprint!(" adding bond: {} {} \n", self.add[2 * k] + 1, self.add[2 * k + 1] + 1);
                self.nadd += 1;
            }
            if line.contains("BREAK") {
                let t = tokenize(line, " \t");
                self.brk.push(c_atoi(&tok(&t, 1)) - 1);
                self.brk.push(c_atoi(&tok(&t, 2)) - 1);
                let k = u(self.nbrk);
                gprint!(" breaking bond: {} {} \n", self.brk[2 * k] + 1, self.brk[2 * k + 1] + 1);
                self.nbrk += 1;
            }
            if line.contains("ANGLE") {
                let t = tokenize(line, " \t");
                self.angles.push(c_atoi(&tok(&t, 1)) - 1);
                self.angles.push(c_atoi(&tok(&t, 2)) - 1);
                self.angles.push(c_atoi(&tok(&t, 3)) - 1);
                self.anglet.push(c_atof(&tok(&t, 4)));
                let k = u(self.nangle);
                gprint!(
                    " angle: {} {} {} align to {:4.3} \n",
                    self.angles[3 * k] + 1,
                    self.angles[3 * k + 1] + 1,
                    self.angles[3 * k + 2] + 1,
                    self.anglet[k]
                );
                self.nangle += 1;
            }
            if line.contains("TORSION") {
                let t = tokenize(line, " \t");
                self.tors.push(c_atoi(&tok(&t, 1)) - 1);
                self.tors.push(c_atoi(&tok(&t, 2)) - 1);
                self.tors.push(c_atoi(&tok(&t, 3)) - 1);
                self.tors.push(c_atoi(&tok(&t, 4)) - 1);
                self.tort.push(c_atof(&tok(&t, 5)));
                let k = u(self.ntors);
                gprint!(
                    " tor: {} {} {} {} align to {:4.3} \n",
                    self.tors[4 * k] + 1,
                    self.tors[4 * k + 1] + 1,
                    self.tors[4 * k + 2] + 1,
                    self.tors[4 * k + 3] + 1,
                    self.tort[k]
                );
                self.ntors += 1;
            }
        }
        if self.nadd > 0 || self.nbrk > 0 || self.nangle > 0 || self.ntors > 0 {
            self.nfound += 1;
        }
        gprint!(" found {} isomer", self.nfound);
        if self.nfound != 1 {
            gprint!("s");
        }
        gprint!("\n\n");
        self.nfound
    }

    /// `GString::structure_init(string xyzfile)`: atoms, charge (comment line), reactant (and product) coordinates.
    fn structure_init(&mut self, xyzfile: &str) {
        gprint!("Reading and initializing string coordinates \n");
        gprint!("  -Opening structure file \n");
        let content = match run::read_file(xyzfile) {
            Some(c) => c,
            None => {
                gprint!("\n Error opening xyz file: {} \n", xyzfile);
                gsm_exit(-1, &format!("Error opening xyz file: {xyzfile}"));
            }
        };
        gprint!("  -reading file... \n");
        let mut infile = LineReader::new(&content);
        let mut line = String::new();
        let success = infile.getline(&mut line);
        if success {
            let l = clean_string(&line);
            self.natoms = c_atoi(&l);
        }
        let natoms = self.natoms;
        gprint!("  -The number of atoms is: {}\n", natoms);
        infile.getline(&mut line);
        let tok_line0 = tokenize(&line, " \t");
        self.CHARGE = 0;
        if !tok_line0.is_empty() {
            self.CHARGE = c_atoi(&tok_line0[0]);
        }
        if self.CHARGE > 5 || self.CHARGE < -5 {
            gprint!("   invalid charge value in initial.xyz: {:2} \n", self.CHARGE);
            gsm_exit(1, "invalid charge value in initial.xyz");
        }
        let na = u(natoms);
        self.anumbers = vec![0; na + 1];
        self.amasses = vec![0.0; na + 1];
        self.anames = vec![String::new(); na + 1];
        self.frozen = vec![0; na + 1];
        gprint!("  -Reading the atomic names...");
        for i in 0..na {
            infile.getline(&mut line);
            let l = clean_string(&line);
            let t = tokenize(&l, " \t");
            // C++: a short file is UB here (tok_line[0] of an empty line); an empty name here, which PTable rejects
            self.anames[i] = t.first().cloned().unwrap_or_default();
            self.anumbers[i] = ptable_atom_number(&self.anames[i]);
            self.amasses[i] = ptable_atom_mass(self.anumbers[i]);
        }
        let nnmax = u(self.nnmax);
        self.coords = vec![Vec::new(); nnmax + 1];
        self.tangents = vec![Vec::new(); nnmax + 1];
        self.grads = vec![Vec::new(); nnmax + 1];
        self.perp_grads = vec![Vec::new(); nnmax + 1];
        self.V_profile = vec![0.0; nnmax + 1];
        for i in 0..nnmax {
            self.V_profile[i] = 0.;
        }
        for i in 0..nnmax {
            self.coords[i] = vec![0.0; 1 + na * 3];
            self.tangents[i] = vec![0.0; 1 + na * 3];
            self.grads[i] = vec![0.0; 1 + na * 3];
            self.perp_grads[i] = vec![0.0; 1 + na * 3];
        }
        gprint!("  -Reading coordinates...");
        gprint!("Opening xyz file \n");
        let mut infile = LineReader::new(&content);
        for i in 0..2 {
            if self.isSSM != 0 && i == 1 {
                break;
            }
            infile.getline(&mut line);
            infile.getline(&mut line);
            for j in 0..na {
                if infile.eof {
                    gprint!("   end of xyz file reached early, exiting \n");
                    gsm_exit(1, "end of xyz file reached early");
                }
                infile.getline(&mut line);
                let l = clean_string(&line);
                let t = tokenize(&l, " \t");
                let n = if i == 0 { 0 } else { nnmax - 1 };
                // C++: missing fields are UB; atof("") = 0 here
                let f = |k: usize| c_atof(t.get(k).map(|s| s.as_str()).unwrap_or(""));
                self.coords[n][3 * j + 0] = f(1);
                self.coords[n][3 * j + 1] = f(2);
                self.coords[n][3 * j + 2] = f(3);
                self.perp_grads[i][3 * j + 0] = 0.0;
                self.perp_grads[i][3 * j + 1] = 0.0;
                self.perp_grads[i][3 * j + 2] = 0.0;
                if t.len() > 4 {
                    self.frozen[j] = 1;
                }
            }
        }
        if self.isSSM != 0 {
            for i in 0..3 * na {
                self.coords[nnmax - 1][i] = self.coords[0][i];
            }
        }
        let mut zero = 0.;
        for i in 0..3 * na {
            zero += self.coords[0][i] * self.coords[0][i];
        }
        if zero < 0.0001 {
            gprint!("\n ERROR: initial.xyz has NULL coordinates \n");
            gsm_exit(1, "initial.xyz has NULL coordinates");
        }
        gprint!("  printing frozen list:");
        for i in 0..na {
            gprint!(" {}", self.frozen[i]);
        }
        gprint!("\n");
        gprint!("Finished reading information from structure file\n");
    }
}

// ------------------------------------------------------------------------------------------------------------
// The driver
// ------------------------------------------------------------------------------------------------------------

impl GString {
    /// `GString::optimize_ts`: final TS optimization of node wn (TS_FINAL_OPT / TS_CONV_TOL).
    #[allow(clippy::too_many_arguments)]
    fn optimize_ts(
        &mut self,
        wn: i32,
        max_iters: i32,
        gradrms: &mut f64,
        gradmax: &mut f64,
        ngrad: &mut i32,
        overlapn: &mut i32,
        overlap: &mut f64,
        ETSf: &mut f64,
        dqa: &mut M,
        dqmaga: &mut Vec<f64>,
        ictan: &mut M,
    ) {
        gprint!("  in optimize_ts for node {} \n", wn);
        let nbonds = u(self.newic.nbonds);
        let nangles = u(self.newic.nangles);
        let ntor = u(self.newic.ntor);
        let size_ic = u(ic_size(&self.newic));
        self.get_tangents_1e(dqa, dqmaga, ictan);
        let mut C = vec![0.0; size_ic];
        let mut C0 = vec![0.0; size_ic];
        let w = u(wn);
        self.icoords[w].OPTTHRESH = self.TS_CONV_TOL;
        self.icoords[w].OPTMAX = self.TS_GRAD_MAX_TOL;
        self.icoords[w].update_ic();
        let mut norm = 0.;
        for i in 0..size_ic {
            norm += ictan[w][i] * ictan[w][i];
        }
        norm = norm.sqrt();
        for i in 0..size_ic {
            C[i] = ictan[w][i] / norm;
        }
        for i in 0..nbonds {
            C0[i] = self.icoords[w].bondd[i] * C[i];
        }
        for i in 0..nangles {
            C0[nbonds + i] = self.icoords[w].anglev[i] * 3.14159 / 180. * C[nbonds + i];
        }
        for i in 0..ntor {
            C0[nbonds + nangles + i] = self.icoords[w].torv[i] * 3.14159 / 180. * C[nbonds + nangles + i];
        }
        let tssteps = 10;
        let mut m = 0;
        while m < max_iters {
            *ETSf = self.icoords[w].opt_eigen_ts("scratch/xyzfile.xyzts", tssteps, &C, &C0);
            self.V_profile[w] = *ETSf;
            gprint!(" {}", self.icoords[w].printout);
            *gradrms = self.icoords[w].gradrms;
            *gradmax = self.icoords[w].gradmax;
            *overlap = self.icoords[w].path_overlap;
            *ngrad += self.icoords[w].noptdone;
            gprint!(
                "\n opt_iter(TS): {:2} current ETS: {:7.3} gradrms: {:8.6} gradmax: {:8.6} overlap: {:5.3} \n",
                m + 1,
                *ETSf,
                *gradrms,
                *gradmax,
                *overlap
            );
            if *overlap < 0.25 {
                gprint!("    error: overlap too low to proceed,\n       refine string further before final ts optimization \n");
                break;
            } else if *overlap < 0.5 {
                gprint!("    warning: overlap is low \n");
            }
            if *gradrms < self.TS_CONV_TOL && *gradmax < self.TS_GRAD_MAX_TOL {
                break;
            }
            m += 1;
        }
        if m == max_iters {
            gprint!("\n warning: maximum iterations reached \n");
        }
    }

    /// `GString::String_Method_Optimization()`: the main driver for DE and SE methods, growth and optimization.
    pub fn String_Method_Optimization(&mut self) {
        gprint!("****************************************\n");
        gprint!("****************************************\n");
        if self.isFSM > 0 {
            gprint!("****** Starting IC-FSM calculation *****\n");
        } else if self.isSSM > 0 {
            gprint!("****** Starting IC-SSM calculation *****\n");
        } else if self.isSSM == -1 && self.isFSM == -1 {
            gprint!("****** Starting OPT calculation *****\n");
        } else {
            gprint!("****** Starting IC-GSM calculation *****\n");
        }
        gprint!("****************************************\n");
        gprint!("****************************************\n");
        let mut climber = 1;
        let mut finder = 1;
        if self.use_exact_climb == 0 {
            climber = 0;
            finder = 0;
        } else if self.use_exact_climb == 1 {
            finder = 0;
        }
        let mut tscontinue = 1;
        let do_tp = 0;
        let mut tp = 0;
        let endenergy = 550.;
        let mut emax: f64;
        let emin: f64;
        let mut overlap: f64;
        let mut overlapn: i32;
        let mut nmax: i32;
        self.gradJobCount = 0;
        self.gradFailCount = 0;
        self.climb = 0;
        self.find = 0;
        self.nsplit = 0;
        self.n0 = 0;
        self.growing = 1;
        let natoms = self.natoms;
        let na = u(natoms);
        let rn3m6 = ((3 * natoms - 6) as f64).sqrt();
        gprint!("\n");
        self.nnR = 1;
        self.nnP = 1;
        self.nn = self.nnR + self.nnP;
        gprint!(" skipped Eckart_align \n");
        // cout << fixed: coordinates with 6 decimals
        gprint!(" {}\n\n", natoms);
        for i in 0..na {
            gprint!(
                "{} {:.6} {:.6} {:.6}\n",
                self.anames[i],
                self.coords[0][3 * i + 0],
                self.coords[0][3 * i + 1],
                self.coords[0][3 * i + 2]
            );
        }
        let nnmax = u(self.nnmax);
        if self.isSSM == 0 {
            gprint!(" {}\n\n", natoms);
            for i in 0..na {
                gprint!(
                    "{} {:.6} {:.6} {:.6}\n",
                    self.anames[i],
                    self.coords[nnmax - 1][3 * i + 0],
                    self.coords[nnmax - 1][3 * i + 1],
                    self.coords[nnmax - 1][3 * i + 2]
                );
            }
        }
        let mut xdistmin = 1000.;
        let mut xdistmax = -1000.;
        for i in 0..na {
            if self.coords[0][3 * i] > xdistmax {
                xdistmax = self.coords[0][3 * i];
            }
        }
        for i in 0..na {
            if self.coords[0][3 * i] < xdistmin {
                xdistmin = self.coords[0][3 * i];
            }
        }
        self.xdist = xdistmax - xdistmin + 1.0 + 0.25;
        gprint!("\n NOTICES \n");
        gprint!(" Not using Davidson \n");
        gprint!(" Not using close dist add \n");
        gprint!(" Not using ONE_SKIP \n");
        gprint!(" Using HESS_TANG \n");
        gprint!(" END NOTICES \n\n");
        for i in 0..nnmax {
            self.active[i] = -1;
        }
        self.active[0] = 0;
        self.active[nnmax - 1] = 0;
        // icoords = new ICoord[nnmax+1]; the last one is constructed but not alloc'd, as in the C++
        self.icoords = (0..nnmax + 1).map(|_| ICoord::new()).collect();
        for i in 0..nnmax {
            self.icoords[i].alloc(natoms);
        }
        for i in 0..nnmax {
            self.icoords[i].gradrms = 1.;
        }
        for i in 1..nnmax - 1 {
            self.icoords[i].reset(natoms, &self.anames, &self.anumbers, &self.coords[0]);
        }
        self.icoords[0].reset(natoms, &self.anames, &self.anumbers, &self.coords[0]);
        self.icoords[nnmax - 1].reset(natoms, &self.anames, &self.anumbers, &self.coords[nnmax - 1]);
        let mut ic1 = ICoord::new();
        let mut ic2 = ICoord::new();
        let mut ic3 = ICoord::new();
        ic1.alloc(natoms);
        ic2.alloc(natoms);
        ic3.alloc(natoms);
        ic1.isOpt = 1;
        ic1.farBond = 1.;
        ic2.isOpt = 1;
        ic2.farBond = 1.;
        if self.isSSM != 0 && self.bondfrags == 0 {
            ic1.isOpt = 0;
            ic2.isOpt = 0;
        }
        if self.bondfrags == 2 {
            ic1.isOpt = 2;
            ic2.isOpt = 2;
        }
        if self.bondfrags == 3 {
            gprint!(" turning on XYZ-IC mode \n");
            ic1.use_xyz = 2;
            ic2.use_xyz = 2;
        }
        ic1.reset(natoms, &self.anames, &self.anumbers, &self.coords[0]);
        ic2.reset(natoms, &self.anames, &self.anumbers, &self.coords[nnmax - 1]);
        ic1.ic_create();
        ic2.ic_create();
        ic1.frozen = Some(self.frozen.clone());
        ic2.frozen = Some(self.frozen.clone());
        if self.isSSM != 0 {
            self.break_planes_ssm(&ic1);
            self.set_ssm_bonds(&mut ic1);
        } else {
            self.set_ssm_bonds(&mut ic1);
        }
        gprint!(" printing ic1 ic's \n");
        ic1.print_ic();
        if self.isSSM == 0 {
            gprint!(" printing ic2 ic's \n");
            ic2.print_ic();
        }
        // allcoords[i] = icoords[i].coords: read as icoords[i].coords throughout
        self.newic.alloc(natoms);
        self.intic.alloc(natoms);
        self.int2ic.alloc(natoms);
        self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[0].coords);
        self.intic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[nnmax - 1].coords);
        self.int2ic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[nnmax - 1].coords);
        self.newic.frozen = Some(self.frozen.clone());
        self.intic.frozen = Some(self.frozen.clone());
        self.int2ic.frozen = Some(self.frozen.clone());
        // union_ic(ICoord ic1, ICoord ic2) / copy_ic(ICoord ic1) take copies in the C++ and only read them
        self.newic.union_ic(&ic1, &ic2);
        self.intic.copy_ic(&self.newic);
        self.int2ic.copy_ic(&self.newic);
        gprint!("\n actual IC's \n");
        self.newic.print_ic();
        self.newic.bmat_alloc();
        self.newic.bmatp_create();
        self.newic.bmatp_to_U();
        self.newic.bmat_create();
        self.intic.bmat_alloc();
        self.intic.bmatp_create();
        self.intic.bmatp_to_U();
        self.intic.bmat_create();
        self.int2ic.bmat_alloc();
        self.int2ic.bmatp_create();
        self.int2ic.bmatp_to_U();
        self.int2ic.bmat_create();
        let size_ic = u(ic_size(&self.newic));
        let len_d = u(self.newic.nicd0);
        gprint!("\n");
        for n in 0..nnmax {
            self.icoords[n].copy_ic(&self.newic);
        }
        for n in 0..nnmax {
            self.icoords[n].bmat_alloc();
        }
        self.icoords[0].bmatp_create();
        self.icoords[nnmax - 1].bmatp_create();
        self.icoords[0].bmatp_to_U();
        self.icoords[nnmax - 1].bmatp_to_U();
        self.icoords[0].bmat_create();
        self.icoords[nnmax - 1].bmat_create();
        for n in 0..nnmax {
            self.icoords[n].id = n as i32;
        }
        for n in 0..nnmax {
            for i in 0..len_d {
                self.icoords[n].dq0[i] = 0.;
            }
        }
        for n in 0..nnmax {
            self.icoords[n].frozen = Some(self.frozen.clone());
        }
        for i in 0..len_d {
            self.newic.dq0[i] = 0.;
        }
        for i in 0..len_d {
            self.intic.dq0[i] = 0.;
        }
        for i in 0..len_d {
            self.int2ic.dq0[i] = 0.;
        }
        let mut ictan: M = vec![vec![0.0; size_ic + 100]; nnmax];
        let mut dq: Vec<f64> = vec![0.0; len_d + 100];
        let mut dqa: M = vec![vec![0.0; len_d + 100]; nnmax];
        let mut dqmaga: Vec<f64> = vec![0.0; nnmax];
        for i in 0..nnmax {
            self.icoords[i].gradrms = 1000.;
        }
        let nstr0 = int2str(self.runNum, 4);
        let strfile0 = format!("restart.xyz{}", nstr0);
        ic1.isOpt = 0;
        ic2.isOpt = 0;
        ic1.ic_create();
        ic2.ic_create();
        self.bondsic.alloc(natoms);
        self.bondsic.reset(natoms, &self.anames, &self.anumbers, &self.coords[0]);
        self.bondsic.union_ic(&ic1, &ic2);
        gprint!(" Number of OpenMP threads: {} \n", 1);
        gprint!("\n\n ---- Now preparing gradients ---- \n");
        let nstr = int2str(self.runNum, 4);
        self.grad1.init(natoms, &self.anumbers, &self.anames, self.runNum, self.runend, self.CHARGE);
        self.newic.grad_init(&self.infile0, self.ncpu, self.runNum, self.runend - 1, 0, self.CHARGE);
        for n in 0..u(self.nnmax0) {
            let rune = self.runend + n as i32;
            self.icoords[n].grad_init(&self.infile0, self.ncpu, self.runNum, rune, 0, self.CHARGE);
        }
        gprint!(" ---- Done preparing gradients ---- \n\n");
        if self.initialOpt > 0 && self.isRestart == 0 {
            gprint!("\n preopt_iter: opting first node \n");
            self.icoords[0].OPTTHRESH = self.CONV_TOL * 3.;
            if self.isSSM == -1 && self.isFSM == -1 {
                self.icoords[0].SCALEQN0 = self.SCALING;
                self.icoords[0].revertOpt = 1;
                self.icoords[0].OPTTHRESH = self.CONV_TOL;
            }
            self.icoords[0].make_Hint();
            self.V_profile[0] = self.icoords[0].opt_b(&format!("scratch/firstnode.xyz{}", nstr), self.initialOpt);
            self.icoords[0].OPTTHRESH = self.CONV_TOL;
            self.gradJobCount += self.icoords[0].noptdone;
            gprint!(" {} \n", self.icoords[0].printout);
            gprint!(" energy of first node: {:9.6} \n", self.V_profile[0] / 627.5);
            self.icoords[0].grad1.e[0] = self.V_profile[0];
            self.V0 = self.V_profile[0];
        }
        if self.isRestart != 0 {
            let ic = &mut self.icoords[0];
            ic.grad1.add_force(&ic.coords, None);
            let ic = &mut self.icoords[nnmax - 1];
            ic.grad1.add_force(&ic.coords, None);
        }
        if self.isSSM == -1 && self.isFSM == -1 {
            let optfname = format!("scratch/firstnode.xyz{}", nstr);
            gprint!("\n done optimizing, output in: {} \n", optfname);
            gprint!(" exiting now \n");
            gsm_exit(1, "OPT done");
        }
        // Grow the string
        gprint!("\n\n Begin Growing the String \n");
        self.nnP = 1;
        self.nnR = 1;
        self.nn = 4;
        if self.isSSM != 0 {
            self.nn = 2;
        }
        if self.isSSM != 0 {
            self.add_linear();
        }
        if self.isRestart == 0 {
            if self.isSSM == 0 {
                self.starting_string(&mut dq, 4);
            } else if self.isRestart == 0 {
                self.starting_string(&mut dq, 3);
            }
            self.active[1] = 1;
            self.active[nnmax - 2] = 1;
            if self.isSSM != 0 {
                self.active[nnmax - 2] = -1;
            }
            if self.GROWD == 1 && self.isSSM == 0 {
                gprint!(" removing product node (GROWD==1) \n");
                self.nnP = 1;
                self.active[nnmax - 2] = -1;
                self.nn -= 1;
            }
            if self.GROWD == 2 && self.isSSM == 0 {
                gprint!(" removing reactant node (GROWD==2) \n");
                self.nnR = 1;
                self.active[1] = -1;
                self.nn -= 1;
            }
            gprint!("  nnR: {:2} nnP: {:2} \n", self.nnR, self.nnP);
            self.ic_reparam_steps = 4;
            if self.isSSM == 0 {
                self.ic_reparam_g(&mut dqa, &mut dqmaga);
            }
        } else {
            self.restart_string(&strfile0);
        }
        // after IC's are ready
        self.grad1.write_on = 0;
        let nstates = self.icoords[0].grad1.nstates;
        if self.initialOpt < 1 || self.isSSM == 0 || self.isRestart != 0 {
            self.V0 = self.grad1.grads(&self.coords[0], &mut self.grads[0], &self.icoords[0].Ut, 3);
        }
        self.V_profile[0] = 0.;
        let nnmax = u(self.nnmax); // restart_string may have changed nnmax
        if self.isSSM == 0 && self.isRestart == 0 {
            self.V_profile[nnmax - 1] =
                self.grad1.grads(&self.coords[nnmax - 1], &mut self.grads[nnmax - 1], &self.icoords[0].Ut, 3) - self.V0;
        }
        gprint!("  setting V0 to: {:8.1} ({:12.8} au) \n", self.V0, self.V0 / 627.5);
        self.newic.V0 = self.V0;
        for n in 0..u(self.nnmax0) {
            self.icoords[n].V0 = self.V0;
        }
        self.gradJobCount += 1;
        if self.isSSM == 0 {
            self.gradJobCount += 1;
        }
        if self.isSSM != 0 && self.isRestart == 0 {
            self.active[nnmax - 2] = 0;
            if self.hessSSM != 0 {
                self.icoords[1].read_hessxyz(&format!("scratch/initial{}.hess", nstr), 0);
            } else {
                self.icoords[1].make_Hint();
            }
        }
        if self.isSSM != 0 {
            gprint!("\n at beginning, starting V is 0.0 ({:8.6}) \n", self.V0 / 627.5);
        } else {
            gprint!("\n at beginning, starting V's are {:8.6} {:8.6} \n", self.V_profile[0], self.V_profile[nnmax - 1]);
        }
        let mut totalgrad = 100.;
        let mut gradrms = 100.;
        emin = self.V_profile[0];
        let gaddmax = self.ADD_NODE_TOL / rn3m6;
        self.newic.SCALEQN0 = self.SCALING;
        for i in 0..nnmax {
            self.icoords[i].SCALEQN0 = self.SCALING * 1.0;
        }
        self.newic.optCG = 0;
        for i in 0..nnmax {
            self.icoords[i].optCG = 0;
        }
        let strfileg = format!("scratch/stringfile.xyz{}g", nstr);
        self.oi = 0;
        let mut osteps = 2;
        if self.isFSM != 0 {
            osteps = self.STEP_OPT_ITERS;
            self.set_fsm_active(1, self.nnmax - 2);
        } else if self.isSSM != 0 {
            osteps = self.STEP_OPT_ITERS;
            if self.isRestart == 0 {
                self.set_fsm_active(1, 1);
            }
        }
        let mut oesteps = 0;
        let max_iter = self.MAX_OPT_ITERS;
        if self.isRestart == 0 {
            self.growth_iters(
                max_iter, &mut totalgrad, &mut gradrms, endenergy, &strfileg, &mut tscontinue, gaddmax, osteps, oesteps,
                &mut dqa, &mut dqmaga, &mut ictan,
            );
        }
        if self.isFSM != 0 {
            gprint!(" FSM run over \n");
            tscontinue = 0;
        }
        gprint!(" writing grown string {} \n", strfileg);
        self.print_string(self.nnmax, &strfileg);
        if self.isFSM == 0 && tscontinue != 0 && self.isRestart == 0 {
            gprint!(" \n initial ic_reparam \n");
            self.ic_reparam_steps = 25;
            if (self.nn == self.nnmax && self.isFSM == 0) || (self.isSSM != 0 && tscontinue != 0) {
                self.ic_reparam(&mut dqa, &mut dqmaga, 0);
            }
        }
        if self.isFSM == 0 && tscontinue != 0 {
            gprint!("\n\n Starting String opt \n");
        }
        osteps = 3;
        oesteps = osteps * 2;
        self.ic_reparam_steps = 5;
        loop {
            if tscontinue == 1 {
                self.opt_iters(
                    max_iter, &mut totalgrad, &mut gradrms, endenergy, &strfileg, &mut tscontinue, gaddmax, osteps,
                    oesteps, &mut dqa, &mut dqmaga, &mut ictan, finder, climber, do_tp, &mut tp,
                );
            }
            if tscontinue == 2 && self.nn < self.nnmax {
                osteps = self.STEP_OPT_ITERS;
                self.growth_iters(
                    max_iter, &mut totalgrad, &mut gradrms, endenergy, &strfileg, &mut tscontinue, gaddmax, osteps,
                    oesteps, &mut dqa, &mut dqmaga, &mut ictan,
                );
                osteps = 3;
                self.ic_reparam_steps = 25;
                if tscontinue == 1 {
                    self.ic_reparam(&mut dqa, &mut dqmaga, 0);
                }
                self.ic_reparam_steps = 5;
            }
            if self.isSSM != 0 && self.nn == self.nnmax && tscontinue == 2 {
                gprint!("\n Max'd out nodes for SSM (nn: {} nnmax0: {}) \n", self.nn, self.nnmax0);
                gsm_exit(1, "Max'd out nodes for SSM");
            }
            if tscontinue == 0 {
                tscontinue = 1;
                break;
            }
        }
        let nnmax = u(self.nnmax);
        emax = -10000.;
        nmax = 1;
        for i in 1..nnmax {
            if self.V_profile[i] > emax {
                emax = self.V_profile[i];
                nmax = i as i32;
            }
        }
        let ts0 = u(self.TSnode0);
        overlapn = self.icoords[ts0].path_overlap_n;
        overlap = self.icoords[ts0].path_overlap;
        gprint!(
            "\n opt_iters over: totalgrad: {:5.3} gradrms: {:6.4} tgrads: {:4}  ol({}): {:3.2} max E: {:5.1} Erxn: {:4.1} nmax: {:2} TSnode: {:2} ",
            totalgrad,
            gradrms,
            self.gradJobCount,
            overlapn,
            overlap,
            emax - emin,
            self.V_profile[nnmax - 1],
            nmax,
            self.TSnode0
        );
        let mut converged = 0;
        if self.isFSM != 0 {
            gprint!("   -FSM done-");
        } else if tp > 1 && tscontinue == 0 && self.oi < max_iter {
            gprint!("   -multi-step-exit-");
        } else if tscontinue == 0 {
            gprint!("   -exit early-");
        } else if self.endearly == 2 {
            gprint!("   -diss growth-");
        } else if nmax == self.TSnode0 && overlapn == 0 && self.oi < max_iter && self.endearly == 0 {
            gprint!("   -XTS-");
            converged = 2;
        } else if nmax == self.TSnode0 && self.oi < max_iter && self.endearly == 0 {
            gprint!("   -TS-");
            converged = 1;
        } else if self.oi == max_iter {
            gprint!("   -max_iter-");
            tscontinue = 0;
        }
        if self.nsplit != 0 {
            gprint!(" split");
        }
        gprint!(" \n");
        gprint!("\n oi: {} nmax: {} TSnode0: {} overlapn: {} \n", self.oi, nmax, self.TSnode0, overlapn);
        if converged != 0 && self.do_post_ts != 0 {
            gprint!("\n will reoptimize TS to higher tolerance {:8.5} / {:8.5} \n", self.TS_CONV_TOL, self.TS_GRAD_MAX_TOL);
            let mut gradTSCount = 0;
            let mut ETSf = 0.;
            let mut ts_iters = self.ts_opt_steps / 10;
            if ts_iters < 1 {
                ts_iters = 1;
            }
            let mut gradmax = 0.;
            let tsn = self.TSnode0;
            self.optimize_ts(
                tsn, ts_iters, &mut gradrms, &mut gradmax, &mut gradTSCount, &mut overlapn, &mut overlap, &mut ETSf,
                &mut dqa, &mut dqmaga, &mut ictan,
            );
            gprint!(
                "\n opt_iters over (TS): gradrms: {:6.4} gradmax: {:8.6} tgrads: {:4}  ol({}): {:3.2} max E: {:5.1} \n",
                gradrms,
                gradmax,
                gradTSCount,
                overlapn,
                overlap,
                ETSf
            );
        }
        let nstr = int2str(self.runNum, 4);
        if self.isFSM != 0 {
            let strfile = format!("stringfile.xyz{}f", nstr);
            self.print_string(self.nnmax, &strfile);
        }
        if self.isSSM != 0 && self.lastOpt > 0 && self.icoords[nnmax - 1].gradrms > self.CONV_TOL && self.endearly == 0 {
            gprint!("\n adding and opting last node \n");
            let noptsteps = self.lastOpt - 15;
            self.add_last_node(1);
            self.nnmax = self.nnR;
            let l = u(self.nnmax - 1);
            if noptsteps > 0 {
                self.V_profile[l] = self.icoords[l].opt_b(&format!("scratch/lastnode.xyz{}", nstr), noptsteps);
            }
            self.gradJobCount += self.icoords[l].noptdone;
            gprint!(" {} \n", self.icoords[l].printout);
        } else if self.isSSM != 0 && self.lastOpt > 0 && self.endearly == 0 {
            gprint!(" last node already optimized \n");
        }
        let nnmax = u(self.nnmax);
        gprint!(" string E (kcal/mol): ");
        for i in 0..nnmax {
            gprint!(" {:.1}", self.V_profile[i]);
        }
        gprint!(" \n");
        gprint!(" string E (au): ");
        for i in 0..nnmax {
            gprint!(" {:12.8}", self.V_profile[i] / 627.5 + self.V0 / 627.5);
        }
        gprint!(" \n");
        gprint!(" string E (au) - force*distance: ");
        for i in 0..nnmax {
            gprint!(" {:12.8}", self.V_profile[i] / 627.5 + self.V0 / 627.5 - self.icoords[i].grad1.fd_e);
        }
        gprint!(" \n");
        gprint!(" max E: {:8.6} for node: {} \n", emax, nmax);
        self.print_em(self.nnmax);
        gprint!(" creating final string file  \n");
        let strfile = format!("stringfile.xyz{}", nstr);
        self.print_string(self.nnmax, &strfile);
        // final data for zstruct
        if self.endearly == 1 {
            let fp = self.find_peaks(1);
            if fp == -2 {
                self.endearly = 0;
            }
        }
        gprint!("\n about to write tsq.xyz, tscontinue: {} endearly: {} \n", tscontinue, self.endearly);
        let mut wts = 0;
        let mut wint = 0;
        let rxnocc = self.check_for_reaction(&mut wts, &mut wint);
        let mut ebts = 0.;
        for i in 0..u(wts) {
            if self.V_profile[i] < ebts {
                ebts = self.V_profile[i];
            }
        }
        gprint!(" E of min node before TS: {:4.1} \n", ebts);
        // scratch/tsq0000.xyz (fixed, precision 6)
        let mut f = String::new();
        f.push_str(&format!(" {}\n", natoms));
        if tscontinue != 0 && self.endearly == 0 {
            f.push_str(&format!(
                "{:.6} {:.6} {:.6}\n",
                (emax + self.V0) / 627.5,
                self.V0 / 627.5,
                (self.V_profile[nnmax - 1] + self.V0) / 627.5
            ));
        } else {
            f.push_str(&format!(
                "{:.6} {:.6} {:.6}\n",
                (emax + self.V0 + 1000.) / 627.5,
                self.V0 / 627.5,
                (self.V_profile[nnmax - 1] + self.V0) / 627.5
            ));
        }
        let nm = u(nmax);
        for i in 0..na {
            f.push_str(&format!(
                "{} {:.6} {:.6} {:.6}\n",
                self.anames[i],
                self.icoords[nm].coords[3 * i + 0],
                self.icoords[nm].coords[3 * i + 1],
                self.icoords[nm].coords[3 * i + 2]
            ));
        }
        f.push('\n');
        run::write_file(&format!("scratch/tsq{}.xyz", nstr), &f);
        if self.nsplit != 0 {
            let l = nnmax - 1;
            let mut f = String::new();
            f.push_str(&format!(" {}\n", natoms));
            f.push_str(&format!("{:.6}\n", (self.V_profile[l] + self.V0) / 627.5));
            for i in 0..na {
                f.push_str(&format!(
                    "{} {:.6} {:.6} {:.6}\n",
                    self.anames[i],
                    self.icoords[l].coords[3 * i],
                    self.icoords[l].coords[3 * i + 1],
                    self.icoords[l].coords[3 * i + 2]
                ));
            }
            f.push('\n');
            run::write_file(&format!("scratch/final.xyz1_{}", nstr), &f);
            // system("mv scratch/initialNNNN.xyz scratch/initialNNNN.xyz1")
            let initial = format!("scratch/initial{}.xyz", nstr);
            if let Some(c) = run::read_file(&initial) {
                run::write_file(&format!("{}1", initial), &c);
            }
            let mut f = String::new();
            f.push_str(&format!(" {}\n", natoms));
            f.push_str(&format!("{:.6}\n", (self.V_profile[0] + self.V0) / 627.5));
            for i in 0..na {
                f.push_str(&format!(
                    "{} {:.6} {:.6} {:.6}\n",
                    self.anames[i],
                    self.icoords[0].coords[3 * i],
                    self.icoords[0].coords[3 * i + 1],
                    self.icoords[0].coords[3 * i + 2]
                ));
            }
            f.push_str(&format!(" {}\n", natoms));
            f.push_str(&format!("{:.6}\n", (self.V_profile[l] + self.V0) / 627.5));
            for i in 0..na {
                f.push_str(&format!(
                    "{} {:.6} {:.6} {:.6}\n",
                    self.anames[i],
                    self.icoords[l].coords[3 * i],
                    self.icoords[l].coords[3 * i + 1],
                    self.icoords[l].coords[3 * i + 2]
                ));
            }
            f.push('\n');
            run::write_file(&initial, &f);
        }
        let _ = (nstates, ic3, len_d, overlapn);
    }
}

// ------------------------------------------------------------------------------------------------------------
// SSM driving coordinates, node creation
// ------------------------------------------------------------------------------------------------------------

impl GString {
    /// `GString::break_planes_ssm(ICoord ic1)`. The C++ returns right after its first printf; the rest of its body
    /// (torsion drivers for flat ADD atoms) is unreachable and not ported. The by-value ICoord copy is therefore
    /// moot: nothing is read or written.
    fn break_planes_ssm(&mut self, _ic1: &ICoord) -> i32 {
        gprint!("  not using break_planes \n");
        0
    }

    /// `GString::set_ssm_bonds(ICoord &ic1)` (by reference in the C++)
    fn set_ssm_bonds(&mut self, ic1: &mut ICoord) {
        gprint!("\n setting SSM bonds \n");
        gprint!(" nbonds: {:2} nangles: {:2} ntor: {:2} \n", ic1.nbonds, ic1.nangles, ic1.ntor);
        ic1.isOpt = 0;
        if self.bondfrags == 2 {
            ic1.isOpt = 2;
        }
        for i in 0..u(self.nbond) {
            let a1 = self.bond[2 * i + 0];
            let a2 = self.bond[2 * i + 1];
            if ic1.bond_exists(a1, a2) == 0 {
                push_bond(ic1, a1, a2);
                gprint!(" added bond for coordinates only: {} {} \n", a1 + 1, a2 + 1);
            }
        }
        if self.isSSM == 0 {
            ic1.ic_create_nobonds();
            return;
        }
        for i in 0..u(self.nadd) {
            let a1 = self.add[2 * i + 0];
            let a2 = self.add[2 * i + 1];
            if ic1.bond_exists(a1, a2) == 0 {
                push_bond(ic1, a1, a2);
                gprint!(" added add bond: {} {} \n", a1 + 1, a2 + 1);
            }
        }
        for i in 0..u(self.nbrk) {
            let b1 = self.brk[2 * i + 0];
            let b2 = self.brk[2 * i + 1];
            if ic1.bond_exists(b1, b2) == 0 {
                push_bond(ic1, b1, b2);
                gprint!(" added brk bond: {} {} \n", b1 + 1, b2 + 1);
            }
        }
        for i in 0..u(self.nangle) {
            let b1 = self.angles[3 * i + 0];
            let b2 = self.angles[3 * i + 1];
            let b3 = self.angles[3 * i + 2];
            if ic1.bond_exists(b1, b2) == 0 {
                push_bond(ic1, b1, b2);
                gprint!(" added angle bond: {} {} \n", b1 + 1, b2 + 1);
            }
            if ic1.bond_exists(b2, b3) == 0 {
                push_bond(ic1, b2, b3);
                gprint!(" added angle bond: {} {} \n", b2 + 1, b3 + 1);
            }
        }
        for i in 0..u(self.ntors) {
            let b1 = self.tors[4 * i + 0];
            let b2 = self.tors[4 * i + 1];
            let b3 = self.tors[4 * i + 2];
            let b4 = self.tors[4 * i + 3];
            if ic1.bond_exists(b1, b2) == 0 {
                push_bond(ic1, b1, b2);
                gprint!(" added tor bond: {} {} \n", b1 + 1, b2 + 1);
            }
            if ic1.bond_exists(b2, b3) == 0 {
                push_bond(ic1, b2, b3);
                gprint!(" added tor bond: {} {} \n", b2 + 1, b3 + 1);
            }
            if ic1.bond_exists(b3, b4) == 0 {
                push_bond(ic1, b3, b4);
                gprint!(" added tor bond: {} {} \n", b3 + 1, b4 + 1);
            }
        }
        ic1.ic_create_nobonds();
    }

    /// `GString::add_linear()`: an ANGLE driver (target 100 degrees) for a nearly linear X-mid-Y along an ADD pair.
    fn add_linear(&mut self) -> i32 {
        gprint!("\n in add_linear \n");
        let mut nnewangle = 0;
        let natoms = self.natoms;
        for i in 0..u(self.nadd) {
            let a1 = self.add[2 * i + 0];
            let a2 = self.add[2 * i + 1];
            let _wbond = self.newic.bond_num(a1, a2);
            let mut found = 0;
            let mut mid = 0;
            for j in 0..natoms {
                if j != a1 && j != a2 && self.newic.angle_val(a1, j, a2) > 165. {
                    gprint!(" angle_val>165. {} {} {} \n", a1, j, a2);
                    found = 1;
                    mid = j;
                    break;
                }
            }
            if found != 0 {
                gprint!(
                    " found possible linear collapse angle: {} {} {} ({:4.3}) \n",
                    a1,
                    mid,
                    a2,
                    self.newic.angle_val(a1, mid, a2)
                );
                found = 0;
                for j in 0..u(self.nangle) {
                    if self.angles[3 * j + 0] == a1 && self.angles[3 * j + 1] == mid && self.angles[3 * j + 2] == a2 {
                        found = 1;
                        break;
                    }
                    if self.angles[3 * j + 0] == a2 && self.angles[3 * j + 1] == mid && self.angles[3 * j + 2] == a1 {
                        found = 1;
                        break;
                    }
                }
                if found == 0 {
                    // C++: writes past the 10-entry angles/anglet arrays when full; the lists grow here
                    self.angles.truncate(3 * u(self.nangle));
                    self.anglet.truncate(u(self.nangle));
                    self.angles.extend_from_slice(&[a1, mid, a2]);
                    self.anglet.push(100.);
                    self.nangle += 1;
                    gprint!(
                        " found linear collapse angle: {} {} {} ({:4.3}) \n",
                        a1,
                        mid,
                        a2,
                        self.newic.angle_val(a1, mid, a2)
                    );
                    if self.newic.angle_num(a1, mid, a2) == -1 {
                        gprint!(" angle not in coordinates! \n");
                        let addangles = [a1, mid, a2];
                        self.add_angles(1, &addangles);
                        nnewangle += 1;
                    }
                }
            }
        }
        gprint!("\n");
        0
    }

    /// `GString::add_bonds(int nadd, int* newbonds)`
    fn add_bonds(&mut self, nadd: i32, newbonds: &[i32]) {
        for i in 0..u(nadd) {
            let a1 = newbonds[2 * i];
            let a2 = newbonds[2 * i + 1];
            let mut found = 0;
            for j in 0..i {
                if a1 == newbonds[2 * j] && a2 == newbonds[2 * j + 1] {
                    found = 1;
                }
            }
            if found == 0 && self.newic.bond_exists(a1, a2) == 0 {
                gprint!(" adding bond: {} {} \n", a1, a2);
                push_bond(&mut self.newic, a1, a2);
                push_bond(&mut self.intic, a1, a2);
                push_bond(&mut self.int2ic, a1, a2);
                for n in 0..u(self.nnmax0) {
                    self.icoords[n].copy_ic(&self.newic);
                }
            }
        }
    }

    /// `GString::add_angles(int nadd, int* newangles)`
    fn add_angles(&mut self, nadd: i32, newangles: &[i32]) {
        for i in 0..u(nadd) {
            let a1 = newangles[3 * i + 0];
            let a2 = newangles[3 * i + 1];
            let a3 = newangles[3 * i + 2];
            let mut found = 0;
            for j in 0..i {
                if a1 == newangles[3 * j] && a2 == newangles[3 * j + 1] && a3 == newangles[3 * j + 2] {
                    found = 1;
                }
            }
            if found == 0 && self.newic.angle_num(a1, a2, a3) == -1 {
                gprint!(" adding angle: {} {} {} \n", a1, a2, a3);
                push_angle(&mut self.newic, a1, a2, a3);
                push_angle(&mut self.intic, a1, a2, a3);
                push_angle(&mut self.int2ic, a1, a2, a3);
                self.newic.nangles += 1;
                self.intic.nangles += 1;
                self.int2ic.nangles += 1;
                for n in 0..u(self.nnmax0) {
                    self.icoords[n].copy_ic(&self.newic);
                }
            }
        }
    }

    /// `GString::set_fsm_active(int nnR, int nnP)`
    fn set_fsm_active(&mut self, nnR: i32, nnP: i32) {
        if nnR != nnP {
            gprint!(" setting active nodes to {} and {} \n", nnR, nnP);
        } else {
            gprint!(" setting active node to {} \n", nnR);
        }
        for i in 0..u(self.nnmax) {
            self.active[i] = -1;
            self.icoords[i].OPTTHRESH = self.CONV_TOL * 2.;
        }
        self.active[u(nnR)] = 1;
        self.active[u(nnP)] = 1;
        if self.isSSM != 0 {
            self.icoords[u(nnR)].OPTTHRESH = self.CONV_TOL * 10.;
            self.icoords[u(nnP)].OPTTHRESH = self.CONV_TOL * 10.;
        }
    }

    /// `GString::get_ssm_dqmag(double bdist)`
    fn get_ssm_dqmag(&self, bdist: f64) -> f64 {
        let minmax = self.DQMAG_SSM_MAX - self.DQMAG_SSM_MIN;
        let mut a = bdist / 1.5;
        if a > 1. {
            a = 1.;
        }
        let mut dqmag = self.DQMAG_SSM_MIN + minmax * a;
        if dqmag < self.DQMAG_SSM_MIN {
            dqmag = self.DQMAG_SSM_MIN;
        }
        gprint!(" dqmag: {:4.3} from bdist: {:4.3} \n", dqmag, bdist);
        dqmag
    }

    /// `GString::tangent_1(double* ictan)`: DE tangent newic - intic in primitive internals.
    fn tangent_1(&self, ictan: &mut [f64]) {
        let nbonds = u(self.newic.nbonds);
        let nangles = u(self.newic.nangles);
        let ntor = u(self.newic.ntor);
        let size_icp = nbonds + nangles + ntor;
        for i in 0..nbonds {
            ictan[i] = self.newic.bondd[i] - self.intic.bondd[i];
        }
        for i in 0..nangles {
            ictan[nbonds + i] = (self.newic.anglev[i] - self.intic.anglev[i]) * 3.14159 / 180.;
        }
        for i in 0..ntor {
            let k = nbonds + nangles + i;
            ictan[k] = (self.newic.torv[i] - self.intic.torv[i]) * 3.14159 / 180.;
            if ictan[k] > 3.14159 {
                ictan[k] = -1. * (2. * 3.14159 - ictan[k]);
            }
            if ictan[k] < -3.14159 {
                ictan[k] = 2. * 3.14159 + ictan[k];
            }
        }
        let mut cxyzic = 0;
        if self.newic.nxyzic > 0 {
            for i in 0..u(self.natoms) {
                if self.newic.xyzic[i] != 0 {
                    for d in 0..3 {
                        ictan[size_icp + cxyzic] = self.newic.coords[3 * i + d] - self.intic.coords[3 * i + d];
                        cxyzic += 1;
                    }
                }
            }
        }
    }

    /// `GString::tangent_1b(double* ictan)`: SSM tangent from the driving coordinates; returns its norm.
    fn tangent_1b(&self, ictan: &mut [f64]) -> f64 {
        gprint!("\n");
        let nbonds = u(self.newic.nbonds);
        let nangles = u(self.newic.nangles);
        let ntor = u(self.newic.ntor);
        let size_icp = nbonds + nangles + ntor;
        let size_ic = size_icp + u(self.newic.nxyzic);
        let mut bdist = 0.;
        for i in 0..size_ic {
            ictan[i] = 0.;
        }
        for i in 0..u(self.nadd) {
            let a1 = self.add[2 * i + 0];
            let a2 = self.add[2 * i + 1];
            let wbond = self.newic.bond_num(a1, a2);
            if wbond == -1 {
                gprint!(" WARNING: bond {} {} not found! \n", a1 + 1, a2 + 1);
                gsm_exit(1, "ADD bond not found");
            }
            let w = u(wbond);
            let d0 = (self.newic.getR(a1) + self.newic.getR(a2)) / 2.8;
            ictan[w] = -1. * (d0 - self.newic.distance(a1, a2));
            if ictan[w] < 0. {
                ictan[w] = 0.;
            }
            gprint!(" bond {} {} d0: {:4.3} diff: {:4.3} \n", a1 + 1, a2 + 1, d0, ictan[w]);
            bdist += ictan[w] * ictan[w];
        }
        let breakdq = 0.3;
        for i in 0..u(self.nbrk) {
            let b1 = self.brk[2 * i + 0];
            let b2 = self.brk[2 * i + 1];
            let wbond = self.newic.bond_num(b1, b2);
            if wbond == -1 {
                gprint!(" WARNING: bond {} {} not found! \n", b1 + 1, b2 + 1);
                gsm_exit(1, "BREAK bond not found");
            }
            let w = u(wbond);
            let d0 = (self.newic.getR(b1) + self.newic.getR(b2)) * 2.0;
            if self.newic.distance(b1, b2) < d0 {
                if self.nadd > 0 {
                    ictan[w] = -breakdq * self.nadd as f64;
                } else {
                    ictan[w] = -breakdq;
                }
            } else {
                ictan[w] = -breakdq;
            }
            gprint!(" bond {} {} d0: {:4.3} diff: {:4.3} \n", b1 + 1, b2 + 1, d0, ictan[w]);
        }
        for i in 0..u(self.nangle) {
            let b1 = self.angles[3 * i + 0];
            let b2 = self.angles[3 * i + 1];
            let b3 = self.angles[3 * i + 2];
            let an1 = self.newic.angle_num(b1, b2, b3);
            gprint!(" tangent angle: {} {} {} is {} \n", b1, b2, b3, an1);
            // C++: an1 == -1 (angle not among the coordinates) reads anglev[-1] and writes ictan[nbonds-1]; the
            // index is used as is here (an out-of-range read stops the run)
            let a = u(an1);
            gprint!(
                " anglev: {:4.3} anglet: {:4.3} diff(rad): {:4.3} \n",
                self.newic.anglev[a],
                self.anglet[i],
                (self.anglet[i] - self.newic.anglev[a]) * 3.14159 / 180.
            );
            ictan[nbonds + a] = -(self.anglet[i] - self.newic.anglev[a]) * 3.14159 / 180.0;
        }
        for i in 0..u(self.ntors) {
            let b1 = self.tors[4 * i + 0];
            let b2 = self.tors[4 * i + 1];
            let b3 = self.tors[4 * i + 2];
            let b4 = self.tors[4 * i + 3];
            let an1 = self.newic.tor_num(b1, b2, b3, b4);
            let a = u(an1); // C++: an1 == -1 is UB (see the angle case)
            let tordiff = self.tort[i] - self.newic.torv[a];
            let mut torfix = 0.;
            if tordiff > 180. {
                torfix = -360.;
            } else if tordiff < -180. {
                torfix = 360.;
            }
            ictan[nbonds + nangles + a] = -(tordiff + torfix) * 3.14159 / 180.0;
            gprint!(" tangent tor: {} {} {} {} is #{} \n", b1 + 1, b2 + 1, b3 + 1, b4 + 1, an1);
            gprint!(
                " torv: {:4.3} tort: {:4.3} diff(rad): {:4.3} \n",
                self.newic.torv[a],
                self.tort[i],
                (tordiff + torfix) * 3.14159 / 180.
            );
        }
        let mut cxyzic = 0;
        let len_icp = size_icp;
        if self.newic.nxyzic > 0 {
            for i in 0..u(self.natoms) {
                if self.newic.xyzic[i] != 0 {
                    for d in 0..3 {
                        ictan[len_icp + cxyzic] = self.newic.coords[3 * i + d] - self.intic.coords[3 * i + d];
                        cxyzic += 1;
                    }
                }
            }
        }
        let mut norm0 = 0.;
        for i in 0..size_ic {
            norm0 += ictan[i] * ictan[i];
        }
        let norm = f64::sqrt(norm0);
        for i in 0..size_ic {
            ictan[i] = ictan[i] / norm;
        }
        bdist = norm;
        bdist
    }

    /// `GString::starting_string(double* dq, int nnodes)`: the first interior node(s).
    fn starting_string(&mut self, _dq: &mut [f64], nnodes: i32) {
        let nbonds = u(self.newic.nbonds);
        let nangles = u(self.newic.nangles);
        let ntor = u(self.newic.ntor);
        let size_ic = u(ic_size(&self.newic));
        let natoms = self.natoms;
        let mut ictan = vec![0.0; size_ic];
        let mut ictan0 = vec![0.0; size_ic];
        let mut rp = -1;
        let (mut iR, mut iP, mut wR, mut wP, mut iN) = (0i32, 0i32, 0i32, 0i32, 0i32);
        for n in 2..nnodes {
            rp *= -1;
            iR = self.nnR - 1;
            iP = self.nnmax - self.nnP;
            if rp == 1 {
                wR = self.nnR;
                iN = wR;
                self.nnR += 1;
                wP = -1;
                gprint!(" creating R node: {}    ", wR);
            } else if rp == -1 {
                self.nnP += 1;
                wP = self.nnmax - self.nnP;
                wR = -1;
                iN = wP;
                gprint!(" creating P node: {}    ", wP);
            }
            gprint!(" iR,iP: {} {} wR,wP: {} {} iN: {} ", iR, iP, wR, wP, iN);
            if rp == 1 {
                self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(iR)].coords);
                self.intic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(iP)].coords);
            } else if rp == -1 {
                self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(iP)].coords);
                self.intic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(iR)].coords);
            }
            self.newic.update_ic();
            self.intic.update_ic();
            let mut bdist = 0.;
            if self.isSSM != 0 {
                bdist = self.tangent_1b(&mut ictan);
            } else {
                self.tangent_1(&mut ictan);
            }
            gprint!(" bdist: {:4.3} \n", bdist);
            let mut dqmag = 0.;
            ictan0.copy_from_slice(&ictan[..size_ic]);
            self.newic.bmatp_create();
            self.newic.bmatp_to_U();
            self.newic.opt_constraint(&mut ictan);
            if self.isSSM != 0 {
                dqmag = self.get_ssm_dqmag(bdist);
                if self.tstype == 2 {
                    dqmag = self.DQMAG_SSM_MAX;
                }
            } else {
                let nicd = u(self.newic.nicd);
                for j in 0..size_ic - ntor {
                    dqmag += ictan0[j] * self.newic.Ut[nicd * size_ic + j];
                }
                for j in nbonds + nangles..size_ic {
                    dqmag += ictan0[j] * self.newic.Ut[nicd * size_ic + j];
                }
            }
            gprint!(" dqmag: {:.2}", dqmag);
            self.newic.bmat_create();
            let c = u(self.newic.nicd0 - 1);
            if self.nnmax - n != 1 {
                self.newic.dq0[c] = -dqmag / (self.nnmax - n) as f64;
            } else {
                self.newic.dq0[c] = -dqmag / 2.;
            }
            if self.isSSM != 0 {
                self.newic.dq0[c] = -dqmag;
            }
            gprint!(" dq0[constraint]: {:.2} \n", self.newic.dq0[c]);
            let mut success = self.newic.ic_to_xyz();
            if self.isSSM != 0 && success == 0 {
                self.newic.dq0[c] = -dqmag / 2.0;
                success = self.newic.ic_to_xyz();
                if success == 0 {
                    self.newic.dq0[c] = -dqmag / 5.0;
                    success = self.newic.ic_to_xyz();
                    if success == 0 {
                        gprint!(" ERROR: couldn't add node, dqmag: {:4.3} \n", dqmag);
                        gsm_exit(1, "couldn't add node");
                    } else {
                        gprint!(" add node working third time \n");
                    }
                } else {
                    gprint!(" add node working second time \n");
                }
            }
            self.newic.update_ic();
            let ni = u(iN);
            self.icoords[ni].reset(natoms, &self.anames, &self.anumbers, &self.newic.coords);
            self.com_rotate_move(iR, iP, iN, 1.0);
            self.icoords[ni].bmatp_create();
            self.icoords[ni].bmatp_to_U();
            self.icoords[ni].bmat_create();
            if self.isSSM == 0 {
                self.icoords[ni].make_Hint();
            } else {
                gprint!(" copying Hessian from node {} \n", iR);
                let r = u(iR);
                let (a, b) = two_mut(&mut self.icoords, ni, r);
                a.Hintp[..size_ic * size_ic].copy_from_slice(&b.Hintp[..size_ic * size_ic]);
                self.icoords[ni].newHess = 2;
            }
            self.V_profile[ni] = 100.;
        }
    }

    /// `GString::addNode(int n1, int n2, int n3)`: adds node n2 between n1 and n3 (SE: n3 is the last node).
    fn addNode(&mut self, n1: i32, n2: i32, n3: i32) -> i32 {
        gprint!(" adding node: {} between {} {} \n", n2, n1, n3);
        if n1 == n2 || n2 == n3 || n1 == n3 {
            gprint!(" cannot add node, exiting \n");
            gsm_exit(1, "cannot add node");
        }
        let nbonds = u(self.newic.nbonds);
        let nangles = u(self.newic.nangles);
        let ntor = u(self.newic.ntor);
        let size_icp = nbonds + nangles + ntor;
        let size_ic = size_icp + u(self.newic.nxyzic);
        let natoms = self.natoms;
        let mut ictan = vec![0.0; size_ic];
        let mut ictan0 = vec![0.0; size_ic];
        let BDISTMIN = 0.01;
        let mut bdist = 0.;
        for _n in 0..1 {
            let iR = n1;
            let iP = n3;
            let iN = n2;
            gprint!(" iR,iP: {} {} iN: {} ", iR, iP, iN);
            self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(iR)].coords);
            self.intic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(iP)].coords);
            self.newic.update_ic();
            self.intic.update_ic();
            if self.isSSM != 0 {
                bdist = self.tangent_1b(&mut ictan);
                gprint!(" bdist: {:4.3} \n", bdist);
                if bdist < BDISTMIN {
                    break;
                }
            } else {
                self.tangent_1(&mut ictan);
            }
            let mut dqmag = 0.;
            self.newic.bmatp_create();
            self.newic.bmatp_to_U();
            self.newic.opt_constraint(&mut ictan);
            if self.isSSM != 0 {
                dqmag = self.get_ssm_dqmag(bdist);
                if self.tstype == 2 {
                    dqmag = self.DQMAG_SSM_MAX;
                }
            } else {
                // copied after opt_constraint: the normalized tangent, as in the C++
                ictan0.copy_from_slice(&ictan[..size_ic]);
                let nicd = u(self.newic.nicd);
                for j in 0..size_icp - ntor {
                    dqmag += ictan0[j] * self.newic.Ut[nicd * size_ic + j];
                }
                for j in nbonds + nangles..size_ic {
                    dqmag += ictan0[j] * self.newic.Ut[nicd * size_ic + j];
                }
            }
            gprint!(" dqmag: {:.2}", dqmag);
            self.newic.bmat_create();
            let c = u(self.newic.nicd0 - 1);
            if self.nnmax - self.nn != 1 {
                self.newic.dq0[c] = -dqmag / (self.nnmax - self.nn) as f64;
            } else {
                self.newic.dq0[c] = -dqmag / 2.;
            }
            if self.isSSM != 0 {
                self.newic.dq0[c] = -dqmag;
            }
            gprint!(" dq0[constraint]: {:.2} \n", self.newic.dq0[c]);
            let mut success = self.newic.ic_to_xyz();
            if self.isSSM != 0 && success == 0 {
                self.newic.dq0[c] = -dqmag / 2.0;
                success = self.newic.ic_to_xyz();
                if success == 0 {
                    gprint!(" ERROR: couldn't add node, dqmag: {:4.3} \n", dqmag);
                    gsm_exit(1, "couldn't add node");
                } else {
                    gprint!(" add node working second time \n");
                }
            }
            self.newic.update_ic();
            let ni = u(iN);
            self.icoords[ni].reset(natoms, &self.anames, &self.anumbers, &self.newic.coords);
            self.com_rotate_move(iR, iP, iN, 1.0);
            self.icoords[ni].bmatp_create();
            self.icoords[ni].bmatp_to_U();
            self.icoords[ni].bmat_create();
            if self.isSSM == 0 {
                self.icoords[ni].make_Hint();
                self.icoords[ni].newHess = 5;
            } else {
                let (a, b) = two_mut(&mut self.icoords, ni, u(iR));
                a.Hintp[..size_ic * size_ic].copy_from_slice(&b.Hintp[..size_ic * size_ic]);
                self.icoords[ni].newHess = 2;
            }
            self.active[ni] = 1;
        }
        let mut success = 1;
        if self.isSSM != 0 {
            if bdist >= BDISTMIN {
                self.nn += 1;
            } else {
                success = 0;
            }
        } else {
            self.nn += 1;
        }
        success
    }

    /// `GString::addCNode(int n1)`: adds a spacer node between n1-1 and n1 (SSM, when the string was trimmed).
    fn addCNode(&mut self, n1: i32) -> i32 {
        if self.nnmax >= self.nnmax0 {
            gprint!(" cannot add space node \n");
            return 0;
        }
        gprint!(" adding spacer node between {} {} \n", n1 - 1, n1);
        let n0 = n1 - 1;
        let n2 = n1 + 1;
        let nbonds = u(self.newic.nbonds);
        let nangles = u(self.newic.nangles);
        let ntor = u(self.newic.ntor);
        let size_ic = u(ic_size(&self.newic));
        let natoms = self.natoms;
        let na3 = u(3 * natoms);
        let mut ictan = vec![0.0; size_ic];
        let mut ictan0 = vec![0.0; size_ic];
        let mut n = self.nnmax;
        while n > n1 {
            let k = u(n);
            self.active[k] = self.active[k - 1];
            self.V_profile[k] = self.V_profile[k - 1];
            let (a, b) = two_mut(&mut self.icoords, k, k - 1);
            a.coords[..na3].copy_from_slice(&b.coords[..na3]);
            self.icoords[k].bmatp_create();
            self.icoords[k].bmatp_to_U();
            self.icoords[k].bmat_create();
            self.icoords[k].make_Hint();
            n -= 1;
        }
        self.V_profile[u(n1)] = (self.V_profile[u(n0)] + self.V_profile[u(n2)]) / 2.0;
        let iR = n0;
        let iP = n2;
        let iN = n1;
        for _n in 0..1 {
            gprint!(" iR,iP: {} {} iN: {} ", iR, iP, iN);
            self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(iR)].coords);
            self.intic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(iP)].coords);
            self.newic.update_ic();
            self.intic.update_ic();
            self.tangent_1(&mut ictan);
            let mut dqmag = 0.;
            self.newic.bmatp_create();
            self.newic.bmatp_to_U();
            self.newic.opt_constraint(&mut ictan);
            ictan0.copy_from_slice(&ictan[..size_ic]);
            let nicd = u(self.newic.nicd);
            for j in 0..size_ic - ntor {
                dqmag += ictan0[j] * self.newic.Ut[nicd * size_ic + j];
            }
            for j in nbonds + nangles..size_ic {
                dqmag += ictan0[j] * self.newic.Ut[nicd * size_ic + j];
            }
            gprint!(" dqmag: {:.2}", dqmag);
            self.newic.bmat_create();
            let c = u(self.newic.nicd0 - 1);
            self.newic.dq0[c] = -dqmag / 2.;
            gprint!(" dq0[constraint]: {:.2} \n", self.newic.dq0[c]);
            let _success = self.newic.ic_to_xyz();
            self.newic.update_ic();
            let ni = u(iN);
            self.icoords[ni].reset(natoms, &self.anames, &self.anumbers, &self.newic.coords);
            self.com_rotate_move(iR, iP, iN, 1.0);
            self.icoords[ni].bmatp_create();
            self.icoords[ni].bmatp_to_U();
            self.icoords[ni].bmat_create();
            let (a, b) = two_mut(&mut self.icoords, ni, u(iR));
            a.Hintp[..size_ic * size_ic].copy_from_slice(&b.Hintp[..size_ic * size_ic]);
            self.icoords[ni].newHess = 2;
            self.active[ni] = 1;
        }
        let failed = check_array(3 * natoms, &self.icoords[u(iN)].coords);
        if failed != 0 {
            // C++: `for (int n=n1;n<nnmax;n)` with a `return 0` in its body: one pass, then return
            if n1 < self.nnmax {
                let k = u(n1);
                gprint!("  WARNING: failed to insert spacer, resetting nodes \n");
                self.active[k] = self.active[k + 1];
                self.V_profile[k] = self.V_profile[k + 1];
                let (a, b) = two_mut(&mut self.icoords, k, k + 1);
                a.coords[..na3].copy_from_slice(&b.coords[..na3]);
                self.icoords[k].bmatp_create();
                self.icoords[k].bmatp_to_U();
                self.icoords[k].bmat_create();
                self.icoords[k].make_Hint();
                return 0;
            }
        } else {
            self.nnR += 1;
            self.nn += 1;
            self.nnmax += 1;
        }
        1
    }

    /// `GString::com_rotate_move(int iR, int iP, int iN, double ff)`: moves the new node iN's center of mass
    /// toward iP by mfrac and rotates it partway onto iP (Eckart).
    fn com_rotate_move(&mut self, iR: i32, iP: i32, iN: i32, ff: f64) {
        let natoms = self.natoms;
        let na = u(natoms);
        self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(iN)].coords);
        let mut xyz1 = vec![0.0; na * 3];
        let mut xyz2 = vec![0.0; na * 3];
        let mut mfrac = 0.5;
        if self.nnmax - self.nn + 1 != 1 {
            mfrac = 1. / (self.nnmax - self.nn + 1) as f64;
        }
        mfrac *= ff;
        let xyz0: Vec<f64> = self.icoords[u(iR)].coords[..3 * na].to_vec();
        xyz2.copy_from_slice(&self.icoords[u(iP)].coords[..3 * na]);
        let (mut mx0, mut my0, mut mz0, mut mx2, mut my2, mut mz2, mut mass) = (0., 0., 0., 0., 0., 0., 0.);
        for i in 0..na {
            mass += self.amasses[i];
            mx0 += self.amasses[i] * xyz0[3 * i];
            my0 += self.amasses[i] * xyz0[3 * i + 1];
            mz0 += self.amasses[i] * xyz0[3 * i + 2];
        }
        mx0 = mx0 / mass;
        my0 = my0 / mass;
        mz0 = mz0 / mass;
        for i in 0..na {
            mx2 += self.amasses[i] * xyz2[3 * i];
            my2 += self.amasses[i] * xyz2[3 * i + 1];
            mz2 += self.amasses[i] * xyz2[3 * i + 2];
        }
        mx2 = mx2 / mass;
        my2 = my2 / mass;
        mz2 = mz2 / mass;
        let mx1 = mfrac * (mx2 - mx0);
        let my1 = mfrac * (my2 - my0);
        let mz1 = mfrac * (mz2 - mz0);
        for i in 0..na {
            self.newic.coords[3 * i] += mx1;
            self.newic.coords[3 * i + 1] += my1;
            self.newic.coords[3 * i + 2] += mz1;
        }
        let mut amassesqm = vec![0.0; na + 1];
        for i in 0..na {
            xyz1[3 * i] = self.newic.coords[3 * i];
            xyz1[3 * i + 1] = self.newic.coords[3 * i + 1];
            xyz1[3 * i + 2] = self.newic.coords[3 * i + 2];
            xyz2[3 * i] = self.icoords[u(iP)].coords[3 * i];
            xyz2[3 * i + 1] = self.icoords[u(iP)].coords[3 * i + 1];
            xyz2[3 * i + 2] = self.icoords[u(iP)].coords[3 * i + 2];
            amassesqm[i] = 1.0;
        }
        eckart::eckart_align(&mut xyz2, &mut xyz1, &amassesqm, na, mfrac);
        for i in 0..na {
            self.newic.coords[3 * i] = xyz1[3 * i];
            self.newic.coords[3 * i + 1] = xyz1[3 * i + 1];
            self.newic.coords[3 * i + 2] = xyz1[3 * i + 2];
        }
        self.icoords[u(iN)].reset(natoms, &self.anames, &self.anumbers, &self.newic.coords);
    }

    /// `GString::add_last_node(int type)`: SSM: copy (type 1) or take (type 2) node nnR and optimize it.
    fn add_last_node(&mut self, type_: i32) {
        if self.nnR >= self.nnmax0 {
            gprint!(" too many nodes, cannot add ({}/{}) \n", self.nnR, self.nnmax0);
            return;
        }
        if self.tstype == 2 && type_ == 1 {
            gprint!(" TS_FINAL_TYPE is 2, not adding last node \n");
            return;
        }
        let noptsteps = 15;
        let r = u(self.nnR);
        let size_ic = u(ic_size(&self.icoords[r - 1]));
        self.icoords[r].OPTTHRESH = self.CONV_TOL;
        if type_ == 1 {
            gprint!(" copying last node, opting \n");
            let (a, b) = two_mut(&mut self.icoords, r, r - 1);
            a.reset(self.natoms, &self.anames, &self.anumbers, &b.coords);
            a.bmatp_create();
            a.bmatp_to_U();
            a.bmat_create();
            a.Hintp[..size_ic * size_ic].copy_from_slice(&b.Hintp[..size_ic * size_ic]);
        } else if type_ == 2 {
            gprint!(" already created node, opting \n");
        }
        let nstr = int2str(self.runNum, 4);
        self.icoords[r].grad1.update_knnr();
        self.V_profile[r] = self.icoords[r].opt_b(&format!("scratch/intopt{}.xyz", nstr), noptsteps);
        self.gradJobCount += self.icoords[r].noptdone;
        gprint!(" {}", self.icoords[r].printout);
        let mut samegeom = 1;
        for i in 0..u(3 * self.natoms) {
            if self.icoords[r].coords[i] != self.icoords[r - 1].coords[i] {
                samegeom = 0;
                break;
            }
        }
        if samegeom != 0 {
            gprint!(" opt did not produce new geometry \n");
        } else {
            self.nnR += 1;
        }
    }
}

/// Two distinct elements of a slice, mutably (a = v[i], b = v[j]).
fn two_mut<T>(v: &mut [T], i: usize, j: usize) -> (&mut T, &mut T) {
    assert!(i != j);
    if i < j {
        let (lo, hi) = v.split_at_mut(j);
        (&mut lo[i], &mut hi[0])
    } else {
        let (lo, hi) = v.split_at_mut(i);
        (&mut hi[0], &mut lo[j])
    }
}

// ------------------------------------------------------------------------------------------------------------
// Growth phase
// ------------------------------------------------------------------------------------------------------------

impl GString {
    /// `GString::past_ts()`: SSM: is the string past the TS?
    fn past_ts(&mut self) -> i32 {
        let mut ispast;
        let mut ispast1 = 0;
        let mut ispast2 = 0;
        let mut ispast3 = 0;
        let THRESH1 = 5.0;
        let THRESH2 = 3.0;
        let THRESH3 = -1.0;
        let CTHRESH = 0.005;
        let OTHRESH = -0.15;
        let mut emax = -100.;
        let mut nodemax = 1;
        let mut ns = self.n0 - 1;
        if ns < nodemax {
            ns = nodemax;
        }
        for n in ns..self.nnR {
            if self.V_profile[u(n)] > emax {
                nodemax = n;
                emax = self.V_profile[u(n)];
            }
        }
        for n in nodemax..self.nnR {
            let v = self.V_profile[u(n)];
            if v < emax - THRESH1 {
                ispast1 += 1;
            }
            if v < emax - THRESH2 {
                ispast2 += 1;
            }
            if v < emax - THRESH3 {
                ispast3 += 1;
            }
            if ispast1 > 1 {
                break;
            }
        }
        gprint!("\n");
        let last = &self.icoords[u(self.nnR - 1)];
        let cgrad = last.gradq[u(last.nicd0 - 1)];
        gprint!(" cgrad: {:4.3} nodemax: {} nnR: {} \n", cgrad, nodemax, self.nnR);
        if cgrad > CTHRESH {
            gprint!(" constraint gradient positive! \n");
            ispast = 2;
        } else if ispast1 > 0 && cgrad > OTHRESH {
            gprint!(" over the hill(1)! \n");
            ispast = 1;
        } else if ispast2 > 1 {
            gprint!(" over the hill(2)! \n");
            ispast = 1;
        } else {
            ispast = 0;
        }
        if ispast == 0 {
            let bch = self.check_for_reaction_g(1);
            if ispast3 > 1 && bch != 0 {
                gprint!(" over the hill(3)! {} connections changed \n", bch);
                ispast = 3;
            }
        }
        ispast
    }

    /// `GString::check_for_reaction_g(int type)`: have the ADD/BREAK bonds formed/broken at node nnR-1?
    fn check_for_reaction_g(&mut self, type_: i32) -> i32 {
        if self.nadd + self.nbrk < 1 {
            return 0;
        }
        let natoms = self.natoms;
        let mut ic2 = ICoord::new();
        ic2.alloc(natoms);
        ic2.isOpt = 0;
        let mut isrxn = 0;
        ic2.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(self.nnR - 1)].coords);
        ic2.ic_create();
        let mut nadded = 0;
        let mut nbroken = 0;
        for i in 0..u(self.nadd) {
            if ic2.bond_exists(self.add[2 * i], self.add[2 * i + 1]) != 0 {
                nadded += 1;
            }
        }
        for i in 0..u(self.nbrk) {
            if ic2.bond_exists(self.brk[2 * i], self.brk[2 * i + 1]) == 0 {
                nbroken += 1;
            }
        }
        if type_ == 1 {
            if nadded + nbroken >= self.nadd + self.nbrk {
                isrxn = nadded + nbroken;
            }
        } else {
            isrxn = nadded + nbroken;
        }
        ic2.freemem();
        gprint!(" check_for_reaction_g isrxn: {} nadd+nbrk: {} \n", isrxn, self.nadd + self.nbrk);
        isrxn
    }

    /// `GString::growth_iters(...)`: optimization and add-node driver of the growth phase (DE and SE).
    #[allow(clippy::too_many_arguments)]
    fn growth_iters(
        &mut self,
        max_iter: i32,
        totalgrad: &mut f64,
        gradrms: &mut f64,
        endenergy: f64,
        strfileg: &str,
        tscontinue: &mut i32,
        gaddmax: f64,
        mut osteps: i32,
        oesteps: i32,
        dqa: &mut M,
        dqmaga: &mut Vec<f64>,
        ictan: &mut M,
    ) {
        let rn3m6 = ((3 * self.natoms - 6) as f64).sqrt();
        let mut nmax: i32;
        let mut emax: f64 = 0.0; // C++: uninitialized; only copied to the unused emaxp
        let mut emaxp: f64;
        let emin = 0.;
        let nstr = int2str(self.runNum, 4);
        let endg = int2str(self.ngrowth + 1, 1);
        *tscontinue = 1;
        self.growing = 1;
        self.TSnode0 = 0;
        self.climb = 0;
        self.find = 0;
        let mut pastts = 0;
        let mut addednode = 0;
        self.endearly = 0;
        if self.isSSM != 0 {
            osteps = self.STEP_OPT_ITERS;
        }
        self.ngrowth += 1;
        if (self.ngrowth > 4 && self.tstype != 2) || (self.ngrowth > 14 && self.tstype == 2) {
            gprint!("\n at limit of growth ({} growth attempts) \n", self.ngrowth);
            gsm_exit(1, "at limit of growth");
        }
        while self.oi < max_iter {
            let oi = self.oi;
            gprint!("\n growing iter: {} \n", oi + 1);
            if oi > 0 && self.isFSM != 0 {
                self.set_fsm_active(self.nnR, self.nnmax - self.nnP - 1);
            }
            if oi > 0 && self.isSSM != 0 {
                self.set_fsm_active(self.nnR, self.nnR);
            }
            if (self.icoords[u(self.nnR - 1)].gradrms < gaddmax && self.GROWD != 2) || self.isFSM != 0 || self.isSSM != 0
            {
                if oi > 0 && self.nn < self.nnmax {
                    addednode = self.addNode(self.nnR - 1, self.nnR, self.nnmax - self.nnP);
                    if addednode != 0 {
                        self.nnR += 1;
                    } else {
                        self.set_fsm_active(self.nnR - 1, self.nnR - 1);
                        self.icoords[u(self.nnR - 1)].OPTTHRESH = self.CONV_TOL;
                    }
                }
            }
            if (self.icoords[u(self.nnmax - self.nnP)].gradrms < gaddmax && self.GROWD != 1) || self.isFSM != 0 {
                if oi > 0 && self.nn < self.nnmax && self.isSSM == 0 {
                    self.addNode(self.nnmax - self.nnP, self.nnmax - self.nnP - 1, self.nnR - 1);
                    self.nnP += 1;
                }
            }
            if self.nn == self.nnmax {
                if self.isFSM != 0 {
                    self.get_tangents_1g(dqa, dqmaga, ictan);
                    self.opt_steps(dqa, ictan, osteps, oesteps);
                } else if self.isSSM == 0 {
                    gprint!(" gopt_iter: string done growing \n");
                    break;
                }
            }
            if self.isFSM == 0 && self.isSSM == 0 {
                self.ic_reparam_g(dqa, dqmaga);
            }
            self.get_tangents_1g(dqa, dqmaga, ictan);
            self.opt_steps(dqa, ictan, osteps, oesteps);
            if self.isSSM != 0 {
                pastts = self.past_ts();
                if pastts != 0 && self.using_break_planes != 0 {
                    let bch = self.check_for_reaction_g(0);
                    if bch == 0 {
                        pastts = 0;
                        gprint!("  break_planes in use and no bond changes: \n");
                        gprint!("   not yet past TS \n");
                    }
                }
                if (pastts != 0 && self.nn > 3) || (addednode == 0 && self.nn > 2) {
                    gprint!(" gopt_iter: SSM string done growing \n\n");
                    if self.tstype == 2 {
                        self.n0 = 0;
                    } else {
                        self.n0 = self.find_uphill(3.0) - 1;
                    }
                    if self.n0 < 0 || self.nnR < 6 {
                        self.n0 = 0;
                    }
                    gprint!(" new n0: {} \n", self.n0);
                    break;
                }
                let fp = self.find_peaks(1);
                if fp == -1 && self.V_profile[u(self.nnR - 1)] > 200. {
                    gprint!(" gopt_iters over: all uphill and high energy \n");
                    self.endearly = 2;
                    *tscontinue = 0;
                    self.nnmax = self.nnR;
                    break;
                }
                if fp == -2 {
                    gprint!(" gopt_iters over: all uphill and flattening out \n");
                    self.endearly = 2;
                    *tscontinue = 0;
                    self.nnmax = self.nnR;
                    break;
                }
            }
            *totalgrad = 0.;
            *gradrms = 0.;
            for i in 1..u(self.nnmax - 1) {
                if self.active[i] > -1 || self.isSSM != 0 || self.isFSM != 0 {
                    if self.icoords[i].gradrms < 1000. {
                        *totalgrad += self.icoords[i].gradrms * rn3m6;
                        *gradrms += self.icoords[i].gradrms * self.icoords[i].gradrms;
                    }
                }
            }
            if self.isSSM != 0 {
                *gradrms = (*gradrms / (self.nnR - 1) as f64).sqrt();
            } else {
                *gradrms = (*gradrms / (self.nn - 2) as f64).sqrt();
            }
            emaxp = emax;
            emax = -10000.;
            nmax = 1;
            for i in 0..u(self.nnmax) {
                if self.active[i] > -1 || self.isFSM != 0 || self.isSSM != 0 {
                    if self.V_profile[i] > emax {
                        emax = self.V_profile[i];
                        nmax = i as i32;
                    }
                }
            }
            gprint!("\n");
            gprint!(
                " gopt_iter: {:2} totalgrad: {:4.3} gradrms: {:5.4} tgrads: {:3}",
                oi + 1,
                *totalgrad,
                *gradrms,
                self.gradJobCount
            );
            gprint!(" max E: {:5.1}", emax - emin);
            if self.isSSM != 0 {
                let last = &self.icoords[u(self.nnR - 1)];
                let cgrad = last.gradq[u(last.nicd0 - 1)];
                gprint!(" cgr: {:6.3}", cgrad);
            }
            gprint!(" \n");
            if (emax > 3. * endenergy && oi > 25) || (emax > 10. * endenergy && oi > 15) || oi > 150 {
                gprint!(" Growth is poor, emax/limit: {:.1} {:.1} oi/limit: {:2} {:2} \n", emax, endenergy, oi, 25);
                gprint!(" Exiting early (Growth Phase)! \n");
                self.endearly = 1;
                *tscontinue = 0;
                break;
            }
            gprint!(" printing string to {}{} \n", strfileg, endg);
            if self.isSSM != 0 {
                self.print_string(self.nnR, &format!("{}{}", strfileg, endg));
            } else {
                self.print_string(self.nnmax, &format!("{}{}", strfileg, endg));
            }
            let _ = (emaxp, nmax);
            self.oi += 1;
        }
        if *tscontinue == 1 && self.isSSM != 0 {
            if pastts == 1 {
                let addedn = self.addNode(self.nnR - 1, self.nnR, self.nnmax - self.nnP);
                if addedn != 0 {
                    self.add_last_node(2);
                }
            } else if pastts == 2 {
                self.add_last_node(1);
                if self.icoords[u(self.nnR - 1)].gradrms > 5. * self.CONV_TOL {
                    self.add_last_node(1);
                }
            } else if pastts == 3 {
                self.add_last_node(1);
            }
            gprint!("\n SSM run, growth phase over \n");
            if self.V_profile[u(self.nnR - 1)] > self.prodelim {
                gprint!(
                    "\n gopt_iter: Last node high energy {:3.1} / {:3.1} tgrads: {:3}  -exit early- \n",
                    self.V_profile[u(self.nnR - 1)],
                    self.prodelim,
                    self.gradJobCount
                );
                gprint!(" V_profile:");
                for i in 0..u(self.nnR) {
                    gprint!(" {:2.1}", self.V_profile[i]);
                }
                gprint!("\n");
                self.print_em(self.nnR);
                gprint!("\n");
                gprint!(" creating final string file  \n");
                let strfile = format!("stringfile.xyz{}", nstr);
                self.print_string(self.nnR, &strfile);
                gsm_exit(1, "Last node high energy");
            } else {
                gprint!(" running string up to node: {} from {} \n", self.nnR, self.n0);
                self.nnmax = self.nnR;
                for n in 1..u(self.nnmax - 1) {
                    self.active[n] = 1;
                }
                for n in 1..u(self.nnmax - 1) {
                    self.icoords[n].OPTTHRESH = self.CONV_TOL;
                }
            }
        }
    }

    /// `GString::print_em(int nmaxp)`: excited-state energies (only with nstates > 1).
    fn print_em(&self, nmaxp: i32) {
        let nstates = self.icoords[0].grad1.nstates;
        let E0 = self.icoords[0].grad1.e[0];
        if nstates > 1 {
            for j in 0..u(nstates) {
                gprint!(" Em[{}]:", j + 1);
                for i in 0..u(nmaxp) {
                    gprint!(" {:2.1}", self.icoords[i].grad1.e[j] - E0);
                }
                gprint!("\n");
            }
        }
    }

    /// `GString::print_string(int nodes, double** allcoords, string xyzstring)` with allcoords = the nodes' coords.
    fn print_string(&self, nodes: i32, xyzstring: &str) {
        let mut nodes = nodes;
        if nodes > self.nnmax0 {
            nodes = self.nnmax0;
        }
        let na = u(self.natoms);
        let mut f = String::new();
        for n in 0..u(nodes) {
            if self.active[n] > -1 || self.active[n] == -2 || self.isFSM != 0 || self.isSSM != 0 {
                f.push_str(&format!(" {}\n {:.6}\n", self.natoms, self.V_profile[n]));
                let c = &self.icoords[n].coords;
                for i in 0..na {
                    f.push_str(&format!("  {} {:.6} {:.6} {:.6}\n", self.anames[i], c[3 * i], c[3 * i + 1], c[3 * i + 2]));
                }
            }
        }
        run::write_file(xyzstring, &f);
    }

    /// `GString::find_uphill(double cutoff)`: first node above cutoff (kcal/mol).
    fn find_uphill(&self, cutoff: f64) -> i32 {
        gprint!(" in find_uphill \n");
        let maxn = self.nnR;
        let mut nup = 0;
        for n in 1..maxn {
            if self.V_profile[u(n)] > cutoff {
                nup = n;
                break;
            }
        }
        gprint!(" first node above {:2.1} is {} \n", cutoff, nup);
        nup
    }

    /// `GString::find_peaks(int type)`: 1 growing, 2 opting, 3 (returns the max node), 4 intermediate check.
    fn find_peaks(&self, type_: i32) -> i32 {
        gprint!(" in find_peaks ({}) \n", type_);
        let maxn;
        if type_ == 1 || type_ == 3 {
            maxn = self.nnR;
        } else if type_ == 2 || type_ == 4 {
            maxn = self.nnmax;
        } else {
            gprint!(" find_peaks, bad input type \n");
            gsm_exit(1, "find_peaks, bad input type");
        }
        let V = &self.V_profile;
        if type_ < 3 {
            gprint!(" V_profile: ");
            for n in 0..maxn {
                if n == self.n0 {
                    gprint!("  {:.1}", V[u(n)]);
                } else {
                    gprint!(" {:.1}", V[u(n)]);
                }
            }
            gprint!("\n");
        }
        let alluptol = 0.1;
        let alluptol2 = 0.5;
        let mut allup = 1;
        for n in 1..maxn {
            if V[u(n)] + alluptol < V[u(n - 1)] {
                allup = 0;
                break;
            }
        }
        if V[u(maxn - 1)] > 15.0 {
            if maxn - 3 > 0 {
                if close_val(V[u(maxn - 1)], V[u(maxn - 2)], alluptol2) != 0
                    && close_val(V[u(maxn - 2)], V[u(maxn - 3)], alluptol2) != 0
                    && close_val(V[u(maxn - 3)], V[u(maxn - 4)], alluptol2) != 0
                {
                    gprint!(" possible dissociative profile \n");
                    allup = -2;
                }
            }
        }
        let mut sn = self.n0;
        if type_ == 1 || type_ == 3 || type_ == 4 {
            sn = 0;
        }
        let mut npeaks1 = 0;
        let mut npeaks2 = 0;
        let mut min = vec![0i32; u(maxn.max(0))];
        let mut max = vec![0i32; u(maxn.max(0))];
        for n in sn + 1..maxn - 1 {
            let k = u(n);
            if V[k + 1] > V[k] {
                if V[k] < V[k - 1] {
                    min[k] = 1;
                }
            }
            if V[k + 1] < V[k] {
                if V[k] > V[k - 1] {
                    max[k] = 1;
                }
            }
        }
        gprint!(" min nodes: ");
        for n in sn + 1..maxn - 1 {
            if min[u(n)] != 0 {
                gprint!(" {}", n);
            }
        }
        gprint!(" max nodes: ");
        for n in sn + 1..maxn - 1 {
            if max[u(n)] != 0 {
                gprint!(" {}", n);
            }
        }
        gprint!("\n");
        for n in sn + 1..maxn - 1 {
            if max[u(n)] != 0 {
                npeaks1 += 1;
            }
        }
        let mut ediff = 0.5;
        if type_ == 1 || type_ == 3 {
            ediff = 1.;
        }
        if type_ == 4 {
            ediff = self.PEAK4_EDIFF;
        }
        let mut nmax = 0;
        let mut found = 0;
        if npeaks1 != 0 {
            for n in sn + 1..maxn - 1 {
                if max[u(n)] != 0 {
                    nmax = n;
                    for m in n + 1..maxn {
                        if V[u(n)] - V[u(m)] > ediff {
                            found = nmax;
                            npeaks2 += 1;
                            break;
                        }
                        if max[u(m)] != 0 {
                            break;
                        }
                    }
                }
            }
        }
        let mut npeaks = npeaks2;
        gprint!(" found {} significant peak(s). TOL: {:3.2} \n", npeaks, ediff);
        if type_ == 4 && npeaks == 1 {
            let mut nextmin = 0;
            for n in found..maxn - 1 {
                if min[u(n)] != 0 {
                    nextmin = n;
                    break;
                }
            }
            if nextmin != 0 {
                npeaks = 2;
            }
        }
        if type_ == 3 {
            return nmax;
        }
        if allup == -2 && npeaks == 0 {
            return -2;
        }
        npeaks
    }

    /// `GString::get_tangents_1g(...)`: growth-phase tangents, referenced to the left or right.
    fn get_tangents_1g(&mut self, _dqa: &mut M, dqmaga: &mut Vec<f64>, ictan: &mut M) {
        let nbonds = u(self.newic.nbonds);
        let nangles = u(self.newic.nangles);
        let ntor = u(self.newic.ntor);
        let size_icp = nbonds + nangles + ntor;
        let size_ic = size_icp + u(self.newic.nxyzic);
        let natoms = self.natoms;
        let mut ictan0 = vec![0.0; size_ic];
        let nnmax = self.nnmax;
        let mut nlist: Vec<i32> = vec![0; u(2 * nnmax + 4)];
        let mut ncurrent = 0usize;
        for n in self.n0..self.nnR - 1 {
            nlist[2 * ncurrent] = n;
            nlist[2 * ncurrent + 1] = n + 1;
            ncurrent += 1;
        }
        for n in nnmax - self.nnP + 1..nnmax {
            nlist[2 * ncurrent] = n;
            nlist[2 * ncurrent + 1] = n - 1;
            ncurrent += 1;
        }
        nlist[2 * ncurrent] = self.nnR - 1;
        nlist[2 * ncurrent + 1] = nnmax - self.nnP;
        if self.nnR == 0 {
            nlist[2 * ncurrent] += 1;
        }
        if self.nnP == 0 {
            nlist[2 * ncurrent + 1] -= 1;
        }
        ncurrent += 1;
        nlist[2 * ncurrent] = nnmax - self.nnP;
        nlist[2 * ncurrent + 1] = self.nnR - 1;
        if self.nnP == 0 {
            nlist[2 * ncurrent] -= 1;
        }
        if self.nnR == 0 {
            nlist[2 * ncurrent + 1] += 1;
        }
        ncurrent += 1;
        for n in 0..ncurrent {
            let a = u(nlist[2 * n]);
            let b = u(nlist[2 * n + 1]);
            self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[b].coords);
            self.intic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[a].coords);
            self.newic.update_ic();
            self.intic.update_ic();
            if self.isSSM != 0 && nlist[2 * n] == self.nnR - 1 {
                self.tangent_1b(&mut ictan[a]);
            } else {
                self.tangent_1(&mut ictan[a]);
            }
            dqmaga[a] = 0.;
            ictan0.copy_from_slice(&ictan[a][..size_ic]);
            self.newic.bmatp_create();
            self.newic.bmatp_to_U();
            self.newic.opt_constraint(&mut ictan[a]);
            let nicd = u(self.newic.nicd);
            let Ut = &self.newic.Ut;
            for j in 0..size_icp - ntor {
                dqmaga[a] += ictan0[j] * Ut[nicd * size_ic + j];
            }
            for j in nbonds + nangles..size_icp {
                dqmaga[a] += ictan0[j] * Ut[nicd * size_ic + j];
            }
            for j in size_icp..size_ic {
                dqmaga[a] += ictan0[j] * Ut[nicd * size_ic + j];
            }
            dqmaga[a] = dqmaga[a].sqrt();
        }
    }

    /// `GString::opt_steps(...)`: one optimization pass over the string's nodes. As the mepd fork (afb8c83) runs
    /// it: the nodes before the exact-TS node at once (one batch of engine calls per optimizer step), then the TS
    /// node alone, then the nodes after it at once -- the serial loop's results, in its order.
    fn opt_steps(&mut self, _dqa: &mut M, ictan: &mut M, osteps: i32, oesteps: i32) {
        gprint!("\n");
        let nnmax = self.nnmax;
        let n0 = self.n0;
        let mut TSnode = 0;
        let mut emax = -1000.;
        for n in n0 + 1..nnmax - 1 {
            if self.find == 0 {
                self.icoords[u(n)].isTSnode = 0;
            }
        }
        if self.climb != 0 && self.find == 0 {
            for n in n0..nnmax - 1 {
                if self.V_profile[u(n)] > emax {
                    TSnode = n;
                    emax = self.V_profile[u(n)];
                }
            }
            self.icoords[u(TSnode)].isTSnode = 1;
        } else if self.find != 0 {
            emax = self.V_profile[u(self.TSnode0)];
            TSnode = self.TSnode0;
        }
        self.cTSnode = TSnode;
        for n in n0 + 1..nnmax - 1 {
            let k = u(n);
            if self.active[k] == -2 {
                self.active[k] = 0;
            }
            if self.active[k] == -1 {
                self.active[k] = -2;
            }
        }
        let mut fp = 0;
        if self.growing == 0 && self.isSSM != 0 {
            fp = self.find_peaks(1);
        }
        let mut optlastnode = 0;
        if self.isSSM != 0
            && self.V_profile[u(nnmax - 1)] > self.V_profile[u(nnmax - 2)]
            && self.climb != 0
            && fp > 0
        {
            optlastnode = 1;
        }
        if self.ptsn != TSnode && self.climb != 0 && self.find == 0 {
            gprint!(" slowing down climb optimization \n");
            self.icoords[u(TSnode)].DMAX = self.icoords[u(TSnode)].DMAX / self.newclimbscale;
            if self.newclimbscale < 5.0 {
                self.newclimbscale += 1.0;
            }
        }
        // C++ (OpenMP builds): " tid: %i/%i node: %i status: %i" per active node when several threads run; not
        // printed here (its order would depend on thread timing).
        let tsn = if self.find != 0 && TSnode > n0 && TSnode < nnmax - 1 { TSnode } else { -1 };
        let first_end = if tsn >= 0 { tsn } else { nnmax };
        self.opt_nodes_par(n0 + 1, first_end, TSnode, optlastnode, osteps, ictan);
        if tsn >= 0 {
            self.opt_node_serial(tsn, TSnode, optlastnode, osteps, oesteps, ictan);
            self.opt_nodes_par(tsn + 1, nnmax, TSnode, optlastnode, osteps, ictan);
        }
        gprint!("\n");
        for n in n0 + 1..nnmax - 1 {
            let k = u(n);
            let was = self.active[k];
            self.active[k] += 1;
            if was > 0 {
                gprint!(" {}", self.icoords[k].printout);
                if self.V_profile[k] > 2500. {
                    self.gradFailCount += 1;
                    self.V_profile[k] = 111.111;
                    self.icoords[k].gradrms = 0.15;
                    if self.find != 0 && n == TSnode {
                        self.find = 0;
                        gprint!(" TS node failed to converge SCF, resetting exact TS search \n");
                    } else if self.climb != 0 && self.find == 0 && n == TSnode {
                        self.climb = 0;
                        gprint!(" TS node failed to converge SCF, resetting climb \n");
                    }
                }
                self.gradJobCount += self.icoords[k].noptdone;
            }
        }
        if optlastnode != 0 {
            let l = u(nnmax - 1);
            gprint!("\n last node opt \n");
            gprint!(" {}", self.icoords[l].printout);
            self.gradJobCount += self.icoords[l].noptdone;
        }
        if self.gradFailCount > 25 {
            gprint!("\n opt_i: Exiting! Too many failed SCF's tgrads: {:3} \n", self.gradJobCount);
            gsm_exit(-1, "Too many failed SCF's");
        }
        if self.climb != 0 {
            self.ptsn = TSnode;
        }
    }

    /// The opt_steps work of nodes nstart..nend (none of them the exact-TS node), all at once.
    fn opt_nodes_par(&mut self, nstart: i32, nend: i32, TSnode: i32, optlastnode: i32, osteps: i32, ictan: &M) {
        let nnmax = self.nnmax;
        let find = self.find;
        let growing = self.growing;
        let nbonds = u(self.newic.nbonds);
        let nangles = u(self.newic.nangles);
        let ntor = u(self.newic.ntor);
        let size_ic = u(ic_size(&self.newic));
        // V_profile[TSnode] as the serial loop sees it when it reaches these nodes (only node n writes V[n])
        let vts = self.V_profile[u(TSnode)];
        let mut jobs: Vec<NodeJob> = Vec::new();
        for (n, (ic, v)) in self.icoords.iter_mut().zip(self.V_profile.iter_mut()).enumerate() {
            let n = n as i32;
            if n < nstart || n >= nend {
                continue;
            }
            let opt_active = self.active[u(n)] > 0 && n != nnmax - 1;
            let opt_last = optlastnode != 0 && n == nnmax - 1;
            if !opt_active && !opt_last {
                continue;
            }
            debug_assert!(!(find != 0 && n == TSnode && opt_active));
            let mut exsteps = 1;
            if find != 0 && *v + 1.5 > vts && n != TSnode {
                exsteps = 2;
            }
            jobs.push(NodeJob { n, ic, v, opt_active, exsteps, opt_last });
        }
        let refs: Vec<(usize, &mut NodeJob)> = jobs.iter_mut().map(|j| (j.n as usize, j)).collect();
        run::par_each(refs, |_n, job| {
            let n = u(job.n);
            if job.opt_active {
                let ic = &mut *job.ic;
                let mut C = vec![0.0; size_ic];
                let mut C0 = vec![0.0; size_ic];
                ic.update_ic();
                ic.bmatp_create();
                ic.bmatp_to_U();
                let mut norm = 0.;
                for i in 0..size_ic {
                    norm += ictan[n][i] * ictan[n][i];
                }
                norm = norm.sqrt();
                for i in 0..size_ic {
                    C[i] = ictan[n][i] / norm;
                }
                for i in 0..nbonds {
                    C0[i] = ic.bondd[i] * C[i];
                }
                for i in 0..nangles {
                    C0[nbonds + i] = ic.anglev[i] * 3.14159 / 180. * C[nbonds + i];
                }
                for i in 0..ntor {
                    C0[nbonds + nangles + i] = ic.torv[i] * 3.14159 / 180. * C[nbonds + nangles + i];
                }
                let nstr = int2str(job.n, 2);
                ic.stage1opt = if growing != 0 { 1 } else { 0 };
                // do_knnr[n] is always 0 in the C++ (no kNNR): knnr_vs_opt is never called here
                *job.v = ic.opt_c(&format!("scratch/xyzfile.xyz{}", nstr), osteps * job.exsteps, &mut C, &C0);
            }
            if job.opt_last {
                let nstr = int2str(job.n, 2);
                *job.v = job.ic.opt_b(&format!("scratch/xyzfile.xyz{}", nstr), osteps);
            }
        });
    }

    /// The opt_steps work of node n on this thread (the exact-TS node: it reads its neighbors and `newic`).
    fn opt_node_serial(&mut self, n: i32, TSnode: i32, optlastnode: i32, osteps: i32, oesteps: i32, ictan: &mut M) {
        let nnmax = self.nnmax;
        let find = self.find;
        let k = u(n);
        let nbonds = u(self.newic.nbonds);
        let nangles = u(self.newic.nangles);
        let ntor = u(self.newic.ntor);
        let size_ic = u(ic_size(&self.newic));
        if self.active[k] > 0 && n != nnmax - 1 {
            let mut exsteps = 1;
            if find != 0 && self.V_profile[k] + 1.5 > self.V_profile[u(TSnode)] && n != TSnode {
                exsteps = 2;
            }
            let mut C = vec![0.0; size_ic];
            let mut C0 = vec![0.0; size_ic];
            self.icoords[k].update_ic();
            if !(find != 0 && n == TSnode) {
                self.icoords[k].bmatp_create();
                self.icoords[k].bmatp_to_U();
            }
            if find != 0 && n == TSnode && self.icoords[k].use_constraint != 0 {
                self.get_eigenv_finite(n, ictan);
            }
            let mut norm = 0.;
            for i in 0..size_ic {
                norm += ictan[k][i] * ictan[k][i];
            }
            norm = norm.sqrt();
            for i in 0..size_ic {
                C[i] = ictan[k][i] / norm;
            }
            let ic = &self.icoords[k];
            for i in 0..nbonds {
                C0[i] = ic.bondd[i] * C[i];
            }
            for i in 0..nangles {
                C0[nbonds + i] = ic.anglev[i] * 3.14159 / 180. * C[nbonds + i];
            }
            for i in 0..ntor {
                C0[nbonds + nangles + i] = ic.torv[i] * 3.14159 / 180. * C[nbonds + nangles + i];
            }
            let nstr = int2str(n, 2);
            if !(find != 0 && n == TSnode) {
                self.icoords[k].stage1opt = if self.growing != 0 { 1 } else { 0 };
                let mut do_opt = 1;
                let do_knnr = 0; // always 0 in the C++
                if do_knnr != 0 {
                    do_opt = self.knnr_vs_opt(n);
                }
                if do_opt != 0 {
                    self.V_profile[k] =
                        self.icoords[k].opt_c(&format!("scratch/xyzfile.xyz{}", nstr), osteps * exsteps, &mut C, &C0);
                }
            } else {
                self.V_profile[k] =
                    self.icoords[k].opt_eigen_ts(&format!("scratch/xyzfile.xyzt{}", nstr), oesteps, &C, &C0);
            }
        }
        if optlastnode != 0 && n == nnmax - 1 {
            let nstr = int2str(n, 2);
            self.V_profile[k] = self.icoords[k].opt_b(&format!("scratch/xyzfile.xyz{}", nstr), osteps);
        }
    }

    /// `GString::knnr_vs_opt(int n)` (kNNR is not ported: never called, as do_knnr is always 0).
    fn knnr_vs_opt(&mut self, n: i32) -> i32 {
        gprint!("\n kvo: {}", n);
        let mut knnr_fail = 0;
        let nicd = u(self.newic.nicd);
        let k = u(n);
        self.icoords[k].noptdone = 0;
        self.V_profile[k] = self.grad1.grads(&self.icoords[k].coords, &mut self.grads[k], &self.icoords[k].Ut, 2) - self.V0;
        let mut grms = 0.;
        for i in 0..nicd {
            grms += self.grads[k][i] * self.grads[k][i];
        }
        grms = (grms / nicd as f64).sqrt();
        if self.V_profile[k] < -1000. {
            self.V_profile[k] = 0.;
            knnr_fail = 1;
            grms = 0.;
        }
        self.icoords[k].gradrms = grms / 1.;
        self.icoords[k].printout = format!("kNNR E: {:3.1} grms: {:4.3} \n", self.V_profile[k], grms);
        gprint!(" E(knn): {:3.1}", self.V_profile[k]);
        gprint!(" grms: {:5.4}", grms);
        if grms > 0.0025 {
            gprint!("x");
        }
        gprint!("\n");
        if grms > 0.0025 || grms < 0.000001 {
            knnr_fail = 1;
        }
        knnr_fail
    }

    /// `GString::close_dist_fix(int type)`: adds bonds for atoms closer than half their covalent radii sum.
    fn close_dist_fix(&mut self, type_: i32) -> i32 {
        let na = u(self.natoms);
        let mut newbonds = vec![0i32; na * na];
        let mut dist = vec![0.0f64; na * na];
        let mut nadd = 0;
        for n in 1..self.nnmax - 1 {
            if self.active[u(n)] != 0 {
                // C++: newbonds has natoms*natoms entries and is written from 2*nadd on without a check
                let start = u(2 * nadd);
                if newbonds.len() < start + na * na {
                    newbonds.resize(start + na * na, 0);
                }
                nadd += self.check_close_dist(n, &mut dist, &mut newbonds[start..]);
            }
        }
        if nadd != 0 {
            self.add_bonds(nadd, &newbonds);
            for n in 1..u(self.nnR) {
                self.icoords[n].bmatp_create();
                self.icoords[n].bmatp_to_U();
                self.icoords[n].bmat_create();
                self.icoords[n].make_Hint();
            }
            for n in u(self.nnmax - self.nnP)..u(self.nnmax - 1) {
                self.icoords[n].bmatp_create();
                self.icoords[n].bmatp_to_U();
                self.icoords[n].bmat_create();
                self.icoords[n].make_Hint();
            }
        }
        if nadd > 0 {
            gprint!(" close_dist type: {} nadd: {} \n", type_, nadd);
        }
        if type_ == 1 && nadd > 0 {
            return 1;
        }
        0
    }

    /// `GString::check_close_dist(int n, double* dist, int* newbonds)`
    fn check_close_dist(&self, n: i32, dist: &mut [f64], newbonds: &mut [i32]) -> i32 {
        let mut nclose = 0usize;
        let na = u(self.natoms);
        let c = &self.icoords[u(n)].coords;
        for i in 0..na {
            for j in 0..i {
                let x0 = c[3 * i + 0] - c[3 * j + 0];
                let y0 = c[3 * i + 1] - c[3 * j + 1];
                let z0 = c[3 * i + 2] - c[3 * j + 2];
                let d = (x0 * x0 + y0 * y0 + z0 * z0).sqrt();
                dist[i * na + j] = d;
                dist[j * na + i] = d;
            }
        }
        let ic = &self.icoords[u(n)];
        for i in 0..na {
            for j in 0..i {
                let (ii, jj) = (i as i32, j as i32);
                if dist[i * na + j] < (ic.getR(ii) + ic.getR(jj)) / 2.0 && ic.bond_exists(ii, jj) == 0 {
                    gprint!(
                        " Close dist (n: {}): {} {}: {:4.3} bond: {} \n",
                        n,
                        i,
                        j,
                        dist[i * na + j],
                        ic.bond_exists(ii, jj)
                    );
                    newbonds[2 * nclose + 0] = ii;
                    newbonds[2 * nclose + 1] = jj;
                    nclose += 1;
                }
            }
        }
        nclose as i32
    }

    /// `GString::ic_reparam_g(double** dqa, double* dqmaga)`: DE growth-phase reparametrization.
    fn ic_reparam_g(&mut self, dqa: &mut M, dqmaga: &mut Vec<f64>) {
        if self.bondfrags < 2 {
            self.close_dist_fix(0);
        }
        let size_ic = u(ic_size(&self.newic));
        let nnmax = self.nnmax;
        let nm = u(nnmax);
        let natoms = self.natoms;
        let n0 = self.n0;
        let mut ictan0: M = vec![vec![0.0; size_ic]; nm];
        let mut ictan: M = vec![vec![0.0; size_ic]; nm];
        let mut rpmove = vec![0.0; nm];
        let mut rpart = vec![0.0; nm];
        let mut totaldqmag;
        let mut disprms = 0.0; // C++: uninitialized if ic_reparam_steps < 1
        for i in 0..nm {
            dqmaga[i] = 0.;
        }
        for i in 0..self.ic_reparam_steps {
            self.get_tangents_1g(dqa, dqmaga, &mut ictan0);
            totaldqmag = 0.;
            for n in n0..self.nnR - 1 {
                totaldqmag += dqmaga[u(n)];
            }
            for n in nnmax - self.nnP + 1..nnmax {
                totaldqmag += dqmaga[u(n)];
            }
            if i == 0 {
                for n in n0..nnmax {
                    rpart[u(n)] = 0.;
                }
                for n in n0 + 1..self.nnR {
                    rpart[u(n)] = 1. / (self.nn - 2) as f64;
                }
                for n in nnmax - self.nnP..nnmax - 1 {
                    rpart[u(n)] = 1. / (self.nn - 2) as f64;
                }
                gprint!(" rpart: ");
                for n in 1..nm {
                    gprint!(" {:.2}", rpart[n]);
                }
                gprint!("\n");
            }
            let nnR0 = self.nnR;
            let nnP0 = self.nnP;
            let mut deltadq;
            for n in n0 + 1..nnR0 {
                deltadq = dqmaga[u(n - 1)] - totaldqmag * rpart[u(n)];
                rpmove[u(n)] = -deltadq;
            }
            for n in nnmax - nnP0..nnmax - 1 {
                deltadq = dqmaga[u(n + 1)] - totaldqmag * rpart[u(n)];
                rpmove[u(n)] = -deltadq;
            }
            let MAXRE = 1.1;
            for n in n0 + 1..nnmax - 1 {
                if rpmove[u(n)].abs() > MAXRE {
                    rpmove[u(n)] = sign(rpmove[u(n)]) as f64 * MAXRE;
                }
            }
            disprms = 0.;
            for n in n0 + 1..nnmax - 1 {
                disprms += rpmove[u(n)] * rpmove[u(n)];
            }
            disprms = disprms.sqrt();
            self.lastdispr = disprms;
            if disprms < 0.02 {
                break;
            }
            for n in n0 + 1..nnmax - 1 {
                let k = u(n);
                if rpmove[k] > 0. {
                    self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[k].coords);
                    self.newic.update_ic();
                    self.newic.bmatp_create();
                    self.newic.bmatp_to_U();
                    ictan[k][..size_ic].copy_from_slice(&ictan0[k][..size_ic]);
                    self.newic.opt_constraint(&mut ictan[k]);
                    self.newic.bmat_create();
                    for j in 0..u(self.newic.nicd0) {
                        self.newic.dq0[j] = 0.;
                    }
                    let c = u(self.newic.nicd0 - 1);
                    self.newic.dq0[c] = rpmove[k];
                    self.newic.ic_to_xyz();
                    self.icoords[k].reset(natoms, &self.anames, &self.anumbers, &self.newic.coords);
                }
            }
        }
        gprint!(" spacings (end ic_reparam, steps: {}): ", self.ic_reparam_steps);
        for n in 0..nm {
            gprint!(" {:.2}", dqmaga[n]);
        }
        gprint!("  disprms: {:.3} ", disprms);
        gprint!("\n");
        let failed = check_array(nnmax, dqmaga);
        if failed != 0 {
            gprint!(" ERROR: bad spacings \n");
            gsm_exit(-1, "bad spacings");
        }
    }

    /// `GString::trim_string()`: cut the string at the minimum after the first significant peak (unused in the C++
    /// too: its call in opt_iters is commented out).
    #[allow(dead_code)]
    fn trim_string_0(&mut self) {
        let maxn = self.nnmax;
        let V = self.V_profile.clone();
        let mut npeaks1 = 0;
        let mut min = vec![0i32; u(maxn)];
        let mut max = vec![0i32; u(maxn)];
        for n in 1..maxn - 1 {
            let k = u(n);
            if V[k + 1] > V[k] {
                if V[k] < V[k - 1] {
                    min[k] = 1;
                }
            }
            if V[k + 1] < V[k] {
                if V[k] > V[k - 1] {
                    max[k] = 1;
                }
            }
        }
        gprint!(" min nodes: ");
        for n in 1..maxn - 1 {
            if min[u(n)] != 0 {
                gprint!(" {}", n);
            }
        }
        gprint!(" max nodes: ");
        for n in 1..maxn - 1 {
            if max[u(n)] != 0 {
                gprint!(" {}", n);
            }
        }
        gprint!("\n");
        for n in 1..maxn - 1 {
            if max[u(n)] != 0 {
                npeaks1 += 1;
            }
        }
        let ediff = self.PEAK4_EDIFF;
        let mut emax;
        let mut nmax = 0;
        let mut found = 0;
        if npeaks1 != 0 {
            for n in 1..maxn - 1 {
                if max[u(n)] != 0 && found == 0 {
                    emax = V[u(n)];
                    nmax = n;
                    gprint!(" at max node: {} \n", n);
                    for m in n + 1..maxn {
                        gprint!(" V[n]: {:4.3} V[m]: {:4.3} \n", V[u(n)], V[u(m)]);
                        if emax - V[u(m)] > ediff {
                            found = m;
                            break;
                        }
                        if max[u(m)] != 0 {
                            break;
                        }
                    }
                }
            }
        }
        let mut nextmin = nmax;
        for n in found..maxn {
            if min[u(n)] != 0 {
                nextmin = n;
                break;
            }
        }
        if nmax == nextmin {
            gprint!(" couldn't find next min mode, something is wrong \n");
            gprint!(" nmax: {} nextmin: {} found: {} \n", nmax, nextmin, found);
        } else {
            self.trim_string(nextmin);
        }
    }

    /// `GString::trim_string(int nextmin)`
    fn trim_string(&mut self, nextmin: i32) {
        gprint!(" running string up to nnmax: {} \n", nextmin + 1);
        self.nnmax = nextmin + 1;
        self.nnR = self.nnmax;
        self.TSnode0 = 0;
        self.find = 0;
    }
}

// ------------------------------------------------------------------------------------------------------------
// Optimization phase
// ------------------------------------------------------------------------------------------------------------

impl GString {
    /// `GString::opt_iters(...)`: optimization driver of DE and SE after growth (climber: climbing image, finder:
    /// exact TS search).
    #[allow(clippy::too_many_arguments)]
    fn opt_iters(
        &mut self,
        max_iter: i32,
        totalgrad: &mut f64,
        gradrms: &mut f64,
        endenergy: f64,
        _strfileg: &str,
        tscontinue: &mut i32,
        _gaddmax: f64,
        osteps: i32,
        oesteps: i32,
        dqa: &mut M,
        dqmaga: &mut Vec<f64>,
        ictan: &mut M,
        finder: i32,
        climber: i32,
        _do_tp: i32,
        tp: &mut i32,
    ) {
        let rn3m6 = ((3 * self.natoms - 6) as f64).sqrt();
        let mut nmax: i32 = 1;
        // C++: emax is uninitialized when the first iteration copies it to emaxp (which was set to -10000 just
        // before); it starts at -10000 here, so the first emaxp is -10000.
        let mut emax: f64 = -10000.;
        let mut emaxp: f64;
        let emin = 0.;
        let mut overlap: f64 = 0.;
        let mut overlapn: i32 = 0;
        let nstr = int2str(self.runNum, 4);
        let mut flat = 0;
        let mut nhessreset = 0;
        let mut hessrcount = 0;
        let mut nclimb = 0;
        let mut peakc = 0;
        self.growing = 0;
        let mut isDiss = 0;
        let mut dfailed = 0;
        self.endearly = 0;
        while self.oi < max_iter {
            let oi = self.oi;
            self.get_tangents_1e(dqa, dqmaga, ictan);
            self.opt_steps(dqa, ictan, osteps, oesteps);
            let nnmax = self.nnmax;
            let n0 = self.n0;
            *totalgrad = 0.;
            *gradrms = 0.;
            for i in n0 + 1..nnmax - 1 {
                let g = self.icoords[u(i)].gradrms;
                *totalgrad += g * rn3m6;
                *gradrms += g * g;
            }
            *gradrms = (*gradrms / (nnmax - 2 - n0) as f64).sqrt();
            emaxp = emax;
            emax = -10000.;
            nmax = 1;
            for i in n0 + 1..nnmax - 1 {
                if self.V_profile[u(i)] > emax {
                    emax = self.V_profile[u(i)];
                    nmax = i;
                }
            }
            let ts0 = u(self.TSnode0);
            overlapn = self.icoords[ts0].path_overlap_n;
            overlap = self.icoords[ts0].path_overlap;
            gprint!("\n");
            if self.climb != 0 && self.find == 0 {
                gprint!("c");
            }
            if self.find != 0 {
                gprint!("x");
            }
            gprint!(
                " opt_iter: {:2} totalgrad: {:.3} gradrms: {:.4} tgrads: {}",
                oi + 1,
                *totalgrad,
                *gradrms,
                self.gradJobCount
            );
            gprint!(" ol({}): {:.2} max E: {:.1}", overlapn, overlap, emax - emin);
            if self.nsplit != 0 {
                gprint!(" s");
            }
            gprint!(" \n");
            if emax > endenergy && emax != 111.1 {
                gprint!(" considering early termination, emax/limit: {:.1} {:.1} \n", emax, endenergy);
                if oi > 50 || (oi > 25 && *totalgrad > 1.5) || (oi > 25 && emax > 2. * endenergy) {
                    gprint!(" Exiting early (Opt Phase! \n");
                    *tscontinue = 0;
                    self.endearly = 1;
                    *tp = 0;
                    break;
                }
            }
            let mut fp = self.find_peaks(2);
            let mut added = 0;
            if self.isSSM != 0 && nmax == self.nnmax - 2 && (self.find != 0 || *totalgrad < 0.2) && fp == 1 {
                gprint!("\n TS node is second to last node, adding one more node \n");
                self.add_last_node(1);
                self.nnmax = self.nnR;
                let nm = u(self.nnmax);
                self.active[nm - 2] = 1;
                self.active[nm - 1] = 1;
                self.icoords[nm - 1].OPTTHRESH = self.CONV_TOL;
                added = 1;
                gprint!("\n");
            }
            let n0 = self.n0;
            if self.isSSM != 0
                && (self.V_profile[u(n0)] > self.V_profile[u(n0 + 1)] || self.V_profile[u(n0)] > emax)
                && n0 > 0
            {
                gprint!(" first opt'd node is high energy, unfreezing \n");
                added = 1;
                self.active[u(n0)] = 1;
                self.n0 -= 1;
            }
            if *totalgrad < 0.3 && fp > 0 && added == 0 {
                let nm = u(nmax);
                let gts = {
                    let ic = &self.icoords[nm];
                    ic.gradq[u(ic.nicd0 - 1)]
                };
                let grms_nmax = self.icoords[nm].gradrms;
                if self.climb != 0
                    && self.find == 0
                    && finder != 0
                    && (emax - emaxp).abs() < 4.
                    && nclimb < 1
                    && ((*totalgrad < 0.2 && grms_nmax < self.CONV_TOL * 10. && gts.abs() < 0.01)
                        || (*totalgrad < 0.1 && grms_nmax < self.CONV_TOL * 10. && gts.abs() < 0.02)
                        || (grms_nmax < self.CONV_TOL * 5.))
                {
                    gprint!(" ** starting exact TS search at node {} ** \n", nmax);
                    gprint!(" totalgrad: {:5.4} gradrms: {:5.4} gts: {:5.4} \n", *totalgrad, grms_nmax, gts);
                    self.TSnode0 = nmax;
                    for n in 1..u(self.nnmax - 1) {
                        self.icoords[n].isTSnode = 0;
                    }
                    self.icoords[nm].isTSnode = 1;
                    self.get_eigenv_finite(nmax, ictan);
                    nhessreset = 10;
                    hessrcount = 0;
                    self.gradJobCount += self.icoords[nm].noptdone;
                    self.find = 1;
                }
                if self.climb != 0 {
                    nclimb -= 1;
                }
                if self.climb == 0 && climber != 0 {
                    gprint!(" ** starting climb ** \n");
                    self.climb = 1;
                }
                for n1 in 1..u(self.nnmax - 1) {
                    self.icoords[n1].OPTTHRESH = self.CONV_TOL * 2.;
                }
                let ts0 = u(self.TSnode0);
                self.icoords[ts0].OPTTHRESH = self.CONV_TOL;
            }
            let ts0 = u(self.TSnode0);
            if self.find != 0
                && self.icoords[ts0].nneg > 3
                && self.icoords[ts0].gradrms > self.CONV_TOL
                && self.isRestart != 3
            {
                if hessrcount < 1 {
                    gprint!(" resetting TS node coords Ut (and Hessian) \n");
                    self.get_eigenv_finite(self.TSnode0, ictan);
                    nhessreset = 10;
                    hessrcount = 1;
                    self.gradJobCount += self.icoords[u(nmax)].noptdone;
                } else {
                    gprint!(" Hessian consistently bad, going back to climb \n");
                    self.find = 0;
                    nclimb = 3;
                }
            } else if self.find != 0 && self.icoords[ts0].nneg <= 3 {
                hessrcount -= 1;
            }
            if self.find != 0 && nhessreset <= 0 && dfailed != 0 {
                dfailed = 0;
            }
            nhessreset -= 1;
            let strfile = format!("stringfile.xyz{}", nstr);
            gprint!(" printing string to {} \n", strfile);
            self.print_string(self.nnmax, &strfile);
            let ts0 = u(self.TSnode0);
            if self.isSSM == 0 {
                if self.icoords[ts0].gradrms < self.CONV_TOL && emax < self.V_profile[ts0] + 0.01 {
                    *tscontinue = 0;
                    break;
                }
                if *totalgrad < 0.1
                    && self.icoords[ts0].gradrms < 2.5 * self.CONV_TOL
                    && emaxp + 0.02 > emax
                    && emaxp - 0.02 < emax
                {
                    *tscontinue = 0;
                    break;
                }
                if climber == 0 && finder == 0 && *totalgrad < 0.025 {
                    *tscontinue = 0;
                    break;
                }
            } else if self.isSSM != 0 && added == 0 {
                if fp == -1 {
                    gprint!(" fp == -1, check V_profile \n");
                    fp = 0;
                }
                if fp == -2 {
                    gprint!(" terminating due to dissociation \n");
                    *tscontinue = 0;
                    self.endearly = 1;
                    isDiss = 1;
                    break;
                }
                if fp == 0 {
                    let mut done = 0;
                    if self.tstype == 2 {
                        gprint!("  checking for total dissociation \n");
                        // C++: brk[0], brk[1] are -1 when there is no BREAK (distance(-1,-1) reads out of
                        // bounds); the distance is taken as 0 (not dissociated) then
                        let dist1 = if self.nbrk > 0 {
                            self.icoords[u(self.nnmax - 1)].distance(self.brk[0], self.brk[1])
                        } else {
                            0.0
                        };
                        gprint!("   current distance: {:8.5} \n", dist1);
                        if dist1 > 10. {
                            done = 1;
                        }
                        if done != 0 && *gradrms < self.CONV_TOL {
                            gprint!(" TS_FINAL_TYPE 2 convergence reached \n");
                            *tscontinue = 0;
                            self.endearly = 1;
                            isDiss = 1;
                            break;
                        }
                    }
                    if done == 0 || self.tstype != 2 {
                        gprint!(" flatland! setting new start node to: {} \n", self.nnR - 1);
                        flat = 1;
                        self.find = 0;
                        self.climb = 0;
                        *tscontinue = 2;
                        self.n0 = self.nnR - 1;
                        if self.n0 < 0 {
                            self.n0 = 0;
                        }
                        self.nnmax = self.nnmax0;
                        break;
                    }
                }
                if self.climb != 0 && fp > 0 {
                    fp = self.find_peaks(4);
                    if fp > 1 {
                        peakc += 1;
                    } else {
                        peakc = 0;
                    }
                    let mut wts = 0;
                    let mut wint = 0;
                    let mut rxnocc = 0;
                    if peakc > 1 {
                        rxnocc = self.check_for_reaction(&mut wts, &mut wint);
                    }
                    if peakc > 1 && rxnocc != 0 && wint < self.nnmax - 1 {
                        gprint!("\n more than one TS! truncating string \n");
                        self.trim_string(wint);
                        self.n0 = self.find_uphill(3.0) - 1;
                        if self.n0 < 0 || self.nnR < 6 {
                            self.n0 = 0;
                        }
                        self.climb = 0;
                        self.find = 0;
                        gprint!(" new n0: {} \n", self.n0);
                    }
                }
                let ts0 = u(self.TSnode0);
                if self.find != 0
                    && self.tstype != 2
                    && self.icoords[ts0].gradrms < self.CONV_TOL
                    && emax < self.V_profile[ts0] + 0.01
                {
                    *tscontinue = 0;
                    break;
                }
                if self.find != 0
                    && self.tstype != 2
                    && *totalgrad < 0.1
                    && self.icoords[ts0].gradrms < 2.5 * self.CONV_TOL
                    && emaxp + 0.02 > emax
                    && emaxp - 0.02 < emax
                {
                    *tscontinue = 0;
                    break;
                }
                if climber == 0 && finder == 0 && self.tstype != 2 && *totalgrad < 0.05 {
                    *tscontinue = 0;
                    break;
                }
            }
            let min = 0;
            if oi != max_iter - 1 {
                if min != 0 && self.nsplit < 1 {
                    self.ic_reparam_cut(min, dqa, dqmaga, 0);
                } else {
                    self.ic_reparam(dqa, dqmaga, 0);
                }
            }
            self.oi += 1;
        }
        let oi = self.oi;
        if oi >= max_iter {
            *tscontinue = 0;
        }
        if *tscontinue == 0 && oi < max_iter && isDiss == 0 && self.endearly == 0 {
            let mut wts = 0;
            let mut wint = 0;
            let rxnocc = self.check_for_reaction(&mut wts, &mut wint);
            if rxnocc == 0 && self.tstype == 1 && self.isSSM != 0 {
                gprint!("\n WARNING: no bond changes in reaction \n");
                self.climb = 0;
                self.find = 0;
                self.n0 = self.nnR - 1;
                if self.n0 < 0 {
                    self.n0 = 0;
                }
                *tscontinue = 2;
                self.nnmax = self.nnmax0;
                gprint!("  will restart growth at node: {} \n", self.n0);
            }
            if rxnocc != 0 {
                let mut emin1 = 10000.;
                let mut nmin1 = wts;
                for i in wts..self.nnmax {
                    if self.V_profile[u(i)] < emin1 {
                        emin1 = self.V_profile[u(i)];
                        nmin1 = i;
                    }
                }
                if nmin1 < self.nnmax - 1 && self.isSSM != 0 {
                    gprint!(" WARNING: string goes up in energy at end \n");
                    gprint!("  setting final node to {} \n", nmin1);
                    self.nnmax = nmin1 + 1;
                }
            }
        }
        if *tscontinue == 0 && oi < max_iter && isDiss == 0 && self.endearly == 0 {
            let mut emax1 = -10000.;
            let mut nmax1 = 1;
            for i in 1..self.nnmax - 1 {
                if self.V_profile[u(i)] > emax1 {
                    emax1 = self.V_profile[u(i)];
                    nmax1 = i;
                }
            }
            if nmax1 != self.TSnode0 && climber != 0 && finder != 0 {
                gprint!("\n need to restart opt iters, TS node is not max E \n");
                *tscontinue = 1;
                self.find = 0;
                if self.isSSM != 0 {
                    if nmax1 > self.TSnode0 {
                        self.n0 = self.TSnode0;
                    } else {
                        self.n0 = 0;
                        self.nnmax = self.TSnode0;
                    }
                    gprint!(" opting node range: {} to {} \n", self.n0, self.nnmax);
                }
            }
        }
        if *tscontinue != 0 {
            gprint!(
                "\n opt_iters over: totalgrad: {:5.3} gradrms: {:5.4} tgrads: {:4}  ol({}): {:3.2} max E: {:4.1} Erxn: {:4.1} nmax: {} TSnode: {} ",
                *totalgrad,
                *gradrms,
                self.gradJobCount,
                overlapn,
                overlap,
                emax - emin,
                self.V_profile[u(self.nnmax - 1)],
                nmax,
                self.TSnode0
            );
        }
        if flat != 0 {
            gprint!(" -FL-");
        }
        if *tscontinue != 0 {
            gprint!("\n");
        }
        self.killcounter += 1;
        if self.killcounter > 1000 {
            gsm_exit(1, "killcounter");
        }
    }

    /// `GString::ic_reparam(double** dqa, double* dqmaga, int rtype)`: reparametrization after growth.
    fn ic_reparam(&mut self, dqa: &mut M, dqmaga: &mut Vec<f64>, rtype: i32) {
        let size_ic = u(ic_size(&self.newic));
        let nnmax = self.nnmax;
        let natoms = self.natoms;
        let ictalloc = u(nnmax + 1);
        let mut ictan0: M = vec![vec![0.0; size_ic]; ictalloc];
        let mut ictan: M = vec![vec![0.0; size_ic]; ictalloc];
        let mut rpmove = vec![0.0; ictalloc];
        let mut rpart = vec![0.0; ictalloc];
        let mut totaldqmag;
        let mut h1dqmag = 0.0; // C++: uninitialized unless climb or rtype 2 (only used then)
        let mut h2dqmag = 0.0;
        let mut disprms = 0.0; // C++: uninitialized if ic_reparam_steps < 1
        let mut dE = vec![0.0; ictalloc];
        let mut edist = vec![0.0; ictalloc];
        if rtype == 1 || rtype == 2 || self.climb != 0 {
            gprint!(" V_profile:");
            for n in 0..u(nnmax) {
                gprint!(" {:.1}", self.V_profile[n]);
            }
            gprint!("\n");
        }
        self.print_em(nnmax);
        let mut TSnode = 0;
        let mut emax = -1000.;
        let n0 = self.n0;
        if self.climb != 0 && self.find == 0 {
            for n in n0..nnmax {
                if self.V_profile[u(n)] > emax {
                    TSnode = n;
                    emax = self.V_profile[u(n)];
                }
            }
        } else if self.find != 0 {
            TSnode = self.TSnode0;
        }
        gprint!(" TSn: {}", TSnode);
        let climb = self.climb;
        for i in 0..self.ic_reparam_steps {
            self.get_tangents_1(dqa, dqmaga, &mut ictan0);
            totaldqmag = 0.;
            for n in n0 + 1..nnmax {
                totaldqmag += dqmaga[u(n)];
            }
            if climb != 0 || rtype == 2 {
                h1dqmag = 0.;
                h2dqmag = 0.;
                for n in n0 + 1..=TSnode {
                    h1dqmag += dqmaga[u(n)];
                }
                for n in TSnode + 1..nnmax {
                    h2dqmag += dqmaga[u(n)];
                }
            }
            if rtype == 0 && i == 0 {
                if climb == 0 {
                    for n in n0 + 1..nnmax {
                        rpart[u(n)] = 1. / (nnmax - 1 - n0) as f64;
                    }
                } else {
                    for n in n0 + 1..TSnode {
                        rpart[u(n)] = 1. / (TSnode - n0) as f64;
                    }
                    for n in TSnode + 1..nnmax {
                        rpart[u(n)] = 1. / (nnmax - TSnode - 1) as f64;
                    }
                    rpart[u(TSnode)] = 0.;
                }
            }
            if rtype == 1 && i == 0 {
                let mut dEmax = 0.;
                for n in n0 + 1..nnmax {
                    dE[u(n)] = (self.V_profile[u(n)] - self.V_profile[u(n - 1)]).abs();
                }
                for n in n0 + 1..nnmax {
                    if dE[u(n)] > dEmax {
                        dEmax = dE[u(n)];
                    }
                }
                for n in n0 + 1..nnmax {
                    edist[u(n)] = dE[u(n)] * dqmaga[u(n)];
                }
                gprint!(" edist: ");
                for n in n0 + 1..nnmax {
                    gprint!(" {:.1}", edist[u(n)]);
                }
                gprint!("\n");
                let mut totaledq = 0.;
                for n in n0 + 1..nnmax {
                    totaledq += edist[u(n)];
                }
                for n in n0 + 1..nnmax {
                    rpart[u(n)] = 1.0 + edist[u(n)] / totaledq;
                }
                for n in n0 + 1..nnmax {
                    rpart[u(n)] = 1. / rpart[u(n)];
                }
                let mut norm = 0.;
                for n in n0 + 1..nnmax {
                    norm += rpart[u(n)];
                }
                for n in n0 + 1..nnmax {
                    rpart[u(n)] = rpart[u(n)] / norm;
                }
            }
            if i == 0 {
                gprint!(" rpart: ");
                for n in 1..u(nnmax) {
                    gprint!(" {:.2}", rpart[n]);
                }
                gprint!("\n");
            }
            if climb == 0 && rtype != 2 {
                for n in n0 + 1..nnmax - 1 {
                    let k = u(n);
                    let mut deltadq = dqmaga[k] - totaldqmag * rpart[k];
                    if n == nnmax - 2 {
                        deltadq += totaldqmag * rpart[k] - dqmaga[k + 1];
                    }
                    rpmove[k] = -deltadq;
                }
            } else {
                let mut deltadq;
                rpmove[u(TSnode)] = 0.;
                for n in n0 + 1..TSnode {
                    let k = u(n);
                    deltadq = dqmaga[k] - h1dqmag * rpart[k];
                    if n == nnmax - 2 {
                        deltadq += h2dqmag * rpart[k] - dqmaga[k + 1];
                    }
                    rpmove[k] = -deltadq;
                }
                for n in TSnode + 1..nnmax - 1 {
                    let k = u(n);
                    deltadq = dqmaga[k] - h2dqmag * rpart[k];
                    if n == nnmax - 2 {
                        deltadq += h2dqmag * rpart[k] - dqmaga[k + 1];
                    }
                    rpmove[k] = -deltadq;
                }
            }
            let MAXRE = 0.5;
            for n in n0 + 1..nnmax - 1 {
                if rpmove[u(n)].abs() > MAXRE {
                    rpmove[u(n)] = sign(rpmove[u(n)]) as f64 * MAXRE;
                }
            }
            for n in n0 + 1..nnmax - 2 {
                if n + 1 != TSnode || climb == 0 {
                    rpmove[u(n + 1)] += rpmove[u(n)];
                }
            }
            for n in n0 + 1..nnmax - 1 {
                if rpmove[u(n)].abs() > MAXRE {
                    rpmove[u(n)] = sign(rpmove[u(n)]) as f64 * MAXRE;
                }
            }
            if climb != 0 || rtype == 2 {
                rpmove[u(TSnode)] = 0.;
            }
            for n in n0 + 1..nnmax - 1 {
                gprint!(" disp[{}]: {:.2}", n, rpmove[u(n)]);
            }
            gprint!("\n");
            disprms = 0.;
            for n in n0 + 1..nnmax - 1 {
                disprms += rpmove[u(n)] * rpmove[u(n)];
            }
            disprms = disprms.sqrt();
            self.lastdispr = disprms;
            if disprms < 0.02 {
                break;
            }
            for n in n0 + 1..nnmax - 1 {
                let k = u(n);
                self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[k].coords);
                self.newic.update_ic();
                self.newic.bmatp_create();
                self.newic.bmatp_to_U();
                if rpmove[k] < 0. {
                    ictan[k][..size_ic].copy_from_slice(&ictan0[k][..size_ic]);
                } else {
                    ictan[k][..size_ic].copy_from_slice(&ictan0[k + 1][..size_ic]);
                }
                self.newic.opt_constraint(&mut ictan[k]);
                self.newic.bmat_create();
                for j in 0..u(self.newic.nicd0) {
                    self.newic.dq0[j] = 0.;
                }
                let c = u(self.newic.nicd0 - 1);
                self.newic.dq0[c] = rpmove[k];
                self.newic.ic_to_xyz();
                self.icoords[k].reset(natoms, &self.anames, &self.anumbers, &self.newic.coords);
            }
        }
        gprint!(" spacings (end ic_reparam, steps: {}): ", self.ic_reparam_steps);
        for n in 1..u(nnmax) {
            gprint!(" {:.2}", dqmaga[n]);
        }
        gprint!("  disprms: {:.3} ", disprms);
        gprint!("\n");
        let failed = check_array(nnmax, dqmaga);
        if failed != 0 {
            gprint!(" ERROR: bad spacings \n");
            gsm_exit(-1, "bad spacings");
        }
        let mut need_space = -1;
        if self.isSSM != 0 && self.climb != 0 && disprms < 0.1 {
            self.get_tangents_1(dqa, dqmaga, &mut ictan0);
            for n in self.n0 + 1..self.nnmax {
                if dqmaga[u(n)] > self.QDISTMAX {
                    gprint!(" need to expand near node {}: {:4.1} \n", n, dqmaga[u(n)]);
                    need_space = n;
                    if self.find != 0 {
                        gprint!(" TS search reset \n");
                        self.find = 0;
                    }
                    break;
                }
            }
            if need_space > -1 {
                let success = self.addCNode(need_space);
                if success == 0 {
                    need_space = -1;
                }
            }
        }
        if need_space > -1 {
            self.ic_reparam(dqa, dqmaga, rtype);
        }
    }

    /// `GString::ic_reparam_cut(int min, ...)`: cut the string at intermediate `min` (DE). Unreachable from
    /// opt_iters (its `min` is always 0), ported for completeness.
    fn ic_reparam_cut(&mut self, min: i32, dqa: &mut M, dqmaga: &mut Vec<f64>, rtype: i32) {
        if self.isSSM != 0 {
            gprint!(" NOT SET UP FOR SSM \n");
        }
        if self.bondfrags < 2 {
            self.close_dist_fix(0);
        }
        gprint!(" found new intermediate \n");
        gprint!(" reparameterizing string to node: {} \n", min);
        self.nsplit += 1;
        self.nn = min;
        gprint!(" resetting climb \n");
        for n in 1..u(self.nnmax - 1) {
            self.icoords[n].isTSnode = 0;
        }
        self.climb = 0;
        self.find = 0;
        gprint!(" V_profile (before):");
        for n in 0..u(self.nnmax) {
            gprint!(" {:.1}", self.V_profile[n]);
        }
        gprint!("\n");
        let osteps = 50;
        let nstr = int2str(self.runNum, 4);
        let natoms = self.natoms;
        self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(min)].coords);
        self.newic.bmatp_create();
        self.newic.bmatp_to_U();
        self.newic.bmat_create();
        self.newic.make_Hint();
        let energyn = self.newic.opt_b(&format!("scratch/cut.xyz{}", nstr), osteps);
        let l = u(self.nnmax - 1);
        self.icoords[l].reset(natoms, &self.anames, &self.anumbers, &self.newic.coords);
        self.icoords[l].update_ic();
        self.V_profile[l] = energyn;
        self.nn += 1;
        if self.bondfrags < 2 {
            self.close_dist_fix(0);
        }
        for n in min..self.nnmax - 1 {
            self.addNode(n - 1, n, self.nnmax - 1);
        }
        let size_ic = u(ic_size(&self.newic));
        let nnmax = self.nnmax;
        let nm = u(nnmax);
        let mut ictan0: M = vec![vec![0.0; size_ic]; nm];
        let mut ictan: M = vec![vec![0.0; size_ic]; nm];
        let mut rpmove = vec![0.0; nm];
        let mut rpart = vec![0.0; nm];
        let mut totaldqmag;
        let mut disprms = 0.0;
        for i in 0..3 * self.ic_reparam_steps {
            self.get_tangents_1(dqa, dqmaga, &mut ictan0);
            totaldqmag = 0.;
            for n in 1..nm {
                totaldqmag += dqmaga[n];
            }
            if rtype == 0 && i == 0 {
                for n in 1..nm {
                    rpart[n] = 1. / (nnmax - 1) as f64;
                }
            }
            if i == 0 {
                gprint!(" rpart: ");
                for n in 1..nm {
                    gprint!(" {:.2}", rpart[n]);
                }
                gprint!("\n");
            }
            for n in 1..nm - 1 {
                let mut deltadq = dqmaga[n] - totaldqmag * rpart[n];
                if n == nm - 2 {
                    deltadq += totaldqmag * rpart[n] - dqmaga[n + 1];
                }
                rpmove[n] = -deltadq;
            }
            let MAXRE = 1.1;
            for n in 1..nm - 1 {
                if rpmove[n].abs() > MAXRE {
                    rpmove[n] = sign(rpmove[n]) as f64 * MAXRE;
                }
            }
            for n in 1..nm.saturating_sub(2) {
                rpmove[n + 1] += rpmove[n];
            }
            for n in 1..nm - 1 {
                if rpmove[n].abs() > MAXRE {
                    rpmove[n] = sign(rpmove[n]) as f64 * MAXRE;
                }
            }
            for n in 1..nm - 1 {
                gprint!(" disp[{}]: {:.2}", n, rpmove[n]);
            }
            gprint!("\n");
            disprms = 0.;
            for n in 1..nm - 1 {
                disprms += rpmove[n] * rpmove[n];
            }
            disprms = disprms.sqrt();
            if disprms < 0.02 {
                break;
            }
            for n in 1..nm - 1 {
                self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[n].coords);
                self.newic.update_ic();
                self.newic.bmatp_create();
                self.newic.bmatp_to_U();
                if rpmove[n] < 0. {
                    ictan[n][..size_ic].copy_from_slice(&ictan0[n][..size_ic]);
                } else {
                    ictan[n][..size_ic].copy_from_slice(&ictan0[n + 1][..size_ic]);
                }
                self.newic.opt_constraint(&mut ictan[n]);
                self.newic.bmat_create();
                for j in 0..u(self.newic.nicd0) {
                    self.newic.dq0[j] = 0.;
                }
                let c = u(self.newic.nicd0 - 1);
                self.newic.dq0[c] = rpmove[n];
                self.newic.ic_to_xyz();
                self.icoords[n].reset(natoms, &self.anames, &self.anumbers, &self.newic.coords);
            }
        }
        gprint!(" spacings (end ic_reparam, steps: {}): ", self.ic_reparam_steps);
        for n in 1..nm {
            gprint!(" {:.2}", dqmaga[n]);
        }
        gprint!("  disprms: {:.3} ", disprms);
        gprint!("\n");
    }

    /// `GString::get_tangents_1(...)`: pairwise tangents and distance magnitudes.
    fn get_tangents_1(&mut self, _dqa: &mut M, dqmaga: &mut Vec<f64>, ictan: &mut M) {
        let nbonds = u(self.newic.nbonds);
        let nangles = u(self.newic.nangles);
        let ntor = u(self.newic.ntor);
        let size_icp = nbonds + nangles + ntor;
        let size_ic = size_icp + u(self.newic.nxyzic);
        let natoms = self.natoms;
        let mut ictan0 = vec![0.0; size_ic];
        for n in u(self.n0 + 1)..u(self.nnmax) {
            self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[n].coords);
            self.intic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[n - 1].coords);
            self.newic.update_ic();
            self.intic.update_ic();
            for i in 0..size_ic {
                ictan[n][i] = 0.;
            }
            self.tangent_1(&mut ictan[n]);
            dqmaga[n] = 0.;
            ictan0.copy_from_slice(&ictan[n][..size_ic]);
            self.newic.bmatp_create();
            self.newic.bmatp_to_U();
            self.newic.opt_constraint(&mut ictan[n]);
            let nicd = u(self.newic.nicd);
            let Ut = &self.newic.Ut;
            for j in 0..nbonds {
                dqmaga[n] += ictan0[j] * Ut[nicd * size_ic + j] * 2.5;
            }
            for j in nbonds..size_icp - ntor {
                dqmaga[n] += ictan0[j] * Ut[nicd * size_ic + j];
            }
            for j in nbonds + nangles..size_icp {
                dqmaga[n] += ictan0[j] * Ut[nicd * size_ic + j];
            }
            for j in size_icp..size_ic {
                dqmaga[n] += ictan0[j] * Ut[nicd * size_ic + j];
            }
            dqmaga[n] = dqmaga[n].sqrt();
        }
    }

    /// `GString::get_tangents_1e(...)`: energy-weighted tangents of the optimization phase.
    fn get_tangents_1e(&mut self, _dqa: &mut M, dqmaga: &mut Vec<f64>, ictan: &mut M) {
        let nbonds = u(self.newic.nbonds);
        let nangles = u(self.newic.nangles);
        let ntor = u(self.newic.ntor);
        let size_icp = nbonds + nangles + ntor;
        let size_ic = size_icp + u(self.newic.nxyzic);
        let natoms = self.natoms;
        let mut t1 = vec![0.0; size_ic];
        let mut t2 = vec![0.0; size_ic];
        let mut ictan0 = vec![0.0; size_ic];
        gprint!(" V_profile: ");
        for n in 0..u(self.nnmax) {
            gprint!(" {:.1}", self.V_profile[n]);
        }
        gprint!("\n");
        let TSnode = self.TSnode0;
        for ni in self.n0 + 1..self.nnmax - 1 {
            let n = u(ni);
            let mut do3 = 0;
            let V = &self.V_profile;
            let (a, b, c): (usize, usize, Option<usize>);
            if self.find == 0 {
                if V[n + 1] > V[n] && V[n] > V[n - 1] {
                    a = n + 1;
                    b = n;
                    c = None;
                } else if V[n - 1] > V[n] && V[n] > V[n + 1] {
                    a = n;
                    b = n - 1;
                    c = None;
                } else {
                    a = n;
                    b = n + 1;
                    c = Some(n - 1);
                    do3 = 1;
                }
            } else if ni < TSnode {
                a = n + 1;
                b = n;
                c = None;
            } else if ni > TSnode {
                a = n;
                b = n - 1;
                c = None;
            } else {
                a = n;
                b = n + 1;
                c = Some(n - 1);
                do3 = 1;
            }
            self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[a].coords);
            self.intic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[b].coords);
            if let Some(c) = c {
                self.int2ic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[c].coords);
            }
            self.newic.update_ic();
            self.intic.update_ic();
            self.int2ic.update_ic();
            if do3 == 0 {
                for i in 0..size_ic {
                    ictan[n][i] = 0.;
                }
                self.tangent_1(&mut ictan[n]);
            } else {
                let V = &self.V_profile;
                let f1;
                let dE1 = (V[n + 1] - V[n]).abs();
                let dE2 = (V[n] - V[n - 1]).abs();
                let dEmax = f64::max(dE1, dE2);
                let dEmin = f64::min(dE1, dE2);
                if V[n + 1] > V[n - 1] {
                    f1 = dEmax / (dEmax + dEmin + 0.00000001);
                } else {
                    f1 = 1. - dEmax / (dEmax + dEmin + 0.00000001);
                }
                gprint!(" 3 way tangent ({}): f1: {:.2} \n", n, f1);
                for i in 0..size_ic {
                    t1[i] = 0.;
                    t2[i] = 0.;
                }
                let (nw, it, i2) = (&self.newic, &self.intic, &self.int2ic);
                for i in 0..nbonds {
                    t1[i] = it.bondd[i] - nw.bondd[i];
                    t2[i] = nw.bondd[i] - i2.bondd[i];
                }
                for i in 0..nangles {
                    t1[nbonds + i] = (it.anglev[i] - nw.anglev[i]) * 3.14159 / 180.;
                    t2[nbonds + i] = (nw.anglev[i] - i2.anglev[i]) * 3.14159 / 180.;
                }
                for i in 0..ntor {
                    let k = nbonds + nangles + i;
                    t1[k] = (it.torv[i] - nw.torv[i]) * 3.14159 / 180.;
                    t2[k] = (nw.torv[i] - i2.torv[i]) * 3.14159 / 180.;
                    if t1[k] > 3.14159 {
                        t1[k] = -1. * (2. * 3.14159 - t1[k]);
                    }
                    if t1[k] < -3.14159 {
                        t1[k] = 2. * 3.14159 + t1[k];
                    }
                    if t2[k] > 3.14159 {
                        t2[k] = -1. * (2. * 3.14159 - t2[k]);
                    }
                    if t2[k] < -3.14159 {
                        t2[k] = 2. * 3.14159 + t2[k];
                    }
                }
                let mut cxyzic = 0;
                if nw.nxyzic > 0 {
                    for i in 0..u(natoms) {
                        if nw.xyzic[i] != 0 {
                            for d in 0..3 {
                                t1[size_icp + cxyzic] = it.coords[3 * i + d] - nw.coords[3 * i + d];
                                t2[size_icp + cxyzic] = nw.coords[3 * i + d] - i2.coords[3 * i + d];
                                cxyzic += 1;
                            }
                        }
                    }
                }
                for i in 0..size_ic {
                    ictan[n][i] = f1 * t1[i] + (1. - f1) * t2[i];
                }
                for i in 0..ntor {
                    let k = nbonds + nangles + i;
                    if ictan[n][k] > 3.14159 {
                        ictan[n][k] = -1. * (2. * 3.14159 - ictan[n][k]);
                    }
                    if ictan[n][k] < -3.14159 {
                        ictan[n][k] = 2. * 3.14159 + ictan[n][k];
                    }
                }
            }
            dqmaga[n] = 0.;
            ictan0.copy_from_slice(&ictan[n][..size_ic]);
            self.newic.bmatp_create();
            self.newic.bmatp_to_U();
            self.newic.opt_constraint(&mut ictan[n]);
            let nicd = u(self.newic.nicd);
            let Ut = &self.newic.Ut;
            for j in 0..nbonds {
                dqmaga[n] += ictan0[j] * Ut[nicd * size_ic + j] * 2.5;
            }
            for j in nbonds..size_icp - ntor {
                dqmaga[n] += ictan0[j] * Ut[nicd * size_ic + j];
            }
            for j in nbonds + nangles..size_icp {
                dqmaga[n] += ictan0[j] * Ut[nicd * size_ic + j];
            }
            for j in size_icp..size_ic {
                dqmaga[n] += ictan0[j] * Ut[nicd * size_ic + j];
            }
        }
    }

    /// `GString::get_eigenv_finite(int enode)`: builds the tangents, then `get_eigenv_finite(enode, ictan)`.
    #[allow(dead_code)]
    fn get_eigenv_finite_0(&mut self, enode: i32) {
        let size_ic = u(ic_size(&self.newic));
        let len_d = u(self.newic.nicd0);
        let nm = u(self.nnmax);
        let mut ictan: M = vec![vec![0.0; size_ic + 100]; nm];
        let mut dqa: M = vec![vec![0.0; len_d + 100]; nm];
        let mut dqmaga = vec![0.0; nm];
        self.get_tangents_1(&mut dqa, &mut dqmaga, &mut ictan);
        self.get_eigenv_finite(enode, &mut ictan);
    }

    /// `GString::get_eigenv_finite(int enode, double** ictan)`: modifies node enode's Hessian along the path
    /// direction with a finite-difference curvature (exact TS search).
    fn get_eigenv_finite(&mut self, enode: i32, ictan: &mut M) {
        let en = u(enode);
        let natoms = self.natoms;
        self.icoords[en].bmatp_create();
        self.icoords[en].bmatp_to_U();
        self.icoords[en].bmat_create();
        self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[en].coords);
        self.newic.bmatp_create();
        self.newic.bmatp_to_U();
        let size_ic = u(ic_size(&self.newic));
        let len = u(self.newic.nicd0);
        let nnmax = u(self.nnmax);
        let mut tan = vec![0.0; len];
        let mut tan0 = vec![0.0; size_ic];
        let E0 = self.V_profile[en] / 627.5;
        let Em1 = self.V_profile[en - 1] / 627.5;
        let Ep1 = if en + 1 < nnmax { self.V_profile[en + 1] / 627.5 } else { Em1 };
        self.newic.opt_constraint(&mut ictan[en]);
        self.newic.bmat_create();
        let q0 = self.newic.q[len - 1];
        for i in 0..size_ic {
            tan0[i] = self.newic.Ut[(len - 1) * size_ic + i];
        }
        self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[en - 1].coords);
        self.newic.bmatp_create();
        self.newic.bmat_create();
        let qm1 = self.newic.q[len - 1];
        let qp1;
        if en + 1 < nnmax {
            self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[en + 1].coords);
            self.newic.bmatp_create();
            self.newic.bmat_create();
            qp1 = self.newic.q[len - 1];
        } else {
            qp1 = qm1;
        }
        self.newic.reset(natoms, &self.anames, &self.anumbers, &self.icoords[en].coords);
        self.newic.bmatp_create();
        self.newic.bmatp_to_U();
        self.newic.bmat_create();
        if enode == self.TSnode0 {
            gprint!(" TS Hess init'd w/existing Hintp \n");
        }
        self.newic.Hintp[..size_ic * size_ic].copy_from_slice(&self.icoords[en].Hintp[..size_ic * size_ic]);
        self.newic.Hintp_to_Hint();
        for i in 0..len {
            tan[i] = 0.;
        }
        for i in 0..len {
            for j in 0..size_ic {
                tan[i] += tan0[j] * self.newic.Ut[i * size_ic + j];
            }
        }
        let mut Ht = vec![0.0; len];
        let mut tHt = 0.;
        for i in 0..len {
            for j in 0..len {
                Ht[i] += self.newic.Hint[i * len + j] * tan[j];
            }
        }
        for i in 0..len {
            tHt += tan[i] * Ht[i];
        }
        let a = (q0 - qm1).abs();
        let b = (qp1 - q0).abs();
        let C = 2. * (Em1 / a / (a + b) - E0 / a / b + Ep1 / b / (a + b));
        gprint!(" tHt: {:.3} a: {:.1} b: {:.1} C: {:.3} \n", tHt, a, b, C);
        let mut ttt = vec![0.0; len * len];
        for i in 0..len {
            for j in 0..len {
                ttt[i * len + j] = tan[i] * tan[j];
            }
        }
        for i in 0..len {
            for j in 0..len {
                self.newic.Hint[i * len + j] += (C - tHt) * ttt[i * len + j];
            }
        }
        self.icoords[en].Hint[..len * len].copy_from_slice(&self.newic.Hint[..len * len]);
        if enode == self.TSnode0 {
            self.icoords[en].newHess = 5;
        } else {
            self.icoords[en].newHess = 2;
        }
        self.icoords[en].optCG = 0;
        self.icoords[en].gradrms = 1.;
        self.icoords[en].pgradrms = 10000.;
    }

    /// `GString::check_for_reaction(int& wts, int& wint)`: bond changes between the first node and the minimum
    /// after a peak.
    fn check_for_reaction(&mut self, wts: &mut i32, wint: &mut i32) -> i32 {
        let nnmax = self.nnmax;
        let nm = u(nnmax);
        let natoms = self.natoms;
        let mut nmin = 1usize;
        let mut nmax = 0usize;
        let mut min = vec![0i32; nm];
        let mut max = vec![0i32; nm];
        let V = &self.V_profile;
        for n in 1..nm - 1 {
            if V[n + 1] > V[n] {
                if V[n] < V[n - 1] {
                    min[nmin] = n as i32;
                    nmin += 1;
                }
            }
            if V[n + 1] < V[n] {
                if V[n] > V[n - 1] {
                    max[nmax] = n as i32;
                    nmax += 1;
                }
            }
        }
        let mut ic1 = ICoord::new();
        let mut ic2 = ICoord::new();
        ic1.alloc(natoms);
        ic2.alloc(natoms);
        ic1.isOpt = 0;
        ic2.isOpt = 0;
        ic1.reset(natoms, &self.anames, &self.anumbers, &self.coords[0]);
        ic1.ic_create();
        let mut isrxn = 0;
        *wts = 0;
        *wint = nnmax - 1;
        let count = |ic1: &ICoord, ic2: &ICoord| -> i32 {
            let mut nnew = 0;
            let mut nmissing = 0;
            for i in 0..u(ic2.nbonds) {
                if ic1.bond_exists(ic2.bonds[i][0], ic2.bonds[i][1]) == 0 {
                    nnew += 1;
                }
            }
            for i in 0..u(ic1.nbonds) {
                if ic2.bond_exists(ic1.bonds[i][0], ic1.bonds[i][1]) == 0 {
                    nmissing += 1;
                }
            }
            nnew + nmissing
        };
        if nmax == 0 {
            ic2.reset(natoms, &self.anames, &self.anumbers, &self.icoords[nm - 1].coords);
            ic2.ic_create();
            isrxn = count(&ic1, &ic2);
            if isrxn != 0 {
                *wts = 0;
                *wint = nnmax - 1;
            }
        } else {
            for n in 0..nmax {
                let mut n2 = nnmax - 1;
                for m in 0..nmin {
                    if min[m] > max[n] {
                        n2 = min[m];
                        break;
                    }
                }
                ic2.reset(natoms, &self.anames, &self.anumbers, &self.icoords[u(n2)].coords);
                ic2.ic_create();
                isrxn = count(&ic1, &ic2);
                if isrxn > 0 {
                    *wts = max[n];
                    *wint = nnmax - 1;
                    for m in 0..nmax {
                        if max[m] > n2 {
                            *wint = n2;
                        }
                    }
                    break;
                }
            }
        }
        ic1.freemem();
        ic2.freemem();
        gprint!(" check_for_reaction wts: {} wint: {} isrxn: {} \n", *wts, *wint, isrxn);
        isrxn
    }
}

// ------------------------------------------------------------------------------------------------------------
// Restart (double-ended path: RESTART=1)
// ------------------------------------------------------------------------------------------------------------

impl GString {
    /// `GString::read_string(string stringfile, double** coordsn, double* energies)`: a string file (as
    /// print_string writes it); returns the number of nodes read (at most nnmax).
    fn read_string(&self, stringfile: &str, coordsn: &mut M, energies: &mut [f64]) -> i32 {
        gprint!("  in read_string \n");
        let content = match run::read_file(stringfile) {
            Some(c) => c,
            None => {
                gprint!("  Error opening string file: {} \n", stringfile);
                gsm_exit(-1, &format!("Error opening string file: {stringfile}"));
            }
        };
        let natoms = self.natoms;
        let mut infile = LineReader::new(&content);
        let mut line = String::new();
        let success = infile.getline(&mut line);
        if success {
            let l = clean_string(&line);
            let natoms0 = c_atoi(&l);
            if natoms0 != natoms {
                gprint!(" xyz size mismatch! {} {} \n", natoms0, natoms);
                gsm_exit(1, "xyz size mismatch");
            }
        }
        let mut nfound = 0;
        for i in 0..u(self.nnmax) {
            if i > 0 {
                infile.getline(&mut line);
            }
            infile.getline(&mut line);
            if infile.eof {
                gprint!("   end of restart.xyz reached \n");
                break;
            }
            let l1 = clean_string(&line);
            let tok_line1 = tokenize(&l1, " \t");
            // C++: an empty energy line is UB (tok_line1[0]); atof("") = 0 here
            energies[i] = c_atof(tok_line1.first().map(|s| s.as_str()).unwrap_or(""));
            for j in 0..u(natoms) {
                infile.getline(&mut line);
                let l = clean_string(&line);
                let t = tokenize(&l, " \t");
                let f = |k: usize| c_atof(t.get(k).map(|s| s.as_str()).unwrap_or(""));
                coordsn[i][3 * j + 0] = f(1);
                coordsn[i][3 * j + 1] = f(2);
                coordsn[i][3 * j + 2] = f(3);
            }
            nfound += 1;
            if infile.eof {
                gprint!(" end of restart.xyz reached \n");
                break;
            }
        }
        nfound
    }

    /// `GString::restart_string(string pstring)`: the string from restart.xyz (RESTART 1; 2 keeps the endpoints
    /// of initial.xyz; 3 also reads a Hessian for the highest node).
    fn restart_string(&mut self, pstring: &str) {
        let natoms = self.newic.natoms;
        let n3 = u(3 * natoms);
        let nm = u(self.nnmax);
        let mut coordsn: M = vec![vec![0.0; n3]; nm];
        let mut energies = vec![0.0; nm];
        let nrnodes = self.read_string(pstring, &mut coordsn, &mut energies);
        let nr = u(nrnodes);
        gprint!("  found {} nodes \n", nrnodes);
        gprint!(" restart energies:");
        for i in 0..nr {
            gprint!(" E[{}]: {:3.2}", i, energies[i]);
        }
        gprint!("\n");
        gprint!(" copying structures to coords \n");
        // C++: with no node read, coords[-1] and energies[-1] are written below (UB); such a run stops here
        if nr == 0 {
            gprint!(" no nodes in {} \n", pstring);
            gsm_exit(1, "no nodes in restart file");
        }
        if self.isRestart == 2 {
            gprint!(" not modifying starting point \n");
        } else {
            self.coords[0][..n3].copy_from_slice(&coordsn[0][..n3]);
        }
        for n in 1..nr.saturating_sub(1) {
            self.coords[n][..n3].copy_from_slice(&coordsn[n][..n3]);
        }
        if self.isRestart != 2 {
            self.coords[nr - 1][..n3].copy_from_slice(&coordsn[nr - 1][..n3]);
        }
        gprint!(" updating icoords \n");
        for n in 0..nr {
            self.icoords[n].reset(natoms, &self.anames, &self.anumbers, &self.coords[n]);
        }
        gprint!(" resetting hessians \n");
        for n in 1..nr {
            let ic = &mut self.icoords[n];
            ic.bmatp_create();
            ic.bmatp_to_U();
            ic.bmat_create();
            ic.update_ic();
            ic.make_Hint();
            ic.gradrms = 0.;
            ic.DMAX = 0.05;
        }
        for n in 1..nr.saturating_sub(1) {
            self.active[n] = 1;
            self.V_profile[n] = energies[n];
        }
        self.V_profile[nr - 1] = energies[nr - 1];
        self.active[nr - 1] = 0;
        self.nn = nrnodes;
        self.nnR = nrnodes;
        self.nnmax = nrnodes;
        self.n0 = 0;
        let mut emax = -1000.;
        let mut nmax = 0;
        for i in 1..nr {
            if self.V_profile[i] > emax {
                nmax = i;
                emax = self.V_profile[i];
            }
        }
        if self.isRestart == 3 {
            gprint!(" RESTART==3, reading Hessian for node {:2} \n", nmax);
            let nstr = int2str(self.runNum, 4);
            let hfilename = format!("scratch/hess{}.xyz", nstr);
            self.icoords[nmax].read_hessxyz(&hfilename, 0);
            self.icoords[nmax].useExactH = 1;
            self.climb = 1;
            self.find = 1;
            self.TSnode0 = nmax as i32;
            for n in 0..u(self.nnmax) {
                self.icoords[n].isTSnode = 0;
            }
            let ic = &mut self.icoords[nmax];
            ic.isTSnode = 1;
            ic.newHess = 1;
            ic.OPTTHRESH = self.CONV_TOL;
            ic.use_constraint = 0;
            ic.pgradrms = 10000.;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::{run_in, Engine, EvalResult, RunCtx};
    use std::collections::HashMap;
    use std::sync::Arc;

    struct NoEngine;
    impl Engine for NoEngine {
        fn eval(&self, _ids: &[i32], coords: &[Vec<f64>]) -> Vec<EvalResult> {
            coords.iter().map(|_| Err("no engine in unit tests".to_string())).collect()
        }
    }

    /// Runs `body` with the given in-memory files; returns (log, files after the run).
    fn with_files(files: &[(&str, &str)], body: impl FnOnce()) -> (String, HashMap<String, String>) {
        let f: HashMap<String, String> = files.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let ctx = RunCtx::new(Arc::new(NoEngine), f, true);
        run_in(&ctx, body).expect("run ended with exit()");
        let files = std::mem::take(&mut *ctx.files.lock().unwrap());
        (ctx.log_text(), files)
    }

    #[test]
    fn c_parsing_helpers() {
        assert_eq!(c_atoi("  12abc"), 12);
        assert_eq!(c_atoi("-3"), -3);
        assert_eq!(c_atoi(""), 0);
        assert_eq!(c_atoi("x1"), 0);
        assert_eq!(c_atof("0.0005 # perp grad"), 0.0005);
        assert_eq!(c_atof("1e-3x"), 1e-3);
        assert_eq!(c_atof(""), 0.0);
        assert_eq!(int2str(0, 4), "0000");
        assert_eq!(int2str(7, 2), "07");
        assert_eq!(int2str(123, 2), "123");
    }

    #[test]
    fn fmt_g_matches_cout() {
        for (x, s) in [
            (1.0, "1"),
            (0.0005, "0.0005"),
            (0.1, "0.1"),
            (100.0, "100"),
            (-578061.2345, "-578061"),
            (1234567.0, "1.23457e+06"),
            (0.00001234, "1.234e-05"),
            (2.5, "2.5"),
            (0.0, "0"),
        ] {
            assert_eq!(fmt_g(x), s, "{x}");
        }
    }

    const INP: &str = "# FSM/GSM/SSM inpfileq\n\n------------- QCHEM Scratch Info ------------------------\n$QCSCRATCH/    # path for scratch dir. end with \"/\"\nGSM_go1q       # name of run\n---------------------------------------------------------\n\n------------ String Info --------------------------------\nSM_TYPE                 SSM    # SSM, FSM or GSM\nRESTART                 0      # read restart.xyz\nMAX_OPT_ITERS           500     # maximum iterations\nSTEP_OPT_ITERS          30     # for FSM/SSM\nCONV_TOL                0.0005 # perp grad\nADD_NODE_TOL            0.1    # for GSM\nSCALING                 1.0    # for opt steps\nSSM_DQMAX               0.8    # add step size\nGROWTH_DIRECTION        0      # normal/react/prod: 0/1/2\nINT_THRESH              2.0    # intermediate detection\nMIN_SPACING             5.0    # node spacing SSM\nBOND_FRAGMENTS          1      # make IC's for fragments\nINITIAL_OPT             0      # opt steps first node\nFINAL_OPT               150    # opt steps last SSM node\nPRODUCT_LIMIT           100.0  # kcal/mol\nTS_FINAL_TYPE           1      # any/delta bond: 0/1\nNNODES                  30      # including endpoints\n---------------------------------------------------------\n";

    #[test]
    fn inpfileq_parsing() {
        let mut g = GString::new();
        let (log, _) = with_files(&[("inpfileq", INP)], || g.parameter_init("inpfileq"));
        assert_eq!(g.isSSM, 1);
        assert_eq!(g.MAX_OPT_ITERS, 500);
        assert_eq!(g.CONV_TOL, 0.0005);
        assert_eq!(g.SCALING, 1.0);
        assert_eq!(g.nnmax, 30);
        assert_eq!(g.tstype, 1);
        for l in ["  -using SSM \n", "  -CONV_TOL = 0.0005\n", "  -SCALING = 1\n", "  -NNODES = 30\n", " Done reading inpfileq \n"]
        {
            assert!(log.contains(l), "log lacks {l:?}:\n{log}");
        }
    }

    #[test]
    fn isomers_beyond_ten_entries() {
        let mut iso = String::from("NEW\n");
        for k in 0..12 {
            iso.push_str(&format!("ADD {} {}\n", k + 1, k + 20));
            iso.push_str(&format!("BREAK\t{} {}\n", k + 2, k + 30));
        }
        let mut g = GString::new();
        g.bondfrags = 1;
        let (log, _) = with_files(&[("scratch/ISOMERS0000", &iso)], || {
            assert_eq!(g.isomer_init("scratch/ISOMERS0000"), 1);
        });
        assert_eq!(g.nadd, 12);
        assert_eq!(g.nbrk, 12);
        assert_eq!(&g.add[22..24], &[11, 30]);
        assert_eq!(&g.brk[22..24], &[12, 40]);
        assert!(log.contains(" adding bond: 12 31 \n"));
        assert!(log.contains(" breaking bond: 13 41 \n"));
        assert!(log.contains(" found 1 isomer\n\n"));
    }

    #[test]
    fn print_then_read_string() {
        let natoms = 3;
        let nn = 4;
        let mut g = GString::new();
        g.natoms = natoms;
        g.nnmax = nn;
        g.nnmax0 = nn;
        g.isSSM = 1;
        g.anames = vec!["O".into(), "H".into(), "H".into()];
        g.active = vec![0; nn as usize];
        g.V_profile = (0..nn).map(|n| 1.25 * n as f64 - 0.5).collect();
        g.icoords = (0..nn)
            .map(|n| {
                let mut ic = ICoord::default();
                ic.coords = (0..9).map(|k| 0.1 * k as f64 + 0.123456 * n as f64 - 0.4).collect();
                ic
            })
            .collect();
        let (_, files) = with_files(&[], || g.print_string(nn, "stringfile.xyz0000"));
        let s = files["stringfile.xyz0000"].clone();
        assert!(s.starts_with(" 3\n -0.500000\n  O -0.400000 -0.300000 -0.200000\n"), "{s}");
        // read back with room for more nodes than the file has
        g.nnmax = 6;
        let mut coordsn = vec![vec![0.0; 9]; 6];
        let mut e = vec![0.0; 6];
        let (log, _) = with_files(&[("restart.xyz0000", &s)], || {
            assert_eq!(g.read_string("restart.xyz0000", &mut coordsn, &mut e), 4);
        });
        assert!(log.contains("   end of restart.xyz reached \n"), "{log}");
        for n in 0..4 {
            assert!((e[n] - g.V_profile[n]).abs() < 1e-6);
            for k in 0..9 {
                assert!((coordsn[n][k] - g.icoords[n].coords[k]).abs() < 1e-6);
            }
        }
        // exactly nnmax nodes in the file: no end-of-file message
        g.nnmax = 4;
        let (log, _) = with_files(&[("restart.xyz0000", &s)], || {
            assert_eq!(g.read_string("restart.xyz0000", &mut coordsn, &mut e), 4);
        });
        assert!(!log.contains("end of restart.xyz reached"), "{log}");
        // no final newline: the last node is still read, then the second message
        let t = s.trim_end_matches('\n');
        g.nnmax = 6;
        let (log, _) = with_files(&[("restart.xyz0000", t)], || {
            assert_eq!(g.read_string("restart.xyz0000", &mut coordsn, &mut e), 4);
        });
        assert!(log.contains("\n end of restart.xyz reached \n"), "{log}");
    }
}
