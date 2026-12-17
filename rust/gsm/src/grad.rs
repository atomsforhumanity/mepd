//! molecularGSM's Gradient (GSM/grad.cpp) for the ASE backend only: one engine call per request, no kNNR, no
//! extra forces (no FORCE file). Energies come back in kcal/mol (Hartree * 627.5) and gradients in
//! Hartree/Angstrom, as the C++ ASE reader gives them. The engine is the run's (`crate::run`), so a request
//! made inside `run::par_each` is batched with the other nodes'.

use crate::run;

#[derive(Clone, Debug, Default)]
pub struct Gradient {
    pub run_num: i32,
    /// molecularGSM's `runend`: the node's file suffix (node index + 1 for the string's nodes).
    pub runend: i32,
    pub natoms: i32,
    pub n3: i32,
    pub charge: i32,
    pub mult: i32,
    pub anames: Vec<String>,
    pub anumbers: Vec<i32>,

    pub knnr_active: i32,
    pub always_do_exact: i32,
    pub write_on: i32,
    pub wrote_grad: i32,
    pub xyz_grad: i32,
    pub gradcalls: i32,
    pub nscffail: i32,
    pub v0: f64,
    /// force * distance energy (no forces here: 0)
    pub fd_e: f64,
    pub energy0: f64,
    pub energy: f64,
    pub nstates: i32,
    pub wstate: i32,
    pub wstate2: i32,
    pub wstate3: i32,
    pub e: Vec<f64>,
    pub seed_type: i32,
    pub res_t: i32,
}

impl Gradient {
    /// `Gradient::init(infilename, natoms, anumbers, anames, coords, run, rune, ncpu, use_knnr, q1)`.
    pub fn init(&mut self, natoms: i32, anumbers: &[i32], anames: &[String], run: i32, rune: i32, charge: i32) {
        self.run_num = run;
        self.runend = rune;
        self.natoms = natoms;
        self.n3 = 3 * natoms;
        self.anumbers = anumbers[..natoms as usize].to_vec();
        self.anames = anames[..natoms as usize].to_vec();
        self.charge = charge;
        self.mult = 1;
        self.knnr_active = 0;
        self.always_do_exact = 0;
        self.write_on = 0;
        self.wrote_grad = 0;
        self.xyz_grad = 0;
        self.gradcalls = 0;
        self.nscffail = 0;
        self.v0 = 0.0;
        self.fd_e = 0.0;
        self.nstates = 1;
        self.wstate = 0;
        self.wstate2 = 0;
        self.wstate3 = 0;
        self.e = vec![0.0; 4];
        self.seed_type = 0;
        self.res_t = 0;
    }

    /// Energy (kcal/mol) and gradient (Hartree/Angstrom, into `grad`) at `coords` (Angstrom). `ut` and `type_`
    /// only mattered for kNNR, which is not ported.
    pub fn grads(&mut self, coords: &[f64], grad: &mut [f64], _ut: &[f64], _type_: i32) -> f64 {
        self.wrote_grad = 0;
        let n3 = self.n3 as usize;
        crate::gprint!(" eg");
        let ctx = run::current();
        let (e_h, g) = ctx.gradient(self.runend, &coords[..n3]);
        grad[..n3].copy_from_slice(&g[..n3]);
        self.energy = e_h * 627.5;
        self.gradcalls += 1;
        self.xyz_grad = 1;
        if self.v0 == 0.0 {
            self.v0 = self.energy;
        }
        // add_force: no forces
        self.fd_e = 0.0;
        self.energy
    }

    /// No extra forces in this port: fdE = 0.
    pub fn add_force(&mut self, _coords: &[f64], _grad: Option<&mut [f64]>) {
        self.fd_e = 0.0;
    }

    pub fn update_knnr(&mut self) {}
}
