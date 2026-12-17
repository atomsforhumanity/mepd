//! molecularGSM's ICoord (GSM/icoord.h): one structure with its primitive internal coordinates (bonds, angles,
//! torsions), delocalized internal coordinates (Ut), B matrices, Hessian and optimizer state.
//!
//! Port conventions (all ICoord code: icoord_impl.rs from icoord.cpp/optic.cpp/mem.cpp/print.cpp, bmat.rs from
//! bmat.cpp):
//! * names as in the C++ (fields and methods), so the port reads side by side with the source;
//! * C `int` is i32, `double` is f64, `double*` / `int*` arrays are Vec, `int**` lists of bonds/angles/torsions are
//!   Vec<[i32; k]> sized as the C++ allocates them (max_bonds, ...) with the count in nbonds/nangles/ntor;
//! * a NULL pointer is None (only `frozen`);
//! * printf is `gprint!`, files are `crate::run::{read_file, write_file, append_file}`, exit() is
//!   `crate::run::gsm_exit`.
//!
//! C++ copies ICoord objects by value in a few places (e.g. `GString::break_planes_ssm(ICoord ic1)`,
//! `ICoord::union_ic(ICoord ic1, ICoord ic2)`). Such a copy shares the arrays (pointers) but not the scalars: a
//! callee that writes into ic1.torsions[...] changes the caller's array, while ic1.ntor++ does not change the
//! caller's count. Each such call site is ported to do exactly what the C++ did (see the notes there).

#![allow(non_snake_case)]

use crate::grad::Gradient;

#[derive(Clone, Debug, Default)]
pub struct ICoord {
    // ---- private in the C++ ----
    pub g_inited: i32,
    pub nretry: i32,
    pub amasses: Vec<f64>,
    pub amasses3: Vec<f64>,
    pub dxm1: Vec<f64>,
    pub dEpre: f64,
    pub smag: f64,
    pub imptor: Vec<[i32; 4]>,
    pub nfrags: i32,
    pub frags: Vec<i32>,
    pub nwater: i32,
    pub water: Vec<i32>,
    pub max_bonds: i32,
    pub max_angles: i32,
    pub max_torsions: i32,
    pub max_imptor: i32,
    pub max_nonbond: i32,
    pub n_nonbond: i32,
    pub nonbond: Vec<[i32; 2]>,
    pub nonbondd: Vec<f64>,
    pub ixflag: i32,
    pub ffR: Vec<f64>,
    pub ffeps: Vec<f64>,
    pub bmat: Vec<f64>,
    pub bmatti: Vec<f64>,
    pub nnodes: i32,

    // ---- public in the C++ ----
    pub revertOpt: i32,
    pub grad1: Gradient,
    pub printout: String,

    pub FMAG: f64,
    pub OPTTHRESH: f64,
    pub OPTMAX: f64,
    pub MAXAD: f64,
    pub DMAX: f64,
    pub DMIN0: f64,
    pub SCALEQN0: f64,
    pub SCALEQN: f64,

    pub V0: f64,
    /// NULL in the C++ until GString sets it
    pub frozen: Option<Vec<i32>>,
    pub use_xyz: i32,
    pub xyzic: Vec<i32>,

    pub farBond: f64,
    pub isTSnode: i32,
    pub nneg: i32,
    pub newHess: i32,
    pub optCG: i32,
    pub do_bfgs: i32,
    pub noptdone: i32,
    pub path_overlap: f64,
    pub path_overlap_n: i32,
    pub path_overlap_e_g: f64,

    pub nicd: i32,
    pub nicd0: i32,

    pub bondd: Vec<f64>,
    pub anglev: Vec<f64>,
    pub torv: Vec<f64>,
    pub torv0: Vec<f64>,
    pub torfix: Vec<f64>,
    pub imptorv: Vec<f64>,

    pub bonds: Vec<[i32; 2]>,
    pub nbonds: i32,
    pub angles: Vec<[i32; 3]>,
    pub nangles: i32,
    pub torsions: Vec<[i32; 4]>,
    pub ntor: i32,
    pub nxyzic: i32,

    pub grad: Vec<f64>,
    pub gradq: Vec<f64>,
    pub pgradq: Vec<f64>,
    pub gradqprim: Vec<f64>,
    pub pgradqprim: Vec<f64>,
    pub dq0: Vec<f64>,
    pub dqm1: Vec<f64>,
    pub dqprim: Vec<f64>,
    pub Hint: Vec<f64>,
    pub Hintp: Vec<f64>,
    pub Hinv: Vec<f64>,
    pub q: Vec<f64>,
    pub useExactH: i32,
    pub isOpt: i32,
    pub stage1opt: i32,
    pub pgradrms: f64,
    pub gradrms: f64,
    pub gradmax: f64,
    pub isDavid: i32,

    pub id: i32,
    pub pid: i32,

    pub natoms: i32,
    pub coords: Vec<f64>,
    pub coordsts: Vec<f64>,
    pub coords0: Vec<f64>,
    pub anames: Vec<String>,
    pub anumbers: Vec<i32>,
    pub coordn: Vec<i32>,
    pub nimptor: i32,

    pub runends: String,
    pub runend2: String,

    pub bmatp: Vec<f64>,
    pub Ut: Vec<f64>,
    pub Ut0: Vec<f64>,

    pub use_constraint: i32,
    pub ridge: i32,
}

impl ICoord {
    /// `ICoord::ICoord()`.
    pub fn new() -> ICoord {
        let mut ic = ICoord::default();
        ic.construct();
        ic
    }
}
