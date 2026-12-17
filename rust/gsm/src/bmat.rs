//! ICoord methods from GSM/bmat.cpp: B matrices, delocalized internal coordinates, Hessians and the optimizers
//! (opt_b, opt_c, opt_eigen_ts). See icoord.rs for the port conventions.
//!
//! STUBS: the signatures below are fixed (gstring.rs calls them); the bodies are being ported.

#![allow(non_snake_case, unused_variables, dead_code)]

use crate::icoord::ICoord;

impl ICoord {
    pub fn bmat_alloc(&mut self) -> i32 { todo!() }
    pub fn bmatp_create(&mut self) -> i32 { todo!() }
    pub fn bmatp_to_U(&mut self) -> i32 { todo!() }
    pub fn bmat_create(&mut self) -> i32 { todo!() }
    /// `grad_init(infilename, ncpu, run, rune, use_knnr, q1)`
    pub fn grad_init(&mut self, infilename: &str, ncpu: i32, run: i32, rune: i32, use_knnr: i32, q1: i32) -> i32 { todo!() }
    pub fn make_Hint(&mut self) { todo!() }
    pub fn Hintp_to_Hint(&mut self) { todo!() }
    pub fn update_bofill(&mut self) { todo!() }
    pub fn update_bfgsp(&mut self, makeHint: i32) { todo!() }
    pub fn save_hess(&mut self) { todo!() }
    pub fn opt_constraint(&mut self, C: &[f64]) { todo!() }
    pub fn opt_b(&mut self, xyzfile_string: &str, nsteps: i32) -> f64 { todo!() }
    pub fn opt_c(&mut self, xyzfile_string: &str, nsteps: i32, C: &[f64], C0: &[f64]) -> f64 { todo!() }
    pub fn opt_eigen_ts(&mut self, xyzfile_string: &str, nsteps: i32, C: &[f64], C0: &[f64]) -> f64 { todo!() }
    pub fn grad_to_q(&mut self) -> i32 { todo!() }
    pub fn ic_to_xyz(&mut self) -> i32 { todo!() }
    pub fn ic_to_xyz_opt(&mut self) -> i32 { todo!() }
    pub fn read_hessxyz(&mut self, filename: &str, write: i32) { todo!() }
}
