//! ICoord methods from GSM/icoord.cpp, optic.cpp (union_ic, copy_ic), mem.cpp (alloc_mem, freemem) and
//! print.cpp (print_ic, print_xyz). See icoord.rs for the port conventions.
//!
//! STUBS: the signatures below are fixed (gstring.rs and bmat.rs call them); the bodies are being ported.

#![allow(non_snake_case, unused_variables, dead_code)]

use crate::icoord::ICoord;

impl ICoord {
    /// The C++ constructor `ICoord::ICoord()`.
    pub fn construct(&mut self) { todo!() }
    pub fn alloc(&mut self, size: i32) -> i32 { todo!() }
    pub fn init(&mut self, natoms: i32, anames: &[String], anumbers: &[i32], xyz: &[f64]) -> i32 { todo!() }
    /// `init(string xyzfile)`
    pub fn init_file(&mut self, xyzfile: &str) -> i32 { todo!() }
    pub fn reset(&mut self, natoms: i32, anames: &[String], anumbers: &[i32], xyz: &[f64]) -> i32 { todo!() }
    /// `reset(double* xyz)`
    pub fn reset_xyz(&mut self, xyz: &[f64]) -> i32 { todo!() }
    pub fn update_ic(&mut self) { todo!() }
    pub fn ic_create(&mut self) -> i32 { todo!() }
    pub fn ic_create_nobonds(&mut self) -> i32 { todo!() }
    /// `union_ic(ICoord ic1, ICoord ic2)` (by value in the C++)
    pub fn union_ic(&mut self, ic1: &ICoord, ic2: &ICoord) -> i32 { todo!() }
    /// `copy_ic(ICoord ic1)` (by value in the C++)
    pub fn copy_ic(&mut self, ic1: &ICoord) -> i32 { todo!() }
    pub fn print_ic(&self) { todo!() }
    pub fn print_xyz(&self) { todo!() }
    pub fn bond_exists(&self, b1: i32, b2: i32) -> i32 { todo!() }
    pub fn bond_num(&self, b1: i32, b2: i32) -> i32 { todo!() }
    pub fn angle_num(&self, b1: i32, b2: i32, b3: i32) -> i32 { todo!() }
    pub fn tor_num(&self, b1: i32, b2: i32, b3: i32, b4: i32) -> i32 { todo!() }
    pub fn distance(&self, i: i32, j: i32) -> f64 { todo!() }
    pub fn angle_val(&self, i: i32, j: i32, k: i32) -> f64 { todo!() }
    pub fn torsion_val(&self, i: i32, j: i32, k: i32, l: i32) -> f64 { todo!() }
    pub fn getR(&self, i: i32) -> f64 { todo!() }
    pub fn freemem(&mut self) { todo!() }
}
