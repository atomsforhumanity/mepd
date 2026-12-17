//! The growing string method of molecularGSM (Zimmerman group, MIT license; see LICENSE), ported to Rust for
//! mepd: double-ended GSM and single-ended SSM with ADD/BREAK driving coordinates, driven by an in-process
//! engine with the nodes of a string iteration evaluated in one batch.

#[macro_use]
pub mod run;
pub mod utils;
pub mod grad;
pub mod icoord;
pub mod icoord_impl;
pub mod ptable;
pub mod bmat;
pub mod gstring;
pub mod driver;
pub mod prof;
mod py;
