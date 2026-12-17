//! molecularGSM's PTable (GSM/pTable.cpp): element symbols and masses. The C++ static methods
//! `PTable::atom_mass/atom_number/atom_name` are the module functions `atom_mass/atom_number/atom_name`.


#![allow(non_upper_case_globals, non_snake_case)]
use crate::run::gsm_exit;

pub const atom_symbol: [&str; 103] = [
    "00", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K",
    "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La",
    "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os",
    "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am",
    "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No",
];

pub const atom_masses: [f64; 103] = [
    -1.00, 1.0079, 4.0026, 6.941, 9.0121, 10.811, 12.010, 14.006, 15.999, 18.998, 20.179, 22.989, 24.305, 26.981,
    28.085, 30.973, 32.065, 35.453, 39.948, 39.098, 40.078, 44.955, 47.867, 50.941, 51.996, 54.00, 55.845, 58.933,
    58.693, 63.546, 65.409, 69.723, 72.64, 74.921, 78.96, 79.904, 83.798, 85.467, 87.62, 88.905, 91.224, 92.906,
    95.94, 98.00, 101.07, 102.90, 106.42, 107.86, 112.41, 114.81, 118.71, 121.76, 127.60, 126.90, 131.29, 132.90,
    137.32, 138.90, 140.11, 140.90, 144.24, 145.00, 150.36, 151.96, 157.25, 158.92, 162.50, 164.93, 167.25, 168.93,
    173.04, 174.96, 178.49, 180.94, 183.84, 186.20, 190.23, 192.21, 195.07, 196.96, 200.59, 204.38, 207.2, 208.98,
    209.0, 210.0, 222.0, 223.0, 226.0, 227.0, 232.0, 231.0, 238.0, 237.0, 244.0, 243.0, 247.0, 247.0, 251.0, 252.0,
    257.0, 258.0, 259.0,
];

/// `PTable::atom_mass(int anumber)`
pub fn atom_mass(anumber: i32) -> f64 {
    if anumber > 0 && anumber < 103 {
        atom_masses[anumber as usize]
    } else {
        crate::gprint!("\nNow in file: :pTable.cpp at line: 86\n");
        crate::gprint!("Failed to find mass of atom: {}\n", anumber);
        gsm_exit(-1, "Failed to find mass of atom");
    }
}

/// `PTable::atom_number(string &aname)`
pub fn atom_number(aname: &str) -> i32 {
    for a in 1..103 {
        if aname == atom_symbol[a] {
            return a as i32;
        }
    }
    crate::gprint!("\nNow in file: :pTable.cpp at line: 104\n");
    crate::gprint!("Failed to find atom named : {}\n", aname);
    gsm_exit(-1, "Failed to find atom named");
}

/// `PTable::atom_name(int aNumber)`
pub fn atom_name(aNumber: i32) -> String {
    if aNumber < 1 || aNumber > 102 {
        crate::gprint!("\nNow in file: :pTable.cpp at line: 114\n");
        crate::gprint!("Failed to find atom with atomic number : {}\n", aNumber);
        gsm_exit(-1, "Failed to find atom with atomic number");
    }
    atom_symbol[aNumber as usize].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ptable_lookup() {
        assert_eq!(atom_number("C"), 6);
        assert_eq!(atom_number("Cl"), 17);
        assert_eq!(atom_number("No"), 102);
        assert_eq!(atom_name(8), "O");
        assert_eq!(atom_mass(1), 1.0079);
        assert_eq!(atom_mass(6), 12.010);
        assert_eq!(atom_mass(102), 259.0);
        assert_eq!(atom_symbol.len(), 103);
    }
}
