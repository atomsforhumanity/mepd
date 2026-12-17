//! molecularGSM's GSM/utils.cpp: the small array helpers and the LAPACK/BLAS calls GSM makes, all row-major as in
//! the C++ (A[i*n + j]). Linear algebra is faer, single-threaded, so a result does not depend on the machine's
//! thread count (threaded MKL made molecularGSM's do).

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par, Side};

/// Bt (m x n) = transpose of B (n x m).
pub fn trans(bt: &mut [f64], b: &[f64], m: i32, n: i32) {
    let (m, n) = (m as usize, n as usize);
    for i in 0..m {
        for j in 0..n {
            bt[i * n + j] = b[j * m + i];
        }
    }
}

pub fn close_val(x1: f64, x2: f64, diff: f64) -> i32 {
    ((x1 - x2).abs() < diff) as i32
}

/// 1 if any of the first `size` values is NaN.
pub fn check_array(size: i32, a: &[f64]) -> i32 {
    a[..size as usize].iter().any(|x| x.is_nan()) as i32
}

/// C (M x N) = A (M x K) * B (K x N).
pub fn mat_times_mat_rect(c: &mut [f64], a: &[f64], b: &[f64], m: i32, n: i32, k: i32) -> i32 {
    let (m, n, k) = (m as usize, n as usize, k as usize);
    if m == 0 || n == 0 {
        return 0;
    }
    let mut cm = MatMut::from_row_major_slice_mut(&mut c[..m * n], m, n);
    if k == 0 {
        cm.fill(0.0);
        return 0;
    }
    let am = MatRef::from_row_major_slice(&a[..m * k], m, k);
    let bm = MatRef::from_row_major_slice(&b[..k * n], k, n);
    matmul(cm, Accum::Replace, am, bm, 1.0, Par::Seq);
    0
}

/// C (M x N) = A (M x K) * B^T, B being N x K.
pub fn mat_times_mat_bt_rect(c: &mut [f64], a: &[f64], b: &[f64], m: i32, n: i32, k: i32) -> i32 {
    let (m, n, k) = (m as usize, n as usize, k as usize);
    if m == 0 || n == 0 {
        return 0;
    }
    let mut cm = MatMut::from_row_major_slice_mut(&mut c[..m * n], m, n);
    if k == 0 {
        cm.fill(0.0);
        return 0;
    }
    let am = MatRef::from_row_major_slice(&a[..m * k], m, k);
    let bm = MatRef::from_row_major_slice(&b[..n * k], n, k);
    matmul(cm, Accum::Replace, am, bm.transpose(), 1.0, Par::Seq);
    0
}

/// Square C = A * B (size x size).
pub fn mat_times_mat(c: &mut [f64], a: &[f64], b: &[f64], size: i32) -> i32 {
    mat_times_mat_rect(c, a, b, size, size, size)
}

/// Square "C = A * B^T" -- as molecularGSM has it, which calls dgemm with NoTrans for B: C = A * B. Kept so.
pub fn mat_times_mat_bt(c: &mut [f64], a: &[f64], b: &[f64], size: i32) -> i32 {
    mat_times_mat_rect(c, a, b, size, size, size)
}

/// A = A^-1 (m x m, LU with partial pivoting as dgetrf/dgetri). A singular A becomes the identity and 1 is
/// returned, as in the C++.
pub fn invert(a: &mut [f64], m: i32) -> i32 {
    if m < 1 {
        crate::gprint!("  WARNING: cannot invert, size: {} \n", m);
        return 1;
    }
    let n = m as usize;
    let am = MatRef::from_row_major_slice(&a[..n * n], n, n);
    let lu = am.partial_piv_lu();
    // dgetrf reports an exactly zero pivot
    let u = lu.U();
    let singular = (0..n).any(|i| u[(i, i)] == 0.0);
    if singular {
        crate::gprint!(" after dgetrf, Info error is: {} \n", 1);
        for v in a[..n * n].iter_mut() {
            *v = 0.0;
        }
        for i in 0..n {
            a[i * n + i] = 1.0;
        }
        return 1;
    }
    let inv: Mat<f64> = faer::linalg::solvers::DenseSolveCore::inverse(&lu);
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = inv[(i, j)];
        }
    }
    0
}

/// Symmetric eigen-decomposition (dsyevx, all pairs): `eigen` gets the eigenvalues in ascending order, and row i
/// of A (size x size) becomes the eigenvector of eigen[i].
pub fn diagonalize(a: &mut [f64], eigen: &mut [f64], size: i32) -> i32 {
    if size < 1 {
        crate::gprint!("  WARNING: cannot Diagonalize, size: {} \n", size);
        return 1;
    }
    let n = size as usize;
    let (vals, vecs) = sym_eig(&a[..n * n], n);
    for i in 0..n {
        eigen[i] = vals[i];
        for j in 0..n {
            a[i * n + j] = vecs[(j, i)];
        }
    }
    0
}

/// As `diagonalize`, the eigenvectors (rows) into `eigenvecs`, A unchanged.
pub fn diagonalize_into(a: &[f64], eigenvecs: &mut [f64], eigen: &mut [f64], size: i32) -> i32 {
    let n = size as usize;
    let (vals, vecs) = sym_eig(&a[..n * n], n);
    for i in 0..n {
        eigen[i] = vals[i];
        for j in 0..n {
            eigenvecs[i * n + j] = vecs[(j, i)];
        }
    }
    0
}

/// Eigenvalues ascending, eigenvectors as columns. dsyevx with UpLo='U' on the column-major view of a row-major
/// array reads the row-major lower triangle.
fn sym_eig(a: &[f64], n: usize) -> (Vec<f64>, Mat<f64>) {
    let am = MatRef::from_row_major_slice(a, n, n);
    match am.self_adjoint_eigen(Side::Lower) {
        Ok(e) => {
            let s = e.S();
            let u = e.U();
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&i, &j| s[i].partial_cmp(&s[j]).unwrap_or(std::cmp::Ordering::Equal));
            let vals: Vec<f64> = idx.iter().map(|&i| s[i]).collect();
            let vecs = Mat::from_fn(n, n, |r, c| u[(r, idx[c])]);
            (vals, vecs)
        }
        Err(_) => {
            crate::gprint!(" WARNING: eigen-decomposition failed (size {}) \n", n);
            (vec![0.0; n], Mat::identity(n, n))
        }
    }
}

pub fn sign(x: f64) -> i32 {
    if x > 0.0 {
        1
    } else {
        -1
    }
}

pub fn cross(m: &mut [f64], r1: &[f64], r2: &[f64]) {
    m[0] = r1[1] * r2[2] - r2[1] * r1[2];
    m[1] = -r1[0] * r2[2] + r2[0] * r1[2];
    m[2] = r1[0] * r2[1] - r2[0] * r1[1];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invert_and_multiply() {
        let a0 = vec![4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0];
        let mut a = a0.clone();
        assert_eq!(invert(&mut a, 3), 0);
        let mut c = vec![0.0; 9];
        mat_times_mat(&mut c, &a0, &a, 3);
        for i in 0..3 {
            for j in 0..3 {
                let e = if i == j { 1.0 } else { 0.0 };
                assert!((c[i * 3 + j] - e).abs() < 1e-12);
            }
        }
        let mut s = vec![0.0; 9];
        assert_eq!(invert(&mut s, 3), 1);
        assert_eq!(s, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn diagonalize_rows_are_eigenvectors() {
        let a0 = vec![2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 5.0];
        let mut a = a0.clone();
        let mut e = vec![0.0; 3];
        diagonalize(&mut a, &mut e, 3);
        assert!((e[0] - 1.0).abs() < 1e-12 && (e[1] - 3.0).abs() < 1e-12 && (e[2] - 5.0).abs() < 1e-12);
        for k in 0..3 {
            for i in 0..3 {
                let av: f64 = (0..3).map(|j| a0[i * 3 + j] * a[k * 3 + j]).sum();
                assert!((av - e[k] * a[k * 3 + i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn bt_rect() {
        // A 2x3, B 2x3 -> C = A B^T 2x2
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let mut c = [0.0; 4];
        mat_times_mat_bt_rect(&mut c, &a, &b, 2, 2, 3);
        assert_eq!(c, [4.0, 2.0, 10.0, 5.0]);
    }
}
