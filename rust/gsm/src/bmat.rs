//! ICoord methods from GSM/bmat.cpp: B matrices, delocalized internal coordinates, Hessians and the optimizers
//! (opt_b, opt_c, opt_eigen_ts). See icoord.rs for the port conventions.
//!
//! Ported function by function from molecularGSM cd668e0 (the ASE build: `#if 0`, USE_PRIMA, RIBBONS and
//! USE_KNNR branches left out), with two fixes of the mepd fork:
//! * 29a3e44: loops that print or fill the first 4 Hessian eigenvalues / overlaps stop at the number of
//!   coordinates (triatomics such as HCN have 3);
//! * 2cbd284: `ic_to_xyz_opt` recomputes q and the B inverse from the restored coordinates when a step is
//!   retried ("Wr").
//! Places where the C++ reads out of bounds or uninitialized memory are marked `// C++:`.
//!
//! Constants of bmat.cpp, as the preprocessor left them in this build: HESS_TANG_TOL 0.75,
//! HESS_TANG_TOL_TS 0.35, RIDGE_STEP_SIZE 0.15, MIN_NEG_STEP 0.00005, STEPCONTROL 1 (the literals below).
//!
//! Linear algebra goes through crate::utils (faer, single-threaded). The C++'s 6-argument `mat_times_mat` /
//! `mat_times_mat_bt` are `mat_times_mat_rect` / `mat_times_mat_bt_rect` (C = A B and C = A B^T).

#![allow(non_snake_case)]

use std::fmt::Write as _;

use crate::icoord::ICoord;
use crate::utils::{cross, diagonalize, invert, mat_times_mat_bt_rect, mat_times_mat_rect, sign};

/// `sprintf(sbuff, ...); printout += sbuff;`
macro_rules! pout {
    ($ic:expr, $($arg:tt)*) => {{
        let _ = write!($ic.printout, $($arg)*);
    }};
}

#[inline]
fn sgn(x: f64) -> f64 {
    sign(x) as f64
}

/// StringTools::int2str(integer, size, "0") for the non-negative run numbers GSM passes.
fn int2str4(i: i32) -> String {
    format!("{:04}", i)
}

/// Whether the run keeps a file of this name (molecularGSM's per-step xyz trajectories are dropped by the run
/// context; skip building their text then).
fn file_kept(name: &str) -> bool {
    match crate::run::try_current() {
        Some(c) => !c.drop_prefixes.iter().any(|p| name.starts_with(p.as_str())),
        None => false,
    }
}

impl ICoord {
    pub fn bmat_alloc(&mut self) -> i32 {
        let size_ic = (self.nbonds + self.nangles + self.ntor + self.nxyzic + 150) as usize; //buffer of 150 for new primitives
        let size_xyz = 3 * self.natoms as usize;
        // C++: `new double[]` without () leaves these uninitialized; here they are zeros
        self.bmat = vec![0.0; size_ic * size_xyz + 100];
        self.bmatp = vec![0.0; size_ic * size_xyz + 1000];
        self.bmatti = vec![0.0; size_ic * size_xyz + 100];
        let mt = (self.max_torsions + 100).max(0) as usize;
        self.torv0 = vec![0.0; mt];
        self.torfix = vec![0.0; mt];
        self.Ut = vec![0.0; size_ic * size_ic + 100];
        self.Ut0 = vec![0.0; size_ic * size_ic + 100];
        self.q = vec![0.0; size_ic + 100];
        self.Hint = vec![0.0; size_ic * size_ic + 100];
        self.Hintp = vec![0.0; size_ic * size_ic + 100];
        self.Hinv = vec![0.0; size_ic * size_ic + 100];
        // Gmh, Gmih (mass-weighting, only for davidson_H / create_mwHint_EV): not ported
        self.dq0 = vec![0.0; size_ic + 100];
        self.dqm1 = vec![0.0; size_ic + 100];
        self.dqprim = vec![0.0; size_ic + 100];
        self.pgradq = vec![0.0; size_ic + 100];
        self.gradq = vec![0.0; size_ic + 100];
        self.pgradqprim = vec![0.0; size_ic + 100];
        self.gradqprim = vec![0.0; size_ic + 100];
        self.OPTTHRESH = 0.0005;
        self.revertOpt = 1;
        self.useExactH = 0;
        self.MAXAD = 0.075; //max along one coordinate (was using 0.1)
        self.DMAX = 0.1; //max of step magnitude (was using 0.125)
        self.DMIN0 = self.DMAX / 5.; //was 5.
        self.SCALEQN0 = 1.0;
        self.SCALEQN = self.SCALEQN0;
        self.ixflag = 0;
        self.isTSnode = 0;
        self.optCG = 1;
        self.do_bfgs = 0;
        self.ridge = 0;
        self.path_overlap = 0.;
        self.path_overlap_n = 0;
        self.path_overlap_e_g = 0.;
        self.noptdone = 0;
        self.nneg = 0;
        self.isDavid = 0;
        self.nretry = 0;
        self.FMAG = 0.015; //was 0.015
        self.use_constraint = 1;
        self.stage1opt = 0;
        self.g_inited = 0;
        self.V0 = 0.;
        0
    }

    /// `grad_init(infilename, ncpu, run, rune, use_knnr, q1)`; `q1` is the charge (GString passes CHARGE).
    pub fn grad_init(&mut self, infilename: &str, ncpu: i32, run: i32, rune: i32, use_knnr: i32, q1: i32) -> i32 {
        let _ = (infilename, ncpu, use_knnr);
        self.runends = int2str4(run);
        self.runend2 = format!("{}.{}", int2str4(run), int2str4(rune));
        self.grad1.init(self.natoms, &self.anumbers, &self.anames, run, rune, q1);
        self.g_inited = 1;
        0
    }

    ///forms the original B matrix
    pub fn bmatp_create(&mut self) -> i32 {
        let _prof = crate::prof::Timer::new("bmatp_create");
        let nbonds = self.nbonds as usize;
        let nangles = self.nangles as usize;
        let ntor = self.ntor as usize;
        let len_icp = nbonds + nangles + ntor;
        let len = len_icp + self.nxyzic as usize;
        let N3 = 3 * self.natoms as usize;
        let max_size_ic = len;
        for v in self.bmatp[..max_size_ic * N3].iter_mut() {
            *v = 0.;
        }

        let mut dqbdx = [0.0f64; 6];
        for i in 0..nbonds {
            dqbdx = [0.0; 6];
            let a1 = self.bonds[i][0];
            let a2 = self.bonds[i][1];
            self.bmatp_dqbdx(a1, a2, &mut dqbdx);
            let (a1, a2) = (a1 as usize, a2 as usize);
            let FACTOR = 1.0;
            for k in 0..3 {
                self.bmatp[i * N3 + 3 * a1 + k] = dqbdx[k] * FACTOR;
                self.bmatp[i * N3 + 3 * a2 + k] = dqbdx[3 + k] * FACTOR;
            }
        }
        let _ = dqbdx;

        let mut dqadx = [0.0f64; 9];
        for i in nbonds..nbonds + nangles {
            dqadx = [0.0; 9];
            let a = self.angles[i - nbonds];
            self.bmatp_dqadx(a[0], a[1], a[2], &mut dqadx);
            for (m, &at) in a.iter().enumerate() {
                let at = at as usize;
                for k in 0..3 {
                    self.bmatp[i * N3 + 3 * at + k] = dqadx[3 * m + k];
                }
            }
        }
        let _ = dqadx;

        let mut dqtdx = [0.0f64; 12];
        for i in nbonds + nangles..len_icp {
            dqtdx = [0.0; 12];
            let t = self.torsions[i - nbonds - nangles];
            self.bmatp_dqtdx(t[0], t[1], t[2], t[3], &mut dqtdx);
            for (m, &at) in t.iter().enumerate() {
                let at = at as usize;
                for k in 0..3 {
                    self.bmatp[i * N3 + 3 * at + k] = dqtdx[3 * m + k];
                }
            }
        }
        let _ = dqtdx;

        let mut cxyzic = 0usize;
        if self.use_xyz == 2 {
            for i in 0..self.natoms as usize {
                if self.xyzic[i] != 0 {
                    for k in 0..3 {
                        self.bmatp[(len_icp + cxyzic) * N3 + 3 * i + k] = 1.0;
                        cxyzic += 1;
                    }
                }
            }
        }
        0
    }

    fn bmatp_dqbdx(&self, i: i32, j: i32, dqbdx: &mut [f64; 6]) {
        let (iu, ju) = (i as usize, j as usize);
        let c = &self.coords;
        let mut u = [c[3 * iu] - c[3 * ju], c[3 * iu + 1] - c[3 * ju + 1], c[3 * iu + 2] - c[3 * ju + 2]];
        let norm = self.distance(i, j);
        u[0] /= norm;
        u[1] /= norm;
        u[2] /= norm;
        dqbdx[0] = u[0];
        dqbdx[1] = u[1];
        dqbdx[2] = u[2];
        dqbdx[3] = -u[0];
        dqbdx[4] = -u[1];
        dqbdx[5] = -u[2];
    }

    fn bmatp_dqadx(&self, i: i32, j: i32, k: i32, dqadx: &mut [f64; 9]) {
        let _angle = self.angle_val(i, j, k) * 3.14159 / 180.; // in radians
        let (iu, ju, ku) = (i as usize, j as usize, k as usize);
        let c = &self.coords;
        let mut u = [c[3 * iu] - c[3 * ju], c[3 * iu + 1] - c[3 * ju + 1], c[3 * iu + 2] - c[3 * ju + 2]];
        let mut v = [c[3 * ku] - c[3 * ju], c[3 * ku + 1] - c[3 * ju + 1], c[3 * ku + 2] - c[3 * ju + 2]];
        let n1 = self.distance(i, j);
        let n2 = self.distance(j, k);
        for x in 0..3 {
            u[x] /= n1;
        }
        for x in 0..3 {
            v[x] /= n2;
        }
        let mut w = [0.0f64; 3];
        cross(&mut w, &u, &v);
        let mut mag = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
        if mag < 1E-3 {
            let mut vn = [0.0, 0.0, 1.0];
            cross(&mut w, &u, &vn);
            mag = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
            if mag < 1E-3 {
                vn = [0.0, 1.0, 0.0];
                cross(&mut w, &u, &vn);
            }
        }
        let n3 = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
        w[0] /= n3;
        w[1] /= n3;
        w[2] /= n3;
        let mut uw = [0.0f64; 3];
        let mut wv = [0.0f64; 3];
        cross(&mut uw, &u, &w);
        cross(&mut wv, &w, &v);
        dqadx[0] = uw[0] / n1;
        dqadx[1] = uw[1] / n1;
        dqadx[2] = uw[2] / n1;
        dqadx[3] = -uw[0] / n1 + -wv[0] / n2;
        dqadx[4] = -uw[1] / n1 + -wv[1] / n2;
        dqadx[5] = -uw[2] / n1 + -wv[2] / n2;
        dqadx[6] = wv[0] / n2;
        dqadx[7] = wv[1] / n2;
        dqadx[8] = wv[2] / n2;
    }

    fn bmatp_dqtdx(&self, i: i32, j: i32, k: i32, l: i32, dqtdx: &mut [f64; 12]) {
        let angle1 = self.angle_val(i, j, k) * 3.14159 / 180.; // in radians
        let angle2 = self.angle_val(j, k, l) * 3.14159 / 180.; // in radians
        if angle1 > 3.0 || angle2 > 3.0 {
            //near-linear angle, skipping bmat element
            return;
        }
        //u is between first and second atoms
        //w is between third and second atoms
        //v is between fourth and third atoms
        let (iu, ju, ku, lu) = (i as usize, j as usize, k as usize, l as usize);
        let c = &self.coords;
        let mut u = [c[3 * iu] - c[3 * ju], c[3 * iu + 1] - c[3 * ju + 1], c[3 * iu + 2] - c[3 * ju + 2]];
        let mut w = [c[3 * ku] - c[3 * ju], c[3 * ku + 1] - c[3 * ju + 1], c[3 * ku + 2] - c[3 * ju + 2]];
        let mut v = [c[3 * lu] - c[3 * ku], c[3 * lu + 1] - c[3 * ku + 1], c[3 * lu + 2] - c[3 * ku + 2]];
        let n1 = self.distance(i, j);
        let n2 = self.distance(j, k);
        let n3 = self.distance(k, l);
        for x in 0..3 {
            u[x] /= n1;
        }
        for x in 0..3 {
            w[x] /= n2;
        }
        for x in 0..3 {
            v[x] /= n3;
        }
        let mut uw = [0.0f64; 3];
        let mut vw = [0.0f64; 3];
        cross(&mut uw, &u, &w);
        cross(&mut vw, &v, &w);
        //do not normalize uw and vw
        let cosphiu = u[0] * w[0] + u[1] * w[1] + u[2] * w[2];
        let cosphiv = -v[0] * w[0] - v[1] * w[1] - v[2] * w[2];
        let sin2phiu = 1. - cosphiu * cosphiu;
        let sin2phiv = 1. - cosphiv * cosphiv;
        if sin2phiu < 1E-3 || sin2phiv < 1E-3 {
            return;
        }
        //CPMZ possible error in uw calc
        for x in 0..3 {
            dqtdx[x] = uw[x] / (n1 * sin2phiu);
        }
        for x in 0..3 {
            dqtdx[3 + x] =
                -uw[x] / (n1 * sin2phiu) + (uw[x] * cosphiu / (n2 * sin2phiu) + vw[x] * cosphiv / (n2 * sin2phiv));
        }
        for x in 0..3 {
            dqtdx[6 + x] =
                vw[x] / (n3 * sin2phiv) - (uw[x] * cosphiu / (n2 * sin2phiu) + vw[x] * cosphiv / (n2 * sin2phiv));
        }
        for x in 0..3 {
            dqtdx[9 + x] = -vw[x] / (n3 * sin2phiv);
        }
    }

    ///Diagonalizes G to form U
    pub fn bmatp_to_U(&mut self) -> i32 {
        let _prof = crate::prof::Timer::new("bmatp_to_U");
        let len_icp = (self.nbonds + self.nangles + self.ntor) as usize;
        let len = len_icp + self.nxyzic as usize;
        let N3 = 3 * self.natoms as i32;

        let mut e = vec![0.0; len];
        let mut G = vec![0.0; len * len];
        mat_times_mat_bt_rect(&mut G, &self.bmatp, &self.bmatp, len as i32, len as i32, N3);
        diagonalize(&mut G, &mut e, len as i32);

        let mut len_d: i32 = N3 - 6;
        if self.use_xyz == 2 {
            len_d = N3;
        }

        let mut lowev = 0;
        for i in 0..len_d.max(0) as usize {
            // C++: with fewer primitives than len_d, e[len-1-i] reads before the array; a missing coordinate
            // counts as a zero eigenvalue here
            if i >= len || e[len - 1 - i] < 0.001 {
                lowev += 1;
            }
        }

        if lowev > 0 {
            crate::gprint!(" lowev: {}", lowev);
        }
        len_d -= lowev;
        if lowev > 3 {
            crate::gprint!("\n\n ERROR: optimization space ({:3}) less than 3N-6 DOF ({:3}) \n", len_d, N3 - 6);
            crate::gprint!("  probably need more IC's \n");
            crate::gprint!("  check fragmentation or linear angles \n");
            crate::run::gsm_exit(-1, "optimization space less than 3N-6 DOF");
        }

        let len_d = len_d.max(0) as usize;
        let redset = len - len_d;
        for i in 0..len_d {
            self.Ut[i * len..(i + 1) * len].copy_from_slice(&G[(i + redset) * len..(i + redset + 1) * len]);
        }
        for i in 0..redset {
            self.Ut[(len_d + i) * len..(len_d + i + 1) * len].copy_from_slice(&G[i * len..(i + 1) * len]);
        }

        self.nicd = len_d as i32;

        for i in 0..self.ntor as usize {
            self.torv0[i] = self.torv[i];
        }

        self.Ut0[..len * len].copy_from_slice(&self.Ut[..len * len]);
        self.nicd0 = self.nicd;
        0
    }

    ///Determines q the components of the molecular geometry in the DI space. Also forms the active B matrix.
    pub fn bmat_create(&mut self) -> i32 {
        let _prof = crate::prof::Timer::new("bmat_create");
        let nbonds = self.nbonds as usize;
        let nangles = self.nangles as usize;
        let ntor = self.ntor as usize;
        let len_icp = nbonds + nangles + ntor;
        let len = len_icp + self.nxyzic as usize;
        let N3 = 3 * self.natoms as usize;
        let len_d = self.nicd0 as usize;

        self.update_ic();

        // The primitive values, computed once (the C++ recomputes them for every i; same values).
        let bv: Vec<f64> = (0..nbonds).map(|j| self.distance(self.bonds[j][0], self.bonds[j][1])).collect();
        let av: Vec<f64> = (0..nangles)
            .map(|j| self.angle_val(self.angles[j][0], self.angles[j][1], self.angles[j][2]))
            .collect();
        let tv: Vec<f64> = (0..ntor)
            .map(|j| {
                let t = self.torsions[j];
                self.torsion_val(t[0], t[1], t[2], t[3])
            })
            .collect();

        for i in 0..len_d {
            self.q[i] = 0.;
        }
        for i in 0..len_d {
            for j in 0..nbonds {
                self.q[i] += self.Ut[len * i + j] * bv[j];
            }
        }
        for i in 0..len_d {
            for j in 0..nangles {
                self.q[i] += self.Ut[len * i + nbonds + j] * av[j] * 3.14159 / 180.;
            }
        }
        for j in 0..ntor {
            self.torfix[j] = 0.;
        }
        for j in 0..ntor {
            let tordiff = self.torv0[j] - tv[j];
            if tordiff > 180. {
                self.torfix[j] = 360.;
            } else if tordiff < -180. {
                self.torfix[j] = -360.;
            } else {
                self.torfix[j] = 0.;
            }
        }
        for i in 0..len_d {
            for j in 0..ntor {
                self.q[i] += self.Ut[len * i + nbonds + nangles + j] * (self.torfix[j] + tv[j]) * 3.14159 / 180.;
            }
        }
        if self.use_xyz == 2 {
            for i in 0..len_d {
                let mut cxyzic = 0usize;
                for j in 0..self.natoms as usize {
                    if self.xyzic[j] != 0 {
                        for k in 0..3 {
                            self.q[i] += self.Ut[len * i + len_icp + cxyzic] * self.coords[3 * j + k];
                            cxyzic += 1;
                        }
                    }
                }
            }
        }

        mat_times_mat_rect(&mut self.bmat, &self.Ut, &self.bmatp, len_d as i32, N3 as i32, len as i32);
        let mut bbti = vec![0.0; len_d * len_d];
        mat_times_mat_bt_rect(&mut bbti, &self.bmat, &self.bmat, len_d as i32, len_d as i32, N3 as i32);
        //need to invert bbt, then bbt-1 * bmat = bt-1
        invert(&mut bbti, len_d as i32);
        mat_times_mat_rect(&mut self.bmatti, &bbti, &self.bmat, len_d as i32, N3 as i32, len_d as i32);
        0
    }

    pub fn update_bfgsp(&mut self, makeHint: i32) {
        let _prof = crate::prof::Timer::new("update_bfgsp");
        // updates Hintp using BFGS
        self.newHess -= 1;
        let len_icp = (self.nbonds + self.nangles + self.ntor) as usize;
        let len0 = len_icp + self.nxyzic as usize;

        let mut dg = vec![0.0; len0];
        let mut dx = vec![0.0; len0];
        let mut Hdx = vec![0.0; len0];
        let mut dgtdx = 0.;
        let mut dxHdx = 0.;

        for i in 0..len0 {
            dx[i] = self.dqprim[i];
        }
        for i in 0..len0 {
            dg[i] = self.gradqprim[i] - self.pgradqprim[i];
        }
        for i in 0..len0 {
            for j in 0..len0 {
                Hdx[i] += self.Hintp[i * len0 + j] * dx[j];
            }
        }
        for i in 0..len0 {
            dxHdx += dx[i] * Hdx[i];
        }
        for i in 0..len0 {
            dgtdx += dg[i] * dx[i];
        }

        if dgtdx > 0. {
            if dgtdx < 0.001 {
                dgtdx = 0.001;
            }
            for i in 0..len0 {
                for j in 0..len0 {
                    self.Hintp[i * len0 + j] += dg[i] * dg[j] / dgtdx;
                }
            }
        }
        if dxHdx > 0. {
            if dxHdx < 0.001 {
                dxHdx = 0.001;
            }
            for i in 0..len0 {
                for j in 0..len0 {
                    self.Hintp[i * len0 + j] += -Hdx[i] * Hdx[j] / dxHdx;
                }
            }
        }

        if makeHint != 0 {
            self.Hintp_to_Hint();
        }
    }

    pub fn Hintp_to_Hint(&mut self) {
        let len_icp = self.nbonds + self.nangles + self.ntor;
        let len0 = len_icp + self.nxyzic;
        let len_d = self.nicd0;
        let mut tmp = vec![0.0; (len0 * len0).max(0) as usize];
        mat_times_mat_bt_rect(&mut tmp, &self.Ut, &self.Hintp, len_d, len0, len0);
        mat_times_mat_bt_rect(&mut self.Hint, &tmp, &self.Ut, len_d, len_d, len0);
    }

    pub fn update_bofill(&mut self) {
        let _prof = crate::prof::Timer::new("update_bofill");
        // updates Hint, Hinv using Bofill
        //Maintain BFGS primitive Hessian
        self.update_bfgsp(0);

        let len0 = self.nicd0 as usize;

        let mut dx = vec![0.0; len0];
        let mut dg = vec![0.0; len0];
        let mut Gdx = vec![0.0; len0];
        let mut dgmGdx = vec![0.0; len0];
        let mut dxtdx = 0.;
        let mut dxtdg = 0.;
        let mut dgmGdxtdx = 0.;
        let mut dxtGdx = 0.;

        for i in 0..len0 {
            dx[i] = self.dq0[i];
        }
        for i in 0..len0 {
            dg[i] = self.gradq[i] - self.pgradq[i];
        }
        // G is a copy of Hint
        for i in 0..len0 {
            for j in 0..len0 {
                Gdx[i] += self.Hint[i * len0 + j] * dx[j];
            }
        }
        for j in 0..len0 {
            dgmGdx[j] = dg[j] - Gdx[j];
        }

        //MS
        for j in 0..len0 {
            dgmGdxtdx += dgmGdx[j] * dx[j];
        }
        // Gms[i][j] = dgmGdx[i]*dgmGdx[j]/dgmGdxtdx (computed in the update below)

        //PSB
        for j in 0..len0 {
            dxtdx += dx[j] * dx[j];
        }
        for j in 0..len0 {
            dxtdg += dx[j] * dg[j];
        }
        for j in 0..len0 {
            dxtGdx += dx[j] * Gdx[j];
        }
        let dxtdx2 = dxtdx * dxtdx;
        let xtdgmxtGdx = dxtdg - dxtGdx;

        // for Bofill mixing
        let mut EtE = 0.;
        let mut dxtE = 0.; //E is dgmGdx
        for i in 0..len0 {
            dxtE += dx[i] * dgmGdx[i];
        }
        for i in 0..len0 {
            EtE += dgmGdx[i] * dgmGdx[i];
        }
        let phi = 1. - dxtE * dxtE / (dxtdx * EtE);

        for i in 0..len0 {
            for j in 0..len0 {
                // same operations as the C++'s Gms and Gpsb arrays (0 + ..., then -=)
                let Gms = 0. + dgmGdx[i] * dgmGdx[j] / dgmGdxtdx;
                let mut Gpsb = 0. + (dgmGdx[i] * dx[j] / dxtdx + dx[i] * dgmGdx[j] / dxtdx);
                Gpsb -= xtdgmxtGdx * (dx[i] * dx[j]) / dxtdx2;
                self.Hint[i * len0 + j] += (1. - phi) * Gms + phi * Gpsb;
            }
        }

        self.Hinv[..len0 * len0].copy_from_slice(&self.Hint[..len0 * len0]);
        invert(&mut self.Hinv, len0 as i32);
    }

    pub fn make_Hint(&mut self) {
        let _prof = crate::prof::Timer::new("make_Hint");
        self.newHess = 5;
        let nbonds = self.nbonds as usize;
        let nangles = self.nangles as usize;
        let ntor = self.ntor as usize;
        let size_icp = nbonds + nangles + ntor;
        let size_ic = size_icp + self.nxyzic as usize;
        let len0 = self.nicd0 as usize;

        let mut tmp = vec![0.0; len0 * size_ic];
        let mut Hdiagp = vec![0.0; size_ic];
        for i in 0..nbonds {
            Hdiagp[i] = 0.35 * self.close_bond(i as i32);
        }
        for i in nbonds..nbonds + nangles {
            Hdiagp[i] = 0.2;
        }
        for i in nbonds + nangles..size_icp {
            Hdiagp[i] = 0.035;
        }
        for i in size_icp..size_ic {
            Hdiagp[i] = 1.0;
        }

        for v in self.Hintp[..size_ic * size_ic].iter_mut() {
            *v = 0.;
        }
        for i in 0..size_ic {
            self.Hintp[i * size_ic + i] = Hdiagp[i];
        }

        for i in 0..len0 {
            for k in 0..size_ic {
                tmp[i * size_ic + k] = self.Ut[i * size_ic + k] * Hdiagp[k];
            }
        }

        mat_times_mat_bt_rect(&mut self.Hint, &tmp, &self.Ut, len0 as i32, len0 as i32, size_ic as i32);

        self.Hinv[..len0 * len0].copy_from_slice(&self.Hint[..len0 * len0]);
        invert(&mut self.Hinv, len0 as i32);

        if self.optCG == 0 || self.isTSnode != 0 {
            let mut tmph = self.Hint[..len0 * len0].to_vec();
            let mut eigen = vec![0.0; len0];
            diagonalize(&mut tmph, &mut eigen, len0 as i32);
            crate::gprint!(" initial Hint ev:");
            // mepd fork 29a3e44: fewer than 4 ICs
            for i in 0..4.min(len0) {
                crate::gprint!(" {:.3}", eigen[i]);
            }
            crate::gprint!("\n");
        }
    }

    /// Takes the constraint vector C (primitive basis, length nbonds+nangles+ntor+nxyzic), projects it into the
    /// space of Ut and makes it the last delocalized coordinate (nicd = nicd0-1 active ones).
    ///
    /// Signature change: `C` is `&mut` because the C++ normalizes the caller's array in place, and GString relies
    /// on it (it copies `ictan` into `ictan0` after `opt_constraint(ictan)` and takes dqmag from the copy).
    pub fn opt_constraint(&mut self, C: &mut [f64]) {
        let len_icp = (self.nbonds + self.nangles + self.ntor) as usize;
        let len = len_icp + self.nxyzic as usize;
        let nicd0 = self.nicd0 as usize;

        self.nicd = self.nicd0;
        self.nicd -= 1;

        //take constraint vector, project it out of all Ut
        //orthonormalize vectors
        //last vector becomes C (projection onto space)

        let mut norm = 0.;
        for i in 0..len {
            norm += C[i] * C[i];
        }
        norm = f64::sqrt(norm);
        for j in 0..len {
            C[j] = C[j] / norm;
        }

        let mut dots = vec![0.0; len];
        let mut Cn = vec![0.0; len];
        for i in 0..len {
            for j in 0..len {
                dots[i] += C[j] * self.Ut[i * len + j];
            }
        }

        for i in 0..nicd0 {
            //CPMZ fix? right now subspace projection
            for j in 0..len {
                Cn[j] += dots[i] * self.Ut[i * len + j];
            }
        }

        norm = 0.;
        for i in 0..len {
            norm += Cn[i] * Cn[i];
        }
        norm = f64::sqrt(norm);
        for j in 0..len {
            Cn[j] = Cn[j] / norm;
        }

        for i in 0..len {
            dots[i] = 0.;
        }
        for i in 0..len {
            for j in 0..len {
                dots[i] += Cn[j] * self.Ut[i * len + j];
            }
        }

        for i in 0..nicd0 {
            if i != nicd0 - 1 {
                for j in 0..len {
                    self.Ut[i * len + j] -= dots[i] * Cn[j];
                }
            }

            for k in 0..i {
                let mut dot2 = 0.;
                for j in 0..len {
                    dot2 += self.Ut[i * len + j] * self.Ut[k * len + j];
                }
                for j in 0..len {
                    self.Ut[i * len + j] -= dot2 * self.Ut[k * len + j];
                }
            } // loop k over previously formed vectors

            let mut norm = 0.;
            for j in 0..len {
                norm += self.Ut[i * len + j] * self.Ut[i * len + j];
            }
            norm = f64::sqrt(norm);
            if norm.abs() < 0.00001 {
                norm = 1.;
            }
            if norm.abs() < 0.00001 {
                crate::gprint!(" WARNING: small norm: {:.7} \n", norm);
            }
            for j in 0..len {
                self.Ut[i * len + j] /= norm;
            }
        }

        let nicd = self.nicd as usize;
        self.Ut[nicd * len..nicd * len + len].copy_from_slice(&Cn[..len]);
    }

    /// Writes one frame of opt_b's xyz trajectory (ofstream with fixed, setprecision(6)).
    fn write_xyz_frame(&self, out: &mut String, energy: f64) {
        let _ = writeln!(out, " {}", self.natoms);
        let _ = writeln!(out, " {:.6}", energy);
        for i in 0..self.natoms as usize {
            let _ = writeln!(
                out,
                "  {} {:.6} {:.6} {:.6}",
                self.anames[i],
                self.coords[3 * i],
                self.coords[3 * i + 1],
                self.coords[3 * i + 2]
            );
        }
    }

    /// optimizes the node to the minimum without a constraint
    pub fn opt_b(&mut self, xyzfile_string: &str, nsteps: i32) -> f64 {
        let _prof = crate::prof::Timer::new("opt_b");
        self.printout.clear();
        let mut OPTSTEPS = nsteps;
        let len_icp = (self.nbonds + self.nangles + self.ntor) as usize;
        let len = len_icp + self.nxyzic as usize;
        let N3 = 3 * self.natoms as usize;
        for i in 0..len {
            self.dq0[i] = 0.;
        }

        self.Hintp_to_Hint();

        let mut energyp;
        let mut energyl;
        // C++: gradrmsl is uninitialized when nsteps < 1 (then read at the end); 0 here
        let mut gradrmsl = 0.;
        let mut stepl = 0;
        let mut xyzl = self.coords[..N3].to_vec();

        self.pgradrms = 10000.;
        self.SCALEQN = self.SCALEQN0;
        self.ixflag = 0;
        let mut rflag;
        let mut nrflag = 0;
        self.noptdone = 1;
        self.do_bfgs = 0; //resets at each step
        let mut energy = self.grad1.grads(&self.coords, &mut self.grad, &self.Ut, 1) - self.V0;
        if energy > 1000. {
            pout!(self, "SCF failed \n");
            return 10000.;
        }
        energyp = energy;
        energyl = energy;

        let keep_xyz = file_kept(xyzfile_string);
        let mut xyzfile = String::new();

        pout!(self, "\n");
        let mut n = 0;
        while n < OPTSTEPS {
            pout!(self, " Opt step: {:2} ", n + 1);

            self.bmatp_create();
            self.bmat_create();
            self.grad_to_q();

            if n == 0 {
                gradrmsl = self.gradrms;
            }
            if (self.gradrms < gradrmsl && energy < energyl) || energy < energyl - 5. {
                gradrmsl = self.gradrms;
                energyl = energy;
                stepl = n;
                xyzl.copy_from_slice(&self.coords[..N3]);
            }

            if self.do_bfgs != 0 {
                self.update_bfgsp(1);
            }
            self.save_hess();
            self.do_bfgs = 1;

            if keep_xyz {
                self.write_xyz_frame(&mut xyzfile, energy);
            }

            if self.gradrms < self.OPTTHRESH {
                break;
            }

            self.update_ic_eigen();

            self.nretry = 0;
            rflag = self.ic_to_xyz_opt();
            self.update_ic();

            if rflag != 0 {
                nrflag += 1;
                self.DMAX /= 1.6;
                pout!(self, " updating SCALE ");
                self.update_ic_eigen();
                self.ic_to_xyz_opt();
                self.update_ic();
                self.do_bfgs = 0;
            }

            if self.ixflag > 2 {
                pout!(self, " bc problem, r Ut ");
                self.bmatp_create();
                self.bmatp_to_U();
                self.make_Hint();
                self.do_bfgs = 0;
                self.ixflag = 0;
            }

            pout!(self, " E(M): {:.1} gRMS: {:.4}", energy, self.gradrms);
            if n < OPTSTEPS - 1 {
                self.noptdone += 1;
                energy = self.grad1.grads(&self.coords, &mut self.grad, &self.Ut, 1) - self.V0;
                if energy > 1000. {
                    pout!(self, "SCF failed \n");
                    self.gradrms = 1.;
                    break;
                }
                let dE = energy - energyp;
                energyp = energy;
                if self.dEpre.abs() < 0.05 {
                    self.dEpre = sgn(self.dEpre) * 0.05;
                }
                let ratio = dE / self.dEpre;
                pout!(self, " ratio: {:2.3} ", ratio);
                if dE > 0. && self.isTSnode == 0 {
                    pout!(self, " dE>0, decreasing DMAX ");
                    if self.smag < self.DMAX {
                        self.DMAX = self.smag / 1.5;
                    } else {
                        self.DMAX /= 1.5;
                    }
                    if dE > 2.0 && self.revertOpt != 0 {
                        pout!(self, " resetting structure \n");
                        self.coords[..N3].copy_from_slice(&xyzl);
                        self.bmatp_create();
                        self.bmatp_to_U();
                        self.Hintp_to_Hint();
                        self.do_bfgs = 0;
                        OPTSTEPS += 1;
                        energy = self.grad1.grads(&self.coords, &mut self.grad, &self.Ut, 1) - self.V0;
                    }
                } else if ratio < 0.25 {
                    pout!(self, " decreasing DMAX ");
                    if self.smag < self.DMAX {
                        self.DMAX = self.smag / 1.1;
                    } else {
                        self.DMAX /= 1.2;
                    }
                } else if ratio > 0.75 && ratio < 1.5 && self.smag > self.DMAX && self.gradrms < self.pgradrms * 1.35 {
                    pout!(self, " increasing DMAX ");
                    self.DMAX = self.DMAX * 1.1 + 0.001;
                    if self.DMAX > 0.25 {
                        self.DMAX = 0.25;
                    }
                }
                if self.DMAX < self.DMIN0 {
                    self.DMAX = self.DMIN0;
                }
            }

            self.pgradrms = self.gradrms;
            pout!(self, "\n");
            n += 1;
        } //loop over opt steps
        let _ = nrflag;

        pout!(self, " E(M): {:.1}", energy);
        pout!(self, " final IC grad RMS: {:.4} ", self.gradrms);
        if self.gradrms < self.OPTTHRESH {
            pout!(self, " *");
        }
        pout!(self, "\n");

        if self.gradrms > gradrmsl * 3.0 && energy > energyl && self.revertOpt != 0 {
            if self.DMAX > self.smag {
                self.DMAX = self.smag / 1.5;
            } else {
                self.DMAX /= 1.5;
            }
            pout!(self, "r{}", stepl);
            self.coords[..N3].copy_from_slice(&xyzl);
            energy = energyl;
            self.gradrms = gradrmsl;
            for j in 0..self.nicd0 as usize {
                self.gradq[j] = 0.0;
            }
        }

        if keep_xyz {
            crate::run::write_file(xyzfile_string, &xyzfile);
        }

        energy
    }

    /// The tangent C (primitive basis) projected into the active delocalized space and normalized (opt_c and
    /// opt_eigen_ts: "Creating Tangent Vector in Delocalized coordinates").
    fn tangent_in_U(&self, C: &[f64], len: usize, len0: usize) -> Vec<f64> {
        let mut dots = vec![0.0; len];
        let mut Cn = vec![0.0; len0];
        for i in 0..len {
            for j in 0..len0 {
                dots[i] += self.Ut[i * len0 + j] * C[j];
            }
        }
        for i in 0..len {
            for j in 0..len0 {
                Cn[j] += dots[i] * self.Ut[i * len0 + j];
            }
        }
        let mut norm = 0.;
        for i in 0..len0 {
            norm += Cn[i] * Cn[i];
        }
        norm = f64::sqrt(norm);
        for j in 0..len0 {
            Cn[j] /= norm;
        }
        Cn
    }

    ///Optimizes the node subject to a constraint, nsteps times.
    ///
    /// Signature change: `C` is `&mut` (opt_constraint normalizes it in place, as in the C++).
    pub fn opt_c(&mut self, xyzfile_string: &str, nsteps: i32, C: &mut [f64], C0: &[f64]) -> f64 {
        let _prof = crate::prof::Timer::new("opt_c");
        let _ = (xyzfile_string, C0);
        self.printout.clear();
        self.use_constraint = 0; //use overlap if possible
        if self.isTSnode != 0 {
            self.use_constraint = 1;
            self.opt_constraint(C);
        }
        if self.stage1opt != 0 && self.use_constraint == 0 {
            self.use_constraint = 1;
            self.opt_constraint(C);
        }

        let OPTSTEPS = nsteps;
        let len_icp = (self.nbonds + self.nangles + self.ntor) as usize;
        let len0 = len_icp + self.nxyzic as usize;
        let len = self.nicd0 as usize;
        let N3 = 3 * self.natoms as usize;
        for i in 0..len {
            self.dq0[i] = 0.;
        }

        //Creating Tangent Vector in Delocalized coordinates
        self.bmatp_create();
        self.bmat_create();
        let mut Cn = self.tangent_in_U(C, len, len0);

        self.pgradrms = 10000.;
        self.Hintp_to_Hint();

        let mut energyp;
        //revert to lowest energy found
        let mut energyl;
        // C++: uninitialized when nsteps < 1; 0 here
        let mut gradrmsl = 0.;
        let mut xyzl = self.coords[..N3].to_vec();

        if self.SCALEQN >= self.SCALEQN0 {
            self.SCALEQN /= 1.2;
        }
        if self.SCALEQN < self.SCALEQN0 {
            self.SCALEQN = self.SCALEQN0;
        }
        if self.DMAX < self.DMIN0 {
            self.DMAX = self.DMIN0;
        }

        self.ixflag = 0;
        self.do_bfgs = 0; //resets at each step
        let mut rflag; //did backconvert work?
        let mut nrflag = 0;
        let mut bcp;
        self.noptdone = 1;
        let mut energy = self.grad1.grads(&self.coords, &mut self.grad, &self.Ut, 1) - self.V0;
        energyp = energy;
        energyl = energy;

        pout!(self, "\n");
        for n in 0..OPTSTEPS {
            pout!(self, " Opt step: {:2} ", n + 1);
            //might want to move
            self.bmatp_create();
            self.bmat_create();
            self.grad_to_q();

            if self.use_constraint != 0 {
                pout!(self, " gqc: {:4.3}", self.gradq[self.nicd0 as usize - 1]);
            }

            if self.do_bfgs != 0 {
                self.update_bfgsp(1);
            }
            self.save_hess();
            self.do_bfgs = 1;

            self.update_ic_eigen_h(&mut Cn, None);

            if n == 0 {
                gradrmsl = self.gradrms;
            }
            if (self.gradrms < gradrmsl && energy < energyl) || energy < energyl - 5. {
                gradrmsl = self.gradrms;
                energyl = energy;
                xyzl.copy_from_slice(&self.coords[..N3]);
            }

            self.nretry = 0;
            rflag = self.ic_to_xyz_opt();
            self.update_ic();

            if rflag != 0 {
                nrflag += 1;
                self.DMAX /= 1.6;
                pout!(self, " updating SCALE ");
                self.update_ic_eigen_h(&mut Cn, None);
                rflag = self.ic_to_xyz_opt();
                self.update_ic();
                self.do_bfgs = 0;
            }
            let _ = rflag;
            if nrflag > 4 {
                break;
            }

            if self.ixflag > 2 {
                self.DMAX /= 1.5;
                pout!(self, " bc problem, r Ut ");
                if self.nicd != self.nicd0 {
                    self.bmatp_create();
                    self.bmatp_to_U();
                    self.opt_constraint(C);
                } else {
                    self.bmatp_create();
                    self.bmatp_to_U();
                }
                self.make_Hint();
                self.do_bfgs = 0;
                self.ixflag = 0;
                bcp = 1;
            } else {
                bcp = 0;
            }

            pout!(self, " E(M): {:.2} gRMS: {:.4}", energy, self.gradrms);
            if self.gradrms < self.OPTTHRESH && bcp == 0 {
                pout!(self, " * \n");
                break;
            }
            if n < OPTSTEPS - 1 {
                self.noptdone += 1;
                energy = self.grad1.grads(&self.coords, &mut self.grad, &self.Ut, 1) - self.V0;
                if energy > 1000. {
                    self.gradrms = 1.;
                    break;
                }
                let dE = energy - energyp;
                energyp = energy;
                let ratio = dE / self.dEpre;
                pout!(self, " ratio: {:2.3} ", ratio);
                if dE > 0.001 && self.isTSnode == 0 {
                    pout!(self, " dE>0, decreasing DMAX ");
                    if self.smag < self.DMAX {
                        self.DMAX = self.smag / 1.5;
                    } else {
                        self.DMAX /= 1.5;
                    }
                } else if (ratio < 0.25 || ratio > 1.5) && self.dEpre.abs() > 0.05 {
                    pout!(self, " decreasing DMAX ");
                    if self.smag < self.DMAX {
                        self.DMAX = self.smag / 1.1;
                    } else {
                        self.DMAX /= 1.2;
                    }
                } else if ratio > 0.75 && ratio < 1.25 && self.smag > self.DMAX && self.gradrms < self.pgradrms * 1.35 {
                    pout!(self, " increasing DMAX ");
                    self.DMAX *= 1.1;
                    if self.DMAX > 0.25 {
                        self.DMAX = 0.25;
                    }
                }
                if self.DMAX < self.DMIN0 {
                    self.DMAX = self.DMIN0;
                }
            }
            pout!(self, "\n");
            self.pgradrms = self.gradrms;
        } //loop n over OPTSTEPS

        if (self.gradrms > gradrmsl * 1.75 && self.isTSnode == 0 && self.revertOpt != 0)
            || (self.gradrms > gradrmsl * 3.0 && self.revertOpt != 0)
        {
            if self.DMAX > self.smag {
                self.DMAX = self.smag / 1.5;
            } else {
                self.DMAX /= 1.5;
            }
            pout!(self, "r");
            self.coords[..N3].copy_from_slice(&xyzl);
            energy = energyl;
            self.gradrms = gradrmsl;
            for j in 0..self.nicd0 as usize {
                self.gradq[j] = 0.0;
            }
        } else if self.gradrms > gradrmsl * 1.5 && self.isTSnode == 0 {
            pout!(self, "S");
            if self.DMAX > self.smag {
                self.DMAX = self.smag / 1.25;
            } else {
                self.DMAX /= 1.25;
            }
        }

        energy
    }

    pub fn opt_eigen_ts(&mut self, xyzfile_string: &str, nsteps: i32, C: &[f64], C0: &[f64]) -> f64 {
        let _prof = crate::prof::Timer::new("opt_eigen_ts");
        let _ = (xyzfile_string, C0);
        self.printout.clear();
        self.use_constraint = 0; //use overlap if possible
        let OPTSTEPS = nsteps;
        let len_icp = (self.nbonds + self.nangles + self.ntor) as usize;
        let len0 = len_icp + self.nxyzic as usize;
        let len = self.nicd0 as usize;
        let N3 = 3 * self.natoms as usize;

        //Creating Tangent Vector in Delocalized coordinates
        self.bmatp_create();
        self.bmat_create();
        let Cn = self.tangent_in_U(C, len, len0);

        let mut energyp;
        //revert to lowest energy found
        let mut energyl;
        let mut gradrmsl = 0.;
        let mut gradrms1 = 0.;
        let mut xyzl = self.coords[..N3].to_vec();

        let mut update_hess = 1;
        if self.pgradrms == 10000. {
            update_hess = 0;
        }

        if self.SCALEQN > self.SCALEQN0 {
            self.SCALEQN /= 1.2;
        }
        if self.SCALEQN < self.SCALEQN0 {
            self.SCALEQN = self.SCALEQN0;
        }
        if self.DMAX < self.DMIN0 {
            self.DMAX = self.DMIN0;
        }

        self.ixflag = 0;
        let mut rflag; //did backconvert work?
        let mut nrflag = 0;
        self.noptdone = 1;
        let mut energy = self.grad1.grads(&self.coords, &mut self.grad, &self.Ut, 3) - self.V0;
        if energy > 1000. {
            return 10000.;
        }
        energyp = energy;
        energyl = energy;

        pout!(self, "\n");
        for n in 0..OPTSTEPS {
            pout!(self, " Opt step: {:2} ", n + 1);

            self.grad_to_q();

            if update_hess != 0 {
                self.update_bofill();
            }
            self.save_hess();
            update_hess = 1;

            if n == 0 {
                gradrmsl = self.gradrms;
            }
            if self.gradrms < gradrmsl {
                gradrmsl = self.gradrms;
                energyl = energy;
                xyzl.copy_from_slice(&self.coords[..N3]);
            }

            if self.gradrms < self.OPTTHRESH {
                break;
            }

            self.nretry = 0;
            self.update_ic_eigen_ts(&Cn);
            rflag = self.ic_to_xyz_opt();
            self.update_ic();
            self.bmatp_create();
            self.bmat_create();

            if rflag != 0 {
                nrflag += 1;
                self.DMAX /= 1.5;
                pout!(self, " updating SCALE ");
                self.update_ic();
                update_hess = 0;
            }

            if self.ixflag > 2 {
                self.DMAX /= 1.5;
                pout!(self, " bc problem, r Ut ");
                self.ixflag = 0;
                update_hess = 0;
                self.nneg = 4;
            }

            if self.nneg > 3 && self.useExactH == 0 {
                break;
            }

            if n == 0 {
                gradrms1 = self.gradrms;
            }

            if n < OPTSTEPS - 1 {
                self.noptdone += 1;
                energy = self.grad1.grads(&self.coords, &mut self.grad, &self.Ut, 3) - self.V0;
                if energy > 1000. {
                    self.gradrms = 1.;
                    break;
                }
                let dE = energy - energyp;
                energyp = energy;
                let ratio = dE / self.dEpre;
                pout!(self, " ratio: {:2.3} ", ratio);
                if ratio < 0. && self.dEpre.abs() > 0.05 {
                    pout!(self, " sign problem, decreasing DMAX ");
                    self.DMAX /= 1.35;
                } else if (ratio < 0.75 || ratio > 1.5) && self.dEpre.abs() > 0.05 {
                    pout!(self, " decreasing DMAX ");
                    if self.smag < self.DMAX {
                        self.DMAX = self.smag / 1.1;
                    } else {
                        self.DMAX /= 1.2;
                    }
                } else if ratio > 0.85 && ratio < 1.3 && self.smag > self.DMAX && self.gradrms < self.pgradrms * 1.35 {
                    pout!(self, " increasing DMAX ");
                    self.DMAX *= 1.1;
                    if self.DMAX > 0.15 {
                        self.DMAX = 0.15;
                    }
                }
                pout!(self, " E(M): {:.2} gRMS: {:.4} \n", energy, self.gradrms);
            } //if not last opt step

            self.pgradrms = self.gradrms;
        } // loop over n
        let _ = nrflag;

        pout!(self, " E(M): {:.2}", energy);
        pout!(self, " gRMS: {:.4} ", self.gradrms);
        if self.gradrms < self.OPTTHRESH {
            pout!(self, " *");
        }
        pout!(self, "\n");

        if self.gradrms > gradrms1 * 1.75 {
            //was 1.5
            pout!(self, "S");
            if self.DMAX > self.smag {
                self.DMAX = self.smag / 1.5;
            } else {
                self.DMAX /= 1.5;
            }
        }

        if (self.nneg > 3 && self.useExactH == 0) || self.gradrms >= 1.0 || energy > energyl + 50. {
            pout!(self, "tsr");
            self.coords[..N3].copy_from_slice(&xyzl);
            energy = energyl;
            self.gradrms = gradrmsl;
        }

        energy
    }

    pub fn save_hess(&mut self) {}

    ///Transforms the gradient in Cartesian representation to delocalized internal coordinate representation
    pub fn grad_to_q(&mut self) -> i32 {
        let _prof = crate::prof::Timer::new("grad_to_q");
        let N3 = 3 * self.natoms as usize;
        let len_d = self.nicd0 as usize;
        let len_icp = (self.nbonds + self.nangles + self.ntor) as usize;
        let len0 = len_icp + self.nxyzic as usize;
        let nicd = self.nicd as usize;

        for i in 0..len_d {
            self.pgradq[i] = self.gradq[i];
        }
        for i in 0..len_d {
            self.gradq[i] = 0.0;
        }

        if let Some(frozen) = &self.frozen {
            for i in 0..self.natoms as usize {
                if frozen[i] != 0 {
                    self.grad[3 * i] = 0.;
                    self.grad[3 * i + 1] = 0.;
                    self.grad[3 * i + 2] = 0.;
                }
            }
        }

        if self.grad1.xyz_grad == 1 || self.g_inited == 0 {
            for i in 0..len_d {
                let row = &self.bmatti[i * N3..(i + 1) * N3];
                let mut s = self.gradq[i];
                for j in 0..N3 {
                    s += row[j] * self.grad[j];
                }
                self.gradq[i] = s;
            }
        }
        if self.grad1.xyz_grad == 0 && self.g_inited != 0 {
            for i in 0..len_d {
                self.gradq[i] = self.grad[i];
            }
        }

        self.gradmax = 0.;
        for i in 0..nicd {
            if self.gradmax < self.gradq[i].abs() {
                self.gradmax = self.gradq[i].abs();
            }
        }
        self.gradrms = 0.;
        for i in 0..nicd {
            self.gradrms += self.gradq[i] * self.gradq[i];
        }
        self.gradrms = f64::sqrt(self.gradrms / nicd as f64);

        // for Hessian update
        for i in 0..len0 {
            self.pgradqprim[i] = self.gradqprim[i];
        }
        for i in 0..len0 {
            self.gradqprim[i] = 0.;
        }
        for i in 0..len0 {
            for j in 0..len_d {
                self.gradqprim[i] += self.Ut[j * len0 + i] * self.gradq[j];
            }
        }
        0
    }

    // steepest ascent
    fn walk_up(&mut self) {
        let k = self.nicd0 as usize - 1;
        pout!(self, " gts: {:.4} ", self.gradq[k]);
        let SCALEW = 1.0;
        let SCALE = self.SCALEQN * 1.0;
        self.dq0[k] = self.gradq[k] / SCALE;
        if self.dq0[k].abs() > self.MAXAD / SCALEW {
            self.dq0[k] = sgn(self.dq0[k]) * self.MAXAD / SCALEW;
        }
        self.dEpre += self.dq0[k] * self.gradq[k] * 627.5;
        pout!(self, " predE: {:5.2} ", self.dEpre);
    }

    /// The predicted energy change of the step dq0 (first + second order with Hint of row stride `stride`),
    /// kcal/mol. Same operations as the C++'s dEtmp loops.
    fn predicted_dE(&self, len: usize, stride: usize) -> f64 {
        let mut dEpre = 0.;
        //first order
        for i in 0..len {
            dEpre += self.dq0[i] * self.gradq[i];
        }
        //second order
        for i in 0..len {
            let mut dEtmp = 0.;
            for j in 0..len {
                dEtmp += self.Hint[i * stride + j] * self.dq0[j];
            }
            dEpre += 0.5 * dEtmp * self.dq0[i];
        }
        dEpre * 627.5
    }

    /// dq0 = eigenvectors^T dqe0, each component capped at MAXAD, then the whole step at DMAX (sets smag).
    fn step_from_eigen(&mut self, tmph: &[f64], dqe0: &[f64], len: usize) {
        for i in 0..len {
            self.dq0[i] = 0.;
        }
        for i in 0..len {
            let mut s = self.dq0[i];
            for j in 0..len {
                s += tmph[j * len + i] * dqe0[j];
            }
            self.dq0[i] = s;
        }
        for i in 0..len {
            if self.dq0[i].abs() > self.MAXAD {
                self.dq0[i] = sgn(self.dq0[i]) * self.MAXAD;
            }
        }
        //regulate max overall step
        self.smag = 0.;
        for i in 0..len {
            self.smag += self.dq0[i] * self.dq0[i];
        }
        self.smag = f64::sqrt(self.smag);
    }

    fn update_ic_eigen(&mut self) {
        let _prof = crate::prof::Timer::new("update_ic_eigen");
        self.path_overlap_n = 0;
        self.path_overlap = 0.;
        let len0 = self.nicd0 as usize;
        let len = self.nicd as usize;
        let mut tmph = vec![0.0; len * len];
        let mut eigen = vec![0.0; len];
        let mut gqe = vec![0.0; len];
        let mut dqe0 = vec![0.0; len];
        let mut lambda1;

        let mut SCALE = self.SCALEQN;
        if self.newHess > 0 {
            SCALE = self.SCALEQN * self.newHess as f64;
        }
        if SCALE > 10.0 {
            SCALE = 10.;
        }

        for i in 0..len {
            for j in 0..len {
                tmph[i * len + j] = self.Hint[i * len0 + j];
            }
        }
        diagonalize(&mut tmph, &mut eigen, len as i32);

        // C++: eigen[0] with len 0 reads past the array; 0 here
        let leig = if len > 0 { eigen[0] } else { 0. };
        if leig < 0. {
            lambda1 = -leig + 0.015;
        } else {
            lambda1 = 0.005;
        }
        if lambda1.abs() < 0.005 {
            lambda1 = 0.005;
        }

        for i in 0..len {
            for j in 0..len {
                gqe[i] += tmph[i * len + j] * self.gradq[j];
            }
        }
        for i in 0..len {
            dqe0[i] = -gqe[i] / (eigen[i] + lambda1) / SCALE;
        }
        for i in 0..len {
            if dqe0[i].abs() > self.MAXAD {
                dqe0[i] = sgn(dqe0[i]) * self.MAXAD;
            }
        }

        //convert grad to new basis
        //take step uphill on first vector
        //downhill elsewhere
        //convert back to q
        self.step_from_eigen(&tmph, &dqe0, len);
        pout!(self, " ss: {:.3} (DMAX: {:.3})", self.smag, self.DMAX);
        if self.smag > self.DMAX {
            for i in 0..len {
                self.dq0[i] = self.dq0[i] * self.DMAX / self.smag;
            }
        }

        //Compute predicted change in energy
        self.dEpre = self.predicted_dE(len, len0);
        if self.isTSnode == 0 {
            pout!(self, " predE: {:5.2} ", self.dEpre);
        }
    }

    /// `update_ic_eigen_h(Cn, Dn)`. `Cn` is changed in place when the overlap is small (opt_constraint normalizes
    /// it), as in the C++. `Dn` None means Dn is Cn (opt_c passes `(Cn, Cn)`).
    fn update_ic_eigen_h(&mut self, Cn: &mut [f64], Dn: Option<&[f64]>) {
        let _prof = crate::prof::Timer::new("update_ic_eigen_h");
        if self.use_constraint != 0 {
            self.update_ic_eigen();
            if self.isTSnode != 0 {
                self.walk_up();
            }
            return;
        }

        let len = self.nicd0 as usize;
        let len_icp = (self.nbonds + self.nangles + self.ntor) as usize;
        let len0 = len_icp + self.nxyzic as usize;
        let mut tmph = vec![0.0; len * len];
        let mut eigen = vec![0.0; len];
        let mut gqe = vec![0.0; len];
        let mut dqe0 = vec![0.0; len];
        let mut lambda1;

        let mut SCALE = self.SCALEQN;
        if self.newHess > 0 {
            SCALE = self.SCALEQN * self.newHess as f64;
        }
        if SCALE > 10.0 {
            SCALE = 10.;
        }

        tmph.copy_from_slice(&self.Hint[..len * len]);
        diagonalize(&mut tmph, &mut eigen, len as i32);

        self.nneg = 0;
        for i in 0..len {
            if eigen[i] < -0.01 {
                self.nneg += 1;
            }
        }

        //Overlap metric
        let mut Cd = vec![0.0; len0];
        let mut overlap = vec![0.0; len];
        for n in 0..len {
            for v in Cd.iter_mut() {
                *v = 0.;
            }
            for i in 0..len {
                for j in 0..len0 {
                    Cd[j] += tmph[n * len + i] * self.Ut[i * len0 + j];
                }
            }
            for j in 0..len0 {
                overlap[n] += Cd[j] * Cn[j];
            }
        }

        let mut maxol = 0.;
        let mut maxoln = 0usize;
        for n in 0..len {
            if overlap[n].abs() > maxol {
                maxol = overlap[n].abs();
                maxoln = n;
            }
        }
        self.path_overlap = maxol;
        self.path_overlap_n = maxoln as i32;
        pout!(self, " t/ol: {}", maxoln);
        pout!(self, " ({:3.2})", maxol);

        //if overlap is small, use Cn constraint
        if maxol < 0.75 || self.gradrms > self.OPTTHRESH * 20. {
            //was 10.
            self.opt_constraint(Cn);
            self.bmatp_create();
            self.bmat_create();
            self.Hintp_to_Hint();
            //must get gradient again for KNNR
            if self.grad1.xyz_grad == 0 {
                let _energy = self.grad1.grads(&self.coords, &mut self.grad, &self.Ut, 1) - self.V0;
            }
            self.grad_to_q();
            self.use_constraint = 1;
            self.update_ic_eigen();
            if self.isTSnode != 0 {
                self.walk_up();
            }
            return;
        }

        // C++: eigen[1] is past the array for one coordinate; eigen[0] here
        let mut leig = if len > 1 { eigen[1] } else { eigen[0] };
        if maxoln != 0 {
            leig = eigen[0];
        }
        if leig < 0.0 {
            lambda1 = -leig + 0.015;
        } else {
            lambda1 = 0.005;
        }
        if lambda1.abs() < 0.005 {
            lambda1 = 0.005;
        }

        for i in 0..len {
            for j in 0..len {
                gqe[i] += tmph[i * len + j] * self.gradq[j];
            }
        }

        //fixed along max overlap direction
        if self.isTSnode == 0 {
            dqe0[maxoln] = 0.;
        } else {
            dqe0[maxoln] = gqe[maxoln] / (eigen[maxoln].abs() + lambda1) / SCALE;
            self.path_overlap_e_g = gqe[maxoln];
            pout!(self, " gtse: {:.4} ", gqe[maxoln]);
        }
        for i in 0..len {
            if i != maxoln {
                dqe0[i] = -gqe[i] / (eigen[i].abs() + lambda1) / SCALE;
            }
        }

        //default move is "forward"
        if self.ridge == 2 {
            crate::gprint!(" 1st ridge step \n");
            //negative -0.15 allowed TS finding at Silane
            if maxoln == 0 {
                dqe0[1] = -0.15;
            } else {
                dqe0[0] = -0.15;
            }
        }

        //first step move along
        if self.ridge > 2 {
            let Dn: &[f64] = match Dn {
                Some(d) => d,
                None => &*Cn,
            };
            let mut maxold = 0.;
            let mut maxolds = 0.;
            let mut maxolnd = 0usize;
            let mut overlapd = vec![0.0; len];
            for n in 0..len {
                for v in Cd.iter_mut() {
                    *v = 0.;
                }
                for i in 0..len {
                    for j in 0..len0 {
                        Cd[j] += tmph[n * len + i] * self.Ut[i * len0 + j];
                    }
                }
                for j in 0..len0 {
                    overlapd[n] += Cd[j] * Dn[j];
                }
            }
            for n in 0..len {
                if overlapd[n].abs() > maxold && n != maxoln {
                    maxold = overlapd[n].abs();
                    maxolds = overlapd[n];
                    maxolnd = n;
                }
            }
            if self.ridge == 3 {
                dqe0[maxolnd] = sgn(maxolds) * 0.15;
            } else if self.ridge == 4 {
                dqe0[maxolnd] = 0.;
            }
            pout!(self, " max r/ol: {}", maxolnd);
            pout!(self, " ({:3.2})", maxold);
            pout!(self, " gtser: {:.4} ", gqe[maxolnd]);
            if maxolds * gqe[maxolnd] > 0. {
                pout!(self, " sign+");
            } else {
                pout!(self, " sign-");
            }
        } //if climbing the ridge

        //convert grad to new basis
        //take step uphill on first vector
        //downhill elsewhere
        //convert back to q
        self.step_from_eigen(&tmph, &dqe0, len);
        pout!(self, " ss: {:.3} ({:.3})", self.smag, self.DMAX);
        if self.smag > self.DMAX {
            for i in 0..len {
                self.dq0[i] = self.dq0[i] * self.DMAX / self.smag;
            }
        }

        //Compute predicted change in energy
        self.dEpre = self.predicted_dE(len, len);
        pout!(self, " predE: {:5.2} ", self.dEpre);

        //adjust gradrms to account for eigenvector constraint
        let nicd0 = self.nicd0 as f64;
        self.gradrms = self.gradrms * self.gradrms * nicd0 - gqe[maxoln] * gqe[maxoln];
        self.gradrms = f64::sqrt(self.gradrms / nicd0);

        pout!(self, " Hint ev:");
        // C++: prints eigen[0..2] even for one coordinate
        for i in 0..2.min(len) {
            pout!(self, " {:.3}", eigen[i]);
        }
    }

    fn update_ic_eigen_ts(&mut self, Cn: &[f64]) {
        let _prof = crate::prof::Timer::new("update_ic_eigen_ts");
        if self.use_constraint != 0 {
            self.update_ic_eigen();
            if self.isTSnode != 0 {
                self.walk_up();
            }
            return;
        }

        let len = self.nicd as usize;
        let len_icp = (self.nbonds + self.nangles + self.ntor) as usize;
        let len0 = len_icp + self.nxyzic as usize;
        let mut tmph = vec![0.0; len * len];
        let mut eigen = vec![0.0; len];
        let mut gqe = vec![0.0; len];
        let mut dqe0 = vec![0.0; len];
        let mut lambda0;
        let mut lambda1;

        let mut SCALE = self.SCALEQN;
        if self.newHess > 0 {
            SCALE = self.SCALEQN * self.newHess as f64;
        }
        if SCALE > 10.0 {
            SCALE = 10.;
        }
        pout!(self, " S: {:.1} ", SCALE);

        // C++: row stride len (= nicd), as written
        tmph.copy_from_slice(&self.Hint[..len * len]);
        diagonalize(&mut tmph, &mut eigen, len as i32);

        //Overlap metric
        let mut Cd = vec![0.0; len0];
        let mut overlap = vec![0.0; len];
        pout!(self, " ol:");
        // mepd fork 29a3e44: overlap[] has len entries (3 for triatomics)
        for n in 0..4.min(len) {
            for v in Cd.iter_mut() {
                *v = 0.;
            }
            for i in 0..len {
                for j in 0..len0 {
                    Cd[j] += tmph[n * len + i] * self.Ut[i * len0 + j];
                }
            }
            for j in 0..len0 {
                overlap[n] += Cd[j] * Cn[j];
            }
            pout!(self, " {:.2}", overlap[n].abs());
        }
        pout!(self, "\n");

        let mut maxol = 0.;
        let mut maxoln = 0usize;
        for n in 0..len {
            if overlap[n].abs() > maxol {
                maxol = overlap[n].abs();
                maxoln = n;
            }
        }
        self.path_overlap = maxol;
        self.path_overlap_n = maxoln as i32;
        pout!(self, " max ol: {}", maxoln);

        self.nneg = 0;
        pout!(self, " (f{})", maxoln);
        if maxol < 0.5 && self.isDavid == 0 {
            self.nneg = 4; //trigger Hessian reset
        }
        if maxol < 0.45 && self.isDavid != 0 {
            self.nneg = 4; //trigger Hessian reset
        }
        for i in 0..len {
            if eigen[i] < -0.01 || (self.useExactH != 0 && eigen[i] < 0.) {
                self.nneg += 1;
            }
        }

        //if overlap is small, use Cn constraint
        if maxol < 0.35 && self.isDavid == 0 && self.useExactH == 0 {
            self.nneg = 4;
            return;
            // (the C++ has an unreachable opt_constraint branch after this return)
        }

        // C++: eigen[1] is past the array for one coordinate; eigen[0] here
        let mut leig = if len > 1 { eigen[1] } else { eigen[0] };
        if maxoln != 0 {
            leig = eigen[0];
        }
        lambda0 = 0.;
        if leig < 0.0 && maxoln == 0 {
            lambda1 = -leig;
        } else {
            lambda1 = 0.01;
        }
        if f64::abs(lambda0) < 0.0025 {
            lambda0 = 0.0025;
        }
        if lambda1.abs() < 0.005 {
            lambda1 = 0.005;
        }

        for i in 0..len {
            for j in 0..len {
                gqe[i] += tmph[i * len + j] * self.gradq[j];
            }
        }

        dqe0[maxoln] = gqe[maxoln] / (eigen[maxoln].abs() + lambda0) / SCALE;
        for i in 0..len {
            if i != maxoln {
                dqe0[i] = -gqe[i] / (eigen[i].abs() + lambda1) / SCALE;
            }
        }

        let negstep = 0.00005;
        if self.useExactH != 0 {
            // C++: nneg can exceed len (it starts at 4 on a small overlap); stop at len here
            for i in 0..(self.nneg.max(0) as usize).min(len) {
                if dqe0[i].abs() < negstep && i != maxoln {
                    crate::gprint!(" dqe0: {:8.5}-->{:8.5} \n", dqe0[i], sgn(dqe0[i]) * negstep);
                    dqe0[i] = sgn(dqe0[i]) * negstep;
                }
            }
        }

        //convert grad to new basis
        //take step uphill on first vector
        //downhill elsewhere
        //convert back to q
        self.step_from_eigen(&tmph, &dqe0, len);
        pout!(self, " ss: {:.3} (DMAX: {:.3})", self.smag, self.DMAX);
        if self.smag > self.DMAX {
            for i in 0..len {
                self.dq0[i] = self.dq0[i] * self.DMAX / self.smag;
            }
        }

        //Compute predicted change in energy
        self.dEpre = self.predicted_dE(len, len);
        pout!(self, " predE: {:5.2} ", self.dEpre);

        pout!(self, " Hint ev:");
        // mepd fork 29a3e44: fewer than 4 ICs
        for i in 0..4.min(len) {
            pout!(self, " {:.3}", eigen[i]);
        }
    }

    /// xyzd = B^-1^T dq (the C++ forms btit = trans(bmatti) first; same products and sums), frozen atoms zeroed.
    fn bt_step(&self, xyzd: &mut [f64], dq: &[f64], N3: usize, len: usize) {
        for i in 0..N3 {
            let mut s = 0.;
            for j in 0..len {
                s += self.bmatti[j * N3 + i] * dq[j];
            }
            xyzd[i] = s;
        }
        if let Some(frozen) = &self.frozen {
            for i in 0..self.natoms as usize {
                if frozen[i] != 0 {
                    xyzd[3 * i] = 0.;
                    xyzd[3 * i + 1] = 0.;
                    xyzd[3 * i + 2] = 0.;
                }
            }
        }
    }

    pub fn ic_to_xyz(&mut self) -> i32 {
        let _prof = crate::prof::Timer::new("ic_to_xyz");
        const MAX_STEPS: usize = 10; //was 6
        let mut success = 1;
        let N3 = 3 * self.natoms as usize;
        let len = self.nicd0 as usize;

        let mut xyzall = vec![0.0; (MAX_STEPS + 2) * N3];
        let mut magall = vec![100.0f64; MAX_STEPS + 2];
        let mut xyz1 = vec![0.0; N3];
        let mut xyzd = vec![0.0; N3];
        let mut dq = vec![0.0; len];
        let mut qn = vec![0.0; len]; //target IC values

        xyzall[..N3].copy_from_slice(&self.coords[..N3]);

        self.update_ic();
        self.bmatp_create();
        self.bmat_create();

        for i in 0..len {
            dq[i] = self.dq0[i];
        }
        for i in 0..len {
            qn[i] = self.q[i] + dq[i];
        }

        let mut mag = 0.;
        let mut magp = 100.;
        let mut SCALEBT = 1.5;
        for n in 0..MAX_STEPS {
            self.bt_step(&mut xyzd, &dq, N3, len);
            mag = 0.;
            for i in 0..N3 {
                mag += xyzd[i] * xyzd[i];
            }
            for i in 0..N3 {
                xyz1[i] = self.coords[i] + xyzd[i] / SCALEBT;
            }
            xyzall[(n + 1) * N3..(n + 2) * N3].copy_from_slice(&xyz1);
            magall[n] = mag;
            if mag > magp {
                SCALEBT *= 1.5;
            }
            magp = mag;
            self.coords[..N3].copy_from_slice(&xyz1);
            self.update_ic();
            self.bmatp_create();
            self.bmat_create();
            for i in 0..len {
                dq[i] = qn[i] - self.q[i];
            }
            if mag < 0.00005 {
                break;
            }
        }

        let MAXMAG = 0.025 * self.natoms as f64;
        if f64::sqrt(mag) > MAXMAG {
            self.ixflag += 1;
            let mut maglow = 100.;
            let mut nlow: i32 = -1;
            for n in 0..MAX_STEPS + 2 {
                if magall[n] < maglow {
                    nlow = n as i32 + 1;
                    maglow = magall[n];
                }
            }
            // C++: nlow is -1 when no step is below 100 (only possible to then pass maglow<MAXMAG past 4000
            // atoms); the else branch is taken then
            if maglow < MAXMAG && nlow >= 0 {
                let nl = nlow as usize;
                self.coords[..N3].copy_from_slice(&xyzall[nl * N3..(nl + 1) * N3]);
                crate::gprint!("W({:6.5}/{})", maglow, nlow);
            } else {
                self.coords[..N3].copy_from_slice(&xyzall[..N3]);
                crate::gprint!("Wf({:6.5}/{})", maglow, nlow);
                success = 0;
            }
        } else if self.ixflag > 0 {
            self.ixflag = 0;
        }

        success
    }

    /// The C++ calls itself again after a halved step ("Wr"); that tail call is the loop here.
    pub fn ic_to_xyz_opt(&mut self) -> i32 {
        let _prof = crate::prof::Timer::new("ic_to_xyz_opt");
        const MAX_STEPS: usize = 8; //was 6
        let N3 = 3 * self.natoms as usize;
        let len = self.nicd0 as usize;
        let nbonds = self.nbonds as usize;
        let nangles = self.nangles as usize;
        let ntor = self.ntor as usize;
        let len_icp = nbonds + nangles + ntor;

        let mut xyzall = vec![0.0; (MAX_STEPS + 2) * N3];
        let mut magall = vec![0.0f64; MAX_STEPS + 2];
        let mut xyz1 = vec![0.0; N3];
        let mut xyzp = vec![0.0; N3];
        let mut xyzd = vec![0.0; N3];
        let mut dq = vec![0.0; len];
        let mut qn = vec![0.0; len]; //target IC values
        let mut qprim = vec![0.0; len_icp + self.nxyzic as usize + 1];

        loop {
            let mut rflag = 0;
            let mut retry = 0;
            for v in magall.iter_mut() {
                *v = 100.;
            }

            self.update_ic();

            for i in 0..nbonds {
                qprim[i] = self.bondd[i];
            }
            for i in 0..nangles {
                qprim[nbonds + i] = self.anglev[i];
            }
            for i in 0..ntor {
                qprim[nbonds + nangles + i] = self.torv[i];
            }
            let mut cxyzic = 0usize;
            if self.use_xyz == 2 {
                for i in 0..self.natoms as usize {
                    if self.xyzic[i] != 0 {
                        for k in 0..3 {
                            qprim[len_icp + cxyzic] = self.coords[3 * i + k];
                            cxyzic += 1;
                        }
                    }
                }
            }

            xyzall[..N3].copy_from_slice(&self.coords[..N3]);

            for i in 0..len {
                dq[i] = self.dq0[i];
            }
            for i in 0..len {
                qn[i] = self.q[i] + dq[i];
            }

            let mut mag = 0.;
            let mut dqmag;
            let mut dqmagp = 100.;
            let mut SCALEBT = 1.5;
            for n in 0..MAX_STEPS {
                self.bt_step(&mut xyzd, &dq, N3, len);
                for i in 0..N3 {
                    xyz1[i] = self.coords[i] + xyzd[i] / SCALEBT;
                }
                mag = 0.;
                for i in 0..N3 {
                    mag += xyzd[i] * xyzd[i];
                }
                xyzall[(n + 1) * N3..(n + 2) * N3].copy_from_slice(&xyz1);
                magall[n] = mag;

                xyzp.copy_from_slice(&self.coords[..N3]);
                self.coords[..N3].copy_from_slice(&xyz1);
                self.update_ic();
                self.bmatp_create();
                self.bmat_create();
                for i in 0..len {
                    dq[i] = qn[i] - self.q[i];
                }
                dqmag = 0.;
                for i in 0..len {
                    dqmag += dq[i] * dq[i];
                }
                dqmag = f64::sqrt(dqmag);
                if dqmag < 0.0001 {
                    break;
                }

                if dqmag > dqmagp * 10. {
                    crate::gprint!("Q{}", n);
                    SCALEBT *= 2.0;
                    self.coords[..N3].copy_from_slice(&xyzp);
                    self.update_ic();
                    self.bmatp_create();
                    self.bmat_create();
                    for i in 0..len {
                        dq[i] = qn[i] - self.q[i];
                    }
                }
                dqmagp = dqmag;
                if mag < 0.00005 {
                    break;
                }
            } //loop over back convert

            let MAXMAG = 0.025 * self.natoms as f64;
            if f64::sqrt(mag) > MAXMAG {
                self.ixflag += 1;
                let mut maglow = 100.;
                let mut nlow: i32 = -1;
                for n in 0..MAX_STEPS + 2 {
                    if magall[n] < maglow {
                        nlow = n as i32 + 1;
                        maglow = magall[n];
                    }
                }
                // C++: nlow -1 is only reachable past 4000 atoms; the else branch is taken then
                if maglow < MAXMAG && nlow >= 0 {
                    let nl = nlow as usize;
                    self.coords[..N3].copy_from_slice(&xyzall[nl * N3..(nl + 1) * N3]);
                    crate::gprint!("Wb({:6.5}/{})", maglow, nlow);
                } else {
                    self.coords[..N3].copy_from_slice(&xyzall[..N3]);
                    // mepd fork 2cbd284: the retry starts from these coordinates, so its q and B inverse must be
                    // theirs, not the failed step's (stale ones compound over retries until they overflow to NaN)
                    self.update_ic();
                    self.bmatp_create();
                    self.bmat_create();
                    rflag = 1;
                    crate::gprint!("Wr({:6.5}/{})", maglow, nlow);
                    for i in 0..self.nicd as usize {
                        self.dq0[i] /= 2.0;
                    }
                    retry = 1;
                    let old = self.nretry;
                    self.nretry += 1;
                    if old > 100 {
                        retry = 0;
                    }
                }
            } else if self.ixflag > 0 {
                self.ixflag = 0;
            }

            if retry == 0 {
                self.update_ic();
                for i in 0..nbonds {
                    self.dqprim[i] = self.bondd[i] - qprim[i];
                }
                for i in 0..nangles {
                    self.dqprim[nbonds + i] = (self.anglev[i] - qprim[nbonds + i]) * 3.1415926 / 180.;
                }
                for i in 0..ntor {
                    let torfix1;
                    let tordiff = qprim[nbonds + nangles + i] - self.torv[i];
                    if tordiff > 180. {
                        torfix1 = -360.;
                    } else if tordiff < -180. {
                        torfix1 = 360.;
                    } else {
                        torfix1 = 0.;
                    }
                    self.dqprim[nbonds + nangles + i] = (tordiff + torfix1) * 3.1415926 / 180.;
                }
                let mut cxyzic = 0usize;
                if self.use_xyz == 2 {
                    for i in 0..self.natoms as usize {
                        if self.xyzic[i] != 0 {
                            // C++: `dqprim[len_icp+cxyzic++] = coords[..] - qprim[len_icp+cxyzic]` (unsequenced
                            // before C++17; C++17 evaluates the right side first): both indices are the old cxyzic
                            for k in 0..3 {
                                self.dqprim[len_icp + cxyzic] = self.coords[3 * i + k] - qprim[len_icp + cxyzic];
                                cxyzic += 1;
                            }
                        }
                    }
                }
                return rflag;
            }
            // retry: ic_to_xyz_opt() again
        }
    }

    pub fn read_hessxyz(&mut self, filename: &str, write: i32) {
        let _ = write;
        crate::gprint!(" reading in Hxyz from file \n");
        let len_icp = (self.nbonds + self.nangles + self.ntor) as usize;
        let len = len_icp + self.nxyzic as usize;
        let len_d = self.nicd0 as usize;
        let len0 = self.nicd0 as usize;
        let N3 = 3 * self.natoms as usize;
        let mut size = len;
        if N3 > size {
            size = N3;
        }

        let text = match crate::run::read_file(filename) {
            Some(t) => t,
            None => {
                crate::gprint!(" Error opening Hess file: {}\n", filename);
                crate::run::gsm_exit(-1, &format!("Error opening Hess file: {}", filename));
            }
        };
        let mut Hxyz = vec![0.0; N3 * N3];
        let mut lines = text.lines();
        let mut found = 0;
        for line in lines.by_ref() {
            if line.contains("Hessian of the SCF Energy") {
                found = 1;
                break;
            }
        }
        if found == 0 {
            crate::gprint!(" couldn't find Hessian! \n");
            crate::run::gsm_exit(1, "couldn't find Hessian");
        }
        let mut nf = 0usize;
        let mut lines = lines.peekable();
        while lines.peek().is_some() && found != 0 {
            nf += 1;
            let _ = lines.next(); // column header
            for j in 0..N3 {
                // getline at the end of the file gives an empty line
                let line = lines.next().unwrap_or("");
                let toks = hess_tokens(line);
                for k in 1..toks.len() {
                    let col = 6 * (nf - 1) + k - 1;
                    // C++: writes past row j (or the array) for lines with more than 6 values; skipped here
                    if col < N3 {
                        Hxyz[N3 * j + col] = atof(toks[k]);
                    }
                }
            }
            if nf * 6 >= N3 {
                break;
            }
        } // while !eof

        self.make_Hint();

        //now converting Hxyz to Hint
        let mut tmp = vec![0.0; size * size];
        for i in 0..len_d {
            for j in 0..N3 {
                for k in 0..N3 {
                    tmp[i * N3 + k] += self.bmatti[i * N3 + j] * Hxyz[j * N3 + k];
                }
            }
        }
        for i in 0..len_d * len_d {
            self.Hint[i] = 0.;
        }
        for i in 0..len_d {
            for j in 0..N3 {
                for k in 0..len_d {
                    self.Hint[i * len_d + k] += tmp[i * N3 + j] * self.bmatti[k * N3 + j];
                }
            }
        }

        //update Hintp with Hint
        for v in tmp.iter_mut() {
            *v = 0.;
        }
        for i in 0..len {
            for j in 0..len_d {
                for k in 0..len_d {
                    tmp[i * len_d + k] += self.Ut[j * len + i] * self.Hint[j * len_d + k];
                }
            }
        }
        for i in 0..len * len {
            self.Hintp[i] = 0.;
        }
        for i in 0..len {
            for j in 0..len {
                for k in 0..len_d {
                    self.Hintp[i * len + j] += tmp[i * len_d + k] * self.Ut[k * len + j];
                }
            }
        }

        if N3 < 50 {
            crate::gprint!(" found Hxyz: \n");
            for i in 0..N3 {
                for j in 0..N3 {
                    crate::gprint!(" {:6.3}", Hxyz[N3 * i + j]);
                }
                crate::gprint!("\n");
            }
            crate::gprint!("\n");
        }

        let mut tmph = self.Hint[..len0 * len0].to_vec();
        let mut eigen = vec![0.0; len0];
        diagonalize(&mut tmph, &mut eigen, len0 as i32);
        crate::gprint!(" initial (read-in) Hint ev:");
        for i in 0..len0 {
            crate::gprint!(" {:.3}", eigen[i]);
        }
        crate::gprint!("\n");
    }
}

/// StringTools::cleanstring + tokenize(line, " \t"): leading " \t,.;" and a '#' comment removed, then split.
fn hess_tokens(line: &str) -> Vec<&str> {
    let line = match line.find('#') {
        Some(p) => &line[..p],
        None => line,
    };
    let line = line.trim_start_matches(|c: char| " \t,.;".contains(c));
    line.split(|c| c == ' ' || c == '\t').filter(|s| !s.is_empty()).collect()
}

/// atof: the longest leading number, 0 if none.
fn atof(s: &str) -> f64 {
    let s = s.trim_start();
    let b = s.as_bytes();
    let mut end = 0;
    let mut best = 0.0;
    while end < b.len() {
        end += 1;
        if let Ok(v) = s[..end].parse::<f64>() {
            best = v;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::{run_in, Engine, EvalResult, RunCtx};
    use std::collections::HashMap;
    use std::sync::Arc;

    /// An ICoord with hand-set primitives, allocated as GString does (bmat_alloc).
    fn mol(anums: &[i32], xyz: &[f64], bonds: &[[i32; 2]], angles: &[[i32; 3]], tors: &[[i32; 4]]) -> ICoord {
        let mut ic = ICoord::default();
        ic.natoms = anums.len() as i32;
        ic.anumbers = anums.to_vec();
        ic.anames = anums
            .iter()
            .map(|&a| match a {
                1 => "H",
                6 => "C",
                7 => "N",
                8 => "O",
                _ => "X",
            }
            .to_string())
            .collect();
        ic.coords = xyz.to_vec();
        ic.grad = vec![0.0; xyz.len()];
        ic.bonds = bonds.to_vec();
        ic.nbonds = bonds.len() as i32;
        ic.angles = angles.to_vec();
        ic.nangles = angles.len() as i32;
        ic.torsions = tors.to_vec();
        ic.ntor = tors.len() as i32;
        ic.max_bonds = ic.nbonds + 10;
        ic.max_angles = ic.nangles + 10;
        ic.max_torsions = ic.ntor + 10;
        ic.bondd = vec![0.0; ic.max_bonds as usize];
        ic.anglev = vec![0.0; ic.max_angles as usize];
        ic.torv = vec![0.0; ic.max_torsions as usize];
        ic.bmat_alloc();
        ic.update_ic();
        ic
    }

    /// H2O2 (twisted, ~115 degree torsion): O O H H; 3 bonds, 2 angles, 1 torsion = 3N-6.
    fn h2o2() -> ICoord {
        let xyz = [0.0, 0.0, 0.0, 1.45, 0.0, 0.0, -0.17, 0.95, 0.0, 1.62, -0.401, 0.861];
        mol(&[8, 8, 1, 1], &xyz, &[[0, 1], [0, 2], [1, 3]], &[[2, 0, 1], [0, 1, 3]], &[[2, 0, 1, 3]])
    }

    /// A bent 5-atom chain C C O H with an H on the first C (redundant set: 4 bonds, 4 angles, 3 torsions).
    fn chain5() -> ICoord {
        let xyz = [
            0.0, 0.0, 0.0, //
            1.52, 0.05, 0.0, //
            2.05, 1.40, 0.20, //
            2.98, 1.45, -0.62, //
            -0.35, -0.2, 1.01,
        ];
        mol(
            &[6, 6, 8, 1, 1],
            &xyz,
            &[[0, 1], [1, 2], [2, 3], [0, 4]],
            &[[0, 1, 2], [1, 2, 3], [4, 0, 1], [4, 0, 2]],
            &[[0, 1, 2, 3], [4, 0, 1, 2], [4, 0, 2, 3]],
        )
    }

    fn prim_values(ic: &ICoord) -> Vec<f64> {
        let mut v = Vec::new();
        for b in &ic.bonds[..ic.nbonds as usize] {
            v.push(ic.distance(b[0], b[1]));
        }
        for a in &ic.angles[..ic.nangles as usize] {
            v.push(ic.angle_val(a[0], a[1], a[2]) * 3.14159 / 180.);
        }
        for t in &ic.torsions[..ic.ntor as usize] {
            v.push(ic.torsion_val(t[0], t[1], t[2], t[3]) * 3.14159 / 180.);
        }
        v
    }

    #[test]
    fn bmatp_matches_finite_differences() {
        for mut ic in [h2o2(), chain5()] {
            ic.bmatp_create();
            let n3 = 3 * ic.natoms as usize;
            let np = (ic.nbonds + ic.nangles + ic.ntor) as usize;
            let h = 1e-5;
            let mut maxerr: f64 = 0.0;
            for x in 0..n3 {
                let x0 = ic.coords[x];
                ic.coords[x] = x0 + h;
                let vp = prim_values(&ic);
                ic.coords[x] = x0 - h;
                let vm = prim_values(&ic);
                ic.coords[x] = x0;
                for p in 0..np {
                    let fd = (vp[p] - vm[p]) / (2. * h);
                    let an = ic.bmatp[p * n3 + x];
                    maxerr = maxerr.max((fd - an).abs());
                    assert!((fd - an).abs() < 1e-6, "prim {p} coord {x}: analytic {an} fd {fd}");
                }
            }
            eprintln!("natoms {} max |B - FD| = {:e}", ic.natoms, maxerr);
        }
    }

    #[test]
    fn delocalized_round_trip() {
        let ctx = RunCtx::new(Arc::new(Springs::new(&h2o2())), HashMap::new(), true);
        let mut out = Vec::new();
        let r = run_in(&ctx, || {
            for mut ic in [h2o2(), chain5()] {
                ic.bmatp_create();
                ic.bmatp_to_U();
                ic.bmat_create();
                let nicd = ic.nicd0 as usize;
                let n3 = 3 * ic.natoms as usize;
                // Ut rows orthonormal
                let len = (ic.nbonds + ic.nangles + ic.ntor) as usize;
                for a in 0..nicd {
                    for b in 0..nicd {
                        let d: f64 = (0..len).map(|j| ic.Ut[a * len + j] * ic.Ut[b * len + j]).sum();
                        let e = if a == b { 1.0 } else { 0.0 };
                        assert!((d - e).abs() < 1e-10);
                    }
                }
                // bmatti is a right inverse: B * bmatti^T = I
                for a in 0..nicd {
                    for b in 0..nicd {
                        let d: f64 = (0..n3).map(|j| ic.bmat[a * n3 + j] * ic.bmatti[b * n3 + j]).sum();
                        let e = if a == b { 1.0 } else { 0.0 };
                        assert!((d - e).abs() < 1e-9, "B Binv^T [{a}][{b}] = {d}");
                    }
                }
                let q0: Vec<f64> = ic.q[..nicd].to_vec();
                let dq: Vec<f64> = (0..nicd).map(|i| 0.08 * ((i as f64 * 1.7).sin() + 0.3)).collect();
                // ic_to_xyz (string growth) and ic_to_xyz_opt (optimizer steps)
                for which in 0..2 {
                    let save = ic.coords.clone();
                    ic.dq0[..nicd].copy_from_slice(&dq);
                    ic.ixflag = 0;
                    if which == 0 {
                        assert_eq!(ic.ic_to_xyz(), 1);
                    } else {
                        ic.nretry = 0;
                        assert_eq!(ic.ic_to_xyz_opt(), 0);
                    }
                    ic.bmatp_create();
                    ic.bmat_create();
                    let mut maxerr: f64 = 0.0;
                    for i in 0..nicd {
                        maxerr = maxerr.max((ic.q[i] - q0[i] - dq[i]).abs());
                    }
                    out.push((ic.natoms, which, maxerr));
                    ic.coords = save;
                    ic.update_ic();
                    ic.bmatp_create();
                    ic.bmat_create();
                }
            }
        });
        assert!(r.is_ok(), "{:?}\n{}", r.err(), ctx.log_text());
        for (na, which, e) in &out {
            eprintln!("natoms {na} {} max |q1 - q0 - dq| = {e:e}", if *which == 0 { "ic_to_xyz" } else { "ic_to_xyz_opt" });
            // ic_to_xyz stops once |dx|^2 < 5e-5 (a third of the last step left); ic_to_xyz_opt once |dq| < 1e-4
            let tol = 5e-3;
            assert!(*e < tol, "round trip error {e}");
        }
    }

    /// Harmonic springs on all atom pairs (minimum: the reference geometry, up to rigid motion). Hartree, Angstrom.
    struct Springs {
        r0: Vec<(usize, usize, f64)>,
        k: f64,
    }

    impl Springs {
        fn new(ic: &ICoord) -> Springs {
            let n = ic.natoms as usize;
            let mut r0 = Vec::new();
            for i in 0..n {
                for j in 0..i {
                    r0.push((i, j, ic.distance(i as i32, j as i32)));
                }
            }
            Springs { r0, k: 0.2 }
        }
        fn eg(&self, x: &[f64]) -> (f64, Vec<f64>) {
            let mut e = 0.;
            let mut g = vec![0.0; x.len()];
            for &(i, j, r0) in &self.r0 {
                let d = [x[3 * i] - x[3 * j], x[3 * i + 1] - x[3 * j + 1], x[3 * i + 2] - x[3 * j + 2]];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                e += self.k * (r - r0) * (r - r0);
                for c in 0..3 {
                    let f = 2. * self.k * (r - r0) * d[c] / r;
                    g[3 * i + c] += f;
                    g[3 * j + c] -= f;
                }
            }
            (e, g)
        }
    }

    impl Engine for Springs {
        fn eval(&self, _ids: &[i32], coords: &[Vec<f64>]) -> Vec<EvalResult> {
            coords.iter().map(|x| Ok(self.eg(x))).collect()
        }
    }

    fn distort(ic: &mut ICoord) {
        let d = [0.12, -0.05, 0.08, -0.1, 0.07, 0.02, 0.05, 0.11, -0.09, -0.06, 0.04, 0.13, 0.03, -0.08, 0.05];
        for i in 0..ic.coords.len() {
            ic.coords[i] += d[i % d.len()];
        }
        ic.update_ic();
    }

    fn opt_b_converges(make: fn() -> ICoord) {
        let reference = make();
        let eng = Arc::new(Springs::new(&reference));
        let ctx = RunCtx::new(eng.clone(), HashMap::new(), true);
        let mut res = (0.0, 0.0, String::new(), Vec::new());
        let r = run_in(&ctx, || {
            let mut ic = make();
            distort(&mut ic);
            ic.grad_init("", 1, 1, 1, 0, 0);
            ic.bmatp_create();
            ic.bmatp_to_U();
            ic.bmat_create();
            ic.make_Hint();
            let e = ic.opt_b("scratch/xyzfile.xyz0001", 60);
            res = (e, ic.gradrms, ic.printout.clone(), ic.coords.clone());
        });
        assert!(r.is_ok(), "{:?}\n{}", r.err(), ctx.log_text());
        let (e, grms, printout, xyz) = res;
        eprintln!("{printout}");
        let (e_check, g) = eng.eg(&xyz);
        let gmax = g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        eprintln!("E(opt_b) {e} kcal/mol, E(check) {} kcal/mol, gradrms(IC) {grms}, max |g_xyz| {gmax}", e_check * 627.5);
        assert!(grms < 0.0005, "not converged: gradrms {grms}");
        assert!(printout.contains(" *\n"));
        assert!(e_check * 627.5 < 0.02, "energy {e_check}");
        assert!(gmax < 2e-3);
    }

    #[test]
    fn opt_b_converges_h2o2() {
        opt_b_converges(h2o2);
    }

    #[test]
    fn opt_b_converges_chain5() {
        opt_b_converges(chain5);
    }

    /// opt_c (constrained along a tangent) and opt_eigen_ts (Bofill updates, eigenvector following) run their
    /// whole control flow without panicking and keep finite numbers.
    #[test]
    fn opt_c_and_opt_eigen_ts_run() {
        let reference = chain5();
        let eng = Arc::new(Springs::new(&reference));
        let ctx = RunCtx::new(eng, HashMap::new(), true);
        let mut outs = Vec::new();
        let r = run_in(&ctx, || {
            let mut ic = chain5();
            distort(&mut ic);
            ic.grad_init("", 1, 1, 2, 0, 0);
            ic.bmatp_create();
            ic.bmatp_to_U();
            ic.bmat_create();
            ic.make_Hint();
            let len = (ic.nbonds + ic.nangles + ic.ntor) as usize;
            let mut c = vec![0.0; len];
            c[1] = 1.0; // stretch the C-O bond
            c[2] = 0.5;
            let c0 = c.clone();
            ic.stage1opt = 1;
            let e1 = ic.opt_c("scratch/xyzfile.xyz0002", 8, &mut c, &c0);
            let cn: f64 = c.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!((cn - 1.0).abs() < 1e-12, "opt_constraint normalizes C in place");
            outs.push((e1, ic.printout.clone()));
            ic.stage1opt = 0;
            let e2 = ic.opt_c("scratch/xyzfile.xyz0002", 8, &mut c, &c0);
            outs.push((e2, ic.printout.clone()));
            ic.isTSnode = 1;
            ic.bmatp_create();
            ic.bmatp_to_U();
            ic.bmat_create();
            ic.make_Hint();
            ic.pgradrms = 1.0;
            let e3 = ic.opt_eigen_ts("scratch/xyzfile.xyzt0002", 6, &c, &c0);
            outs.push((e3, ic.printout.clone()));
            assert!(ic.coords.iter().all(|x| x.is_finite()));
        });
        assert!(r.is_ok(), "{:?}\n{}", r.err(), ctx.log_text());
        for (e, p) in &outs {
            eprintln!("E {e}\n{p}");
            assert!(e.is_finite());
        }
        assert!(outs[0].1.contains(" gqc:"));
        assert!(outs[1].1.contains(" t/ol:") || outs[1].1.contains(" gqc:"));
        assert!(outs[2].1.contains(" ol:"));
    }

    /// HCN: 3 atoms, 3 coordinates (two bonds and the angle; nicd0 = 3); the fork's < 4 IC guards.
    #[test]
    fn triatomic_eigen_ts() {
        let xyz = [0.0, 0.0, 0.0, 1.07, 0.0, 0.0, 1.9, 0.75, 0.0];
        let make = || mol(&[1, 6, 7], &xyz, &[[0, 1], [1, 2]], &[[0, 1, 2]], &[]);
        let eng = Arc::new(Springs::new(&make()));
        let ctx = RunCtx::new(eng, HashMap::new(), true);
        let r = run_in(&ctx, || {
            let mut ic = make();
            distort(&mut ic);
            ic.grad_init("", 1, 1, 1, 0, 0);
            ic.bmatp_create();
            ic.bmatp_to_U();
            assert_eq!(ic.nicd0, 3);
            ic.bmat_create();
            ic.isTSnode = 1;
            ic.make_Hint();
            ic.pgradrms = 1.0;
            let c = vec![1.0, -1.0, 0.0];
            let e = ic.opt_eigen_ts("scratch/xyzfile.xyzt0001", 4, &c, &c);
            assert!(e.is_finite());
        });
        assert!(r.is_ok(), "{:?}\n{}", r.err(), ctx.log_text());
    }
}
