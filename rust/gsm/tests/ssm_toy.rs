//! End-to-end SSM runs of the ported GString on a toy pair potential (inputs of a real mepd SE-GSM run:
//! 44 atoms, 4 BREAK + 4 ADD). Checks that the run goes through growth and the optimization phase without a
//! panic, that the log carries the lines mepd parses, that the pre-gradient part of the log matches the C++
//! molecularGSM log of the same inputs, and that two runs give identical files and logs.

use std::collections::HashMap;
use std::sync::Arc;

use mepd_gsm::driver::{run_files, RunOptions};
use std::sync::Mutex;

use mepd_gsm::run::{Engine, EvalResult, STOP_CODE};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/ssm_toy");

fn rcov(sym: &str) -> f64 {
    match sym {
        "H" => 0.31,
        "C" => 0.76,
        "N" => 0.71,
        "O" => 0.66,
        _ => 0.8,
    }
}

/// Morse wells (De 0.15 Eh) for pairs bonded at the start or named by ADD, a soft exponential wall elsewhere.
struct Toy {
    n: usize,
    re: Vec<f64>,
    de: Vec<f64>,
    bonded: Vec<bool>,
    /// barrier mode: one-sided wall k*(rw - r)^2 for r < rw (rw below the starting distance); else None
    rw: Option<Vec<f64>>,
    /// barrier mode: ADD pairs, which get a Gaussian hump (0.08 Eh) 0.7 A outside their well
    add: Vec<bool>,
}

impl Toy {
    /// `barrier`: wells at the starting bond lengths (the start is a minimum) and weaker ADD wells, so the
    /// product lies higher and the path has a barrier; else wells at covalent-radius sums (downhill).
    fn new(xyz: &str, isomers: &str, barrier: bool) -> Toy {
        let lines: Vec<&str> = xyz.lines().collect();
        let n: usize = lines[0].trim().parse().unwrap();
        let mut sym = vec![];
        let mut x = vec![];
        for l in &lines[2..2 + n] {
            let t: Vec<&str> = l.split_whitespace().collect();
            sym.push(t[0].to_string());
            for k in 1..4 {
                x.push(t[k].parse::<f64>().unwrap());
            }
        }
        let mut re = vec![0.0; n * n];
        let mut de = vec![0.15; n * n];
        let mut bonded = vec![false; n * n];
        let mut rw = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let r = ((0..3).map(|d| (x[3 * i + d] - x[3 * j + d]).powi(2)).sum::<f64>()).sqrt();
                re[i * n + j] = rcov(&sym[i]) + rcov(&sym[j]);
                bonded[i * n + j] = i != j && r < 1.3 * re[i * n + j];
                if barrier && bonded[i * n + j] {
                    re[i * n + j] = r;
                }
                rw[i * n + j] = f64::min(0.9 * r, 1.2 * re[i * n + j]);
            }
        }
        let mut add = vec![false; n * n];
        for l in isomers.lines() {
            let t: Vec<&str> = l.split_whitespace().collect();
            if t.len() == 3 && t[0] == "ADD" {
                let a: usize = t[1].parse::<usize>().unwrap() - 1;
                let b: usize = t[2].parse::<usize>().unwrap() - 1;
                bonded[a * n + b] = true;
                bonded[b * n + a] = true;
                if barrier {
                    add[a * n + b] = true;
                    add[b * n + a] = true;
                    de[a * n + b] = 0.13;
                    de[b * n + a] = 0.13;
                }
            }
        }
        Toy { n, re, de, bonded, rw: if barrier { Some(rw) } else { None }, add }
    }

    fn energy_grad(&self, x: &[f64]) -> (f64, Vec<f64>) {
        let n = self.n;
        let mut e = 0.0;
        let mut g = vec![0.0; 3 * n];
        for i in 0..n {
            for j in i + 1..n {
                let d: Vec<f64> = (0..3).map(|k| x[3 * i + k] - x[3 * j + k]).collect();
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let re = self.re[i * n + j];
                let (v, dv) = if self.bonded[i * n + j] {
                    let a = if self.add[i * n + j] { 3.0 } else { 1.8 };
                    let de = self.de[i * n + j];
                    let ex = (-a * (r - re)).exp();
                    let (mut v, mut dv) = (de * (1. - ex) * (1. - ex) - de, 2. * de * a * ex * (1. - ex));
                    if self.add[i * n + j] {
                        let (h, c, w) = (0.08, re + 0.7, 0.35);
                        let gs = h * (-((r - c) / w).powi(2)).exp();
                        v += gs;
                        dv += -2. * (r - c) / (w * w) * gs;
                    }
                    (v, dv)
                } else if let Some(rw) = &self.rw {
                    let w = rw[i * n + j];
                    if r < w {
                        (0.5 * (w - r) * (w - r), -(w - r))
                    } else {
                        (0.0, 0.0)
                    }
                } else {
                    let (c, a) = (0.02, 3.0);
                    let ex = (-a * (r - re)).exp();
                    (c * ex, -a * c * ex)
                };
                e += v;
                for k in 0..3 {
                    g[3 * i + k] += dv * d[k] / r;
                    g[3 * j + k] -= dv * d[k] / r;
                }
            }
        }
        (e, g)
    }
}

impl Engine for Toy {
    fn eval(&self, _ids: &[i32], coords: &[Vec<f64>]) -> Vec<EvalResult> {
        coords.iter().map(|c| Ok(self.energy_grad(c))).collect()
    }
}

fn inputs(barrier: bool) -> (HashMap<String, String>, Toy) {
    let rd = |f: &str| std::fs::read_to_string(format!("{DATA}/{f}")).unwrap();
    let mut files = HashMap::new();
    files.insert("inpfileq".to_string(), rd("inpfileq"));
    files.insert("scratch/initial0000.xyz".to_string(), rd("initial0000.xyz"));
    files.insert("scratch/ISOMERS0000".to_string(), rd("ISOMERS0000"));
    let toy = Toy::new(&rd("initial0000.xyz"), &rd("ISOMERS0000"), barrier);
    (files, toy)
}

#[test]
fn toy_gradient_is_consistent() {
    let (_, toy) = inputs(true);
    let xyz = std::fs::read_to_string(format!("{DATA}/initial0000.xyz")).unwrap();
    let mut x: Vec<f64> = vec![];
    for l in xyz.lines().skip(2).take(toy.n) {
        x.extend(l.split_whitespace().skip(1).map(|s| s.parse::<f64>().unwrap()));
    }
    let (_, g) = toy.energy_grad(&x);
    for k in [0, 7, 40, 100] {
        let h = 1e-6;
        let mut xp = x.clone();
        xp[k] += h;
        let mut xm = x.clone();
        xm[k] -= h;
        let fd = (toy.energy_grad(&xp).0 - toy.energy_grad(&xm).0) / (2. * h);
        assert!((fd - g[k]).abs() < 1e-6, "{k}: {fd} vs {}", g[k]);
    }
}

fn run(barrier: bool) -> mepd_gsm::driver::RunOutput {
    let (files, toy) = inputs(barrier);
    run_files(Arc::new(toy), files, RunOptions { stop_at_top: false, keep_log: true })
}

#[test]
fn ssm_toy_end_to_end() {
    check(false, "downhill");
}

/// About 7 minutes in release (two runs of ~3600 gradients): reaches climbing and the exact TS search.
#[test]
#[ignore]
fn ssm_toy_barrier_end_to_end() {
    check(true, "barrier");
}

fn check(barrier: bool, tag: &str) {
    let a = run(barrier);
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(dir.join(format!("ssm_toy_{tag}.log")), &a.log).unwrap();
    for (k, v) in &a.files {
        if k.starts_with("stringfile") || k.starts_with("scratch/stringfile") {
            std::fs::write(dir.join(format!("{tag}_{}", k.replace('/', "_"))), v).unwrap();
        }
    }
    eprintln!("code {} why {:?} requests {} batches {}", a.code, a.why, a.n_requests, a.n_batches);
    assert!(!a.internal_error, "internal error: {}", a.why);
    for needle in ["growing iter:", "SSM run, growth phase over", "opt_iter:"] {
        assert!(a.log.contains(needle), "log lacks {needle:?}");
    }
    assert!(a.files.contains_key("stringfile.xyz0000"), "no stringfile");

    // the part of the log before the first gradient is engine-independent: it must be the C++ log's
    // (without main.cpp's " Number of QC processors" line)
    let cpp = std::fs::read_to_string(format!("{DATA}/gsm.out")).unwrap();
    let head = |s: &str| -> String {
        let s = &s[..s.find(" eg").unwrap_or(s.len())];
        s.lines().filter(|l| !l.contains("Number of QC processors") && !l.contains("grad initiated: ASE mode")).collect::<Vec<_>>().join("\n")
    };
    let (hc, hr) = (head(&cpp), head(&a.log));
    if hc != hr {
        for (i, (lc, lr)) in hc.lines().zip(hr.lines()).enumerate() {
            if lc != lr {
                panic!("pre-gradient log differs at line {}:\n C++: {lc:?}\n Rust: {lr:?}", i + 1);
            }
        }
        panic!("pre-gradient log lengths differ: C++ {} lines, Rust {}", hc.lines().count(), hr.lines().count());
    }

    let b = run(barrier);
    assert_eq!(a.code, b.code);
    std::fs::write(dir.join(format!("ssm_toy_{tag}_b.log")), &b.log).unwrap();
    // nodes optimized in parallel print their step markers ("eg", "Q3", "Wb(..)", a node's "initial Hint ev" line)
    // in any order, as the C++ OpenMP build does: those lines are compared as one multiset of characters, every
    // other line exactly and in order; the numbers in the stringfiles (below) must not change at all
    let marker = |l: &str| l.contains(" eg") || l.contains("Hint ev") || l.trim().is_empty();
    let rest = |s: &str| s.lines().filter(|l| !marker(l)).map(str::to_string).collect::<Vec<_>>();
    let chars = |s: &str| {
        let mut c: Vec<char> = s.lines().filter(|l| marker(l)).flat_map(|l| l.chars()).collect();
        c.sort();
        c
    };
    let (ra, rb) = (rest(&a.log), rest(&b.log));
    for (i, (la, lb)) in ra.iter().zip(rb.iter()).enumerate() {
        assert_eq!(la, lb, "two runs differ at non-marker line {}", i + 1);
    }
    assert_eq!(ra.len(), rb.len(), "two runs gave different numbers of lines");
    assert!(chars(&a.log) == chars(&b.log), "two runs printed different step markers");
    let mut ka: Vec<_> = a.files.keys().collect();
    ka.sort();
    let mut kb: Vec<_> = b.files.keys().collect();
    kb.sort();
    assert_eq!(ka, kb);
    for k in ka {
        assert_eq!(a.files[k], b.files[k], "file {k} differs between two runs");
    }
}

/// Double-ended GSM between the start and the last node of a barrier-surface SSM string (tests/data), fresh and
/// restarted from that string (RESTART 1): both must run their optimization phase and end without an internal error.
#[test]
fn de_gsm_toy_and_restart() {
    let rd = |f: &str| std::fs::read_to_string(format!("{DATA}/{f}")).unwrap();
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    for (tag, inp) in [("de", "de_inpfileq"), ("de_restart", "de_restart_inpfileq")] {
        let mut files = HashMap::new();
        files.insert("inpfileq".to_string(), rd(inp));
        files.insert("scratch/initial0000.xyz".to_string(), rd("de_initial0000.xyz"));
        files.insert("scratch/ISOMERS0000".to_string(), rd("ISOMERS0000"));
        files.insert("restart.xyz0000".to_string(), rd("restart.xyz0000"));
        let toy = Toy::new(&rd("initial0000.xyz"), &rd("ISOMERS0000"), true);
        let a = run_files(Arc::new(toy), files, RunOptions { stop_at_top: false, keep_log: true });
        std::fs::write(dir.join(format!("{tag}.log")), &a.log).unwrap();
        eprintln!("{tag}: code {} why {:?} requests {}", a.code, a.why, a.n_requests);
        assert!(!a.internal_error, "{tag}: internal error: {}", a.why);
        assert!(a.log.contains("opt_iter:"), "{tag}: no optimization phase");
        if tag == "de_restart" {
            assert!(a.log.contains("  found 9 nodes \n"), "{tag}: restart string not read");
        }
    }
}

/// Records every geometry asked for, in order.
struct Recorder {
    toy: Toy,
    asked: Mutex<Vec<Vec<f64>>>,
}

impl Engine for Recorder {
    fn eval(&self, ids: &[i32], coords: &[Vec<f64>]) -> Vec<EvalResult> {
        self.asked.lock().unwrap().extend(coords.iter().cloned());
        self.toy.eval(ids, coords)
    }
}

/// mepd's use: stop once growth is over the top. Also checks what does not depend on the engine against the C++
/// run of the same inputs: the first two geometries asked for (node 0, then the first node that starting_string
/// makes from the driving coordinates) and the node-0 block of the grown-string file.
#[test]
fn ssm_stop_at_top_and_first_geometries() {
    let (files, toy) = inputs(false);
    let rec = Arc::new(Recorder { toy, asked: Mutex::new(vec![]) });
    let a = run_files(rec.clone(), files, RunOptions { stop_at_top: true, keep_log: true });
    eprintln!("code {} why {:?} stop {:?} requests {}", a.code, a.why, a.stop_reason, a.n_requests);
    assert_eq!(a.code, STOP_CODE);
    assert_eq!(a.stop_reason.as_deref(), Some("top"));
    assert!(a.files.contains_key("scratch/stringfile.xyz0000g"));

    let reference: Vec<Vec<Vec<f64>>> =
        parse_json_xyz(&std::fs::read_to_string(format!("{DATA}/first_requests.json")).unwrap());
    let asked = rec.asked.lock().unwrap();
    for k in 0..2 {
        let mut worst: f64 = 0.0;
        for (i, xyz) in reference[k].iter().enumerate() {
            for d in 0..3 {
                worst = worst.max((asked[k][3 * i + d] - xyz[d]).abs());
            }
        }
        eprintln!("request {}: max |Rust - C++| = {worst:.2e} A", k + 1);
        // the C++ log has 6 significant digits
        assert!(worst < 2e-5, "request {}: geometry differs from the C++ by {worst}", k + 1);
    }

    let refblock = std::fs::read_to_string(format!("{DATA}/ref_stringfile_node0.xyz")).unwrap();
    let ours = &a.files["scratch/stringfile.xyz0000g"];
    assert!(ours.starts_with(&refblock), "node-0 block of scratch/stringfile.xyz0000g differs from the C++");
}

/// The nested [[[x, y, z], ...], ...] lists of first_requests.json (no serde in this crate).
fn parse_json_xyz(s: &str) -> Vec<Vec<Vec<f64>>> {
    let inner = s.trim().trim_start_matches('[').trim_end_matches(']');
    inner
        .split("]], [[")
        .map(|mol| {
            mol.trim_matches(|c| c == '[' || c == ']')
                .split("], [")
                .map(|at| at.split(',').map(|v| v.trim().parse::<f64>().unwrap()).collect())
                .collect()
        })
        .collect()
}

/// Uphill surface (the BREAK bonds stretch, no ADD well): growth must end over PRODUCT_LIMIT with the C++'s
/// "Last node high energy ... -exit early-" and exit(1), after writing the final string file.
#[test]
fn ssm_product_limit_exit() {
    let (files, _) = inputs(true);
    let rd = |f: &str| std::fs::read_to_string(format!("{DATA}/{f}")).unwrap();
    let breaks_only: String = rd("ISOMERS0000").lines().filter(|l| !l.starts_with("ADD")).map(|l| format!("{l}\n")).collect();
    let toy = Toy::new(&rd("initial0000.xyz"), &breaks_only, true);
    let a = run_files(Arc::new(toy), files, RunOptions { stop_at_top: false, keep_log: true });
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(dir.join("ssm_toy_uphill.log"), &a.log).unwrap();
    eprintln!("code {} why {:?} requests {}", a.code, a.why, a.n_requests);
    assert_eq!(a.code, 1, "{}", a.why);
    assert!(a.log.contains("\n gopt_iter: Last node high energy "), "no PRODUCT_LIMIT exit");
    assert!(a.log.contains("  -exit early- \n"));
    assert!(a.files.contains_key("stringfile.xyz0000"));
}
