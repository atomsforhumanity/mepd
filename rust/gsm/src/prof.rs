//! Wall time per function, for finding where a run spends its time: on when MEPD_GSM_PROFILE is set (the totals
//! are printed to stderr at the end of each run). Off, a timer costs one atomic load.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

static ON: AtomicBool = AtomicBool::new(false);
static TOTALS: Mutex<Option<HashMap<&'static str, (f64, u64)>>> = Mutex::new(None);

pub fn init_from_env() {
    ON.store(std::env::var_os("MEPD_GSM_PROFILE").is_some(), Ordering::Relaxed);
}

pub struct Timer(Option<(&'static str, Instant)>);

impl Timer {
    #[inline]
    pub fn new(name: &'static str) -> Timer {
        if ON.load(Ordering::Relaxed) {
            Timer(Some((name, Instant::now())))
        } else {
            Timer(None)
        }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some((name, t0)) = self.0.take() {
            let dt = t0.elapsed().as_secs_f64();
            let mut g = TOTALS.lock().unwrap();
            let e = g.get_or_insert_with(HashMap::new).entry(name).or_insert((0.0, 0));
            e.0 += dt;
            e.1 += 1;
        }
    }
}

/// Print and reset the totals (stderr).
pub fn report() {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    let mut g = TOTALS.lock().unwrap();
    if let Some(m) = g.take() {
        let mut v: Vec<_> = m.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
        for (k, (t, n)) in v {
            eprintln!("prof {:<24} {:9.3} s {:8} calls {:9.3} ms/call", k, t, n, 1000.0 * t / n as f64);
        }
    }
}
