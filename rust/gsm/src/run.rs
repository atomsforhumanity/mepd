//! One GSM run's context: its engine (batched), its in-memory files, its log, and how it ends.
//!
//! molecularGSM talks to the outside through files (inpfileq, scratch/initial0000.xyz, scratch/ISOMERS0000,
//! restart.xyz0000 in; stringfile.xyz0000, scratch/stringfile.xyz0000g... out), its stdout, a `./grad.py` call per
//! gradient, and `exit()`. The port keeps those names and formats but holds them in memory:
//!
//! * files: `read_file` / `write_file` / `append_file` on a per-run map (same names as the C++ paths);
//! * stdout: `gprint!` (printf) into the run's log, with an optional per-line hook (mepd's stop-at-top watch);
//! * gradients: `RunCtx::gradient` sends one geometry to the engine; requests made at the same time by the
//!   nodes of one string iteration (`par_each`) go to the engine as one batch;
//! * `exit(code)`: `gsm_exit(code, why)` unwinds to the run's entry (`run_gsm`), which returns the code.
//!
//! The context is per thread (`with_ctx`), so several runs can go on at once in one process.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Result of one engine evaluation: energy (Hartree) and gradient (Hartree/Angstrom, 3N).
pub type EvalResult = Result<(f64, Vec<f64>), String>;

/// A batch evaluator: `ids[k]` is the GSM node id that asked for `coords[k]` (3N, Angstrom).
pub trait Engine: Send + Sync {
    fn eval(&self, ids: &[i32], coords: &[Vec<f64>]) -> Vec<EvalResult>;
}

/// How a run ended early (the C++ `exit()` calls and mepd's stops).
#[derive(Debug, Clone)]
pub struct GsmExit {
    pub code: i32,
    pub why: String,
}

/// `exit(code)` of the C++ code: unwinds to `run_gsm`.
pub fn gsm_exit(code: i32, why: &str) -> ! {
    std::panic::panic_any(GsmExit { code, why: why.to_string() })
}

#[derive(Default)]
struct BrokerState {
    active: usize,
    pending: Vec<(u64, i32, Vec<f64>)>,
    results: HashMap<u64, EvalResult>,
    next_id: u64,
    dispatching: bool,
}

pub struct RunCtx {
    engine: Arc<dyn Engine>,
    state: Mutex<BrokerState>,
    cv: Condvar,
    pub files: Mutex<HashMap<String, String>>,
    /// Files whose name starts with one of these are not kept (per-step trajectories nobody reads).
    pub drop_prefixes: Vec<String>,
    log: Mutex<(String, usize)>,
    line_hook: Mutex<Option<Box<dyn FnMut(&str) + Send>>>,
    /// Set by the line hook or from outside: the next gradient request ends the run (`gsm_exit(STOP_CODE)`).
    pub stop: AtomicBool,
    pub stop_reason: Mutex<Option<String>>,
    pub n_requests: AtomicUsize,
    pub n_batches: AtomicUsize,
    pub engine_error: Mutex<Option<String>>,
    /// Points the engine could not compute (a NaN energy from the callback): each got its node's last result.
    pub n_engine_failures: AtomicUsize,
    /// Each node id's last computed (energy, gradient): what molecularGSM reads when the engine fails, since its
    /// scratch/GRAD file for that node is still the one from the node's previous call.
    last: Mutex<HashMap<i32, (f64, Vec<f64>)>>,
    pub keep_log: bool,
}

pub const STOP_CODE: i32 = -1000;
pub const ENGINE_ERROR_CODE: i32 = -1001;

impl RunCtx {
    pub fn new(engine: Arc<dyn Engine>, files: HashMap<String, String>, keep_log: bool) -> Arc<RunCtx> {
        Arc::new(RunCtx {
            engine,
            state: Mutex::new(BrokerState { active: 1, ..Default::default() }),
            cv: Condvar::new(),
            files: Mutex::new(files),
            drop_prefixes: vec![
                "scratch/xyzfile".into(),
                "scratch/firstnode".into(),
                "scratch/lastnode".into(),
                "scratch/intopt".into(),
                "scratch/paragsm".into(),
            ],
            log: Mutex::new((String::new(), 0)),
            line_hook: Mutex::new(None),
            stop: AtomicBool::new(false),
            stop_reason: Mutex::new(None),
            n_requests: AtomicUsize::new(0),
            n_batches: AtomicUsize::new(0),
            engine_error: Mutex::new(None),
            n_engine_failures: AtomicUsize::new(0),
            last: Mutex::new(HashMap::new()),
            keep_log,
        })
    }

    pub fn set_line_hook(&self, hook: Box<dyn FnMut(&str) + Send>) {
        *self.line_hook.lock().unwrap() = Some(hook);
    }

    pub fn request_stop(&self, why: &str) {
        let mut r = self.stop_reason.lock().unwrap();
        if r.is_none() {
            *r = Some(why.to_string());
        }
        self.stop.store(true, Ordering::SeqCst);
    }

    pub fn log_text(&self) -> String {
        self.log.lock().unwrap().0.clone()
    }

    fn print(&self, s: &str) {
        let mut done_lines: Vec<String> = Vec::new();
        {
            let mut g = self.log.lock().unwrap();
            g.0.push_str(s);
            // complete lines not yet given to the hook
            let start = g.1;
            if let Some(last_nl) = g.0[start..].rfind('\n') {
                let end = start + last_nl + 1;
                for l in g.0[start..end].lines() {
                    done_lines.push(l.to_string());
                }
                g.1 = end;
            }
            if !self.keep_log && g.1 > (1 << 20) {
                // keep the log bounded: the hook has seen everything before g.1
                let cut = g.1;
                g.0.drain(..cut);
                g.1 = 0;
            }
        }
        if !done_lines.is_empty() {
            if let Some(h) = self.line_hook.lock().unwrap().as_mut() {
                for l in &done_lines {
                    h(l);
                }
            }
        }
    }

    /// One gradient for node `id`: (energy Hartree, gradient Hartree/Angstrom). Blocks until the batch it is in
    /// has been evaluated. A NaN geometry ends the run as molecularGSM's ASE backend does (exit -1).
    pub fn gradient(&self, id: i32, coords: &[f64]) -> (f64, Vec<f64>) {
        if coords.iter().any(|x| x.is_nan()) {
            crate::gprint!(" ERROR: Geometry contains NaN, exiting! \n");
            gsm_exit(-1, "Geometry contains NaN");
        }
        if self.stop.load(Ordering::SeqCst) {
            let why = self.stop_reason.lock().unwrap().clone().unwrap_or_default();
            gsm_exit(STOP_CODE, &why);
        }
        self.n_requests.fetch_add(1, Ordering::Relaxed);
        let mut st = self.state.lock().unwrap();
        let my = st.next_id;
        st.next_id += 1;
        st.pending.push((my, id, coords.to_vec()));
        loop {
            if let Some(r) = st.results.remove(&my) {
                drop(st);
                return match r {
                    Ok((e, _)) if e.is_nan() => self.failed_point(id, coords.len()),
                    Ok(v) => {
                        self.last.lock().unwrap().insert(id, v.clone());
                        v
                    }
                    Err(e) if e == "__stop__" => {
                        self.request_stop("engine");
                        gsm_exit(STOP_CODE, "engine")
                    }
                    Err(e) => {
                        *self.engine_error.lock().unwrap() = Some(e.clone());
                        gsm_exit(ENGINE_ERROR_CODE, &e)
                    }
                };
            }
            if !st.dispatching && !st.pending.is_empty() && st.pending.len() >= st.active {
                st = self.dispatch(st);
                continue;
            }
            st = self.cv.wait(st).unwrap();
        }
    }

    /// The engine could not compute this point (an SCF that does not converge, atoms on top of each other). With
    /// the binary, mepd's engine server then writes no scratch/GRAD file and molecularGSM reads the one the node's
    /// previous call left: its last energy and gradient. A node never computed has no file: "Error opening gradient
    /// file!", energy -1 Hartree and a zero gradient (GSM/ase.cpp), which GSM's optimizer takes as a failed SCF.
    fn failed_point(&self, id: i32, n: usize) -> (f64, Vec<f64>) {
        self.n_engine_failures.fetch_add(1, Ordering::Relaxed);
        crate::gprint!("ERROR (engine failed at node {})\n", id);
        match self.last.lock().unwrap().get(&id) {
            Some(v) => v.clone(),
            None => {
                crate::gprint!(" Error opening gradient file! \n");
                (-1.0, vec![0.0; n])
            }
        }
    }

    fn dispatch<'a>(&'a self, mut st: std::sync::MutexGuard<'a, BrokerState>) -> std::sync::MutexGuard<'a, BrokerState> {
        st.dispatching = true;
        let mut batch: Vec<(u64, i32, Vec<f64>)> = std::mem::take(&mut st.pending);
        // The workers queue in thread-timing order; the engine gets the nodes in node order, so that an engine whose
        // result depends on what it computed before (an SCF guess from the last geometry) gives the same run each time.
        batch.sort_by_key(|b| b.1);
        drop(st);
        let ids: Vec<i32> = batch.iter().map(|b| b.1).collect();
        let coords: Vec<Vec<f64>> = batch.iter().map(|b| b.2.clone()).collect();
        self.n_batches.fetch_add(1, Ordering::Relaxed);
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.engine.eval(&ids, &coords)))
            .unwrap_or_else(|_| vec![Err("engine panicked".to_string()); batch.len()]);
        let mut st = self.state.lock().unwrap();
        for (b, r) in batch.iter().zip(out.into_iter().chain(std::iter::repeat(Err("engine returned too few results".into())))) {
            st.results.insert(b.0, r);
        }
        st.dispatching = false;
        self.cv.notify_all();
        st
    }

    fn workers_begin(&self, k: usize) {
        let mut st = self.state.lock().unwrap();
        st.active = st.active + k - 1;
    }

    /// A worker is done: it no longer counts toward a full batch. If the others are all waiting, it sends their
    /// batch itself.
    fn worker_end(&self) {
        let mut st = self.state.lock().unwrap();
        st.active -= 1;
        if !st.dispatching && !st.pending.is_empty() && st.pending.len() >= st.active {
            let _st = self.dispatch(st);
        } else {
            self.cv.notify_all();
        }
    }

    fn workers_done(&self) {
        let mut st = self.state.lock().unwrap();
        st.active += 1;
    }
}

thread_local! {
    static CUR: RefCell<Option<Arc<RunCtx>>> = const { RefCell::new(None) };
}

/// Run `f` with `ctx` as this thread's run context.
pub fn with_ctx<R>(ctx: &Arc<RunCtx>, f: impl FnOnce() -> R) -> R {
    let prev = CUR.with(|c| c.replace(Some(ctx.clone())));
    struct Restore(Option<Arc<RunCtx>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let p = self.0.take();
            CUR.with(|c| *c.borrow_mut() = p);
        }
    }
    let _r = Restore(prev);
    f()
}

/// This thread's run context. Panics outside a run.
pub fn current() -> Arc<RunCtx> {
    CUR.with(|c| c.borrow().clone()).expect("no GSM run context on this thread")
}

pub fn try_current() -> Option<Arc<RunCtx>> {
    CUR.with(|c| c.borrow().clone())
}

/// printf into the run's log (nothing outside a run).
pub fn print_args(args: std::fmt::Arguments) {
    if let Some(c) = try_current() {
        c.print(&std::fmt::format(args));
    }
}

#[macro_export]
macro_rules! gprint {
    ($($arg:tt)*) => { $crate::run::print_args(format_args!($($arg)*)) };
}

/// The content of an in-memory file, as `ifstream` would read it (None: "could not open").
pub fn read_file(name: &str) -> Option<String> {
    current().files.lock().unwrap().get(name).cloned()
}

/// `ofstream` (truncate) on an in-memory file.
pub fn write_file(name: &str, content: &str) {
    let c = current();
    if c.drop_prefixes.iter().any(|p| name.starts_with(p.as_str())) {
        return;
    }
    c.files.lock().unwrap().insert(name.to_string(), content.to_string());
    // A stop asked for while the string grew (mepd's stop at the top): the grown string is what the caller
    // wants, so the run ends as soon as it is written, not at the next gradient request (molecularGSM would first
    // reparametrize the string, ~1 s on 44 atoms, for nothing).
    if name.ends_with("stringfile.xyz0000g") && c.stop.load(Ordering::SeqCst) {
        let why = c.stop_reason.lock().unwrap().clone().unwrap_or_default();
        gsm_exit(STOP_CODE, &why);
    }
}

/// `ofstream(..., ios::app)` on an in-memory file.
pub fn append_file(name: &str, content: &str) {
    let c = current();
    if c.drop_prefixes.iter().any(|p| name.starts_with(p.as_str())) {
        return;
    }
    c.files.lock().unwrap().entry(name.to_string()).or_default().push_str(content);
}

pub fn file_exists(name: &str) -> bool {
    current().files.lock().unwrap().contains_key(name)
}

/// Run `f(n, item)` for every `(n, item)` of `jobs` at once, one thread each, so that their engine calls go out
/// as one batch (molecularGSM's OpenMP loop over the nodes of a string, `GString::opt_steps`). The order of the
/// work inside each job is unchanged, and jobs must not share mutable state: the results are then the same as the
/// serial loop's. One job runs on this thread.
pub fn par_each<T: Send, F>(jobs: Vec<(usize, &mut T)>, f: F)
where
    F: Fn(usize, &mut T) + Sync,
{
    if jobs.len() <= 1 {
        for (n, t) in jobs {
            f(n, t);
        }
        return;
    }
    let ctx = current();
    let k = jobs.len();
    ctx.workers_begin(k);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (n, t) in jobs {
                let ctx = ctx.clone();
                let f = &f;
                handles.push(s.spawn(move || {
                    with_ctx(&ctx, || {
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(n, t)));
                        ctx.worker_end();
                        r
                    })
                }));
            }
            let mut first_panic = None;
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(p)) | Err(p) => {
                        if first_panic.is_none() {
                            first_panic = Some(p);
                        }
                    }
                }
            }
            first_panic
        })
    }));
    ctx.workers_done();
    match result {
        Ok(None) => {}
        Ok(Some(p)) | Err(p) => std::panic::resume_unwind(p),
    }
}

/// Run `body` as one GSM run in `ctx`: Ok(()) when it returned, Err(exit) when it called `gsm_exit`.
pub fn run_in(ctx: &Arc<RunCtx>, body: impl FnOnce()) -> Result<(), GsmExit> {
    install_quiet_hook();
    with_ctx(ctx, || match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(()) => Ok(()),
        Err(p) => match p.downcast::<GsmExit>() {
            Ok(e) => Err(*e),
            Err(p) => {
                let msg = if let Some(s) = p.downcast_ref::<String>() {
                    s.clone()
                } else if let Some(s) = p.downcast_ref::<&str>() {
                    s.to_string()
                } else {
                    "panic".to_string()
                };
                Err(GsmExit { code: -2, why: format!("internal error: {msg}") })
            }
        },
    })
}

fn install_quiet_hook() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if info.payload().downcast_ref::<GsmExit>().is_some() {
                return; // a GSM exit(), not a bug
            }
            prev(info);
        }));
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Energy = first coordinate; NaN (a point the engine could not compute) when it is negative.
    struct Flaky;
    impl Engine for Flaky {
        fn eval(&self, _ids: &[i32], coords: &[Vec<f64>]) -> Vec<EvalResult> {
            coords.iter().map(|c| Ok((if c[0] < 0.0 { f64::NAN } else { c[0] }, vec![c[0]; c.len()]))).collect()
        }
    }

    #[test]
    fn a_failed_point_gets_the_nodes_last_result_or_minus_one_hartree() {
        let ctx = RunCtx::new(Arc::new(Flaky), HashMap::new(), true);
        let ok = with_ctx(&ctx, || ctx.gradient(3, &[2.0, 0.0, 0.0]));
        assert_eq!(ok, (2.0, vec![2.0; 3]));
        // node 3 fails: molecularGSM reads the GRAD file node 3's last call left
        let stale = with_ctx(&ctx, || ctx.gradient(3, &[-1.0, 0.0, 0.0]));
        assert_eq!(stale, (2.0, vec![2.0; 3]));
        // node 4 never computed: no GRAD file, -1 Hartree and a zero gradient
        let none = with_ctx(&ctx, || ctx.gradient(4, &[-1.0, 0.0, 0.0]));
        assert_eq!(none, (-1.0, vec![0.0; 3]));
        assert_eq!(ctx.n_engine_failures.load(Ordering::Relaxed), 2);
        assert!(ctx.log.lock().unwrap().0.contains("Error opening gradient file!"));
    }
}
