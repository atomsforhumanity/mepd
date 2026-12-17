//! One run as molecularGSM's `gsm 0 1` would do it (main.cpp: GString::init("inpfileq", 0, 1), then
//! String_Method_Optimization), on in-memory files, with mepd's stop-at-top watch built in.

use std::collections::HashMap;
use std::sync::Arc;

use crate::gstring::GString;
use crate::run::{run_in, Engine, RunCtx, STOP_CODE};

#[derive(Clone, Copy, Debug, Default)]
pub struct RunOptions {
    /// End the run once its growth phase is over the top (mepd's segsm._TopWatch, same lines, same rules).
    pub stop_at_top: bool,
    /// Keep the whole log (else only a bounded tail).
    pub keep_log: bool,
}

#[derive(Debug)]
pub struct RunOutput {
    /// 0: String_Method_Optimization returned; else molecularGSM's exit() code, or STOP_CODE (-1000) for a stop,
    /// -1001 an engine error, -2 an internal error (a bug in the port).
    pub code: i32,
    pub why: String,
    pub files: HashMap<String, String>,
    pub log: String,
    pub n_requests: usize,
    pub n_batches: usize,
    pub n_engine_failures: usize,
    pub stop_reason: Option<String>,
    pub internal_error: bool,
}

/// mepd's `_TopWatch` (mepd/pathminimizers/segsm.py): True once a growth phase ended over the top.
#[derive(Default)]
pub struct TopWatch {
    hill: bool,
    ended_past: bool,
    pub past_top: bool,
}

impl TopWatch {
    pub fn line(&mut self, line: &str) -> bool {
        if line.contains("growing iter:") {
            self.hill = false;
        } else if line.contains("over the hill") || line.contains("constraint gradient positive") {
            self.hill = true;
        } else if line.contains("SSM string done growing") {
            self.ended_past = self.hill;
        } else if line.contains("flatland!") {
            self.ended_past = false;
        } else if line.contains("growth phase over") && self.ended_past {
            self.past_top = true;
        }
        self.past_top
    }
}

pub fn run_files(engine: Arc<dyn Engine>, files: HashMap<String, String>, opts: RunOptions) -> RunOutput {
    crate::prof::init_from_env();
    let ctx = RunCtx::new(engine, files, opts.keep_log);
    if opts.stop_at_top {
        let weak = Arc::downgrade(&ctx);
        let mut watch = TopWatch::default();
        ctx.set_line_hook(Box::new(move |l: &str| {
            if !watch.past_top && watch.line(l) {
                if let Some(c) = weak.upgrade() {
                    c.request_stop("top");
                }
            }
        }));
    }
    let res = run_in(&ctx, || {
        let mut g = GString::new();
        g.init("inpfileq", 0, 1);
        g.String_Method_Optimization();
    });
    crate::prof::report();
    let (code, why) = match res {
        Ok(()) => (0, String::new()),
        Err(e) => (e.code, e.why),
    };
    let stop_reason = if code == STOP_CODE { ctx.stop_reason.lock().unwrap().clone() } else { None };
    let files = std::mem::take(&mut *ctx.files.lock().unwrap());
    RunOutput {
        code,
        why,
        files,
        log: ctx.log_text(),
        n_requests: ctx.n_requests.load(std::sync::atomic::Ordering::Relaxed),
        n_batches: ctx.n_batches.load(std::sync::atomic::Ordering::Relaxed),
        n_engine_failures: ctx.n_engine_failures.load(std::sync::atomic::Ordering::Relaxed),
        stop_reason,
        internal_error: code == -2,
    }
}
