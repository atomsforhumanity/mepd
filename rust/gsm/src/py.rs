//! Python module `mepd_gsm._gsm`: one GSM run with a Python engine callback.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::driver::{run_files, RunOptions};
use crate::run::{Engine, EvalResult};

struct PyEngine {
    cb: Py<PyAny>,
    err: Mutex<Option<PyErr>>,
    stopped: Mutex<bool>,
}

impl Engine for PyEngine {
    fn eval(&self, ids: &[i32], coords: &[Vec<f64>]) -> Vec<EvalResult> {
        let n = coords.len();
        Python::with_gil(|py| {
            let res: PyResult<Option<(Vec<f64>, Vec<Vec<f64>>)>> = (|| {
                let arr = PyArray2::from_vec2(py, coords).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                let out = self.cb.call1(py, (ids.to_vec(), arr))?;
                let out = out.bind(py);
                if out.is_none() {
                    return Ok(None);
                }
                let (e, g): (PyReadonlyArray1<f64>, PyReadonlyArray2<f64>) = out.extract()?;
                let e = e.as_slice()?.to_vec();
                let g = g.as_array();
                let rows: Vec<Vec<f64>> = (0..g.nrows()).map(|i| g.row(i).to_vec()).collect();
                Ok(Some((e, rows)))
            })();
            match res {
                Ok(Some((e, g))) if e.len() == n && g.len() == n => {
                    e.into_iter().zip(g).map(|(e, g)| Ok((e, g))).collect()
                }
                Ok(Some(_)) => vec![Err("engine callback returned arrays of the wrong length".into()); n],
                Ok(None) => {
                    *self.stopped.lock().unwrap() = true;
                    vec![Err("__stop__".into()); n]
                }
                Err(e) => {
                    let msg = e.to_string();
                    let mut slot = self.err.lock().unwrap();
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                    vec![Err(msg); n]
                }
            }
        })
    }
}

/// run(files, engine, stop_at_top=False, keep_log=True) -> dict
///
/// `files`: {name: text} as molecularGSM reads them ("inpfileq", "scratch/initial0000.xyz",
/// "scratch/ISOMERS0000", "restart.xyz0000"). `engine(ids, coords)`: ids (list of GSM node ids, molecularGSM's
/// file suffix), coords (B x 3N, Angstrom) -> (energies (B,) Hartree, gradients (B x 3N) Hartree/Angstrom), or
/// None to end the run. A NaN energy marks a point the engine could not compute (the node keeps its last result,
/// as molecularGSM does). Returns {"code", "why", "files", "log", "n_requests", "n_batches", "stopped"}; an engine
/// exception is re-raised.
#[pyfunction]
#[pyo3(signature = (files, engine, stop_at_top=false, keep_log=true))]
fn run(py: Python<'_>, files: HashMap<String, String>, engine: Py<PyAny>, stop_at_top: bool, keep_log: bool) -> PyResult<PyObject> {
    let eng = Arc::new(PyEngine { cb: engine, err: Mutex::new(None), stopped: Mutex::new(false) });
    let opts = RunOptions { stop_at_top, keep_log };
    let e2: Arc<dyn Engine> = eng.clone();
    let out = py.allow_threads(move || run_files(e2, files, opts));
    if let Some(err) = eng.err.lock().unwrap().take() {
        return Err(err);
    }
    let d = PyDict::new(py);
    d.set_item("code", out.code)?;
    d.set_item("why", out.why)?;
    d.set_item("files", out.files)?;
    d.set_item("log", out.log)?;
    d.set_item("n_requests", out.n_requests)?;
    d.set_item("n_batches", out.n_batches)?;
    d.set_item("n_engine_failures", out.n_engine_failures)?;
    d.set_item("stopped", out.stop_reason.or(if *eng.stopped.lock().unwrap() { Some("engine".to_string()) } else { None }))?;
    d.set_item("internal_error", out.internal_error)?;
    Ok(d.into_any().unbind())
}

#[pymodule]
fn _gsm(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
