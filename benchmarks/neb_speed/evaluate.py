"""The evaluate boundary every gradient of a benchmark run crosses, and the adapter that puts today's
mepd path methods behind it.

`Evaluator(molecule)` is the callable of team42's interface (BRIEF.md, "Interface arms build to"):

    E, G = evaluate(X_list, image_ids)        # Hartree, Hartree/bohr; X in bohr, (N, 3) each

one batch per call, energies and gradients together, run in the calling thread (1 thread per path).
Every geometry it computes is one record: kind ("grad" or "hess"), phase (set by the harness:
band / ts_refine / verify), sub-phase (where in mepd the call came from, read off the call stack),
the image id, wall and CPU seconds. Arms call it directly. Hessians go through `evaluate.hessian`
and are counted apart (axtb's analytic Hessian; a Hessian axtb_backend hands back from its cache is
recorded with `cached: true` and costs nothing).

`CountedEngine(evaluate)` is mepd's g-xTB engine whose every calculation goes through `evaluate`:
today's methods (neb.py, FNEB, FSM-TS, GSM, geomeTRIC NEB, ASE through mepd's calculator) run on it
unchanged. Its class is named GXTBCalculator because mepd chooses some behaviour by the engine's class
name (FSM-TS's pseudo-IRC Hessian, TSInputs' exact Hessian): the methods behave as under `mepd run`.
It runs a batch's images one after another and minimizations one after another (no thread pools),
so the stack names the caller and wall time is the 1-thread-per-path number.

GSM's engine server is another process (it unpickles the engine): there `evaluate` appends its records
to `spill` (a jsonl file), which `Evaluator.merged()` reads back.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from mepd.engines.gxtb import GXTBCalculator as _MepdGXTB

# Function names on the call stack that say where a calculation came from, outermost first in the label.
_SITES = {
    "_run_post_convergence_climbing_refinement": "climb_refine",
    "_maybe_adapt_chain_resolution": "adapt",
    "upsample_chain": "upsample",
    "check_if_elem_step": "elem_check",
    "_ts_and_pseudo_irc": "ts+pseudo_irc",
    "_fallback": "fallback",
    "stationary_point_modes": "modes",
    "run_geodesic": "interpolation",
    "_handoff_mode_check": "mode_check",
    "_pseudo_irc": "split_pseudo_irc",          # team42/split (splitter.py)
    "_irc_ends": "split_irc",
    "_confirm_minimum": "split_confirm_min",
    "_band_minimum": "split_band_min",
}
_QCOPT = {"transition_state": "ts_opt", "irc": "irc", "minimize": "min"}
_COMPUTE = {"find_ts": "find_ts", "irc": "irc", "minimize": "minimize", "frequencies": "freq"}
_DRIVERS = {"optimize_chain"}           # labelled by the class of `self` (NEB, FreezingNEB, FSMTS, GSM, ...)


_INHERITED = threading.local()     # a pool worker's site: where its task was submitted


def call_site(limit: int = 200, depth: int = 2) -> str:
    """'FSMTS>ts+pseudo_irc>ts_opt'-style label of the mepd code that led to this call. In a thread-pool
    worker (vri's finite-difference Hessian columns) it starts from where the task was submitted
    (install_pool_sites)."""
    labels = []
    f = sys._getframe(depth)
    n = 0
    while f is not None and n < limit:
        name = f.f_code.co_name
        mod = f.f_globals.get("__name__", "")
        lab = None
        if name in _DRIVERS and "self" in f.f_locals:
            lab = type(f.f_locals["self"]).__name__
        elif name in _SITES:
            lab = _SITES[name]
        elif mod == "mepd.engines._qcopt" and name in _QCOPT:
            lab = _QCOPT[name]
        elif mod == "mepd.compute" and name in _COMPUTE:
            lab = _COMPUTE[name]
        elif mod.startswith("sella") and name == "run":
            lab = "sella"
        elif mod.startswith("ase.optimize") and name == "run":
            lab = "ase_opt"
        if lab and (not labels or labels[-1] != lab):
            labels.append(lab)
        f = f.f_back
        n += 1
    inner = ">".join(reversed(labels))
    outer = getattr(_INHERITED, "site", None)
    if outer:
        return outer + ("|" + inner if inner else "|pool")
    return inner or "-"


def install_pool_sites() -> None:
    """Make tasks submitted to a ThreadPoolExecutor carry their submitter's call site (harness only:
    mepd's code is unchanged; this only labels where its calculations come from)."""
    from concurrent.futures import ThreadPoolExecutor

    if getattr(ThreadPoolExecutor.submit, "_bench_sites", False):
        return
    submit = ThreadPoolExecutor.submit

    def labelled(self, fn, /, *args, **kwargs):
        site = call_site(depth=2)

        def run(*a, **k):
            old = getattr(_INHERITED, "site", None)
            _INHERITED.site = site
            try:
                return fn(*a, **k)
            finally:
                _INHERITED.site = old
        return submit(self, run, *args, **kwargs)

    labelled._bench_sites = True
    ThreadPoolExecutor.submit = labelled


class Evaluator:
    """evaluate(X_list, image_ids) -> (E, G) for one molecule at the benchmark level, counting every call."""

    def __init__(self, template_node, base_engine=None, spill: str | os.PathLike | None = None):
        from mepd.nodes.node import StructureNode

        from common import make_engine

        self.base = base_engine if base_engine is not None else make_engine()
        self.template = StructureNode(structure=template_node.structure, has_molecular_graph=False)
        self.spill = str(spill) if spill else None
        self.owner = os.getpid()
        self.phase = "unset"
        self.records: list[dict] = []
        self.batches = 0
        self._lock = threading.Lock()

    # pickled into GSM's engine server: no lock, no records; that process spills to the file
    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_lock", None)
        state["records"] = []
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = threading.Lock()

    @contextmanager
    def in_phase(self, phase: str):
        old, self.phase = self.phase, phase
        try:
            yield
        finally:
            self.phase = old

    def _record(self, rec: dict) -> None:
        rec.update(phase=self.phase, pid=os.getpid())
        with self._lock:
            if os.getpid() == self.owner or not self.spill:
                self.records.append(rec)
            else:
                with open(self.spill, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")

    def node(self, X):
        return self.template.update_coords(np.asarray(X, dtype=float).reshape(self.template.coords.shape))

    def __call__(self, X_list, image_ids=None):
        X_list = list(X_list)
        ids = list(image_ids) if image_ids is not None else [None] * len(X_list)
        site = call_site() if os.getpid() == self.owner else "engine_server"
        self.batches += 1
        batch = self.batches
        E = np.empty(len(X_list))
        G = np.empty((len(X_list), *self.template.coords.shape))
        for k, (X, iid) in enumerate(zip(X_list, ids)):
            t0, c0 = time.perf_counter(), time.thread_time()
            ok = False
            try:
                out = self.base._compute_node(self.node(X))
                E[k] = float(out.results.energy)
                G[k] = np.asarray(out.results.gradient, dtype=float).reshape(G[k].shape)
                ok = True
            finally:
                self._record({"kind": "grad", "site": site, "id": iid, "batch": batch, "n_batch": len(X_list),
                              "wall": time.perf_counter() - t0, "cpu": time.thread_time() - c0, "ok": ok})
        return E, G

    def hessian(self, X, compute):
        """`compute()` gives the Hessian at X (the engine's own route); recorded as one Hessian, or as a
        cache hit when axtb_backend handed back one it had (no new entry in its cache)."""
        from mepd.engines import axtb_backend

        before = next(reversed(axtb_backend._HESSIANS), None)
        t0, c0 = time.perf_counter(), time.thread_time()
        ok = False
        try:
            out = compute()
            ok = True
            return out
        finally:
            after = next(reversed(axtb_backend._HESSIANS), None)
            self._record({"kind": "hess", "site": call_site(), "id": None, "batch": None, "n_batch": 1,
                          "wall": time.perf_counter() - t0, "cpu": time.thread_time() - c0, "ok": ok,
                          "cached": ok and after is before and before is not None})

    def merged(self) -> list[dict]:
        """This process's records plus any another process (GSM's server) spilled."""
        recs = list(self.records)
        if self.spill and Path(self.spill).exists():
            recs += [json.loads(line) for line in Path(self.spill).read_text().splitlines() if line.strip()]
        return recs


def summarize(records: list[dict]) -> dict:
    """Counts by phase and by phase/site: gradients, Hessians computed, Hessian cache hits, wall."""
    out = {"grad": 0, "hess": 0, "hess_cached": 0, "grad_failed": 0, "eval_wall_s": 0.0, "eval_cpu_s": 0.0,
           "by_phase": {}, "by_site": {}}
    for r in records:
        for key, bucket in (("by_phase", r["phase"]), ("by_site", f"{r['phase']}:{r['site']}")):
            d = out[key].setdefault(bucket, {"grad": 0, "hess": 0, "hess_cached": 0, "wall": 0.0})
            if r["kind"] == "grad":
                d["grad"] += 1
            elif r.get("cached"):
                d["hess_cached"] += 1
            else:
                d["hess"] += 1
            d["wall"] += r["wall"]
        if r["kind"] == "grad":
            out["grad"] += 1
            out["grad_failed"] += 0 if r["ok"] else 1
        elif r.get("cached"):
            out["hess_cached"] += 1
        else:
            out["hess"] += 1
        out["eval_wall_s"] += r["wall"]
        out["eval_cpu_s"] += r["cpu"]
    return out


class GXTBCalculator(_MepdGXTB):
    """mepd's g-xTB engine with every energy, gradient and Hessian through an Evaluator (see module doc).
    Same name as mepd's class on purpose: mepd picks some behaviour by `type(engine).__name__`."""

    evaluate: Evaluator | None = None

    def _run_calc(self, chain):
        from mepd.fakeoutputs import FakeQCIOOutput, FakeQCIOResults
        from mepd.nodes.nodehelpers import update_node_cache

        nodes = self._coerce_nodes(chain)
        todo = [n for n in nodes if n._cached_energy is None or n._cached_gradient is None]
        if todo:
            E, G = self.evaluate([n.coords for n in todo], [getattr(n, "_bench_id", None) for n in todo])
            results = [FakeQCIOOutput.model_validate({"results": FakeQCIOResults.model_validate(
                {"energy": float(e), "gradient": g})}) for e, g in zip(E, G)]
            update_node_cache(node_list=todo, results=results)
        return nodes

    def _compute_node(self, node):
        from mepd.fakeoutputs import FakeQCIOOutput, FakeQCIOResults

        E, G = self.evaluate([node.coords], [getattr(node, "_bench_id", None)])
        return FakeQCIOOutput.model_validate({"results": FakeQCIOResults.model_validate(
            {"energy": float(E[0]), "gradient": G[0]})})

    def _map(self, fn, items):
        return [fn(x) for x in items]          # one thread per path: no pool inside a run

    def compute_hessian(self, node, *args, **kwargs):
        return self.evaluate.hessian(node.coords, lambda: _MepdGXTB.compute_hessian(self, node, *args, **kwargs))

    def _compute_hessian_result(self, node, **kwargs):
        return self.evaluate.hessian(node.coords, lambda: _MepdGXTB._compute_hessian_result(self, node, **kwargs))


def counted_engine(evaluate: Evaluator) -> GXTBCalculator:
    """mepd's engine at the benchmark level, every calculation through `evaluate`."""
    from common import LEVEL

    eng = GXTBCalculator(backend=LEVEL["backend"], axtb_conventions=LEVEL["axtb_conventions"],
                         n_threads=LEVEL["n_threads"], n_parallel=LEVEL["n_parallel"])
    eng.evaluate = evaluate
    return eng
