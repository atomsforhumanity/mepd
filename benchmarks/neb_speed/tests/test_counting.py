"""The evaluate boundary counts every calculation the engine really makes, no more and no fewer:
checked against axtb_backend's own call log ($MEPD_CALL_LOG, one line per computed point or Hessian),
with cached nodes, cached Hessians, thread-pool (parallel) evaluations, a whole path method, and a
second process (GSM's engine server) that spills its records to a file."""
import copy
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

pytest.importorskip("axtb")

from common import load_end  # noqa: E402
from evaluate import Evaluator, counted_engine, install_pool_sites, summarize  # noqa: E402


def _log_counts(folder: Path) -> dict:
    out = {"--grad": 0, "--hess": 0}
    for fp in folder.glob("*.jsonl"):
        for line in fp.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("ok") and "--axtb" in rec["flags"]:
                out[rec["flags"][-1]] += 1
    return out


@pytest.fixture
def call_log(tmp_path, monkeypatch):
    folder = tmp_path / "calls"
    folder.mkdir()
    monkeypatch.setenv("MEPD_CALL_LOG", str(folder))
    from mepd.engines import axtb_backend

    axtb_backend._HESSIANS.clear()
    return folder


def test_counts_match_engine_calls_with_caches_and_threads(call_log):
    import mepd
    from mepd.discovery import vri

    install_pool_sites()
    R = load_end("zm032", "reactant")
    P = load_end("zm032", "product")
    ev = Evaluator(R)
    eng = counted_engine(ev)
    with ev.in_phase("band"):
        path = mepd.interpolate(R, P, nimages=6)
        eng.compute_gradients(path)                 # one batch of 6 new geometries
        eng.compute_energies(path)                  # all cached: no calls
        eng.compute_gradients([path.nodes[2]])      # cached: no call
        fresh = path.nodes[2].update_coords(path.nodes[2].coords)
        eng.compute_gradients([fresh])              # same geometry, new node: one real call
    with ev.in_phase("ts_refine"):
        mepd.frequencies(path.nodes[3], eng)        # one analytic Hessian
        mepd.frequencies(path.nodes[3], eng)        # axtb's Hessian cache: no new Hessian
        vri.stationary_point_modes(path.nodes[3], vri.GradientHessianEngine(eng))   # FD Hessian on a pool
    c = summarize(ev.merged())
    log = _log_counts(call_log)
    natoms = len(R.symbols)
    assert c["grad"] == log["--grad"]
    assert c["hess"] == log["--hess"] == 1
    assert c["hess_cached"] == 1
    assert c["by_phase"]["band"]["grad"] == 7
    assert c["by_phase"]["ts_refine"]["grad"] == log["--grad"] - 7 >= 3 * natoms
    pool_sites = [s for s in c["by_site"] if "|" in s]
    assert pool_sites and all(s.startswith("ts_refine:modes") for s in pool_sites)


def test_a_path_method_is_counted_whole(call_log):
    """FSM-TS (band, TS search, pseudo-IRC with its pooled FD Hessian, minimizations) and the
    harness's refine/verify: every engine call shows up once."""
    import run_one

    res = run_one.run("zm032", "fsm_ts", 0, call_log.parent / "run")
    assert res["status"] == "verified", res["failure"]
    log = _log_counts(call_log)
    # the run's own evaluator, plus the uncounted reactant energy for the floor (1 point)
    assert res["counts"]["grad"] == log["--grad"] - 1
    assert res["counts"]["hess"] == log["--hess"]
    assert res["counts"]["grad"] == sum(v["grad"] for v in res["counts"]["by_phase"].values())


def test_records_from_another_process_are_merged(tmp_path, call_log):
    R = load_end("bs02_hcn", "reactant")
    ev = Evaluator(R, spill=tmp_path / "spill.jsonl")
    eng = counted_engine(ev)
    with ev.in_phase("band"):
        eng.compute_gradients([R.copy()])
        blob = tmp_path / "engine.pkl"
        blob.write_bytes(pickle.dumps({"engine": eng, "node": R}))   # as GSM hands its engine to its server
    code = ("import pickle,sys; sys.path.insert(0, %r); d=pickle.load(open(%r,'rb')); "
            "n=d['node']; d['engine'].compute_gradients([n.update_coords(n.coords*1.01), n.update_coords(n.coords*0.99)])"
            % (str(HERE), str(blob)))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(HERE), str(HERE.parents[1])])}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
    recs = ev.merged()
    c = summarize(recs)
    assert c["grad"] == 3 == _log_counts(call_log)["--grad"]
    other = [r for r in recs if r["pid"] != os.getpid()]
    assert len(other) == 2 and all(r["phase"] == "band" and r["site"] == "engine_server" for r in other)
    assert np.isfinite([r["wall"] for r in recs]).all()


def test_an_arm_minimizer_runs_inside_the_splitting_loop(tmp_path):
    """multistep.run_tree hands every piece to the arm's minimizer factory; its leaves come back in order."""
    from mepd.pathminimizers.fneb import FreezingNEB

    from methods import _run_inputs
    from multistep import run_tree

    calls = []

    def arm(initial_chain, inputs, engine):
        calls.append(len(initial_chain))
        return FreezingNEB(initial_chain=initial_chain, engine=engine, parameters=inputs.path_min_inputs,
                           optimizer=copy.deepcopy(inputs.optimizer), gi_inputs=inputs.gi_inputs)

    R, P = load_end("zm032", "reactant"), load_end("zm032", "product")
    ev = Evaluator(R)
    eng = counted_engine(ev)
    ri = _run_inputs("FNEB", 0)
    ri.engine = eng
    with ev.in_phase("band"):
        tree, leaves, info = run_tree(R, P, eng, ri, minimizer=arm)
    assert calls and info["path_searches"] == len(calls)
    assert leaves and leaves[0].guess is not None
    assert summarize(ev.merged())["grad"] > 0
