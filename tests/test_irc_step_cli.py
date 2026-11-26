"""`step_verdict = "irc"` through the command line: `mepd channels` and `mepd run --recursive --use-tsopt --irc`
take each leaf's transition state and IRC from the path search and compute neither again; with "band" nothing
of the new code runs."""
import json
from pathlib import Path

import pytest

pytest.importorskip("axtb")

from typer.testing import CliRunner  # noqa: E402

import mepd.compute  # noqa: E402
from mepd.cli import app  # noqa: E402
from mepd.inputs import RunInputs  # noqa: E402

DATA = Path(__file__).parent / "data" / "irc_step"


@pytest.fixture
def profile(tmp_path):
    fp = tmp_path / "irc.toml"
    fp.write_text('[path_min_inputs]\nstep_verdict = "irc"\n')
    return fp


@pytest.fixture
def calls(monkeypatch):
    """How often mepd.find_ts and mepd.irc run (every caller looks them up in mepd.compute when it calls)."""
    n = {"find_ts": 0, "irc": 0}
    for name in n:
        real = getattr(mepd.compute, name)

        def counted(*a, _real=real, _name=name, **k):
            n[_name] += 1
            return _real(*a, **k)

        monkeypatch.setattr(mepd.compute, name, counted)
    return n


def _ends(name, charge):
    return ["--start", str(DATA / f"{name}_start.xyz"), "--end", str(DATA / f"{name}_end.xyz"), "--charge", str(charge),
            "--multiplicity", "1"]


def test_channels_follow_up_takes_the_leaf_results_and_runs_no_second_ts_or_irc(tmp_path, profile, calls, monkeypatch):
    import mepd.channel_search as cs

    def no_follow_up(*a, **k):
        raise AssertionError("the follow-up computed a transition state or an IRC again")

    monkeypatch.setattr(cs, "_optimize_ts_and_irc", no_follow_up)
    out = tmp_path / "out"
    res = CliRunner().invoke(app, ["channels", *_ends("two_step", 0), "-i", str(profile), "--workers", "1",
                                   "--no-parallel", "--max-pairs", "2", "-o", str(out)])
    assert res.exit_code == 0, res.output[-2000:]
    trees = sorted((out / "pairs").glob("*/tree"))
    steps = [json.loads(fp.read_text()) for t in trees for fp in t.glob("node_*_step.json")
             if "kept_from" not in json.loads(fp.read_text())["irc_step"]]
    with_ts = [s for s in steps if s["verdict"] in ("elementary", "split", "unconnected")]
    assert with_ts and calls["find_ts"] == len([s for s in steps if s["verdict"] != "band_minima"])
    assert calls["irc"] == len(with_ts)                                # one IRC per step, none after
    labels = sorted(p.name[:-4] for p in (out / "ts").glob("ts_pair_*_leaf_*.xyz") if not p.name.endswith("_irc.xyz"))
    stored = sorted(f"ts_{t.parent.name}_leaf_{fp.stem.split('_')[1]}" for t in trees for fp in t.glob("node_*_ts.xyz"))
    assert labels == stored and all((out / "ts" / f"{lab}_irc.xyz").exists() for lab in labels)
    assert (out / "channels").is_dir() and list((out / "channels").iterdir())
    for t in trees:                                                     # tree.json says what converged
        for rec in json.loads((t / "tree.json").read_text())["nodes"]:
            if rec.get("irc_step"):
                assert rec["converged"] is (rec["irc_step"]["verdict"] in ("elementary", "split", "unconnected"))


def test_run_recursive_with_tsopt_and_irc_writes_the_stored_results(tmp_path, profile, calls):
    out = tmp_path / "out"
    res = CliRunner().invoke(app, ["run", *_ends("one_step", -1), "-i", str(profile), "--recursive", "--use-tsopt",
                                   "--irc", "-o", str(out)])
    assert res.exit_code == 0, res.output[-2000:]
    assert calls == {"find_ts": 1, "irc": 1}                           # the step's own; the follow-up adds none
    assert "Using the IRC the path search already ran (ts_leaf_0)" in res.output
    assert (out / "ts_leaf_0.xyz").exists() and (out / "ts_leaf_0_irc.xyz").exists() and (out / "mep_output.xyz").exists()


def test_run_without_recursive_refuses_the_setting(tmp_path, profile):
    res = CliRunner().invoke(app, ["run", *_ends("one_step", -1), "-i", str(profile), "-o", str(tmp_path / "out")])
    assert res.exit_code == 1 and "--recursive" in res.output


def test_profile_load_refuses_what_was_not_measured(caplog):
    from mepd.errors import InputsError

    assert not hasattr(RunInputs().path_min_inputs, "step_verdict")     # "band" adds nothing to a profile
    for kw in ({"path_min_method": "NEB", "path_min_inputs": {"step_verdict": "irc"}},
               {"path_min_method": "GSM", "path_min_inputs": {"step_verdict": "irc"}},
               {"path_min_inputs": {"step_verdict": "irc", "barrier_cutoff_kcal": 40.0}},
               {"path_min_inputs": {"step_verdict": "irc", "defer_split_pieces": True}},
               {"path_min_inputs": {"step_verdict": "irc"}, "chain_inputs": {"frozen_atom_indices": [0]}},
               {"path_min_inputs": {"step_verdict": "sometimes"}},
               {"path_min_inputs": {"step_verdict": "irc", "fallback": "LST"}}):
        with pytest.raises(InputsError):
            RunInputs(**kw)
    with caplog.at_level("WARNING"):
        RunInputs(path_min_inputs={"step_verdict": "irc", "fallback": "none", "gsm_inputs": {"max_opt_iters": 500},
                                   "min_images": 3, "ts_fmax": 0.01, "pseudo_irc_amplitude": 0.2})
    assert "pseudo_irc_amplitude, ts_fmax" in caplog.text and "min_images" not in caplog.text
    assert "fallback" not in caplog.text and "gsm_inputs" not in caplog.text


def test_a_precomputed_irc_needs_an_already_optimized_ts(tmp_path):
    from mepd.cli_common import _optimize_ts_and_irc

    ri = RunInputs()
    with pytest.raises(ValueError):
        _optimize_ts_and_irc(object(), ri, tmp_path, run_irc=True, irc_chain=object())


def test_the_engines_tally_counts_this_process_and_is_never_reset():
    import mepd as m
    from mepd.engines import axtb_backend

    if not hasattr(axtb_backend, "call_counts"):
        pytest.skip("axtb_backend.call_counts is not on this build (engine file; the paper build leaves it out)")
    ri = RunInputs()
    node = m.load(DATA / "one_step_start.xyz", charge=-1, multiplicity=1)
    before = axtb_backend.call_counts()
    m.energies(node, ri.engine)
    freqs = m.frequencies(node, ri.engine)
    m.frequencies(node, ri.engine)                                      # the same geometry: served from the cache
    after = axtb_backend.call_counts()
    assert after["gradients"] - before["gradients"] >= 1 and after["hessians"] - before["hessians"] == 1
    assert after["hessians_cached"] - before["hessians_cached"] == 1 and len(freqs.wavenumbers_cm) > 0
    after["gradients"] = -1                                             # a copy: the tally itself is untouched
    assert axtb_backend.call_counts()["gradients"] >= before["gradients"] + 1


def test_a_band_trees_record_is_what_it_was():
    """tree.json of a search with step_verdict = "band" is unchanged: the same keys, `converged` as the path
    method set it."""
    from types import SimpleNamespace

    from mepd.tree_log import node_record

    data = SimpleNamespace(chain_trajectory=[1, 2], search_converged=True, path_method_used="GSM", fallback_reason="why",
                           pseudo_irc={"verdict": "split"})
    rec = node_record(SimpleNamespace(data=data, children=[], index=0))
    assert rec == {"leaf_status": None, "n_steps": 2, "converged": True, "split_criterion": None, "error": None,
                   "traceback": None, "n_rejected_pieces": 0, "path_method_used": "GSM", "fallback_reason": "why",
                   "pseudo_irc": {"verdict": "split"}, "outcome": "elementary", "why": "The path is one elementary step."}
    assert list(rec) == ["leaf_status", "n_steps", "converged", "split_criterion", "error", "traceback",
                         "n_rejected_pieces", "path_method_used", "fallback_reason", "pseudo_irc", "outcome", "why"]


@pytest.mark.skipif(__import__("shutil").which("gsm") is None, reason="no molecularGSM binary")
@pytest.mark.parametrize("gsm_fails", [False, True])
def test_channels_with_the_gsm_fallback_writes_and_reads_its_nodes(tmp_path, monkeypatch, gsm_fails):
    """The fallback end to end: every FSM string fails, so every piece is searched with GSM; channels writes the
    tree (tree.json's path_method_used / fallback_case), exports the GSM leaves' TS and IRC and classifies them.
    With GSM failing too, each piece ends failed at "path" with no string, and the run still finishes."""
    from mepd.pathminimizers.fneb import FreezingNEB
    from mepd.pathminimizers.gsm import GSM

    def boom(self):
        raise RuntimeError("forced failure (test)")

    monkeypatch.setattr(FreezingNEB, "optimize_chain", boom)
    if gsm_fails:
        monkeypatch.setattr(GSM, "optimize_chain", boom)
    prof = tmp_path / "irc.toml"
    prof.write_text('[path_min_inputs]\nstep_verdict = "irc"\ngsm_inputs = { nnodes = 9, node_threads = 1 }\n')
    out = tmp_path / "out"
    res = CliRunner().invoke(app, ["channels", *_ends("one_step", -1), "-i", str(prof), "--workers", "1",
                                   "--no-parallel", "--max-pairs", "1", "-o", str(out)])
    assert gsm_fails or res.exit_code == 0, res.output[-2000:]
    recs = [r for t in (out / "pairs").glob("*/tree") for r in json.loads((t / "tree.json").read_text())["nodes"]]
    stepped = [r for r in recs if r.get("irc_step")]
    assert stepped and all(r["irc_step"]["fallback_case"] == "failed_path" for r in stepped)
    if gsm_fails:     # no pair completed: channels says so; the failed node still says which attempts failed
        assert "No pairs completed successfully" in res.output
        assert all(r["leaf_status"] == "path_failed" and r["path_method_used"] == "GSM" for r in stepped)
        assert all(r["irc_step"]["verdict"] == "failed" and r["irc_step"]["stage"] == "path" for r in stepped)
        assert all(r["irc_step"]["other_attempt"]["path_method"] == "FSM" for r in stepped)
    else:
        assert all(r["path_method_used"] == "GSM" and r["fallback_reason"].startswith("[failed_path]") for r in stepped)
        assert any(r["irc_step"]["verdict"] == "elementary" for r in stepped)
        assert list((out / "ts").glob("ts_pair_*_leaf_*_irc.xyz")) and list((out / "channels").iterdir())
        steps = [json.loads(fp.read_text()) for fp in (out / "pairs").glob("*/tree/node_*_step.json")]
        assert all(s["path_method"] == "GSM" and s["other_attempt"]["path_method"] == "FSM" for s in steps
                   if "kept_from" not in s["irc_step"])


def test_a_gsm_nodes_record_says_how_its_gsm_runs_ended():
    from types import SimpleNamespace

    from mepd.tree_log import node_record

    att = [{"seeded": True, "stop": "max_iter", "converged": False, "opt_iters": 80}]
    data = SimpleNamespace(chain_trajectory=[1], search_converged=False, path_method_used="GSM", gsm_attempts=att)
    assert node_record(SimpleNamespace(data=data, children=[], index=0))["gsm_attempts"] == att
