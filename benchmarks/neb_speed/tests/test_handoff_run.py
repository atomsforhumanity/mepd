"""run_one's fall-back loop (methods with `fallback`) and the hand-off arm end to end on a small reaction."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

pytest.importorskip("axtb")

import methods  # noqa: E402
import run_one  # noqa: E402
from methods import Band, Method  # noqa: E402

RXN = "bs18_sn2"          # 6 atoms: a whole run takes a few seconds


def _highest_image_band(R, P, eng):
    import mepd

    path = mepd.interpolate(R, P)
    mepd.energies(path.nodes, eng)
    return Band(chain=path, guess=path.get_ts_node(), info={"from": "interpolation"})


def test_fallback_after_a_failed_refine(tmp_path, monkeypatch):
    import mepd
    from mepd.errors import ConvergenceError
    from mepd.inputs import TSInputs

    calls = {"refine": 0, "fallback": 0}

    def run_band(R, P, eng, seed, outdir):
        b = _highest_image_band(R, P, eng)
        b.resume = (R, P)
        return b

    def refine(guess, eng):
        calls["refine"] += 1
        if calls["refine"] == 1:
            raise ConvergenceError("refiner gave up (test)")
        return mepd.find_ts(guess, eng, **TSInputs().find_ts_keywords(eng))

    def fallback(band, eng, outdir):
        calls["fallback"] += 1
        return _highest_image_band(*band.resume, eng)

    m = Method(name="t_fb", run_band=run_band, settings=lambda s: {}, refine=refine, fallback=fallback)
    monkeypatch.setitem(methods.METHODS, "t_fb", m)
    monkeypatch.setattr(run_one, "METHODS", methods.METHODS)
    res = run_one.run(RXN, "t_fb", 0, tmp_path / "fb")
    assert calls == {"refine": 2, "fallback": 1}
    assert res["status"] == "verified"
    assert [a["outcome"] for a in res["handoff_attempts"]] == ["refine_failed"]
    assert "band" in res["counts"]["by_phase"] and "verify" in res["counts"]["by_phase"]

    # without a fallback the same refiner failure fails the run, as before
    calls.update(refine=0, fallback=0)
    m2 = Method(name="t_nofb", run_band=run_band, settings=lambda s: {}, refine=refine)
    monkeypatch.setitem(methods.METHODS, "t_nofb", m2)
    res2 = run_one.run(RXN, "t_nofb", 0, tmp_path / "nofb")
    assert res2["status"] == "failed" and res2["failure"].startswith("ts_refine: ConvergenceError")
    assert "handoff_attempts" not in res2


def test_handoff_arm_hands_off_and_reuses_the_mode_check_hessian(tmp_path):
    res = run_one.run(RXN, "handoff", 0, tmp_path / "ho")
    assert res["status"] == "verified" and res["band"]["handed_off"]
    ev = res["band"]["gate_events"]
    assert ev[-1]["action"] == "check_mode" and ev[-1]["passed"] and ev[-1]["cos"] >= 0.85
    sites = res["counts"]["by_site"]
    assert sites["band:HandoffNEB>mode_check"]["hess"] == 1
    # the refiner's starting Hessian is the gate's (same geometry): a cache hit, not a second Hessian
    assert sites["ts_refine:find_ts>ts_opt"]["hess"] == 0 and sites["ts_refine:find_ts>ts_opt"]["hess_cached"] == 1
    json.dumps(res, default=str)


def test_core_handoff_hands_off_through_neb_core_hooks(tmp_path):
    res = run_one.run(RXN, "core_handoff", 0, tmp_path / "core")
    assert res["status"] == "verified" and res["band"]["handed_off"] and res["band"]["reason"] == "stopped"
    sites = res["counts"]["by_site"]
    assert sum(v["hess"] for k, v in sites.items() if "mode_check" in k) == 1
    assert sites["ts_refine:find_ts>ts_opt"]["hess"] == 0 and sites["ts_refine:find_ts>ts_opt"]["hess_cached"] == 1
