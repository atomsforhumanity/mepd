"""team42/control: the IRC-driven splitter on FSM-TS (split_method's band_method hook, fsm_ts_band)."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

pytest.importorskip("axtb")

import methods  # noqa: E402
import run_one  # noqa: E402

RXN = "bs18_sn2"          # 6 atoms: a whole run takes a few seconds


def test_split_fsm_irc_is_fsm_ts_inside_the_same_splitter():
    fsm, ho = methods.METHODS["fsm_ts"], methods.METHODS["split_ho_irc"]
    for name in ("split_fsm_irc", "split_fsm_irc_nopirc"):
        s = methods.METHODS[name].settings(1)
        assert s["split"] == ho.settings(1)["split"]
        assert s["gi_inputs"] == fsm.settings(1)["gi_inputs"] and s["path_min_method"] == "FSM-TS"
        other = {k: v for k, v in s["path_min_inputs"].items() if k != "do_elem_step_checks"}
        assert other == {k: v for k, v in fsm.settings(1)["path_min_inputs"].items() if k != "do_elem_step_checks"}
    assert methods.METHODS["split_fsm_irc"].settings(0)["path_min_inputs"] == fsm.settings(0)["path_min_inputs"]
    assert methods.METHODS["split_fsm_irc_nopirc"].settings(0)["path_min_inputs"]["do_elem_step_checks"] is False


def test_split_fsm_irc_runs_fsm_ts_then_the_splitters_irc(tmp_path):
    res = run_one.run(RXN, "split_fsm_irc", 0, tmp_path / "fsm")
    assert res["status"] == "verified"
    sites = res["counts"]["by_site"]
    assert any(k.startswith("band:FSMTS>FreezingNEB") for k in sites)
    assert any(k.startswith("band:FSMTS>ts+pseudo_irc>min") for k in sites)       # FSM-TS's own pseudo-IRC kept
    assert any(k.startswith("band:split_irc>irc") for k in sites)                 # the splitter's IRC decides
    res2 = run_one.run(RXN, "split_fsm_irc_nopirc", 0, tmp_path / "nopirc")
    assert res2["status"] == "verified"
    assert not any("pseudo_irc" in k for k in res2["counts"]["by_site"] if k.startswith("band:FSMTS"))
    assert abs(res2["barrier_kcal"] - res["barrier_kcal"]) < 0.05


def test_fsm_ts_band_string_guess_and_one_fallback(tmp_path):
    import mepd
    from common import load_end
    from evaluate import Evaluator, counted_engine
    from splitter import fsm_ts_band

    R, P = load_end(RXN, "reactant"), load_end(RXN, "product")
    eng = counted_engine(Evaluator(R))
    m = fsm_ts_band("t")
    band = m.run_band(R, P, eng, 0, tmp_path)
    n = band.resume
    assert n is not None and n.path_method_used == "FSM" and n.ts_node is not None
    assert band.guess is n.ts_node                     # fsm_ts's own guess: FSM-TS's TS
    assert len(band.chain) > 3 and band.chain is not n.optimized       # FSM's string, not [R, TS, P]

    path = mepd.interpolate(R, P)
    mepd.energies(path.nodes, eng)

    def fake_fallback(reason, fsm_chain=None):          # FSM-TS's GSM fall-back, stubbed
        n.path_method_used, n.optimized, n.fallback_reason = "GSM", path, reason

    n._fallback = fake_fallback
    nb = m.fallback(band, eng, tmp_path)
    assert nb.chain is path and nb.guess is path.get_ts_node() and nb.resume is None
    assert nb.info["fallback"]["path_method_used"] == "GSM"
    assert m.fallback(nb, eng, tmp_path) is None       # once: a GSM / NEB band has no fall-back

    nop = fsm_ts_band("t2", {"do_elem_step_checks": False}).run_band(R, P, eng, 0, tmp_path)
    assert nop.resume.ts_node is None and nop.guess is nop.chain.get_ts_node()   # the string's highest image
