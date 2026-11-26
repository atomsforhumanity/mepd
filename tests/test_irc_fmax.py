"""An IRC takes mepd.engines.engine's IRC_FMAX and IRC_MAX_STEPS whichever optimizer follows it (Sella or qcopt), and
its end checks say how each branch ended."""
from __future__ import annotations

import types

import pytest
from qcdata import Structure

import mepd.engines._qcopt as Q
from mepd.engines.engine import IRC_FMAX, IRC_MAX_STEPS
from mepd.nodes.node import StructureNode

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"


class _Stop(Exception):
    pass


def _qcopt_irc_keywords(monkeypatch, keywords):
    """The keywords mepd's qcopt IRC hands to qcopt.irc (a fake qcopt that stops there)."""
    seen = {}

    def irc(structure, gradient, *, hessian=None, evaluator=None, **kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(Q, "_qcopt", lambda: types.SimpleNamespace(FunctionEvaluator=lambda *a, **k: None, irc=irc))
    with pytest.raises(_Stop):
        Q.irc(object(), StructureNode(structure=Structure.from_xyz(WATER)), keywords)
    return seen


def test_the_qcopt_irc_ends_where_the_sella_irc_does(monkeypatch):
    assert IRC_FMAX == 0.01                                     # eV/Angstrom, the Sella path's end since before
    assert _qcopt_irc_keywords(monkeypatch, None)["gmax"] == pytest.approx(IRC_FMAX * Q._FORCE)
    assert _qcopt_irc_keywords(monkeypatch, None)["gmax"] < 5e-4    # tighter than qcopt's own default
    assert _qcopt_irc_keywords(monkeypatch, {"fmax": 0.05})["gmax"] == pytest.approx(0.05 * Q._FORCE)
    assert _qcopt_irc_keywords(monkeypatch, {"gmax": 1e-4})["gmax"] == 1e-4     # qcopt's own keyword, as given


def test_the_qcopt_irc_takes_up_to_as_many_steps_as_sellas(monkeypatch):
    kw = _qcopt_irc_keywords(monkeypatch, None)
    assert kw["max_steps"] == IRC_MAX_STEPS == 3000                     # qcopt's own: 300
    assert "step_size" not in kw                                       # qcopt's own step (see IRC_MAX_STEPS's note)
    given = _qcopt_irc_keywords(monkeypatch, {"steps": 50, "dx": 0.2})
    assert given["max_steps"] == 50 and given["step_size"] == pytest.approx(0.2 * 1.8897261246, rel=1e-6)


def test_end_checks_say_how_each_branch_ended_and_how_far_from_flat(caplog):
    import numpy as np

    import mepd.compute as C
    from mepd.chain import Chain

    def node(fmax_ev_a):
        n = StructureNode(structure=Structure.from_xyz(WATER))
        g = np.zeros((3, 3))
        g[1, 0] = fmax_ev_a / 51.42206751119721                          # eV/Angstrom -> Hartree/bohr
        n._cached_gradient = g
        return n

    chain = Chain.model_validate({"nodes": [node(0.004), node(0.5), node(0.0142)]})
    chain._irc_branch_ends = {"first": "converged", "last": "max steps"}

    class Engine:
        def compute_irc_chain(self, ts, keywords=None):
            return chain

    with caplog.at_level("WARNING"):
        res = C.irc(chain.nodes[1], Engine(), minimize_ends=False)
    first, last = res.end_checks
    assert (first.branch_end, last.branch_end) == ("converged", "max steps")
    assert first.raw_fmax_ev_a == pytest.approx(0.004) and last.raw_fmax_ev_a == pytest.approx(0.0142)
    assert "last end stopped at 0.0142" in caplog.text and "first end" not in caplog.text
    assert first.status == last.status == "not_checked"


def test_an_end_check_record_without_the_new_fields_still_reads():
    from mepd.irc_ends import EndCheck, classify_irc_end

    c = classify_irc_end([12.0, 80.0], branch_end="converged (flat)", raw_fmax_ev_a=0.012)
    assert EndCheck.from_dict(c.to_dict()) == c
    old = {k: v for k, v in c.to_dict().items() if k not in ("branch_end", "raw_fmax_ev_a")}
    assert EndCheck.from_dict(old).raw_fmax_ev_a is None and EndCheck.from_dict(old).status == "minimum"


def test_a_failed_qcopt_irc_is_run_again_with_sella_and_says_so(monkeypatch, caplog):
    pytest.importorskip("axtb")
    from mepd.chain import Chain
    from mepd.engines.gxtb import GXTBCalculator
    from mepd.errors import ElectronicStructureError

    eng = GXTBCalculator(backend="axtb", n_parallel=1)
    assert eng._ts_optimizer() == "qcopt"
    ts = StructureNode(structure=Structure.from_xyz(WATER))

    def failing(engine, node, keywords):
        raise ElectronicStructureError(msg="qcopt IRC failed: the reverse branch did not go downhill from the "
                                           "transition state")

    class Sella:
        def compute_irc_chain(self, ts_node, keywords=None):
            return Chain.model_validate({"nodes": [ts_node.copy(), ts_node.copy(), ts_node.copy()]})

    monkeypatch.setattr(Q, "irc", failing)
    monkeypatch.setattr(GXTBCalculator, "_as_ase_engine_for_node", lambda self, node: Sella())
    with caplog.at_level("WARNING"):
        chain = eng.compute_irc_chain(ts, keywords={"fmax": 0.01})
    code = "sella (qcopt: the reverse branch did not go downhill from the transition state)"
    assert chain._irc_branch_ends == {"first": code, "last": code}
    assert "running the IRC with Sella instead" in caplog.text
