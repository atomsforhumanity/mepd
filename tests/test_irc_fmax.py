"""An IRC branch ends at mepd.engines.engine.IRC_FMAX whichever optimizer follows it (Sella or qcopt)."""
from __future__ import annotations

import types

import pytest
from qcdata import Structure

import mepd.engines._qcopt as Q
from mepd.engines.engine import IRC_FMAX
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
