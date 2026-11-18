"""team42/split: the splitter's decision rules (split_rules.py) and the driver (splitter.split_route) on a model
surface, without mepd or an engine."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from split_rules import (SplitParams, accept_minimum, after_connect, apply_shortcuts, band_split_points,  # noqa: E402
                         label_end, may_split, pieces, shortcut_side)
from splitter import Ops, split_route  # noqa: E402

KCAL = 627.509474


# ---------------------------------------------------------------- decision rules
def test_label_end():
    assert label_end("a", "a", "b") == "A"
    assert label_end("b", "a", "b") == "B"
    assert label_end("c", "a", "b", behind=("c",)) == "behind"
    assert label_end("d", "a", "b", behind=("c",), ahead=("d",)) == "ahead"
    assert label_end("x", "a", "b", behind=("c",)) == "new"


@pytest.mark.parametrize("labels,same,want", [
    (("A", "B"), False, "leaf"), (("B", "A"), False, "leaf"),
    (("A", "new"), False, "split"), (("new", "B"), False, "split"),
    (("new", "new"), False, "split2"), (("new", "new"), True, "retry"),
    (("A", "A"), False, "retry"), (("B", "B"), False, "retry"),
    (("A", "ahead"), False, "shortcut"), (("behind", "B"), False, "shortcut"),
    (("A", "behind"), False, "retry"), (("ahead", "B"), False, "retry"), (("ahead", "behind"), False, "retry"),
])
def test_after_connect(labels, same, want):
    assert after_connect(labels, same) == want


def test_pieces_in_path_order():
    assert pieces(("A", "new")) == [("leaf", "A", "e1"), ("todo", "e1", "B")]
    assert pieces(("new", "A")) == [("leaf", "A", "e0"), ("todo", "e0", "B")]
    assert pieces(("B", "new")) == [("todo", "A", "e1"), ("leaf", "e1", "B")]
    assert pieces(("new", "new"), first_nearer_a=False) == [("todo", "A", "e1"), ("leaf", "e1", "e0"), ("todo", "e0", "B")]
    with pytest.raises(ValueError):
        pieces(("A", "B"))


def test_accept_minimum_guards():
    p = SplitParams(max_minimum_kcal=150.0)
    assert accept_minimum(-1.0 + 10 / KCAL, -1.0 + 50 / KCAL, -1.0, p) == (True, "ok")
    assert not accept_minimum(-1.0 + 60 / KCAL, -1.0 + 50 / KCAL, -1.0, p)[0]          # above its TS
    assert not accept_minimum(-1.0 + 396 / KCAL, -1.0 + 400 / KCAL, -1.0, p)[0]        # SCF-failure-like end
    assert not accept_minimum(float("nan"), 0.0, -1.0, p)[0]


def test_may_split_limits():
    p = SplitParams(max_depth=2, max_leaves=3)
    assert may_split(0, 1, 1, p)[0]
    assert not may_split(2, 1, 1, p)[0]                  # depth
    assert may_split(0, 2, 1, p)[0] and not may_split(0, 3, 1, p)[0]   # 3 steps + 1 > 3


def test_band_split_points_dedupes_species_runs():
    assert band_split_points(["a", "x", "x", "b", "y", None], "a", "b") == [1, 4]
    assert band_split_points(["a", "b"], "a", "b") == []


def test_shortcut_side():
    assert shortcut_side(("A", "ahead")) == "forward"
    assert shortcut_side(("behind", "B")) == "backward"
    assert shortcut_side(("A", "behind")) is None
    assert shortcut_side(("A", "B")) is None and shortcut_side(None) is None


def test_apply_shortcuts():
    # route R-Y (shortcut: R->X found instead), Y-X, X-P: the Y-X leaf is bypassed
    keep, applied = apply_shortcuts(["R", "Y", "X"], ["X", "X", "P"], ["forward", None, None])
    assert keep == [0, 2] and applied == [(0, True)]
    # a forward shortcut straight to the route's end drops everything after it
    keep, _ = apply_shortcuts(["R", "Y"], ["P", "P"], ["forward", None])
    assert keep == [0]
    # backward: R-X, X-Y, (shortcut X->P found for piece Y-P): the X-Y leaf is bypassed
    keep, applied = apply_shortcuts(["R", "X", "X"], ["X", "Y", "P"], [None, None, "backward"])
    assert keep == [0, 2] and applied == [(2, True)]
    # a forward shortcut to a minimum that lies behind it does not apply
    keep, applied = apply_shortcuts(["R", "X", "Y"], ["X", "Y", "X"], [None, None, "forward"])
    assert keep == [0, 1, 2] and applied == [(2, False)]


# ---------------------------------------------------------------- the driver on a model surface
class _Chain(list):
    @property
    def energies(self):
        return np.array([n.e for n in self])


class _Node:
    def __init__(self, x, f):
        self.x, self.e, self.coords = float(x), float(f(x)), np.array([float(x)])


class _Band:
    def __init__(self, chain, guess, resumable=True):
        self.chain, self.guess, self.info, self.resume = chain, guess, {}, resumable


class Model:
    """1-D surface E(x) = h(x) (1 - cos 2 pi x) / 2 with minima at the integers and barriers between them
    whose heights h(x) sets; the band is a straight string of images, the refiner a Newton search for E' = 0,
    the IRC a steepest descent from the TS +- 0.05, signatures the nearest integer."""

    def __init__(self, h=lambda x: 1.0 + 0.5 * x, shift=lambda x: 0.0, n_images=4, bad_refine=0):
        self.h, self.shift, self.n, self.bad_refine = h, shift, n_images, bad_refine
        self.calls = {"band": 0, "refine": 0, "connect": 0, "fallback": 0}

    def E(self, x):
        return self.h(x) * (1 - np.cos(2 * np.pi * x)) / 2 + self.shift(x)

    def dE(self, x, d=1e-6):
        return (self.E(x + d) - self.E(x - d)) / (2 * d)

    def node(self, x):
        return _Node(x, self.E)

    def band(self, A, B):
        self.calls["band"] += 1
        ch = _Chain(self.node(x) for x in np.linspace(A.x, B.x, self.n))
        return _Band(ch, max(ch[1:-1], key=lambda n: n.e))

    def fallback(self, band):
        self.calls["fallback"] += 1
        return _Band(band.chain, band.guess, resumable=False) if band.resume else None

    def refine(self, guess):
        self.calls["refine"] += 1
        if self.calls["refine"] <= self.bad_refine:
            raise RuntimeError("refiner failed")
        x = guess.x
        for _ in range(50):
            d2 = (self.dE(x + 1e-4) - self.dE(x - 1e-4)) / 2e-4
            x -= self.dE(x) / d2
        return self.node(x)

    def descend(self, x):
        for _ in range(20000):
            g = self.dE(x)
            if abs(g) < 1e-8:
                break
            x -= 0.002 * g
        return self.node(x)

    def connect(self, ts):
        self.calls["connect"] += 1
        return [self.descend(ts.x - 0.05), self.descend(ts.x + 0.05)]

    def ops(self):
        return Ops(band=self.band, fallback=self.fallback, refine=self.refine, connect=self.connect,
                   confirm=lambda n: n, minimize=lambda n: self.descend(n.x), signature=lambda n: int(round(n.x)),
                   energy=lambda n: n.e, distance=lambda a, b: abs(a.x - b.x))


def _route(m, x0=0.0, x1=2.0, p=SplitParams()):
    leaves, info = split_route(m.node(x0), m.node(x1), m.ops(), p)
    return [(round(lf.start.x), round(lf.end.x)) for lf in leaves], leaves, info


def test_two_step_split_at_the_irc_minimum():
    m = Model()   # barriers at 0.5 (1.25) and 1.5 (1.75); the 4-image band rises monotonically to x=4/3, hiding x=1
    steps, leaves, info = _route(m)
    assert steps == [(0, 1), (1, 2)]
    assert all(lf.status.startswith("elementary") for lf in leaves)
    assert [round(lf.guess.x, 3) for lf in leaves] == pytest.approx([0.5, 1.5], abs=0.05)
    assert info["path_searches"] == 2 and m.calls["fallback"] == 0
    assert "split_band" not in [e["event"] for e in info["events"]]
    # the intermediate end is the IRC's own minimized end, shared by both steps
    assert leaves[0].end is leaves[1].start


def test_three_step_route_and_leaf_limit():
    m = Model(h=lambda x: 1.0 + 0.3 * (x - 1.4) ** 2, n_images=5)      # minima 0..3
    steps, leaves, info = _route(m, 0.0, 3.0)
    assert steps == [(0, 1), (1, 2), (2, 3)]
    assert leaves[1].status == "elementary (split2)"      # the middle TS came first: both its ends are new
    # runaway guard: the middle split would make 3 steps > 2, so the route is reported unsplit
    steps, leaves, _ = _route(Model(h=lambda x: 1.0 + 0.3 * (x - 1.4) ** 2, n_images=5), 0.0, 3.0,
                              SplitParams(max_leaves=2))
    assert steps == [(0, 3)] and leaves[0].status == "unsplit:leaf limit 2"
    # depth guard: no split below depth 1, so the second piece stays one (unsplit) step
    steps, leaves, _ = _route(Model(), 0.0, 2.0, SplitParams(max_depth=0))
    assert steps == [(0, 2)] and leaves[0].status == "unsplit:depth limit 0"


def test_single_step_is_one_leaf():
    m = Model()
    steps, leaves, info = _route(m, 0.0, 1.0)
    assert steps == [(0, 1)] and leaves[0].status == "elementary" and info["path_searches"] == 1


def test_conformer_ends_need_no_step():
    m = Model()
    leaves, info = split_route(m.node(0.0), m.node(0.02), m.ops())
    assert leaves == [] and info["path_searches"] == 0


def test_energy_guard_refuses_a_high_minimum():
    # the intermediate at x=1 sits 200 kcal/mol above the floor (an SCF-failure-like end): no split there
    m = Model(h=lambda x: 400 / KCAL, shift=lambda x: 200 / KCAL * np.exp(-((x - 1) / 0.6) ** 2))
    steps, leaves, _ = _route(m)
    assert steps == [(0, 2)] and leaves[0].status.startswith("unsplit:")


def test_refine_failure_falls_back_once_then_reports_no_ts():
    m = Model(bad_refine=1)
    steps, leaves, _ = _route(m, 0.0, 1.0)
    assert steps == [(0, 1)] and leaves[0].status == "elementary" and m.calls["fallback"] == 1
    m = Model(bad_refine=99)
    _, leaves, _ = _route(m, 0.0, 1.0)
    assert leaves[0].guess is None and leaves[0].status.startswith("unconnected:refine")


def test_band_minimum_splits_before_any_ts():
    # a visible intermediate: an 11-image straight band holds an image at x=1
    m = Model(n_images=11)
    steps, leaves, info = _route(m)
    events = [e["event"] for e in info["events"]]
    assert "split_band" in events and steps == [(0, 1), (1, 2)]


def test_species_identity_is_verifications():
    """Species (the mepd wiring's identity): conformers / rigid copies alike, a mirror image (same signature,
    other stereo) not: the identity verification uses, so the splitter never makes a leaf that cannot verify."""
    mepd = pytest.importorskip("mepd")
    from splitter import Species

    a = mepd.from_smiles("[C@H](F)(Cl)Br")
    X = np.asarray(a.coords, float)
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rotated = a.update_coords(X @ rot.T)
    mirror = a.update_coords(X * np.array([-1.0, 1.0, 1.0]))
    assert Species(a) == Species(a) and Species(a) == Species(rotated)
    assert Species(a).sig == Species(mirror).sig and Species(a) != Species(mirror)
    assert hash(Species(a)) == hash(Species(mirror))
