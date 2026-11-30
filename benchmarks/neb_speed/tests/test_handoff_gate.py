"""The hand-off gate's pure functions (handoff_gate.py): tangents, forces, intermediates, the lowest mode,
the gate's decisions and what a refined TS's verification means for the band."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import handoff_gate as hg  # noqa: E402

KCAL = 1 / hg.HARTREE_TO_KCAL


def _band(energies_kcal, natoms=3, seed=0):
    """A straight band along x of atom 0 (images 0.5 bohr apart), the other atoms fixed."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(natoms, 3)) * 2.0
    X = np.array([base + np.array([[0.5 * i, 0, 0]] + [[0, 0, 0]] * (natoms - 1)) for i in range(len(energies_kcal))])
    E = np.asarray(energies_kcal, float) * KCAL
    return X, E


def test_improved_tangent_matches_mepd():
    pytest.importorskip("mepd")
    from mepd.chainhelpers import _create_tangent_path

    class N:
        def __init__(self, x, e):
            self.coords, self.energy = x, e

    rng = np.random.default_rng(1)
    for es in ([0, 1, 2], [2, 1, 0], [0, 2, 1], [1, 2, 0], [0, -1, 0.5], [1, 1, 1]):
        x = rng.normal(size=(3, 4, 3))
        t = _create_tangent_path(N(x[0], es[0]), N(x[1], es[1]), N(x[2], es[2]))
        ours = hg.improved_tangent(x[0], x[1], x[2], *es)
        assert np.allclose(ours, t / np.linalg.norm(t))


def test_perp_force_removes_the_tangent_component():
    X, E = _band([0, 2, 5, 2, 0])
    T = hg.tangents(X, E)
    G = 0.03 * T                                     # all along the path
    assert np.allclose(hg.perp_forces(X, E, G), 0)
    G[2, 1, 2] = 0.01                                # one atom pushed off the path
    f = hg.perp_forces(X, E, G)
    assert f[2] == pytest.approx(0.01) and f[0] == f[-1] == 0


def test_interior_minima():
    assert hg.interior_minima(np.array([0, 5, 10, 5, 0]) * KCAL) == []
    assert hg.interior_minima(np.array([0, 8, 3, 9, 1]) * KCAL) == [2]           # an intermediate between two maxima
    assert hg.interior_minima(np.array([0, 8, 7.8, 9, 1]) * KCAL) == []          # a dip under 0.5 kcal/mol: noise
    assert hg.interior_minima(np.array([0, -3, 4, 8, 1]) * KCAL) == []           # a well next to an end: no maximum before it
    assert hg.interior_minima(np.array([0, 2, -3, 4, 8, 1]) * KCAL) == [2]       # a complex behind a small bump


def test_lowest_mode_projects_rigid_body_motion():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(4, 3))
    B = hg.rigid_body_basis(x)
    assert B.shape == (12, 6) and np.allclose(B.T @ B, np.eye(6))
    P = np.eye(12) - B @ B.T
    # an internal mode with curvature -0.2, everything else internal +0.5; a translation with -5 added
    v = P @ rng.normal(size=12)
    v /= np.linalg.norm(v)
    H = 0.5 * P - 0.7 * np.outer(v, v) - 5.0 * np.outer(B[:, 0], B[:, 0])
    lam, w = hg.lowest_mode(H, x)
    assert lam == pytest.approx(-0.2)
    assert hg.alignment(w, v) == pytest.approx(1.0)


def _grads_with_ci_force(X, E, f_ci, f_others):
    """Gradients whose perpendicular part is f_ci at the highest interior image and f_others elsewhere."""
    T = hg.tangents(X, E)
    ci = hg.climbing_index(E)
    G = np.zeros_like(X)
    for i in range(1, len(X) - 1):
        n = np.zeros_like(X[i])
        n[1, 1] = 1.0
        n -= np.vdot(n, T[i]) * T[i]
        n /= np.linalg.norm(n[1])
        G[i] = (f_ci if i == ci else f_others) * n + 0.02 * T[i]
    return G


def test_gate_climbs_then_latches_then_asks_for_the_mode():
    p = hg.GateParams(climb_frac=0.5, stop_frac=0.2, cos_min=0.85, latch=2)
    X, E = _band([0, 4, 9, 4, 0])
    s = hg.GateState()
    s, a, info = hg.gate_step(s, p, X, E, _grads_with_ci_force(X, E, 0.05, 0.10))
    assert a == "continue" and info["f0"] == pytest.approx(0.10)
    s, a, _ = hg.gate_step(s, p, X, E, _grads_with_ci_force(X, E, 0.01, 0.04))
    assert a == "climb_on" and s.climbing
    ids = [0, 1, 2, 3, 4]
    s, a, _ = hg.gate_step(s, p, X, E, _grads_with_ci_force(X, E, 0.03, 0.04), ids)
    assert a == "continue"                                        # CI force 0.03 > 0.2 * F0
    s = replace(s, ci_same=0)
    s, a, _ = hg.gate_step(s, p, X, E, _grads_with_ci_force(X, E, 0.015, 0.04), ids)
    assert a == "continue"                                        # below, but the latch wants 2 evaluations
    s, a, _ = hg.gate_step(s, p, X, E, _grads_with_ci_force(X, E, 0.015, 0.04), ids)
    assert a == "check_mode"
    s2, a2, _ = hg.gate_step(s, p, X, E, _grads_with_ci_force(X, E, 0.015, 0.04), [9, 9, 7, 9, 9])
    assert a2 == "continue" and s2.ci_same == 1                  # a new climbing image resets the latch


def test_gate_never_hands_off_a_band_with_an_intermediate():
    p = hg.GateParams(latch=1, cos_min=None)
    X, E = _band([0, 8, 3, 9, 1])
    s = hg.GateState(f0=1.0, climbing=True)
    s, a, info = hg.gate_step(s, p, X, E, _grads_with_ci_force(X, E, 1e-4, 1e-4))
    assert a == "continue" and info["minima"] == [2]
    X, E = _band([0, 8, 7.8, 9, 1])
    s, a, _ = hg.gate_step(hg.GateState(f0=1.0, climbing=True), p, X, E, _grads_with_ci_force(X, E, 1e-4, 1e-4))
    assert a == "stop"                                            # no alignment gate: the fixed-threshold control


def test_mode_check_pass_fail_and_exhaustion():
    p = hg.GateParams(cos_min=0.85, recheck_factor=0.5, max_checks=2)
    X, E = _band([0, 4, 9, 4, 0])
    ci = 2
    tau = hg.improved_tangent(X[1], X[2], X[3], E[1], E[2], E[3]).ravel()
    B = hg.rigid_body_basis(X[ci])
    P = np.eye(9) - B @ B.T
    t = P @ tau
    t /= np.linalg.norm(t)
    good = 0.3 * P - 0.5 * np.outer(t, t)
    s, ok, info = hg.mode_check(hg.GateState(f0=0.1, climbing=True), p, good, X, E, ci, 0.01)
    assert ok and s.stopped and info["cos"] > 0.85 and info["lambda"] < 0
    other = P @ np.eye(9)[7]
    other -= np.dot(other, t) * t
    other /= np.linalg.norm(other)
    bad = 0.3 * P - 0.5 * np.outer(other, other)
    s, ok, info = hg.mode_check(hg.GateState(f0=0.1, climbing=True), p, bad, X, E, ci, 0.01)
    assert not ok and s.next_level == pytest.approx(0.005) and not s.exhausted
    s, ok, _ = hg.mode_check(s, p, bad, X, E, ci, 0.004)
    assert not ok and s.exhausted and s.n_checks == 2
    positive = 0.3 * P                                             # aligned but no negative curvature
    _, ok, _ = hg.mode_check(hg.GateState(f0=0.1), p, positive + 0.1 * np.outer(t, t), X, E, ci, 0.01)
    assert not ok


def test_after_refine():
    assert hg.after_refine("verified", ["R", "P"]) == "accept"
    assert hg.after_refine("verified", ["P", "other"]) == "split"     # an intermediate: the splitter's
    for ends in (["R", "R"], ["P", "P"], ["other", "other"]):
        assert hg.after_refine("verified", ends) == "fallback"
    assert hg.after_refine("refine_failed") == "fallback"
    assert hg.after_refine("not_first_order") == "fallback"


def test_rigid_tangent_has_no_rigid_part():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(5, 4, 3))
    E = np.array([0, 2, 5, 3, 1.0]) * KCAL
    T = hg.tangents(X, E, rigid=True)
    for i in range(1, 4):
        B = hg.rigid_body_basis(X[i])
        assert np.allclose(B.T @ T[i].ravel(), 0, atol=1e-10)
        assert np.linalg.norm(T[i]) == pytest.approx(1.0)
