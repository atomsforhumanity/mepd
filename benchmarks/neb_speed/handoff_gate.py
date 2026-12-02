"""The hand-off gate (team42/handoff): when to switch on the climbing image, when to stop the band and hand
its climbing image to a single-ended TS refiner, and when the refined TS sends the band back to work.

Pure functions of plain arrays (bohr, Hartree, Hartree/bohr): coordinates X (n_images, N, 3), energies E
(n_images,), gradients G (n_images, N, 3), and, for the mode check, a Cartesian Hessian (3N, 3N). No mepd,
no engine, no files: the state is a plain dataclass handed back with every decision, so the gate ports onto
any band optimizer that steps on arrays (BRIEF, "Interface arms build to").

The rule (`gate_step`, `mode_check`):
  F0           the largest perpendicular force over the interior images of the first band evaluated;
  climb on     once that largest force falls to `climb_frac` x F0 (the highest image climbs from then on);
  candidate    climbing, the band holds no intermediate (`interior_minima`), the climbing image has been the
               same image for `latch` evaluations, and its perpendicular force is <= `stop_frac` x F0
               (and <= the next re-check level after a failed mode check);
  stop         a candidate whose lowest Hessian mode (rigid-body modes projected out) has a negative
               eigenvalue and |cos| >= `cos_min` with the band's tangent at the climbing image (its
               rigid-body part projected out too). Without
               the alignment gate (`cos_min` None) a candidate stops at once (the fixed-threshold control
               the catalogue warns about). A failed check sets the next re-check at `recheck_factor` x the
               force it failed at; after `max_checks` failed checks the band runs to its own end.
Forces are the largest atomic norm of the perpendicular gradient (the "max force" of ORCA and ASE).
`after_refine` says what the verification of a refined TS means for the band (fall back or not).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class GateParams:
    # defaults: the setting recommended from the dev-split sweep (seed 0, 2026-11-17, team42/handoff NOTES.md)
    climb_frac: float = 0.5        # climbing image on at max |F_perp| <= climb_frac * F0
    stop_frac: float = 0.5         # hand-off candidate at |F_perp(CI)| <= stop_frac * F0
    cos_min: float | None = 0.7    # alignment of the lowest Hessian mode with the tangent (None: no mode check)
    latch: int = 2                 # evaluations the climbing image must have been the same image
    recheck_factor: float = 0.5    # after a failed mode check: the next check at this x the failed force
    max_checks: int = 3            # mode checks (Hessians) at most per band
    min_drop_kcal: float = 0.5     # an interior image this far below the maxima on both sides is an intermediate
    rigid_tangent: bool = False    # forces against the tangent without its rigid-body part (as neb_core's
                                   # rigid_tangent; mepd's neb.py keeps it)


@dataclass(frozen=True)
class GateState:
    f0: float | None = None
    climbing: bool = False
    ci_id: object = None           # the climbing image's id (identity, not index)
    ci_same: int = 0               # consecutive evaluations with the same climbing image
    n_checks: int = 0
    next_level: float | None = None   # a re-check needs |F_perp(CI)| at or below this (after a failed check)
    stopped: bool = False
    exhausted: bool = False
    log: tuple = field(default_factory=tuple)


HARTREE_TO_KCAL = 627.509474


def improved_tangent(x_prev, x, x_next, e_prev, e, e_next) -> np.ndarray:
    """Henkelman-Jonsson improved tangent at an interior image (unit vector, same shape as x); the same
    rule as mepd's chainhelpers._create_tangent_path."""
    tp, tm = x_next - x, x - x_prev
    if e_next > e > e_prev:
        t = tp
    elif e_next < e < e_prev:
        t = tm
    else:
        dmax = max(abs(e_next - e), abs(e_prev - e))
        dmin = min(abs(e_next - e), abs(e_prev - e))
        if e_next > e_prev:
            t = dmax * tp + dmin * tm
        elif e_next < e_prev:
            t = dmin * tp + dmax * tm
        else:
            t = 0.5 * (tp + tm)
    n = np.linalg.norm(t)
    return t / n if n > 0 else t


def tangents(X, E, rigid: bool = False) -> np.ndarray:
    """Unit tangents of every image (zeros at the two ends); `rigid`: with translation and rotation about
    the image's centroid removed (Cartesian-orthogonal), then renormalized."""
    X, E = np.asarray(X, float), np.asarray(E, float)
    T = np.zeros_like(X)
    for i in range(1, len(X) - 1):
        t = improved_tangent(X[i - 1], X[i], X[i + 1], E[i - 1], E[i], E[i + 1])
        if rigid:
            B = rigid_body_basis(X[i])
            t = (t.ravel() - B @ (B.T @ t.ravel())).reshape(t.shape)
            n = np.linalg.norm(t)
            t = t / n if n > 0 else t
        T[i] = t
    return T


def perp(g, tau) -> np.ndarray:
    g = np.asarray(g, float)
    return g - np.vdot(g, tau) * tau


def max_atom_norm(v) -> float:
    v = np.asarray(v, float).reshape(-1, 3)
    return float(np.max(np.linalg.norm(v, axis=1))) if v.size else 0.0


def perp_forces(X, E, G, rigid: bool = False) -> np.ndarray:
    """Largest atomic |perpendicular gradient| of each image (0 at the ends)."""
    T = tangents(X, E, rigid)
    G = np.asarray(G, float)
    f = np.zeros(len(G))
    for i in range(1, len(G) - 1):
        f[i] = max_atom_norm(perp(G[i], T[i]))
    return f


def climbing_index(E) -> int:
    """The highest interior image."""
    E = np.asarray(E, float)
    return int(np.argmax(E[1:-1])) + 1


def interior_minima(E, min_drop_kcal: float = 0.5) -> list[int]:
    """Interior images that are local minima of the band's profile with a maximum at least `min_drop_kcal`
    above them on each side: an intermediate the band holds (MSMEP would split there). The ends count as
    the profile's boundary, not as maxima."""
    E = np.asarray(E, float) * HARTREE_TO_KCAL
    out = []
    for i in range(2, len(E) - 2):            # a maximum needs an interior image on each side
        if E[i] < E[i - 1] and E[i] <= E[i + 1] \
                and E[1:i].max() - E[i] >= min_drop_kcal and E[i + 1:-1].max() - E[i] >= min_drop_kcal:
            out.append(i)
    return out


def rigid_body_basis(x) -> np.ndarray:
    """Orthonormal basis (3N, k) of the translations and infinitesimal rotations at geometry x (N, 3)."""
    x = np.asarray(x, float).reshape(-1, 3)
    c = x - x.mean(axis=0)
    n = len(x)
    vecs = []
    for a in range(3):
        t = np.zeros((n, 3))
        t[:, a] = 1.0
        vecs.append(t.ravel())
    for a in range(3):
        e = np.zeros(3)
        e[a] = 1.0
        vecs.append(np.cross(e, c).ravel())
    B = np.array(vecs).T
    u, s, _ = np.linalg.svd(B, full_matrices=False)
    return u[:, s > 1e-8 * s.max()]


def lowest_mode(H, x) -> tuple[float, np.ndarray]:
    """Lowest eigenvalue and unit eigenvector (3N) of the Cartesian Hessian with rigid-body motion projected
    out (P H P, the rigid-body directions pushed to a large value so they are never the lowest)."""
    H = np.asarray(H, float)
    H = 0.5 * (H + H.T)
    B = rigid_body_basis(x)
    P = np.eye(len(H)) - B @ B.T
    Hp = P @ H @ P + B @ B.T * (abs(np.trace(H)) + 1.0)
    w, v = np.linalg.eigh(Hp)
    return float(w[0]), v[:, 0]


def alignment(v, tau) -> float:
    """|cos| between a mode and a tangent (both flattened)."""
    v, tau = np.ravel(v), np.ravel(tau)
    d = np.linalg.norm(v) * np.linalg.norm(tau)
    return float(abs(np.dot(v, tau)) / d) if d > 0 else 0.0


def gate_step(state: GateState, p: GateParams, X, E, G, ids=None) -> tuple[GateState, str, dict]:
    """One decision on a freshly evaluated band. Returns (state, action, info); action is
    'continue', 'climb_on' (switch the climbing image on before the next step), 'check_mode' (the climbing
    image is a hand-off candidate: compute the lowest mode there and call `mode_check`), or 'stop' (hand
    off now: no mode check asked for)."""
    X, E, G = np.asarray(X, float), np.asarray(E, float), np.asarray(G, float)
    ids = list(ids) if ids is not None else list(range(len(E)))
    f = perp_forces(X, E, G, p.rigid_tangent)
    fmax = float(f[1:-1].max()) if len(f) > 2 else 0.0
    ci = climbing_index(E)
    mins = interior_minima(E, p.min_drop_kcal)
    s = state
    if s.f0 is None:
        s = replace(s, f0=fmax)
    same = s.ci_same + 1 if ids[ci] == s.ci_id else 1
    s = replace(s, ci_id=ids[ci], ci_same=same)
    info = {"fmax": fmax, "f_ci": float(f[ci]), "f0": s.f0, "ci": ci, "ci_same": same, "minima": mins}
    if s.stopped or s.exhausted:
        return s, "continue", info
    if not s.climbing:
        if fmax <= p.climb_frac * s.f0:
            return replace(s, climbing=True), "climb_on", info
        return s, "continue", info
    level = p.stop_frac * s.f0 if s.next_level is None else min(p.stop_frac * s.f0, s.next_level)
    if mins or same < p.latch or f[ci] > level:
        return s, "continue", info
    if p.cos_min is None:
        return replace(s, stopped=True), "stop", info
    return s, "check_mode", info


def mode_check(state: GateState, p: GateParams, H, X, E, ci: int, f_ci: float) -> tuple[GateState, bool, dict]:
    """The alignment gate at the climbing image `ci`: lowest mode negative and |cos(mode, tangent)| >= cos_min.
    A failure moves the next check to recheck_factor x f_ci, and after max_checks failures the gate is spent."""
    X, E = np.asarray(X, float), np.asarray(E, float)
    lam, v = lowest_mode(H, X[ci])
    tau = improved_tangent(X[ci - 1], X[ci], X[ci + 1], E[ci - 1], E[ci], E[ci + 1]).ravel()
    B = rigid_body_basis(X[ci])
    cos = alignment(v, tau - B @ (B.T @ tau))          # the tangent's internal part (the mode has no other)
    ok = lam < 0 and cos >= float(p.cos_min)
    n = state.n_checks + 1
    info = {"lambda": lam, "cos": cos, "passed": ok, "check": n}
    if ok:
        s = replace(state, n_checks=n, stopped=True)
    else:
        s = replace(state, n_checks=n, next_level=p.recheck_factor * f_ci, exhausted=n >= p.max_checks)
    return replace(s, log=s.log + (info,)), ok, info


def after_refine(outcome: str, ends: list[str] | None = None) -> str:
    """What a hand-off's outcome means for the band: 'accept', 'fallback' (continue the band) or 'split'.
    outcome: 'refine_failed' (the refiner raised or did not converge), 'not_first_order', or 'verified'
    with the verification's end labels ('R', 'P', or anything else for a new minimum). A TS joining one of
    the band's ends to a new minimum is an intermediate: it feeds the splitter, it is not a failure; R+R,
    P+P or two new minima mean the refiner left the band's saddle."""
    if outcome in ("refine_failed", "not_first_order"):
        return "fallback"
    e = sorted(ends or [])
    if e == ["P", "R"]:
        return "accept"
    known = [x for x in e if x in ("R", "P")]
    if len(known) == 1 and len(e) == 2:
        return "split"
    return "fallback"
