"""Portable NEB: the nudged elastic band as pure functions of (coordinates, energies, gradients).

Written to team42's interface (BRIEF "Interface arms build to"):

    step(state, X, E, G) -> (X_next, state, converged)        one band step, no side effects
    run(X0, ids, evaluate, settings, ...) -> NEBResult          the loop around it
    evaluate(X_list, image_ids) -> (E, G)                       handed in; one batch per step

Units are the caller's (mepd: bohr, Hartree, Hartree/bohr). X has shape (n_images, n_atoms, 3); the two
ends never move. Image ids are identities: an inserted image gets a new id, and every per-image value
the loop keeps is keyed by id. No threads, files, globals or engine probes: the only outside contact is
`evaluate`, an optional `stop()` checked once per step and an optional `progress(event)` called once per
step with the band's energies.

The NEB itself is mepd's (neb.py / chainhelpers.py), re-expressed on arrays: Henkelman-Jonsson improved
tangent, energy-weighted springs (ORCA scheme: k between k - delta_k and k), spring force
k+|x+ - x| - k-|x - x-| along the tangent, rigid-body motion projected out of the band force, and
NEBInputs' convergence tests (including the TS-region stop with its barrier window). Optimizers: mepd's
Polak-Ribiere+ CG with correlation-adapted step (the control), global L-BFGS with a per-image step cap,
and FIRE 2.0 (Guenole et al., Comput. Mater. Sci. 175, 109584, 2020). Climbing: after convergence (mepd
today: insert an image between the two highest, climb it alone) or switched on during the run at a
force threshold. Freezing: mepd's (0.1 x the thresholds) or DyNEB-style (Lindgren et al., JCTC 15,
5787, 2019: thresholds loosened with distance from the highest image).

For recursive splitting (MSMEP): `interior_minima(E)` is the pure test "the band holds a minimum
between maxima"; images at and next to such a minimum are never frozen; `minimum_stop_steps` ends the
band (reason "minimum") once a minimum has persisted that many steps, so the splitter can take over.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Optional, Sequence

import numpy as np

KCAL = 627.5            # mepd's Chain.energies_kcalmol factor (the barrier tests use it)


@dataclass(frozen=True)
class NEBSettings:
    # band
    k: float = 0.1                      # largest spring constant, Eh/bohr^2 (ChainInputs.k)
    delta_k: float = 0.09               # energy weighting (ChainInputs.delta_k)
    optimizer: str = "cg"               # "cg" | "lbfgs" | "fire"
    rigid_tangent: bool = False         # tangent without rigid motion (mepd: off; its g_perp and spring
                                        # force then keep rigid parts that only cancel in their sum)
    max_steps: int = 2000
    # convergence (NEBInputs defaults)
    rms_grad_thre: float = 0.005
    max_rms_grad_thre: float = 0.01
    ts_grad_thre: float = 0.005
    ts_spring_thre: float = 0.005
    barrier_thre: float = 0.1           # kcal/mol
    ts_converged_stop: bool = True
    ts_converged_window: int = 15
    ts_converged_window_thre: float = 0.5
    plateau_window: int = 500           # stop (no climbing) when no force metric improved by plateau_rtol
    plateau_rtol: float = 0.01          # over this many steps (neb.py's plateau exit); 0: off
    # climbing image
    climb: str = "after"                # "after" (insert + climb alone) | "during" | "none"
    climb_thre: float = 0.02            # "during": switched on when every image's |g_perp|_inf is below this
    climb_max_steps: int = 100
    # freezing
    freeze: str = "fraction"            # "fraction" (mepd) | "dyneb" | "none"
    fraction_freeze: float = 0.1
    dyneb_fmax: float = 0.005           # |NEB gradient|_inf of the highest image's neighbours
    dyneb_scale: float = 1.0            # alpha_s: threshold x (1 + alpha_s * |i - i_max|)
    # splitting
    minimum_stop_steps: int = 0         # > 0: stop once a band minimum between maxima has lasted this many steps
    # CG (mepd ConjugateGradient defaults)
    cg_timestep: float = 0.5
    cg_max_step_norm: float = 1.0       # per image, RMS per coordinate
    cg_step_up: float = 1.5
    cg_step_down: float = 0.5
    cg_corr_decrease_thre: float = 0.75
    cg_corr_increase_thre: float = 0.95
    cg_negative_steps_thre: int = 2
    cg_positive_steps_thre: int = 3
    # L-BFGS / FIRE
    max_step: float = 0.2               # bohr: largest atom displacement per image per step
    lbfgs_memory: int = 10
    lbfgs_h0: float = 1.0               # first-step inverse Hessian, bohr^2/Eh; later s.y/y.y
    fire_dt: float = 1.0
    fire_dt_max: float = 5.0
    fire_dt_min: float = 0.02
    fire_n_delay: int = 5
    fire_f_inc: float = 1.1
    fire_f_dec: float = 0.5
    fire_alpha: float = 0.25
    fire_f_alpha: float = 0.99


# ------------------------------------------------------------------ NEB geometry and forces (pure)

def tangents(X: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Henkelman-Jonsson improved tangents (unit), zero at the ends (chainhelpers._create_tangent_path)."""
    n = len(X)
    T = np.zeros_like(X, dtype=float)
    for i in range(1, n - 1):
        e0, e1, e2 = E[i - 1], E[i], E[i + 1]
        tp, tm = X[i + 1] - X[i], X[i] - X[i - 1]
        if e2 > e1 > e0:
            t = tp
        elif e2 < e1 < e0:
            t = tm
        else:
            dmax = max(abs(e2 - e1), abs(e0 - e1))
            dmin = min(abs(e2 - e1), abs(e0 - e1))
            if e2 > e0:
                t = dmax * tp + dmin * tm
            elif e2 < e0:
                t = dmin * tp + dmax * tm
            else:
                t = 0.5 * (tm + tp)
        T[i] = t / np.linalg.norm(t)
    return T


def spring_constants(E: np.ndarray, k: float, delta_k: float) -> np.ndarray:
    """Per segment (i, i+1): energy-weighted k (chainhelpers._k_between_nodes)."""
    e_ref = max(E[0], E[-1])
    e_max = float(np.max(E))
    out = np.empty(len(E) - 1)
    for i in range(len(E) - 1):
        e_i = max(E[i], E[i + 1])
        if e_i > e_ref:
            a = (e_max - e_i) / (e_max - e_ref)
            out[i] = (1 - a) * k + a * (k - delta_k)
        else:
            out[i] = k - delta_k
    return out


def project_rigid(X: np.ndarray, F: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """F (n_atoms, 3) without net translation and rotation about the centre of mass at X
    (helper_functions.project_rigid_body_forces)."""
    M = masses.sum()
    s = X - np.average(X, axis=0, weights=masses)
    F = F - (masses[:, None] / M) * F.sum(axis=0)
    L = np.sum(np.cross(s, F), axis=0)
    inertia = (masses * np.einsum("ai,ai->a", s, s)).sum() * np.eye(3) - np.einsum("a,ai,aj->ij", masses, s, s)
    try:
        omega = np.linalg.solve(inertia, L)
    except np.linalg.LinAlgError:
        omega = np.linalg.pinv(inertia) @ L
    return F - masses[:, None] * np.cross(omega, s)


@dataclass(frozen=True)
class Forces:
    tangent: np.ndarray     # (n, N, 3), zero at ends
    gperp: np.ndarray       # gradient without its tangent part (climbing: g - 2(g.t)t), zero at ends
    gspring: np.ndarray     # spring force along the tangent (zero at ends and the climbing image)
    gneb: np.ndarray        # the band gradient the optimizer follows: gperp - gspring, rigid motion out


def neb_forces(X, E, G, k: float, delta_k: float, climb: Optional[int] = None,
               masses: Optional[np.ndarray] = None, rigid_tangent: bool = False) -> Forces:
    """The NEB gradient of a band (chainhelpers.compute_NEB_gradient), its parts, and the tangents.
    rigid_tangent: each tangent has translation and rotation about the image's centroid removed
    (Cartesian-orthogonal) before it is used, so g_perp and the spring force carry no rigid part."""
    X, E, G = np.asarray(X, float), np.asarray(E, float), np.asarray(G, float)
    T = tangents(X, E)
    if rigid_tangent:
        ones = np.ones(X.shape[1])
        for i in range(1, len(X) - 1):
            t = project_rigid(X[i], T[i], ones)
            T[i] = t / np.linalg.norm(t)
    ks = spring_constants(E, k, delta_k)
    gperp = np.zeros_like(X)
    gspring = np.zeros_like(X)
    for i in range(1, len(X) - 1):
        par = np.vdot(G[i], T[i])
        if i == climb:
            gperp[i] = G[i] - 2 * par * T[i]
        else:
            gperp[i] = G[i] - par * T[i]
            f = ks[i] * np.linalg.norm(X[i + 1] - X[i]) - ks[i - 1] * np.linalg.norm(X[i] - X[i - 1])
            gspring[i] = f * T[i]
    gneb = gperp - gspring
    if masses is not None:
        gneb[1:-1] = [project_rigid(X[i], gneb[i], masses) for i in range(1, len(X) - 1)]
    return Forces(tangent=T, gperp=gperp, gspring=gspring, gneb=gneb)


def interior_minima(E: Sequence[float]) -> list[int]:
    """Indices of interior images lower than both neighbours with a higher image on each side: the
    band holds an intermediate between two maxima (the splitter's cue; chainhelpers._get_ind_minima
    plus the maxima on both sides)."""
    E = np.asarray(E, float)
    out = []
    for i in range(1, len(E) - 1):
        if E[i] < E[i - 1] and E[i] < E[i + 1] and E[:i].max() > E[i] and E[i + 1:].max() > E[i]:
            out.append(i)
    return out


# ------------------------------------------------------------------ convergence (pure)

def _infnorm(a) -> np.ndarray:
    return np.abs(a.reshape(len(a), -1)).max(axis=1)


def _rms(a) -> np.ndarray:
    return np.sqrt(np.mean(a.reshape(len(a), -1) ** 2, axis=1))


def barrier_kcal(E) -> float:
    E = np.asarray(E, float)
    return float(np.max((E - E[0]) * KCAL))


def band_metrics(E, G, f: Forces) -> dict:
    """NEBInputs' convergence values (convergence_helpers.chain_converged): RMS of each image's gradient
    (the full gradient, as mepd computes it), the highest image's |g_perp|_inf (0 when an end is
    highest), the largest spring force around the highest interior image and over the band."""
    E = np.asarray(E, float)
    rms = _rms(np.asarray(G, float))
    spring = _infnorm(f.gspring)[1:-1]
    i_ts = int(np.argmax(E))
    j = int(np.argmax(E[1:-1]))               # interior index of the highest interior image
    trip = spring[max(j - 1, 0): j + 2]
    return {"max_rms_grad": float(rms.max()), "mean_rms_grad": float(rms.mean()),
            "ts_grad": 0.0 if i_ts in (0, len(E) - 1) else float(_infnorm(f.gperp)[i_ts]),
            "ts_spring": float(trip.max()), "max_spring": float(spring.max()), "barrier": barrier_kcal(E),
            "i_ts": i_ts, "max_gperp": float(_infnorm(f.gperp)[1:-1].max())}


def band_converged(m: dict, prev_barrier: Optional[float], s: NEBSettings) -> bool:
    """All six of NEBInputs' criteria."""
    return (m["max_rms_grad"] <= s.max_rms_grad_thre and m["mean_rms_grad"] <= s.rms_grad_thre
            and m["ts_grad"] <= s.ts_grad_thre and m["ts_spring"] <= s.ts_spring_thre
            and m["max_spring"] <= s.ts_spring_thre
            and prev_barrier is not None and abs(m["barrier"] - prev_barrier) <= s.barrier_thre)


def ts_region_converged(m: dict, barriers: Sequence[float], n_images: int, s: NEBSettings) -> bool:
    """neb.NEB._ts_region_converged: an interior highest image converged, springs around it within
    threshold, and a barrier that has stopped moving since the last step and over the window.
    `barriers` is the barrier of every band so far, this one last."""
    if not s.ts_converged_stop or m["i_ts"] in (0, n_images - 1) or len(barriers) < 2:
        return False
    if not (m["ts_grad"] <= s.ts_grad_thre and m["ts_spring"] <= s.ts_spring_thre
            and abs(barriers[-1] - barriers[-2]) <= s.barrier_thre):
        return False
    w = s.ts_converged_window
    if w <= 0:
        return True
    if len(barriers) - 1 < w:
        return False
    return abs(barriers[-1] - barriers[-1 - w]) <= s.ts_converged_window_thre


_PLATEAU_KEYS = ("max_rms_grad", "mean_rms_grad", "ts_grad", "ts_spring", "max_spring")


def plateaued(history: Sequence[tuple], window: int, rtol: float) -> bool:
    """neb.NEB._metrics_plateauing: none of the force metrics (tuples in _PLATEAU_KEYS order, this step
    last) improved by more than rtol (relative) between `window` steps ago and now."""
    if window <= 0 or len(history) < window + 1:
        return False
    a, b = history[-window - 1], history[-1]
    return all((x - y) / max(abs(x), 1e-12) <= rtol for x, y in zip(a, b))


def frozen_mask(E, G, f: Forces, s: NEBSettings, climb: Optional[int] = None) -> np.ndarray:
    """Images that do not move (and are not recomputed) this step. Ends always. Never the highest
    image (with DyNEB, nor its two neighbours), the climbing image, or an interior minimum between maxima and its two neighbours (a region
    the splitter may cut)."""
    E = np.asarray(E, float)
    n = len(E)
    mask = np.zeros(n, bool)
    mask[[0, -1]] = True
    if s.freeze == "fraction":
        ff = s.fraction_freeze
        ok = ((_rms(np.asarray(G, float)) <= s.rms_grad_thre * ff) & (_infnorm(f.gperp) <= s.rms_grad_thre * ff)
              & (_infnorm(f.gspring) < s.ts_spring_thre * ff))
    elif s.freeze == "dyneb":
        i_max = int(np.argmax(E[1:-1])) + 1
        thr = s.dyneb_fmax * (1 + s.dyneb_scale * np.abs(np.arange(n) - i_max))
        ok = _infnorm(f.gneb) <= thr
    else:
        ok = np.zeros(n, bool)
    keep = {int(np.argmax(E))}
    if s.freeze == "dyneb":                 # the TS-region test reads the springs next to the top
        keep |= {i_max - 1, i_max + 1}
    if climb is not None:
        keep.add(climb)
    for i in interior_minima(E):
        keep |= {i - 1, i, i + 1}
    ok[list(keep)] = False
    mask[1:-1] |= ok[1:-1]
    return mask


# ------------------------------------------------------------------ optimizers (pure on flat arrays)

def cap_per_image(dX: np.ndarray, max_step: float) -> np.ndarray:
    """Scale each image's displacement so that no atom moves more than max_step."""
    worst = np.linalg.norm(dX, axis=2).max(axis=1)
    scale = np.where(worst > max_step, max_step / np.maximum(worst, 1e-300), 1.0)
    return dX * scale[:, None, None]


def cap_rms_per_image(dX: np.ndarray, max_step_norm: float) -> np.ndarray:
    """optimizers.optimizer.scale_step_imagewise: each image's norm at most max_step_norm * sqrt(3N)."""
    flat = dX.reshape(len(dX), -1)
    cap = max_step_norm * np.sqrt(flat.shape[1])
    norms = np.linalg.norm(flat, axis=1)
    scale = np.where(norms > cap, cap / (norms + 1e-16), 1.0)
    return dX * scale[:, None, None]


def cg_step(opt: dict, g: np.ndarray, moving: np.ndarray, s: NEBSettings) -> tuple[np.ndarray, dict]:
    """mepd's ConjugateGradient.optimize_step: Polak-Ribiere+ with a steepest-descent restart, step
    dt * p, per-image RMS cap."""
    g = np.where(moving[:, None, None], g, 0.0)
    gf = g.ravel()
    g_old, p_old = opt.get("g_old"), opt.get("p_old")
    if g_old is not None and g_old.shape == gf.shape:
        den = g_old @ g_old
        beta = 0.0 if den <= 1e-16 else max(0.0, gf @ (gf - g_old) / den)
        p = -gf + beta * (p_old if p_old is not None else -g_old)
        if p @ gf >= 0.0:
            p = -gf
    else:
        p = -gf
    dX = (opt["dt"] * p).reshape(g.shape)
    dX[~moving] = 0.0
    return cap_rms_per_image(dX, s.cg_max_step_norm), {**opt, "g_old": gf.copy(), "p_old": p.copy()}


def cg_adapt_dt(opt: dict, corr: float, s: NEBSettings) -> dict:
    """ConjugateGradient.update_timestep_from_correlation."""
    lo, hi, prev = opt["n_low"], opt["n_high"], opt["prev_corr"]
    if corr < s.cg_corr_decrease_thre:
        lo, hi = lo + 1, 0
    elif corr > s.cg_corr_increase_thre:
        lo = 0
        if prev > s.cg_corr_increase_thre:
            hi += 1
    else:
        lo = hi = 0
    dt = opt["dt"]
    dt_min, dt_max = max(1e-6, 1e-3 * s.cg_timestep), max(s.cg_timestep, 6.0 * s.cg_timestep)
    if lo >= max(1, s.cg_negative_steps_thre):
        dt, lo = max(dt_min, dt * s.cg_step_down), 0
    elif hi >= max(1, s.cg_positive_steps_thre):
        dt, hi = min(dt_max, dt * s.cg_step_up), 0
    return {**opt, "dt": dt, "n_low": lo, "n_high": hi, "prev_corr": corr}


def lbfgs_step(opt: dict, X: np.ndarray, g: np.ndarray, moving: np.ndarray, s: NEBSettings) -> tuple[np.ndarray, dict]:
    """Global L-BFGS over the band (Sheppard et al. 2008; ORCA's NEB): two-loop recursion on the NEB
    gradient, pairs with s.y <= 0 skipped (the NEB force is not a gradient), initial inverse Hessian
    lbfgs_h0 then s.y/y.y, memory reset when the step is not downhill, per-image step cap."""
    g = np.where(moving[:, None, None], g, 0.0)
    x, gf = X.ravel(), g.ravel()
    S, Y = list(opt.get("S", [])), list(opt.get("Y", []))
    if opt.get("x") is not None and opt["x"].shape == x.shape:
        sv, yv = x - opt["x"], gf - opt["g"]
        if sv @ yv > 1e-12:
            S.append(sv)
            Y.append(yv)
            S, Y = S[-s.lbfgs_memory:], Y[-s.lbfgs_memory:]
    else:
        S, Y = [], []
    q = gf.copy()
    alphas = []
    for sv, yv in zip(reversed(S), reversed(Y)):
        a = (sv @ q) / (yv @ sv)
        alphas.append(a)
        q -= a * yv
    h0 = (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) if S else s.lbfgs_h0
    r = h0 * q
    for (sv, yv), a in zip(zip(S, Y), reversed(alphas)):
        r += sv * (a - (yv @ r) / (yv @ sv))
    d = -r
    if d @ gf >= 0.0:                          # not downhill: reset
        S, Y = [], []
        d = -s.lbfgs_h0 * gf
    dX = d.reshape(g.shape)
    dX[~moving] = 0.0
    return cap_per_image(dX, s.max_step), {**opt, "S": S, "Y": Y, "x": x.copy(), "g": gf.copy()}


def fire_step(opt: dict, g: np.ndarray, moving: np.ndarray, s: NEBSettings) -> tuple[np.ndarray, dict]:
    """FIRE 2.0 (Guenole et al. 2020, Algorithm 2) on the whole band, unit masses: power check with
    delayed dt growth, half-step back-off and velocity reset on an uphill step, semi-implicit Euler
    with the velocity mixed toward the force, per-image step cap."""
    F = -np.where(moving[:, None, None], g, 0.0)
    v = opt.get("v")
    if v is None or v.shape != F.shape:
        v = np.zeros_like(F)
        opt = {**opt, "dt": s.fire_dt, "a": s.fire_alpha, "n_pos": 0, "n_neg": 0, "n": 0}
    dt, a, n_pos, n_neg, n = opt["dt"], opt["a"], opt["n_pos"], opt["n_neg"], opt["n"]
    back = np.zeros_like(F)
    P = float(np.vdot(F, v))
    if P > 0:
        n_pos, n_neg = n_pos + 1, 0
        if n_pos > s.fire_n_delay:
            dt, a = min(dt * s.fire_f_inc, s.fire_dt_max), a * s.fire_f_alpha
    else:
        n_pos, n_neg = 0, n_neg + 1
        if n >= s.fire_n_delay:                # initial delay: no dt cut in the first steps
            dt, a = max(dt * s.fire_f_dec, s.fire_dt_min), s.fire_alpha
        back = -0.5 * dt * v                   # x <- x - dt/2 v (uphill correction)
        v = np.zeros_like(F)
    v = v + dt * F
    fn, vn = np.linalg.norm(F), np.linalg.norm(v)
    if fn > 0:
        v = (1 - a) * v + a * vn * F / fn
    v[~moving] = 0.0
    dX = back + dt * v
    dX[~moving] = 0.0
    return cap_per_image(dX, s.max_step), {**opt, "v": v, "dt": dt, "a": a, "n_pos": n_pos, "n_neg": n_neg, "n": n + 1}


def _new_opt(s: NEBSettings) -> dict:
    if s.optimizer == "cg":
        return {"dt": s.cg_timestep, "n_low": 0, "n_high": 0, "prev_corr": 0.0}
    if s.optimizer in ("lbfgs", "fire"):
        return {}
    raise ValueError(f"unknown optimizer {s.optimizer!r}")


def _optimizer_step(opt, X, g, moving, s):
    if s.optimizer == "cg":
        return cg_step(opt, g, moving, s)
    if s.optimizer == "lbfgs":
        return lbfgs_step(opt, X, g, moving, s)
    return fire_step(opt, g, moving, s)


# ------------------------------------------------------------------ the step

@dataclass(frozen=True)
class NEBState:
    settings: NEBSettings
    ids: tuple                          # image ids, in band order
    masses: Optional[np.ndarray] = None
    phase: str = "band"                 # "band" | "climb" | "done"
    nstep: int = 0                      # band steps taken in this phase
    climb_id: object = None
    evaluate_ids: tuple = ()            # images to (re)compute before the next step
    barriers: tuple = ()
    opt: dict = field(default_factory=dict)
    prev_gneb: Optional[np.ndarray] = None
    minimum_steps: int = 0
    plateau: tuple = ()                 # recent force metrics (plateau test), at most plateau_window + 1
    reason: Optional[str] = None        # why the band stopped: converged | ts_region | plateau | minimum | max_steps
    climb_reason: Optional[str] = None  # climb="after": climb_converged | climb_max_steps
    metrics: dict = field(default_factory=dict)
    next_id: int = 0


def init_state(ids: Sequence, settings: NEBSettings, masses=None) -> NEBState:
    ids = tuple(ids)
    nxt = max([i for i in ids if isinstance(i, (int, np.integer))], default=-1) + 1
    return NEBState(settings=settings, ids=ids, masses=None if masses is None else np.asarray(masses, float),
                    evaluate_ids=ids, opt=_new_opt(settings), next_id=int(nxt))


def _climb_pair(E: np.ndarray) -> tuple[int, int]:
    """neb.NEB._get_climbing_pair_indices: the two highest interior images if adjacent, else the
    highest and its higher neighbour."""
    cand = np.arange(1, len(E) - 1)
    if cand.size < 2:
        cand = np.arange(len(E))
    order = cand[np.argsort(E[cand])[::-1]]
    hi, second = int(order[0]), int(order[1])
    if abs(hi - second) == 1:
        return min(hi, second), max(hi, second)
    nb = [j for j in (hi - 1, hi + 1) if 0 <= j < len(E)]
    j = max(nb, key=lambda q: E[q])
    return min(hi, j), max(hi, j)


def step(state: NEBState, X, E, G) -> tuple[np.ndarray, NEBState, bool]:
    """One NEB step from the band X (n, N, 3) with its energies E (n,) and gradients G (n, N, 3), every
    image's values current (frozen images keep the values computed where they stand). Returns the next
    band (it may hold one image more: the climbing image of climb="after", with a new id), the new
    state (its `evaluate_ids` are the images to compute next) and whether the run is finished."""
    s = state.settings
    X, E, G = np.asarray(X, float), np.asarray(E, float), np.asarray(G, float)
    n = len(X)
    climb = state.ids.index(state.climb_id) if state.climb_id is not None else None
    f = neb_forces(X, E, G, s.k, s.delta_k, climb=climb, masses=state.masses, rigid_tangent=s.rigid_tangent)
    m = band_metrics(E, G, f)
    barriers = state.barriers + (m["barrier"],)

    def finish(reason):
        key = "climb_reason" if state.phase == "climb" else "reason"
        return X, replace(state, phase="done", metrics=m, barriers=barriers, evaluate_ids=(), **{key: reason}), True

    if state.phase == "climb":
        ci = float(np.abs(f.gperp[climb]).max())
        m["climb_grad"] = ci
        if ci <= s.ts_grad_thre:
            return finish("climb_converged")
        if state.nstep >= s.climb_max_steps:
            return finish("climb_max_steps")
        moving = np.zeros(n, bool)
        moving[climb] = True
        dX, opt = _optimizer_step(state.opt, X, f.gneb, moving, s)
        return X + dX, replace(state, nstep=state.nstep + 1, opt=opt, metrics=m, barriers=barriers,
                               evaluate_ids=(state.climb_id,)), False

    # band phase
    mins = interior_minima(E)
    min_steps = state.minimum_steps + 1 if mins else 0
    m["interior_minima"] = mins
    done = None
    if s.minimum_stop_steps and min_steps >= s.minimum_stop_steps:
        done = "minimum"
    elif band_converged(m, state.barriers[-1] if state.barriers else None, s):
        done = "converged"
    elif ts_region_converged(m, barriers, n, s):
        done = "ts_region"
    elif state.nstep >= s.max_steps:
        done = "max_steps"
    plateau = (state.plateau + (tuple(m[k] for k in _PLATEAU_KEYS),))[-(s.plateau_window + 1):]
    if done is None and plateaued(plateau, s.plateau_window, s.plateau_rtol):
        done = "plateau"
    state = replace(state, plateau=plateau)
    if done is not None:
        if s.climb == "after" and done not in ("minimum", "plateau"):
            lo, hi = _climb_pair(E)
            new = 0.5 * (X[lo] + X[hi])          # neb.py: geodesic midpoint; here linear
            cid = state.next_id
            ids = state.ids[:hi] + (cid,) + state.ids[hi:]
            Xn = np.concatenate([X[:hi], new[None], X[hi:]])
            st = replace(state, phase="climb", nstep=0, climb_id=cid, ids=ids, next_id=cid + 1, opt=_new_opt(s),
                         prev_gneb=None, metrics=m, barriers=barriers, evaluate_ids=(cid,), reason=done,
                         minimum_steps=min_steps)
            return Xn, st, False
        return finish(done)

    if s.climb == "during":
        i_hi = int(np.argmax(E[1:-1])) + 1
        if climb is not None or m["max_gperp"] < s.climb_thre:
            if climb != i_hi:                        # the climbing image follows the highest image
                opt = _new_opt(s) if climb is None and s.optimizer != "cg" else state.opt   # new force: new memory
                state = replace(state, climb_id=state.ids[i_hi], opt=opt)
                climb = i_hi
                f = neb_forces(X, E, G, s.k, s.delta_k, climb=climb, masses=state.masses, rigid_tangent=s.rigid_tangent)

    opt = state.opt
    if s.optimizer == "cg" and state.prev_gneb is not None and state.prev_gneb.shape == f.gneb.shape:
        a, b = f.gneb.ravel(), state.prev_gneb.ravel()
        corr = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))
        opt = cg_adapt_dt(opt, corr, s)
    frozen = frozen_mask(E, G, f, s, climb=climb)
    dX, opt = _optimizer_step(opt, X, f.gneb, ~frozen, s)
    moved = tuple(state.ids[i] for i in range(n) if not frozen[i])
    m["n_frozen"] = int(frozen[1:-1].sum())
    return X + dX, replace(state, nstep=state.nstep + 1, opt=opt, prev_gneb=f.gneb, metrics=m, barriers=barriers,
                           evaluate_ids=moved, minimum_steps=min_steps), False


# ------------------------------------------------------------------ the loop

@dataclass
class NEBResult:
    X: np.ndarray
    E: np.ndarray
    G: np.ndarray
    ids: tuple
    reason: str                         # see NEBState.reason; "stopped" when stop() asked
    climb_reason: Optional[str]
    climb_id: object
    steps: dict                         # band steps and climbing steps
    evaluations: dict                   # gradients computed, by phase
    metrics: dict                       # the last step's convergence values

    @property
    def ts_index(self) -> int:
        """The climbing image if there is one, else the highest interior image."""
        if self.climb_id is not None:
            return self.ids.index(self.climb_id)
        return int(np.argmax(self.E[1:-1])) + 1


def run(X0, ids, evaluate: Callable, settings: NEBSettings = NEBSettings(), masses=None,
        stop: Optional[Callable[[], bool]] = None, progress: Optional[Callable[[dict], None]] = None,
        known: Optional[dict] = None, retry_on: tuple = (), max_retries: int = 3) -> NEBResult:
    """Optimize the band X0 (its ends fixed). `evaluate(X_list, image_ids) -> (E, G)` is called once per
    step with the images that moved. `known` = {id: (E, G)} for images already computed (the ends).
    An evaluation raising one of `retry_on` (e.g. an SCF failure) moves those images halfway back to
    where they were last computed and resets the optimizer's memory, at most `max_retries` times in a
    row; then the error propagates."""
    X = np.asarray(X0, float)
    state = init_state(ids, settings, masses)
    values = {i: (float(e), np.asarray(g, float), None) for i, (e, g) in (known or {}).items()}
    state = replace(state, evaluate_ids=tuple(i for i in state.ids if i not in values))
    counts = {"band": 0, "climb": 0, "retreats": 0}
    steps = {"band": 0, "climb": 0}
    fails = 0
    while True:
        if stop is not None and stop():
            reason = "stopped"
            break
        todo = list(state.evaluate_ids)
        if todo:
            pos = [state.ids.index(i) for i in todo]
            try:
                e, g = evaluate([X[p] for p in pos], todo)
            except retry_on:
                fails += 1
                if fails > max_retries:
                    raise
                X = X.copy()
                for i, p in zip(todo, pos):
                    if i in values and values[i][2] is not None:
                        X[p] = 0.5 * (X[p] + values[i][2])
                state = replace(state, opt=_new_opt(settings), prev_gneb=None)
                counts["retreats"] += 1
                continue
            fails = 0
            for i, p, ei, gi in zip(todo, pos, e, g):
                values[i] = (float(ei), np.asarray(gi, float).reshape(X.shape[1:]), X[p].copy())
            counts[state.phase] += len(todo)
        ids_now = list(state.ids)
        E = np.array([values[i][0] for i in ids_now])
        G = np.array([values[i][1] for i in ids_now])
        phase = state.phase
        X_next, state, done = step(state, X, E, G)
        if not done and state.phase == phase:
            steps[phase] += 1
        if progress is not None:
            progress({"phase": phase, "step": steps[phase], "ids": ids_now, "energies": E.tolist(),
                      "n_evaluated": len(todo), **state.metrics})
        X = X_next
        if done:
            reason = state.reason
            break
    E = np.array([values[i][0] for i in state.ids if i in values])
    G = np.array([values[i][1] for i in state.ids if i in values])
    return NEBResult(X=X, E=E, G=G, ids=state.ids, reason=reason, climb_reason=state.climb_reason,
                     climb_id=state.climb_id, steps=steps, evaluations=counts, metrics=state.metrics)
