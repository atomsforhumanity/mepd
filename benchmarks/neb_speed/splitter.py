"""team42/split: an IRC-driven splitting driver for multi-step reactions, beside MSMEP (mepd/msmep.py, not edited).

MSMEP decides from the band whether a piece is elementary (its elementary-step check minimizes band images) and
only later is each leaf's TS refined and its IRC run. Bench's multi-step baselines (ms_base_s0) show where that
goes wrong: the band passes the check while its TS's IRC runs from one end to a new minimum (missed splits),
and no first guess ever shows the intermediate. This driver lets the IRC decide instead:

  piece (A, B):  band (core_handoff: neb_core + the hand-off gate)
                 -> if the finished band holds interior minima: minimize them; new species split the piece there
                 -> TS refined from the hand-off image (mepd.find_ts at `mepd ts` defaults, frequency-checked)
                 -> pseudo-IRC (push 0.3 bohr both ways along the TS mode, minimize) or mepd.irc
                 -> ends A+B: one elementary step; A (or B) + a new minimum X: the step A-X is done, X-B is a new
                    piece (X is the IRC's minimized end, frequency-checked); two new minima X, Y: X-Y is done,
                    A-X and Y-B are new pieces; anything else: the band is continued once (the gate's fall-back)
                    and its TS tried again; a TS joining A (B) to a minimum already on the route further on (back)
                    is kept as a shortcut and the pieces it bypasses are dropped.
  Stop rules (split_rules.py): depth and leaf limits, new minima below their TS and <= 150 kcal/mol above the
  floor, failed SCF / minimizations end the piece as failed (never as a split), pieces whose ends share a
  signature are skipped (a conformer split is never made).

The decisions are split_rules.py's pure functions; this file only runs them on `Ops` (callables: band, fall-back,
refine, connect, confirm, minimize, signature, energy, distance), so the same driver runs on mepd + axtb
(`split_method`) and on a model surface (tests/test_splitter.py). Everything is counted at the evaluate
boundary in run_one's band phase (band + splits + refines), as MSMEP's recursive methods are.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from multistep import Leaf
from split_rules import (HARTREE_TO_KCAL, SplitParams, accept_minimum, after_connect, apply_shortcuts,
                         band_split_images, band_split_points, label_end, may_split, pieces, same_ends,
                         shortcut_side)


@dataclass
class Ops:
    band: Callable[[Any, Any], Any]        # (A, B) -> Band (chain, guess, info, resume)
    fallback: Callable[[Any], Any]         # Band -> Band | None: the band continued (the gate's fall-back)
    refine: Callable[[Any], Any]           # guess -> TS; raises when it fails or is not first order
    connect: Callable[[Any], list]         # TS -> [e0, e1], both sides minimized
    confirm: Callable[[Any], Any]          # node -> a checked minimum (raises when it is not one)
    minimize: Callable[[Any], Any]         # node -> minimized node (band minima)
    signature: Callable[[Any], Any]        # node -> hashable species key; == is the identity (conformers alike)
    energy: Callable[[Any], float]         # Hartree
    distance: Callable[[Any, Any], float]


@dataclass
class _Route:
    p: SplitParams
    e_floor: float
    n_steps: int = 1                       # steps emitted + pieces still to search
    bands: int = 0
    max_depth: int = 0
    events: list = field(default_factory=list)


def split_route(A, B, ops: Ops, p: SplitParams = SplitParams()) -> tuple[list[Leaf], dict]:
    """The route from A to B as leaves in path order (multistep.Leaf: start, end, guess = the step's refined TS,
    or None for a piece that failed; status says how the leaf came about) and a summary."""
    st = _Route(p=p, e_floor=min(ops.energy(A), ops.energy(B)))
    leaves = _piece(A, B, 0, (), (), ops, st)
    marks = [lf.info.get("shortcut") for lf in leaves]
    if any(marks):
        keep, applied = apply_shortcuts([ops.signature(lf.start) if lf.start is not None else None for lf in leaves],
                                        [ops.signature(lf.end) if lf.end is not None else None for lf in leaves], marks)
        for k, ok in applied:
            if not ok:
                leaves[k].status = "unconnected:shortcut points back along the route"
        st.events.append({"event": "shortcuts", "applied": applied, "dropped": [k for k in range(len(leaves)) if k not in keep]})
        leaves = [leaves[k] for k in keep]
    return leaves, {"path_searches": st.bands, "n_leaves": len(leaves), "depth": st.max_depth,
                    "leaf_statuses": [lf.status for lf in leaves], "events": st.events, "split_params": asdict(p)}


def _err(exc) -> str:
    return f"{type(exc).__name__}: {exc}"[:300]


def _ts_and_ends(guess, sa, sb, behind, ahead, ops: Ops):
    """(ts, ends, labels, same_new, why) for one TS attempt from `guess`."""
    if guess is None:
        return None, None, None, False, "no guess"
    try:
        ts = ops.refine(guess)
    except Exception as exc:
        return None, None, None, False, "refine: " + _err(exc)
    try:
        ends = list(ops.connect(ts))
    except Exception as exc:
        return ts, None, None, False, "connect: " + _err(exc)
    sigs = [ops.signature(e) for e in ends]
    labels = tuple(label_end(s, sa, sb, behind, ahead) for s in sigs)
    return ts, ends, labels, sigs[0] == sigs[1], "ok"


def _band_split(A, B, band, sa, sb, ops: Ops, st: _Route) -> list:
    """New route minima at the finished band's interior minima, in path order (empty: none)."""
    chain = band.chain
    if chain is None or len(chain) < 3:
        return []
    imgs = band_split_images(np.asarray(chain.energies, float), st.p)
    if not imgs:
        return []
    found, sigs = [], []
    for i in imgs:
        try:
            m = ops.minimize(chain[i])
            found.append(m)
            sigs.append(ops.signature(m))
        except Exception as exc:
            found.append(None)
            sigs.append(None)
            st.events.append({"event": "band_minimum_failed", "image": i, "error": _err(exc)})
    out = []
    for k in band_split_points(sigs, sa, sb):
        try:
            m = ops.confirm(found[k])
        except Exception as exc:
            st.events.append({"event": "band_minimum_rejected", "image": imgs[k], "why": _err(exc)})
            continue
        ok, why = accept_minimum(ops.energy(m), float(np.max(chain.energies)), st.e_floor, st.p)
        if ok and ops.signature(m) not in (sa, sb):
            out.append(m)
        else:
            st.events.append({"event": "band_minimum_rejected", "image": imgs[k], "why": why})
    st.events.append({"event": "band_minima", "images": imgs, "new": len(out)})
    return out


def _children(nodes, behind, ahead, ops: Ops):
    """(x, y, behind, ahead) for each consecutive pair of `nodes` (A, ..., B in path order): the route minima on
    each side of the piece, as signatures."""
    sigs = [ops.signature(n) for n in nodes]
    return [(nodes[i], nodes[i + 1], behind + tuple(sigs[:i]), tuple(sigs[i + 2:]) + ahead) for i in range(len(nodes) - 1)]


def _piece(A, B, depth: int, behind: tuple, ahead: tuple, ops: Ops, st: _Route) -> list[Leaf]:
    """The leaves of piece (A, B); `behind` / `ahead`: signatures of the route's minima before A / after B."""
    st.max_depth = max(st.max_depth, depth)
    sa, sb = ops.signature(A), ops.signature(B)
    if same_ends(sa, sb):
        st.n_steps -= 1
        st.events.append({"event": "skip_same_species", "depth": depth})
        return []
    try:
        band = ops.band(A, B)
    except Exception as exc:
        st.bands += 1
        return [Leaf(start=A, end=B, status=f"failed:band:{type(exc).__name__}", info={"error": _err(exc)})]
    st.bands += 1

    # the band itself shows intermediates: split at them first (each part gets its own band)
    mins = _band_split(A, B, band, sa, sb, ops, st)
    if mins:
        ok, why = may_split(depth, st.n_steps, len(mins), st.p)
        if ok:
            st.n_steps += len(mins)
            st.events.append({"event": "split_band", "depth": depth, "n": len(mins)})
            out = []
            for x, y, bh, ah in _children([A, *mins, B], behind, ahead, ops):
                out += _piece(x, y, depth + 1, bh, ah, ops, st)
            return out
        st.events.append({"event": "band_split_refused", "why": why})

    # the TS from the hand-off, its IRC ends decide; one fall-back (the band continued) on a wrong saddle
    ts = ends = labels = None
    tries = []
    for attempt in range(2):
        ts, ends, labels, same_new, why = _ts_and_ends(band.guess, sa, sb, behind, ahead, ops)
        decision = after_connect(labels, same_new) if labels is not None else "retry"
        tries.append({"labels": labels, "decision": decision, "why": why})
        if decision != "retry" or attempt == 1:
            break
        try:
            nb = ops.fallback(band)
        except Exception as exc:
            tries.append({"fallback_error": _err(exc)})
            break
        if nb is None or nb.guess is None:
            break
        band = nb
    st.events.append({"event": "piece", "depth": depth, "tries": tries})
    info = {"depth": depth, "tries": tries, "band": {k: band.info.get(k) for k in ("handed_off", "reason", "n_images")}}

    if decision == "leaf":
        return [Leaf(start=A, end=B, guess=ts, chain=band.chain, status="elementary", info={**info, "refined": True})]
    if decision in ("split", "split2"):
        named = {"A": A, "B": B, "e0": ends[0], "e1": ends[1]}
        e_ts = ops.energy(ts)
        problem = None
        for key, lab in zip(("e0", "e1"), labels):
            if lab != "new":
                continue
            try:
                m = ops.confirm(named[key])
            except Exception as exc:
                problem = f"{key} not a minimum: {_err(exc)}"
                break
            if label_end(ops.signature(m), sa, sb, behind, ahead) != "new":
                problem = f"{key} left its species on minimization"
                break
            ok, why = accept_minimum(ops.energy(m), e_ts, st.e_floor, st.p)
            if not ok:
                problem = f"{key} {why}"
                break
            named[key] = m
        if problem is None:
            plan = pieces(labels, ops.distance(named["e0"], A) <= ops.distance(named["e1"], A))
            ok, why = may_split(depth, st.n_steps, len(plan) - 1, st.p)
            if ok:
                st.n_steps += len(plan) - 1
                out = []
                seq = [named[plan[0][1]]] + [named[pc[2]] for pc in plan]
                for (kind, _, _), (x, y, bh, ah) in zip(plan, _children(seq, behind, ahead, ops)):
                    if kind == "leaf":
                        out.append(Leaf(start=x, end=y, guess=ts, chain=band.chain,
                                        status=f"elementary ({decision})", info={**info, "refined": True}))
                    else:
                        out += _piece(x, y, depth + 1, bh, ah, ops, st)
                return out
            problem = why
        st.events.append({"event": "split_refused", "depth": depth, "why": problem})
        return [Leaf(start=A, end=B, guess=ts, chain=band.chain, status=f"unsplit:{problem}"[:200],
                     info={**info, "refined": True})]
    if decision == "shortcut":
        # a step from this piece's end to a route minimum further on; split_route drops the pieces it bypasses
        side = shortcut_side(labels)
        other = ends[[lab in ("ahead", "behind") for lab in labels].index(True)]
        start, end = (A, other) if side == "forward" else (other, B)
        st.events.append({"event": "shortcut", "depth": depth, "side": side})
        return [Leaf(start=start, end=end, guess=ts, chain=band.chain, status=f"elementary (shortcut {side})",
                     info={**info, "refined": True, "shortcut": side})]
    # no TS joins this piece
    return [Leaf(start=A, end=B, guess=ts, chain=band.chain,
                 status="unconnected:" + ("+".join(labels) if labels else tries[-1].get("why", "?"))[:200],
                 info={**info, "refined": ts is not None})]


# ---------------------------------------------------------------- the benchmark wiring (mepd + axtb, counted)
def _pseudo_irc(ts, eng, amplitude: float, check: bool):
    """FSM-TS's pseudo-IRC: push `amplitude` bohr (largest atomic shift) both ways along the TS's imaginary mode
    (the frequencies find_ts checked), minimize each side."""
    import mepd
    from mepd.discovery.vri import push_along_mode

    freqs = getattr(ts, "frequencies", None)
    if freqs is None or freqs.modes is None:
        freqs = mepd.frequencies(ts, eng)
    mode = np.asarray(freqs.modes[0], dtype=float)
    return [mepd.minimize(n, eng, check_frequencies=check) for n in push_along_mode(ts, mode, amplitude)]


def _irc_ends(ts, eng, amplitude: float):
    """mepd.irc's path, both ends minimized without the frequency check (only new minima are checked, by
    `confirm`); the pseudo-IRC when the IRC itself fails (as run_one's verification)."""
    import mepd

    try:
        ends = mepd.irc(ts, eng, minimize_ends=False).ends
    except mepd.ConvergenceError:
        return _pseudo_irc(ts, eng, amplitude, check=False)
    return [mepd.minimize(n, eng, check_frequencies=False) for n in ends]


def _confirm_minimum(node, eng):
    import mepd

    return mepd.minimize(node, eng)


def _band_minimum(node, eng):
    import mepd

    return mepd.minimize(node, eng, check_frequencies=False)


class Species:
    """A minimum's identity for the splitter, the same as verification's (common.end_label / same_species): the
    mapped signature (common.signature: heavy-atom bonds by index, H count per heavy atom) and the same
    stereochemistry (common.stereo_same: from 3D, 5-/6-coordinate stereo labels ignored). A stereochemistry that
    cannot be decided counts as the same here (the signature decides): an undecidable comparison must not make a
    split. Hashes by the signature alone."""

    __slots__ = ("sig", "node")

    def __init__(self, node):
        from common import signature

        self.sig, self.node = signature(node), node

    def __eq__(self, other):
        if not isinstance(other, Species) or self.sig != other.sig:
            return False
        if self.node is other.node:
            return True
        from mepd.compare import compare_structures

        from common import stereo_same

        c = compare_structures(self.node, other.node)
        return c.stereo is None or stereo_same(c)

    def __hash__(self):
        return hash(self.sig)

    def __repr__(self):
        return f"Species({self.sig!r})"


def mepd_ops(eng, band_method, seed, outdir, p: SplitParams) -> Ops:
    import mepd
    from mepd.inputs import TSInputs

    def energy(n):
        if n._cached_energy is None:
            mepd.energies([n], eng)
        return float(n._cached_energy)

    return Ops(
        band=lambda A, B: band_method.run_band(A, B, eng, seed, outdir),
        fallback=lambda band: band_method.fallback(band, eng, outdir),
        refine=lambda guess: mepd.find_ts(guess, eng, **TSInputs().find_ts_keywords(eng)),
        connect=(lambda ts: _pseudo_irc(ts, eng, p.pseudo_irc_bohr, check=False)) if p.connect == "pseudo"
        else (lambda ts: _irc_ends(ts, eng, p.pseudo_irc_bohr)),
        confirm=lambda n: _confirm_minimum(n, eng),
        minimize=lambda n: _band_minimum(n, eng),
        signature=Species, energy=energy,
        distance=lambda a, b: float(np.linalg.norm(np.asarray(a.coords) - np.asarray(b.coords))),
    )


def fsm_ts_band(name: str, path_min_inputs: dict | None = None):
    """team42/control: mepd's FSM-TS (the `fsm_ts` method: mepd defaults, the seeded geodesic start) as the
    splitter's band. The guess is fsm_ts's own (FSM-TS's TS when its pseudo-IRC called the pair elementary,
    else the highest image of the path it ended on). The splitter's band-minimum check reads FSM-TS's own
    string (the FSM path the TS came from, not FSM-TS's [R, TS, P] summary of it). Fall-back (the splitter's
    one retry): FSM-TS's own fall-back, GSM on the pair (NEB if GSM fails), when the band is still FSM's
    path; a band that already is GSM / NEB has none (as core_handoff has none for a band it did not stop)."""
    from methods import Band, Method, mepd_method

    base = mepd_method(name, "FSM-TS", path_min_inputs)

    def _band(n, guess, info):
        traj = list(getattr(n, "chain_trajectory", None) or [])
        string = traj[-2] if n.ts_node is not None and len(traj) >= 2 else (n.optimized or (traj[-1] if traj else None))
        return Band(chain=string, guess=guess, info=info, resume=n if n.path_method_used == "FSM" else None)

    def run_band(A, B, eng, seed, outdir):
        band = base.run_band(A, B, eng, seed, outdir)
        return _band(band.resume, band.guess, band.info)

    def fallback(band, eng, outdir):
        n = band.resume
        if n is None:
            return None
        n._fallback("splitter: the TS's IRC ends do not join this piece")
        chain = n.optimized or (n.chain_trajectory[-1] if n.chain_trajectory else None)
        guess = chain.get_ts_node() if chain is not None and len(chain) > 2 else None
        if guess is not None and guess._cached_energy is None:
            eng.compute_energies([guess])
        info = {**band.info, "fallback": {"path_method_used": n.path_method_used, "reason": n.fallback_reason,
                                          "n_images": len(chain) if chain is not None else None}}
        return Band(chain=chain, guess=guess, info=info, resume=None)

    return Method(name=name, run_band=run_band, settings=base.settings, fallback=fallback)


def split_method(name: str, p: SplitParams = SplitParams(), nimages: int | None = None, band_method=None,
                 **core_settings):
    """The splitter on core_handoff (neb_core FIRE 2.0 + rigid-motion-free tangent + DyNEB + climbing during the
    run, the gate's hand-off and fall-back), or on `band_method` (a Method with run_band and, optionally,
    fallback; team42/control: fsm_ts_band). Multi-step part: run_route gives the leaves, each with its refined
    TS (run_one's ts_refine hands it back unchanged; verify is the common one). Single-step part: the route
    too, and the run's TS is its highest step's (a route that split reads as "step" or a failure there)."""
    from handoff import core_handoff_method
    from handoff_gate import GateParams
    from methods import Band, Method

    kind = "split(neb_core+handoff)" if band_method is None else f"split({band_method.name})"
    if band_method is None:
        band_method = core_handoff_method(name + "/band", GateParams(), nimages=nimages, **core_settings)
    refined: dict = {}                     # the route's own TSs (one run per process)

    def settings(seed):
        return {**band_method.settings(seed), "kind": kind, "split": asdict(p),
                "driver": "splitter.split_route (IRC-driven; split_rules.py)",
                "refine_in_driver": "mepd.find_ts, TSInputs().find_ts_keywords (mepd ts defaults)"}

    def run_route(R, P, eng, seed, outdir):
        leaves, info = split_route(R, P, mepd_ops(eng, band_method, seed, outdir, p), p)
        for lf in leaves:
            if lf.guess is not None and lf.info.get("refined"):
                refined[id(lf.guess)] = lf.guess
        return leaves, {**info, "splitting": True}

    def refine(guess, eng):
        if id(guess) in refined:
            return guess
        import mepd
        from mepd.inputs import TSInputs

        return mepd.find_ts(guess, eng, **TSInputs().find_ts_keywords(eng))

    def run_band(R, P, eng, seed, outdir):
        leaves, info = run_route(R, P, eng, seed, outdir)
        withts = [(k, lf) for k, lf in enumerate(leaves) if lf.guess is not None]
        info = {**info, "n_steps": len(leaves)}
        if not withts:
            return Band(chain=None, guess=None, info={**info, "error": "; ".join(lf.status for lf in leaves)})
        k, top = max(withts, key=lambda t: float(t[1].guess.energy))
        return Band(chain=top.chain, guess=top.guess, info={**info, "top_step": k})

    return Method(name=name, run_band=run_band, settings=settings, refine=refine, run_route=run_route)


def register(methods: dict) -> None:
    # split_ho (pseudo-IRC connectivity) lost to split_ho_irc on the dev split (team42/split NOTES): not kept
    for m in [split_method("split_ho_irc", SplitParams(connect="irc")),
              split_method("split_ho_irc_n9", SplitParams(connect="irc"), nimages=9),
              # team42/control: the same splitter and split settings on FSM-TS (mepd defaults) instead of
              # core_handoff; _nopirc: FSM-TS without its own TS search + pseudo-IRC (do_elem_step_checks off)
              split_method("split_fsm_irc", SplitParams(connect="irc"), band_method=fsm_ts_band("split_fsm_irc/band")),
              split_method("split_fsm_irc_nopirc", SplitParams(connect="irc"),
                           band_method=fsm_ts_band("split_fsm_irc_nopirc/band", {"do_elem_step_checks": False}))]:
        methods[m.name] = m


__all__ = ["Ops", "split_route", "split_method", "fsm_ts_band", "register", "HARTREE_TO_KCAL"]
