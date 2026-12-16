"""team42/split: when an IRC-driven splitter splits a piece, where, and when it stops: pure decision functions.

The splitter (splitter.py) runs, for a piece (A, B) of a route: a band (core_handoff), the TS refined from it,
and an IRC or pseudo-IRC from that TS whose ends are minimized. The decisions here are on plain values only:
species signatures (any hashable: benchmark common.signature, the mapped heavy-atom bonds + H counts, so
conformers of one species share one), energies (Hartree) and counters. No mepd, no engine, no files, no global
state: they port to any driver (BRIEF, "Interface arms build to").

Rules:
  label_end        an IRC end is "A" or "B" (same signature as that piece end: a conformer of it), "behind" or
                   "ahead" (the signature of a route minimum outside this piece, on A's or B's side), or "new".
  after_connect    A+B: the piece is one elementary step ("leaf"). One of A/B + a new minimum: "split" there.
                   Two new minima of different species: "split2" (a middle step; the pieces either side are
                   searched). A + ahead / B + behind: a "shortcut" (a step from this piece's end to a minimum
                   further along the route; the pieces it bypasses are dropped). A+A, B+B, A + behind, B + ahead,
                   two route minima, or two new ends of one species: "retry" (the TS is not this piece's; the band
                   is continued once and its new TS tried).
  pieces           the pieces a split makes, in path order: the step this TS makes ("leaf") and the pieces
                   still to search ("todo").
  accept_minimum   a new minimum becomes a route minimum only if it lies below the TS it came from and at most
                   `max_minimum_kcal` above the route's floor (minima far above it come from SCF failures:
                   NEB-CG-rec split zmc_088_092 into 55+ leaves at ~396 kcal/mol in bench's ms_base_s0).
  may_split        depth and leaf limits against runaway splitting.
  band_split_images  interior minima of a finished band (handoff_gate.interior_minima) to minimize.
  band_split_points  which minimized band minima are new species, in path order, one per species run.
  same_ends        a todo piece whose ends share a signature needs no step (the conformer dedupe).
  shortcut_side,   which way a shortcut goes; apply_shortcuts drops the leaves it bypasses (FSM-TS calls every
  apply_shortcuts  TS that leads to a species split at above "not connected").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from handoff_gate import interior_minima

HARTREE_TO_KCAL = 627.509474


@dataclass(frozen=True)
class SplitParams:
    connect: str = "pseudo"           # "pseudo": push 0.3 bohr both ways along the TS mode, minimize; "irc": mepd.irc
    max_depth: int = 5                # a piece this deep is not split again (reported as it is)
    max_leaves: int = 8               # steps (emitted + still to search) a route may hold
    max_minimum_kcal: float = 150.0   # a new minimum at most this far above the route's floor
    band_min_drop_kcal: float = 0.5   # a band image this far below the maxima on both sides is a candidate minimum
    pseudo_irc_bohr: float = 0.3      # push along the TS mode (largest atomic shift), FSM-TS's amplitude


def label_end(sig, sig_a, sig_b, behind=(), ahead=()) -> str:
    if sig == sig_a:
        return "A"
    if sig == sig_b:
        return "B"
    if sig in tuple(ahead):
        return "ahead"
    if sig in tuple(behind):
        return "behind"
    return "new"


def after_connect(labels, same_new: bool = False) -> str:
    """'leaf' | 'split' | 'split2' | 'shortcut' | 'retry' for the two IRC end labels of a piece's TS.
    `same_new`: the two ends are both new and of one species."""
    lab = sorted(labels)
    if lab == ["A", "B"]:
        return "leaf"
    if shortcut_side(labels) is not None:
        return "shortcut"
    if lab in (["A", "new"], ["B", "new"]):
        return "split"
    if lab == ["new", "new"] and not same_new:
        return "split2"
    return "retry"


def pieces(labels, first_nearer_a: bool = True) -> list[tuple[str, str, str]]:
    """The piece (A, B) after a split, in path order: ("leaf", x, y) is the step the TS makes, ("todo", x, y) a
    piece still to search. Ends are named "A", "B", "e0", "e1" (the TS's two IRC ends). For two new ends,
    `first_nearer_a` says whether e0 is the one on A's side."""
    l0, l1 = labels
    d = after_connect(labels)
    if d == "split":
        known, new = (("e0", l0), "e1") if l0 in ("A", "B") else (("e1", l1), "e0")
        if known[1] == "A":
            return [("leaf", "A", new), ("todo", new, "B")]
        return [("todo", "A", new), ("leaf", new, "B")]
    if d == "split2":
        x, y = ("e0", "e1") if first_nearer_a else ("e1", "e0")
        return [("todo", "A", x), ("leaf", x, y), ("todo", y, "B")]
    raise ValueError(f"no split for IRC ends {labels}")


def accept_minimum(e_min: float, e_ts: float, e_floor: float, p: SplitParams) -> tuple[bool, str]:
    if not np.isfinite(e_min):
        return False, "no energy"
    if e_min >= e_ts:
        return False, "not below its TS"
    if (e_min - e_floor) * HARTREE_TO_KCAL > p.max_minimum_kcal:
        return False, f"more than {p.max_minimum_kcal:g} kcal/mol above the floor"
    return True, "ok"


def may_split(depth: int, n_steps: int, n_new: int, p: SplitParams) -> tuple[bool, str]:
    """A piece at `depth` may split, adding `n_new` pieces, while the route holds `n_steps` (emitted + to
    search, this piece included)."""
    if depth >= p.max_depth:
        return False, f"depth limit {p.max_depth}"
    if n_steps + n_new > p.max_leaves:
        return False, f"leaf limit {p.max_leaves}"
    return True, "ok"


def band_split_images(E, p: SplitParams) -> list[int]:
    return list(interior_minima(np.asarray(E, float), p.band_min_drop_kcal))


def band_split_points(sigs, sig_a, sig_b) -> list[int]:
    """Positions (into `sigs`, the minimized band minima in path order; None for one that failed) that are new
    species: neither end's, and not the species of the point just before (one split per run of a species)."""
    out, prev = [], sig_a
    for k, s in enumerate(sigs):
        if s is None or s == sig_a or s == sig_b or s == prev:
            continue
        out.append(k)
        prev = s
    return out


def same_ends(sig_x, sig_y) -> bool:
    return sig_x == sig_y


def shortcut_side(labels) -> str | None:
    """A TS that joins this piece's A to a route minimum ahead of the piece is a step A -> that minimum
    ('forward'); B + a route minimum behind it, a step from it to B ('backward'). None otherwise."""
    lab = sorted(labels or ())
    if lab == ["A", "ahead"]:
        return "forward"
    if lab == ["B", "behind"]:
        return "backward"
    return None


def apply_shortcuts(start_sigs, end_sigs, marks) -> tuple[list[int], list[tuple[int, bool]]]:
    """Leaves in path order (their start/end signatures); marks[k] is None or the shortcut side of leaf k, whose
    end (forward) or start (backward) is a minimum met elsewhere on the route. A forward shortcut at k replaces
    the leaves after it up to the one starting at its end (or to the route's end); a backward one the leaves
    before it back to the one ending at its start (or to the route's start). Returns the kept leaf indices in
    order and, per shortcut, whether it applied (a shortcut pointing the other way stays unconnected)."""
    keep = list(range(len(start_sigs)))
    applied = []
    for k in [i for i, m in enumerate(marks) if m]:
        if k not in keep:
            continue
        pos = keep.index(k)
        if marks[k] == "forward":
            s = end_sigs[k]
            js = [p for p in range(pos + 1, len(keep)) if start_sigs[keep[p]] == s]
            if js:
                keep = keep[:pos + 1] + keep[js[0]:]
            elif pos < len(keep) - 1 and end_sigs[keep[-1]] == s:
                keep = keep[:pos + 1]
            else:
                applied.append((k, False))
                continue
        else:
            s = start_sigs[k]
            js = [p for p in range(pos) if end_sigs[keep[p]] == s]
            if js:
                keep = keep[:js[-1] + 1] + keep[pos:]
            elif pos > 0 and start_sigs[keep[0]] == s:
                keep = keep[pos:]
            else:
                applied.append((k, False))
                continue
        applied.append((k, True))
    return keep, applied
