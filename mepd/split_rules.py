"""When an IRC-driven path search splits a piece, where, and when it stops: pure decision functions.

For a piece (A, B) of a route the splitter (mepd/splitter.py, the driver; mepd/irc_step.py, one step) grows a
string, optimizes the transition state from its highest image and follows the IRC from it to two minimized
ends. The decisions here are on plain values only: species keys (anything comparable with ==; conformers of
one species must compare equal), energies (Hartree) and counters. numpy only: no mepd import, no engine, no
files, no global state.

Rules:
  label_end        an IRC end is "A" or "B" (the same species as that piece end), "behind" or "ahead" (a route
                   minimum outside this piece, on A's or B's side), or "new".
  after_connect    A+B: the piece is one elementary step ("leaf"). One of A/B + a new minimum: "split" there.
                   Two new minima of different species: "split2" (a middle step; the pieces either side are
                   searched). A + ahead / B + behind: a "shortcut" (a step from this piece's end to a minimum
                   further along the route). A+A, B+B, A + behind, B + ahead, two route minima, or two new
                   ends of one species: "retry" (the transition state is not this piece's).
  pieces           the pieces a split makes, in path order: the step this transition state makes ("leaf") and
                   the pieces still to search ("todo").
  accept_minimum   a new minimum becomes a route minimum only if it lies below the transition state it came
                   from and at most `max_minimum_kcal` above the route's floor (minima far above it come from
                   SCF failures).
  may_split        depth and leaf limits against runaway splitting.
  interior_minima, band_split_images   interior minima of a finished string, to minimize.
  band_split_points  which minimized string minima are new species, in path order, one per species run.
  same_ends        a piece whose ends are one species needs no step (a conformer split is never made).
  shortcut_side,   which way a shortcut goes; apply_shortcuts says which leaves it bypasses.
  apply_shortcuts

Ported unchanged from the benchmark harness that measured them (team42/split, team46/splitfresh), except that
SplitParams lost the two settings of the harness's pseudo-IRC and `interior_minima` came along from its gate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HARTREE_TO_KCAL = 627.509474


@dataclass(frozen=True)
class SplitParams:
    max_depth: int = 5                # a piece this deep is not split again
    max_leaves: int = 8               # steps (found + still to search) a route may hold
    max_minimum_kcal: float = 150.0   # a new minimum at most this far above the route's floor
    band_min_drop_kcal: float = 0.5   # a string image this far below the maxima on both sides is a candidate minimum


def interior_minima(E, min_drop_kcal: float = 0.5) -> list[int]:
    """Interior images that are local minima of the string's profile with a maximum at least `min_drop_kcal`
    above them on each side: an intermediate the string holds. The ends count as the profile's boundary, not
    as maxima."""
    E = np.asarray(E, float) * HARTREE_TO_KCAL
    out = []
    for i in range(2, len(E) - 2):            # a maximum needs an interior image on each side
        if E[i] < E[i - 1] and E[i] <= E[i + 1] \
                and E[1:i].max() - E[i] >= min_drop_kcal and E[i + 1:-1].max() - E[i] >= min_drop_kcal:
            out.append(i)
    return out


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
