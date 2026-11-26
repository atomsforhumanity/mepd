"""Is the end of an IRC a minimum? One rule, for every caller.

After an IRC each end is minimized and its frequencies checked. This module
holds the verdict on those frequencies (`classify_irc_end`) and its record
(`EndCheck`). It imports no engine: `mepd.irc`, a path splitter that follows
an IRC step by step, and a backend that runs the IRC elsewhere all call the
same function on mepd's projected frequencies, so "a small leftover mode"
means the same everywhere.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence

#: A mode counts as imaginary below -10 cm^-1 (`mepd.compute.IMAGINARY_CUTOFF_CM`).
IRC_END_CUTOFF_CM = 10.0

#: An IRC end whose lowest mode lies between -IRC_END_CUTOFF_CM and
#: -IRC_END_SOFT_LIMIT_CM after minimization and displacements is kept and
#: marked "soft_mode"; below it the end is "not_minimum" and the IRC fails.
#: Evidence (2026-11-23, 314 recorded IRCs that failed on such an end): every
#: leftover mode lay between -10 and -34 cm^-1 (112 down to -12.5, 67 to -15,
#: 105 to -20, 21 to -25, 6 to -30, 3 to -34, none below), mostly on loose
#: complexes of 2-4 molecules. What those numbers were computed with: 279 of
#: the 314 are from runs of October 2026 (the g-xTB program, a Hessian from
#: finite differences), and 310 are dated before the frequency analysis
#: projected translations and rotations out (frequencies epoch 1, which
#: dropped the six smallest modes). Run again with today's projected analysis
#: on the analytic Hessian, 267 of the 268 IRCs that finished ended in two
#: clean minima, and the one that kept a mode (-12 cm^-1) lost it on a
#: tighter minimization, 0.008 kcal/mol lower. So the limit is chosen on the
#: older, noisier numbers: 35 is the smallest value that keeps every recorded
#: case, conservative rather than tight. No end that was plainly not a
#: minimum has been recorded, so nothing supports a larger one.
IRC_END_SOFT_LIMIT_CM = 35.0

STATUSES = ("minimum", "soft_mode", "not_checked", "not_minimum", "unminimized")


@dataclass(frozen=True)
class EndCheck:
    """What the frequency check of one IRC end found (plain data).

    `status`: "minimum" (no mode below -`cutoff_cm1`), "soft_mode" (the
    lowest mode is between -`cutoff_cm1` and -`soft_limit_cm1`: the end is
    kept and marked), "not_checked" (no frequencies: the ends were not asked
    to be minimized, or the engine has no frequency check), "not_minimum" (a
    mode below -`soft_limit_cm1`) or "unminimized" (the end's minimization
    was asked for and did not converge). The first three stand as an IRC
    end; the last two fail the IRC.
    `lowest_frequency_cm1`: negative = imaginary. `n_imaginary`: modes below
    -`cutoff_cm1`. `escapes_tried`: displacements along the imaginary mode
    the minimization tried. `branch_end`: the IRC program's own end code for
    this branch, when it gives one (qcopt: "converged", "converged (flat)",
    "max steps", "energy rose", "stalled", ...). `raw_fmax_ev_a`: the largest
    atomic force (eV/Angstrom) at the IRC's own end, before its minimization;
    above mepd.engines.engine.IRC_FMAX the branch stopped early."""
    status: str
    lowest_frequency_cm1: Optional[float]
    n_imaginary: Optional[int]
    cutoff_cm1: float
    soft_limit_cm1: float
    escapes_tried: Optional[int] = None
    branch_end: Optional[str] = None
    raw_fmax_ev_a: Optional[float] = None

    @property
    def accepted(self) -> bool:
        """The end can stand as an IRC end: a minimum, a marked soft one, or one nobody checked."""
        return self.status in ("minimum", "soft_mode", "not_checked")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EndCheck":
        return cls(**{k: data.get(k) for k in cls.__dataclass_fields__})


def classify_irc_end(frequencies_cm1: Optional[Sequence[float]], *, minimized: bool = True,
                     cutoff: float = IRC_END_CUTOFF_CM, soft_limit: float = IRC_END_SOFT_LIMIT_CM,
                     escapes_tried: Optional[int] = None, branch_end: Optional[str] = None,
                     raw_fmax_ev_a: Optional[float] = None) -> EndCheck:
    """The verdict on one IRC end from its frequencies (cm^-1, imaginary
    ones negative, translations and rotations removed; any order).
    `minimized=False`: the end's minimization did not converge
    ("unminimized", whatever the frequencies). No frequencies (None or
    empty): "not_checked".

    >>> classify_irc_end([-25.0, 80.0, 150.0]).status
    'soft_mode'
    """
    cutoff, soft_limit = abs(float(cutoff)), abs(float(soft_limit))
    values = [] if frequencies_cm1 is None else [float(x) for x in frequencies_cm1]
    if not minimized or not values:
        return EndCheck("not_checked" if minimized else "unminimized", min(values) if values else None,
                        sum(1 for x in values if x < -cutoff) if values else None, cutoff, soft_limit,
                        escapes_tried, branch_end, raw_fmax_ev_a)
    lowest = min(values)
    n_imaginary = sum(1 for x in values if x < -cutoff)
    status = "minimum" if n_imaginary == 0 else "soft_mode" if lowest >= -soft_limit else "not_minimum"
    return EndCheck(status, lowest, n_imaginary, cutoff, soft_limit, escapes_tried, branch_end, raw_fmax_ev_a)


def end_checks_to_dict(checks) -> dict:
    """{"version": 1, "first": {...}, "last": {...}} for the two ends of an IRC path, by position."""
    first, last = checks
    return {"version": 1, "first": first.to_dict(), "last": last.to_dict()}


def end_checks_from_dict(data: dict) -> tuple[EndCheck, EndCheck]:
    return EndCheck.from_dict(data["first"]), EndCheck.from_dict(data["last"])


def any_soft(checks) -> Optional[bool]:
    """Whether an IRC was kept with a marked end; None when there is no record."""
    if not checks:
        return None
    return any(c.status == "soft_mode" for c in checks)
