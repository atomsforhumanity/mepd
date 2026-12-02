"""g-xTB through axtb, in this process.

axtb (github.com/atomsforhumanity/axtb) is AFH's Rust reimplementation of g-xTB 2.0.1. Called here,
an energy and gradient needs no g-xTB program start, input files or output parsing, and Hessians are
analytic (the program differentiates gradients numerically, at `hessian_acc`). axtb reproduces the
program's numbers: with conventions="gxtb" total energies to <= 2e-12 Eh, with its default
conventions ("axtb": CODATA 2022 units, integer electron count, smooth cutoffs) within ~1e-9 Eh on
small molecules (axtb's README and bench/ report).

`GXTBCalculator(backend="axtb")` routes its energies, gradients and Hessians here; minimizations, TS
optimizations and IRCs are the same Python drivers (Sella, geomeTRIC) either way.

Also here, each in one in-process call (mepd#40, mepd#41):
* g-xTB in implicit solvent, the composite E_gxtb + [E_GFN2+ALPB/GBSA - E_GFN2] (mepd.solvation),
  with analytic Hessians (`solvation=`; the program route runs three xtb processes per gradient
  and differentiates the composite numerically);
* the GFN2-xTB solvation pair alone, the correction for any other engine (`solvation_pair`);
* GFN-FF, the QM/MM environment's default force field (`gfnff_point`, `gfnff_hessian`): no xtb
  process or topology file per call, and none of xtb's memory ceiling (xtb allocates
  N_AB^2 x N_H for hydrogen bonds: 1700 waters need 37 GiB there, 0.5 GiB here).
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

METHOD = "gxtb-v2.0.1"
# The program's retry ladder for an SCF that does not converge (gxtb.SCF_FALLBACKS): Fermi
# smearing at 1000 K, then 3000 K, with up to 1000 iterations.
FALLBACKS = ({"etemp": 1000.0, "max_iter": 1000}, {"etemp": 3000.0, "max_iter": 1000})
# When those fail too: the electronic temperature of the program (0 K) at looser SCF accuracies, 0.1 and then the
# program's default 1.0 (thresholds 1e-6 x accuracy Eh and 2e-5 x accuracy e). g-xTB 2.0.1's SCF (simple mixing,
# then DIIS over 7 iterates with no restart, as in the program) can get to a residual of ~2e-6 within ~20 iterations
# and then wander between 1e-5 and 5e-4 for good, never reaching ACCURACY's 2e-7, at 1000 and 3000 K too (2 of the
# channels paper's IRC points, 250-2000 iterations). It stops below the looser thresholds, on the same surface,
# where the 1000 and 3000 K rungs move the energy by up to ~1e-3 Eh.
LOOSE_FALLBACKS = ({"accuracy": 0.1}, {"accuracy": 1.0})
# The last rung (Jan, 12/2: one last retry): the SCF at the settings' accuracy started from the converged wavefunction
# of the nearest geometry (RMSD, A, all atoms in order) of the same molecule that this thread converged before, if one
# lies within WARM_CAP_A. At points where every fresh start wanders (residual 1e-5 to 1e-3 at every rung) the
# neighbour's wavefunction converged 8 of 9 in 11-17 iterations, on the neighbour's own SCF state (the channels paper's
# screen, review/rerun_v001fix.md). Each thread keeps the last WARM_KEEP converged wavefunctions per molecule, in call
# order, so the rung depends only on what that thread computed before (deterministic for a deterministic caller).
# Every firing is logged and written as one JSON line to $OUT_DIR/scf_warm_restarts.jsonl when OUT_DIR is set (the
# afh runner's output folder), so it reaches the task's kept files; $MEPD_CONTEXT, when a caller sets it (e.g. the
# reaction id of a multi-reaction task), is part of the record.
WARM_CAP_A = 0.05
WARM_KEEP = 64
# xtb command-line options axtb takes (as Calculator keywords); anything else raises.
_OPTIONS = {"--etemp": ("etemp", float), "--acc": ("accuracy", float), "--iterations": ("max_iter", int)}
# SCF accuracy (xtb --acc) unless extra_args set one. At the program's default (1.0) the SCF stops loosely
# enough that its gradients can be off by ~1e-4 Eh/bohr, five times the minimizations' 1e-3 eV/Angstrom
# (1.9e-5 Eh/bohr), on structures far from equilibrium: qcopt then never reached it on 35 of 31k IRC ends
# (methyl formate, scoreboard sb-t11). At 0.01 the error is ~1e-6 for ~4 more SCF iterations (9 -> 13);
# qcopt's benchmarks are at 0.01 too.
ACCURACY = 0.01

_LOCAL = threading.local()


def settings_from_args(extra_args) -> dict[str, Any]:
    """axtb Calculator keywords for the xtb options in `extra_args` that axtb takes (--etemp K,
    --acc X, --iterations N); the accuracy is ACCURACY unless --acc sets it. Any other option raises
    ValueError: axtb would not apply it."""
    out: dict[str, Any] = {"accuracy": ACCURACY}
    args = [str(a) for a in extra_args]
    k = 0
    while k < len(args):
        name = args[k]
        if name in _OPTIONS and k + 1 < len(args):
            key, conv = _OPTIONS[name]
            out[key] = conv(args[k + 1])
            k += 2
            continue
        raise ValueError(f"backend = \"axtb\" does not take the xtb option {name!r} (extra_args); it takes "
                         f"{', '.join(_OPTIONS)}.")
    return out


def version() -> str | None:
    try:
        import axtb
    except ImportError:
        return None
    return str(axtb.__version__)


_FEATURES: dict = {}


def supports(feature: str) -> bool:
    """Whether the installed axtb can do `feature`: "composite" (g-xTB in implicit solvent,
    `solvation_correction`; also taken as the sign of the 0.1.0 release mepd was checked with, for
    the GFN2 solvation pair) or "gfnff" (GFN-FF with xtb 6.7.1's conventions). Older builds (the
    image's former pin 59cc1a4 had neither) make mepd use the xtb program for those. Probed once,
    on H2."""
    if feature not in ("composite", "gfnff"):
        raise ValueError(f"unknown axtb feature {feature!r}")
    if feature not in _FEATURES:
        ok = False
        if version() is not None:
            import axtb

            h2 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
            try:
                if feature == "composite":
                    axtb.Calculator(METHOD, [1, 1], h2, alpb="water", solvation_correction="gfn2")
                else:
                    axtb.Calculator("gfnff", [1, 1], h2, conventions=GFNFF_CONVENTIONS, topology_positions=h2)
                ok = True
            except Exception:          # an unknown keyword, method or conventions: an older build
                ok = False
        _FEATURES[feature] = ok
    return _FEATURES[feature]


def _import():
    try:
        import axtb
    except ImportError as exc:
        from mepd.errors import ElectronicStructureError

        raise ElectronicStructureError(
            msg="backend = \"axtb\" needs the axtb Python package (`pip install axtb`, or mepd's gxtb "
                "extra).") from exc
    return axtb


def _thread_cache() -> dict:
    """This thread's calculators (an axtb Calculator serves one call at a time: a second thread
    using it gets "Already borrowed"). A forked child starts with none of its parent's."""
    cache = _LOCAL.__dict__.setdefault("cache", {})
    if _LOCAL.__dict__.get("pid") != os.getpid():
        cache.clear()
        _LOCAL.pid = os.getpid()
    return cache


def _remember(cache: dict, key, calc, limit: int = 16) -> None:
    cache[key] = calc
    while len(cache) > limit:
        cache.pop(next(iter(cache)))


def _calculator(numbers: tuple, positions: np.ndarray, charge: int, uhf: int | None, threads: int,
                conventions: str | None, settings: dict, method: str = METHOD):
    """This thread's axtb Calculator for one molecule and settings, made once, then reused. Every SCF
    starts from the method's own guess (`guess: "fresh"`, unless the settings name another), so a reused
    calculator gives the bits a new one would: axtb's default starts from the last geometry's
    wavefunction, which made a result depend on what the thread computed before (1.5e-7 Eh/bohr on a
    gradient; the order of an IRC's or a worker's calls, which differs run to run and machine to machine).
    A forked child makes its own."""
    cache = _thread_cache()
    key = (method, numbers, charge, uhf, threads, conventions, tuple(sorted(settings.items())))
    calc = cache.get(key)
    if calc is None:
        axtb = _import()
        kwds = {"guess": "fresh", **dict(settings)}
        if conventions:
            kwds["conventions"] = conventions
        calc = axtb.Calculator(method, list(numbers), positions, charge=float(charge), uhf=uhf,
                               threads=int(threads), **kwds)
        _remember(cache, key, calc)
    return calc


def _molecule(node) -> tuple[tuple, np.ndarray, int, int | None]:
    numbers = tuple(int(z) for z in node.structure.atomic_numbers)
    positions = np.ascontiguousarray(node.structure.geometry, dtype=float)     # bohr
    multiplicity = int(node.structure.multiplicity)
    # As the program is run: --uhf only for open shells.
    uhf = multiplicity - 1 if multiplicity > 1 else None
    return numbers, positions, int(node.structure.charge), uhf


def _scf_failure(exc: Exception) -> bool:
    text = str(exc).lower()
    return "scf" in text or "converge" in text


def _log(kind: str, t0: float, c0: float, ok: bool, extra: dict | None = None) -> None:
    """With $MEPD_CALL_LOG set (a folder), one JSON line per call in <folder>/<pid>.jsonl, as the
    program runs log theirs (gxtb._run_gxtb_process)."""
    folder = os.environ.get("MEPD_CALL_LOG")
    if not folder:
        return
    rec = {"t": round(t0, 3), "wall": round(time.time() - t0, 5), "cpu": round(time.thread_time() - c0, 5),
           "ok": ok, "flags": ["--axtb", kind], **(extra or {})}
    try:
        with open(Path(folder) / f"{os.getpid()}.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def solvation_settings(solvent: str, model: str) -> dict:
    """Calculator keywords for g-xTB in `solvent` through the GFN2-xTB composite (`model` "alpb" or
    "gbsa"; solvent by xtb's name, mepd.solvation.SOLVENTS' keys)."""
    model = str(model).lower()
    if model not in ("alpb", "gbsa"):
        raise ValueError(f"axtb's solvation composite takes ALPB or GBSA, not {model!r}")
    return {model: str(solvent), "solvation_correction": "gfn2"}


_RUNG_COUNTS: dict = {}

#: The engine-call cap of one search (`mepd channels --max-engine-calls`, `work_cap`): every energy-and-gradient
#: call of this module counts 1, every Hessian HESSIAN_CALLS_PER_ATOM x the atoms (its 3N gradient-equivalents
#: by one-sided finite differences); a call that would pass the cap raises WorkCapReached before it runs. The
#: count is of calls made, so the same inputs stop at the same call on any machine. Off (None) unless a search
#: arms it; this process only (a forked worker counts its own).
HESSIAN_CALLS_PER_ATOM = 3
_WORK: dict = {"cap": None, "units": 0, "points": 0, "hessians": 0, "pid": None}


def _work(kind: str, n_atoms: int) -> None:
    if _WORK["cap"] is None or _WORK["pid"] != os.getpid():
        return
    units = 1 if kind == "point" else HESSIAN_CALLS_PER_ATOM * int(n_atoms)
    if _WORK["units"] + units > _WORK["cap"]:
        from mepd.errors import WorkCapReached

        raise WorkCapReached(f"the search's engine-call cap ({_WORK['cap']}) is reached: {_WORK['units']} used "
                             f"({_WORK['points']} energy-and-gradient calls, {_WORK['hessians']} Hessians)")
    _WORK["units"] += units
    _WORK["points" if kind == "point" else "hessians"] += 1


def work_done() -> dict:
    """The armed cap's count so far: {"cap", "units", "points", "hessians"} (units = points + Hessians x 3N)."""
    return {k: _WORK[k] for k in ("cap", "units", "points", "hessians")}


class work_cap:
    """`with work_cap(n):` arms the engine-call cap for the block (n falsy: nothing armed), counting from 0."""

    def __init__(self, cap):
        self.cap = int(cap) if cap else None

    def __enter__(self):
        if self.cap is not None:
            _WORK.update(cap=self.cap, units=0, points=0, hessians=0, pid=os.getpid())
        return self

    def __exit__(self, *exc):
        if self.cap is not None:
            self.used = work_done()
            _WORK.update(cap=None, pid=None)
        return False


def _warn_rungs(res: dict, what: str) -> dict | None:
    """The retry rungs a composite's parts converged on ({part: rung}); None if none.

    Logged once per kind of retry in a process, then as a running count at 10, 100, 1000, ...: a
    path search on a hard system meets one at nearly every geometry, and a line per call buried the
    job's log (a live channels run printed thousands)."""
    rungs = {name: part.get("retry") for name, part in (res.get("parts") or {}).items() if part.get("retry")}
    if rungs:
        import logging

        text = ", ".join(f"{k}: {v}" for k, v in rungs.items())
        if _RUNG_COUNTS.get("pid") != os.getpid():      # a forked worker counts its own
            _RUNG_COUNTS.clear()
            _RUNG_COUNTS["pid"] = os.getpid()
        key = (what, text)
        first = key not in _RUNG_COUNTS
        _RUNG_COUNTS[key] = _RUNG_COUNTS.get(key, 0) + 1
        total = _RUNG_COUNTS["total"] = _RUNG_COUNTS.get("total", 0) + 1
        log = logging.getLogger(__name__)
        if first:
            log.warning("axtb %s: an SCF converged only on a retry rung (%s); this structure's energy is from a "
                        "smeared or longer SCF. Further ones like it are counted, not each logged.", what, text)
        elif total >= 10 and str(total).rstrip("0") == "1":
            log.warning("axtb: %d SCFs in this process so far converged only on a retry rung", total)
    return rungs or None


def _wfn_store() -> dict:
    """This thread's converged wavefunctions: {(method, numbers, charge, uhf, conventions): [(positions, state, rung)]}."""
    store = _LOCAL.__dict__.setdefault("wfn", {})
    if _LOCAL.__dict__.get("wfn_pid") != os.getpid():
        store.clear()
        _LOCAL.wfn_pid = os.getpid()
    return store


def _keep_wfn(key, positions: np.ndarray, calc, rung: str) -> None:
    try:
        state = calc.guess_state()
    except Exception:  # noqa: BLE001  (an older axtb without guess states: no last rung)
        return
    if state is None:
        return
    kept = _wfn_store().setdefault(key, [])
    kept.append((np.array(positions, dtype=float), state, rung))
    del kept[:-WARM_KEEP]


def _nearest_wfn(key, positions: np.ndarray):
    """(RMSD in A, state, rung) of the nearest kept wavefunction within WARM_CAP_A, the latest on a tie; else None."""
    best = None
    for x, state, rung in _wfn_store().get(key, ()):
        d = float(np.sqrt(((x - positions) ** 2).sum(axis=1).mean())) * 0.529177210903
        if d <= WARM_CAP_A and (best is None or d <= best[0]):
            best = (d, state, rung)
    return best


def warm_restarts() -> list:
    """This thread's records of the last rung (a copy)."""
    return list(_LOCAL.__dict__.get("warm_log", []))


def _record_warm(rec: dict) -> None:
    import logging

    _LOCAL.__dict__.setdefault("warm_log", []).append(rec)
    logging.getLogger(__name__).warning("axtb %s SCF: last rung from the converged wavefunction %.4f A away: %s",
                                        rec["method"], rec["source_rmsd_A"], "converged in %s iterations"
                                        % rec["iterations"] if rec["ok"] else "failed: " + rec["error"][:200])
    folder = os.environ.get("OUT_DIR")
    if folder:
        try:
            with open(Path(folder) / "scf_warm_restarts.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            pass


def point(node, *, threads: int = 1, conventions: str | None = None, settings: dict | None = None,
          molden: bool = False, solvation: dict | None = None, method: str = METHOD) -> dict:
    """Energy (Eh) and gradient (Eh/bohr, (N, 3)) of `node`. An SCF that does not converge is
    retried with the program's ladder (FALLBACKS), unless the settings fix an electronic
    temperature; each retry is logged. With `molden`, the result's "molden" is the orbitals' file.

    `solvation` ({"solvent", "model"}): g-xTB in that implicit solvent, the composite
    E_gxtb + [E_GFN2+model - E_GFN2] in one calculation (mepd#40). axtb runs the retry ladders of
    both parts itself (g-xTB's FALLBACKS; the GFN2 pair's solvation.SolvationCorrection.SCC_FALLBACKS,
    both halves alike), stops on a first geometry whose dG_solv is zero, and its conventions follow
    `conventions` ("gxtb": the three programs mepd ran before, rung for rung)."""
    from mepd.errors import ElectronicStructureError

    settings = dict(settings or {})
    if solvation:
        settings.update(solvation_settings(solvation["solvent"], solvation.get("model", "alpb")))
    numbers, positions, charge, uhf = _molecule(node)
    _work("point", len(numbers))
    ladder = [settings]
    warm = "etemp" not in settings and "solvation_correction" not in settings and not solvation
    if "etemp" not in settings and "solvation_correction" not in settings:
        ladder += [{**settings, **fb} for fb in FALLBACKS]
        ladder += [{**settings, **fb} for fb in LOOSE_FALLBACKS if fb["accuracy"] > settings.get("accuracy", 1.0)]
    key = (method, numbers, charge, uhf, conventions)
    t0, c0 = time.time(), time.thread_time()
    errors = []
    scf_only = True
    for k, st in enumerate(ladder):
        try:
            calc = _calculator(numbers, positions, charge, uhf, threads, conventions, st, method)
            res = calc.singlepoint(positions, gradient=True, molden=True if molden else None)
        except Exception as exc:          # axtb raises on SCF failure (it never returns an unconverged result)
            errors.append(f"{st or 'defaults'}: {exc}")
            if not _scf_failure(exc):
                scf_only = False
                break
            continue
        if warm:
            _keep_wfn(key, positions, calc, json.dumps(st, sort_keys=True))
        if k:
            import logging

            if "etemp" in st:
                logging.getLogger(__name__).warning(
                    "axtb %s SCF did not converge; converged with etemp %s K, %s iterations", _label(method),
                    st["etemp"], st["max_iter"])
            else:
                logging.getLogger(__name__).warning(
                    "axtb %s SCF did not converge, also at 1000 and 3000 K; converged at 0 K with SCF accuracy %s",
                    _label(method), st["accuracy"])
        rungs = _warn_rungs(res, "g-xTB in solvent") if solvation else None
        _log("--grad", t0, c0, True, {"retries": k} if k else ({"rungs": rungs} if rungs else None))
        out = {"energy": float(res["energy"]), "gradient": np.asarray(res["gradient"], dtype=float)}
        if solvation:
            out["components"] = dict(res.get("components") or {})
            out["rungs"] = rungs
        if molden:
            out["molden"] = res.get("molden")
        return out
    src = _nearest_wfn(key, positions) if warm and scf_only else None
    if src is not None:
        d, state, rung = src
        rec = {"method": _label(method), "natoms": len(numbers), "numbers": list(numbers),
               "geometry_sha1": __import__("hashlib").sha1((np.round(positions, 8) + 0.0).tobytes()).hexdigest(),
               "source_rmsd_A": round(d, 6), "source_rung": rung, "accuracy": settings.get("accuracy"),
               "context": os.environ.get("MEPD_CONTEXT"), "pid": os.getpid()}
        try:
            axtb = _import()
            kwds = {k: v for k, v in settings.items() if k != "guess"}
            if conventions:
                kwds["conventions"] = conventions
            wc = axtb.Calculator(method, list(numbers), positions, charge=float(charge), uhf=uhf, threads=int(threads),
                                 **kwds)
            wc.set_guess_state(state)
            res = wc.singlepoint(positions, gradient=True, molden=True if molden else None)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"last rung from a wavefunction {d:.4f} A away: {exc}")
            rec.update(ok=False, iterations=getattr(exc, "iterations", None), error=str(exc)[:300])
            _record_warm(rec)
        else:
            rec.update(ok=True, iterations=res.get("iterations"), energy=float(res["energy"]), error="")
            _record_warm(rec)
            _keep_wfn(key, positions, wc, "last rung")
            _log("--grad", t0, c0, True, {"retries": len(ladder)})
            out = {"energy": float(res["energy"]), "gradient": np.asarray(res["gradient"], dtype=float)}
            if molden:
                out["molden"] = res.get("molden")
            return out
    _log("--grad", t0, c0, False)
    raise ElectronicStructureError(msg=f"axtb {_label(method)} calculation failed: " + " | ".join(errors))


def hessian(node, *, threads: int = 1, conventions: str | None = None, settings: dict | None = None,
            solvation: dict | None = None, method: str = METHOD) -> dict:
    """axtb's analytic g-xTB Hessian of `node` ("hessian", (3N, 3N) Eh/bohr^2, not projected), with
    the energy and gradient. No SCF retry ladder, as for the program's --hess. With `solvation`
    (see `point`): the composite's, H_gxtb + H_GFN2+model - H_GFN2, every part analytic.

    Without axtb's vibrational analysis (vibrations=False): that multiplies matrices on rayon's
    global thread pool (axtb 59cc1a4, vibrations::modes_axtb), which a forked child inherits
    without its threads and waits on forever."""
    from mepd.errors import ElectronicStructureError

    settings = dict(settings or {})
    if solvation:
        settings.update(solvation_settings(solvation["solvent"], solvation.get("model", "alpb")))
    numbers, positions, charge, uhf = _molecule(node)
    key = (numbers, charge, uhf, threads, conventions, tuple(sorted(settings.items())), method,
           (np.round(positions, 10) + 0.0).tobytes())
    if key in _HESSIANS:
        return _copied(_HESSIANS[key])
    _work("hessian", len(numbers))
    t0, c0 = time.time(), time.thread_time()
    try:
        calc = _calculator(numbers, positions, charge, uhf, threads, conventions, settings, method)
        res = calc.hessian(positions, vibrations=False)
    except Exception as exc:
        _log("--hess", t0, c0, False)
        raise ElectronicStructureError(msg=f"axtb {_label(method)} Hessian failed: {exc}") from exc
    if solvation:
        _warn_rungs({"parts": res.get("hessian_parts")}, "g-xTB in solvent, Hessian")
    _log("--hess", t0, c0, True)
    _HESSIANS[key] = _copied(res)
    while len(_HESSIANS) > HESSIANS_KEPT:
        _HESSIANS.pop(next(iter(_HESSIANS)))
    return res


# The last Hessians this process computed, by molecule, settings and geometry (to 1e-10 bohr: a structure read
# back from its xyz file, 17 digits, is the same one): a TS search's frequency check and the thermal correction of
# the same TS, one after the other in one job, cost one Hessian (team30: ~3 per TS search, 13 % of a scoreboard
# run's work in all).
HESSIANS_KEPT = 8
_HESSIANS: dict = {}


def _copied(res: dict) -> dict:
    return {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in res.items()}


# ------------------------------------------------------------ the GFN2-xTB solvation pair
def _gfn2_calculator(numbers: tuple, positions: np.ndarray, charge: int, uhf: int | None, threads: int,
                     conventions: str | None, settings: dict):
    """This thread's GFN2-xTB Calculator for one molecule and settings (cached, and every SCF from GFN2's
    own guess, as `_calculator`)."""
    cache = _thread_cache()
    key = ("gfn2", numbers, charge, uhf, threads, conventions, tuple(sorted(settings.items())))
    calc = cache.get(key)
    if calc is None:
        axtb = _import()
        kwds = {"guess": "fresh", **dict(settings)}
        if conventions:
            kwds["conventions"] = conventions
        calc = axtb.Calculator("gfn2", list(numbers), positions, charge=float(charge), uhf=uhf,
                               threads=int(threads), **kwds)
        _remember(cache, key, calc)
    return calc


def solvation_pair(node, *, solvent: str, model: str = "alpb", ladder=({},), threads: int = 1,
                   conventions: str | None = None, accuracy: float = ACCURACY) -> tuple[float, np.ndarray, int]:
    """(dG_solv in Eh, its gradient in Eh/bohr, the ladder rung it converged on) of `node`: GFN2-xTB
    with `model` in `solvent` minus GFN2-xTB in the gas phase, both halves with the same settings.
    `ladder`: Calculator settings tried in turn while an SCF does not converge (both halves rerun).
    Raises mepd's ElectronicStructureError when every rung fails or axtb refuses the input."""
    from mepd.errors import ElectronicStructureError

    numbers, positions, charge, uhf = _molecule(node)
    solv = {str(model).lower(): str(solvent)}
    t0, c0 = time.time(), time.thread_time()
    errors = []
    for k, rung in enumerate(ladder):
        st = {"accuracy": float(accuracy), **dict(rung)}
        try:
            gas = _gfn2_calculator(numbers, positions, charge, uhf, threads, conventions, st)
            sol = _gfn2_calculator(numbers, positions, charge, uhf, threads, conventions, {**st, **solv})
            r_gas = gas.singlepoint(positions, gradient=True)
            r_sol = sol.singlepoint(positions, gradient=True)
        except Exception as exc:
            errors.append(f"{rung or 'defaults'}: {exc}")
            if not _scf_failure(exc):
                break
            continue
        _log("--gfn2-pair", t0, c0, True, {"retries": k} if k else None)
        return (float(r_sol["energy"]) - float(r_gas["energy"]),
                np.asarray(r_sol["gradient"], dtype=float) - np.asarray(r_gas["gradient"], dtype=float), k)
    _log("--gfn2-pair", t0, c0, False)
    raise ElectronicStructureError(msg="axtb GFN2-xTB solvation pair failed: " + " | ".join(errors))


# ------------------------------------------------------------ GFN2-xTB as an engine
#: axtb's conventions for GFN2-xTB computed in place of the xtb program (engine_name = "xtb", or "gxtb" with
#: add_gxtb_flag = false), unless told otherwise: xtb 6.7.1's. They reproduce the g-xTB build of xtb 6.7.1 (axtb's
#: validation matrix: 0 failing checks) and the 6.7.1 release's energies, charges and dipoles; the release's
#: gradient leaves out the H0/S term of atom pairs that share a Cartesian coordinate (xtb PR #1208), which axtb, the
#: g-xTB build and xtb 6.8.0 include.
GFN2_CONVENTIONS = "xtb-6.7.1"


def _label(method: str) -> str:
    return {"gfn2": "GFN2-xTB", "gfnff": "GFN-FF"}.get(str(method).lower(), "g-xTB")


def gfn2_point(numbers, positions, *, charge: int = 0, uhf: int | None = None, etemp: float | None = None,
               rungs=(1000.0, 3000.0), threads: int = 1, conventions: str | None = None,
               settings: dict | None = None) -> dict:
    """GFN2-xTB energy (Eh), gradient (Eh/bohr, (N, 3)) and charges at `positions` (bohr), as the xtb program
    runs it for mepd's xtb engine: at `etemp` (K; None: the method's 300 K), and an SCF that does not converge
    retried with 1000 iterations at `etemp`, then at each of `rungs` above it. "etemp" in the result: the
    temperature it converged at when a retry raised it (else None), for the engine to hold from then on."""
    from mepd.errors import ElectronicStructureError

    positions = np.ascontiguousarray(positions, dtype=float).reshape(-1, 3)
    # Each SCF from GFN2's own start, as the program runs it: reproducible call for call (axtb's default starts
    # from the previous geometry's wavefunction, which moves results by ~1e-9 Eh); settings may say "previous".
    base = {"guess": "fresh", **dict(settings or {})}
    if etemp:
        base["etemp"] = float(etemp)
    ladder = [base] + ([{**base, "max_iter": 1000}] if etemp else []) + \
        [{**base, "etemp": float(t), "max_iter": 1000} for t in rungs if t > float(etemp or 0.0)]
    t0, c0 = time.time(), time.thread_time()
    errors = []
    for k, st in enumerate(ladder):
        try:
            calc = _calculator(tuple(numbers), positions, int(charge), uhf, threads, conventions or GFN2_CONVENTIONS,
                               st, "gfn2")
            res = calc.singlepoint(positions, gradient=True)
        except Exception as exc:
            errors.append(f"{st or 'defaults'}: {exc}")
            if not _scf_failure(exc):
                break
            continue
        _log("--gfn2", t0, c0, True, {"retries": k} if k else None)
        raised = st.get("etemp") if k and st.get("etemp", 0.0) > float(etemp or 0.0) else None
        return {"energy": float(res["energy"]), "gradient": np.asarray(res["gradient"], dtype=float).reshape(-1, 3),
                "charges": np.asarray(res.get("charges"), dtype=float) if res.get("charges") is not None else None,
                "etemp": raised}
    _log("--gfn2", t0, c0, False)
    raise ElectronicStructureError(msg="axtb GFN2-xTB calculation failed: " + " | ".join(errors))


def gfn2_hessian(numbers, positions, *, charge: int = 0, uhf: int | None = None, etemp: float | None = None,
                 threads: int = 1, conventions: str | None = None, settings: dict | None = None) -> np.ndarray:
    """axtb's analytic GFN2-xTB Hessian ((3N, 3N) Eh/bohr^2, not projected) at `positions` (bohr)."""
    from mepd.errors import ElectronicStructureError

    positions = np.ascontiguousarray(positions, dtype=float).reshape(-1, 3)
    st = {"guess": "fresh", **dict(settings or {})}
    if etemp:
        st["etemp"] = float(etemp)
    t0, c0 = time.time(), time.thread_time()
    try:
        calc = _calculator(tuple(numbers), positions, int(charge), uhf, threads, conventions or GFN2_CONVENTIONS,
                           st, "gfn2")
        res = calc.hessian(positions, vibrations=False)
    except Exception as exc:
        _log("--gfn2-hess", t0, c0, False)
        raise ElectronicStructureError(msg=f"axtb GFN2-xTB Hessian failed: {exc}") from exc
    _log("--gfn2-hess", t0, c0, True)
    return np.asarray(res["hessian"], dtype=float)


# ------------------------------------------------------------ GFN-FF
#: axtb's conventions for GFN-FF unless told otherwise: xtb 6.7.1's force field, the one mepd ran
#: through the xtb program (the official 6.7.1 release in the image, and the g-xTB 2.0.1 build).
#: "axtb" / "xtb" are xtb 6.8.0's (lanthanides and actinides reparametrized, topology changes).
GFNFF_CONVENTIONS = "xtb-6.7.1"


def gfnff_memory_gb(natoms: int) -> float:
    """Peak memory of one axtb GFN-FF energy and gradient (measured, axtb 0.1.0: 10 MiB at 300
    atoms, 189 MiB at 3000, 460 MiB at 5100, 1.5 GiB at 9900)."""
    return 0.02 + 1.6e-8 * natoms ** 2


def _gfnff_key(numbers, charge: int, reference: np.ndarray | None, conventions: str, threads: int):
    import hashlib

    h = hashlib.sha1(np.asarray(numbers, dtype=np.int64).tobytes())
    h.update(str(int(charge)).encode())
    if reference is not None:
        h.update(np.ascontiguousarray(reference, dtype=float).tobytes())
    return ("gfnff", h.hexdigest(), conventions, int(threads))


# GFN-FF calculators by topology, shared by every thread of this process: each caller borrows an
# idle one (an axtb Calculator serves one call at a time) and puts it back, so a topology is set up
# once per concurrent caller, also from the short-lived threads of a pool made per batch. GFN-FF
# has no SCF, so which calculator a geometry gets changes nothing in its numbers.
_GFNFF_POOL: dict = {}
_GFNFF_GUARD = threading.Lock()
_GFNFF_PID = [os.getpid()]
_GFNFF_TOPOLOGIES = 8          # topologies kept (least recently used dropped)


@contextlib.contextmanager
def _gfnff_calculator(numbers, positions, charge: int, reference, conventions: str | None, threads: int):
    """A GFN-FF Calculator with the topology of `reference` (bohr), borrowed for one call; with no
    reference, a new one with the topology of `positions` (as xtb without a gfnff_topo)."""
    conventions = conventions or GFNFF_CONVENTIONS
    if reference is None:
        axtb = _import()
        yield axtb.Calculator("gfnff", [int(z) for z in numbers], positions, charge=float(charge),
                              threads=int(threads), conventions=conventions)
        return
    key = _gfnff_key(numbers, charge, reference, conventions, threads)
    with _GFNFF_GUARD:
        if _GFNFF_PID[0] != os.getpid():         # a forked child: none of the parent's
            _GFNFF_POOL.clear()
            _GFNFF_PID[0] = os.getpid()
        idle = _GFNFF_POOL.pop(key, [])
        calc = idle.pop() if idle else None
        _GFNFF_POOL[key] = idle                  # most recently used last
    if calc is None:
        axtb = _import()
        calc = axtb.Calculator("gfnff", [int(z) for z in numbers], np.ascontiguousarray(reference, dtype=float),
                               charge=float(charge), threads=int(threads), conventions=conventions)
    try:
        yield calc
    finally:
        with _GFNFF_GUARD:
            if _GFNFF_PID[0] == os.getpid():
                _GFNFF_POOL.setdefault(key, []).append(calc)
                while len(_GFNFF_POOL) > _GFNFF_TOPOLOGIES:
                    _GFNFF_POOL.pop(next(iter(_GFNFF_POOL)))


def gfnff_point(numbers, positions, *, charge: int = 0, reference=None, conventions: str | None = None,
                threads: int = 1) -> tuple[float, np.ndarray]:
    """GFN-FF energy (Eh) and gradient (Eh/bohr, (N, 3)) at `positions` (bohr), with the topology of
    `reference` (bohr; None: of `positions`, as xtb run without a gfnff_topo)."""
    from mepd.errors import ElectronicStructureError

    positions = np.ascontiguousarray(positions, dtype=float).reshape(-1, 3)
    t0, c0 = time.time(), time.thread_time()
    try:
        with _gfnff_calculator(numbers, positions, charge, reference, conventions, threads) as calc:
            res = calc.singlepoint(positions, gradient=True)
    except Exception as exc:
        _log("--gfnff", t0, c0, False)
        raise ElectronicStructureError(msg=f"axtb GFN-FF failed: {exc}") from exc
    _log("--gfnff", t0, c0, True)
    return float(res["energy"]), np.asarray(res["gradient"], dtype=float).reshape(-1, 3)


def gfnff_hessian(numbers, positions, *, charge: int = 0, reference=None, conventions: str | None = None,
                  threads: int = 1) -> np.ndarray:
    """axtb's analytic GFN-FF Hessian ((3N, 3N) Eh/bohr^2, not projected) at `positions`, with the
    topology of `reference` (as `gfnff_point`). Memory: the matrix, 72 N^2 bytes, and axtb's
    work (3.1 GiB at 5100 atoms)."""
    from mepd.errors import ElectronicStructureError

    positions = np.ascontiguousarray(positions, dtype=float).reshape(-1, 3)
    t0, c0 = time.time(), time.thread_time()
    try:
        with _gfnff_calculator(numbers, positions, charge, reference, conventions, threads) as calc:
            res = calc.hessian(positions, vibrations=False)
    except Exception as exc:
        _log("--gfnff --hess", t0, c0, False)
        raise ElectronicStructureError(msg=f"axtb GFN-FF Hessian failed: {exc}") from exc
    _log("--gfnff --hess", t0, c0, True)
    return np.asarray(res["hessian"], dtype=float)
