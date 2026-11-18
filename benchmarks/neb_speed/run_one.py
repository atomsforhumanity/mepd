"""One benchmark run: one reaction, one method configuration, one seed.

Phases, each counted at the evaluate boundary (evaluate.py):
  band       the method under test, from the reaction's two prepared ends: the initial path (geodesic,
             seeded with `seed`), the band or string, and whatever the method runs itself (its own
             elementary-step checks, climbing refinement, FSM-TS's TS search and pseudo-IRC, fallbacks);
  ts_refine  the hand-off: mepd.find_ts from the method's TS (FSM-TS) or its highest image, at `mepd ts`'s
             defaults (qcopt, axtb Hessian, fmax 0.001 eV/A, frequency check); a method may name its own
             refiner instead (ASE NEB -> Sella);
  verify     the same for every method: frequencies at the TS (one imaginary mode below -10 cm^-1) and
             mepd.irc (qcopt, ends minimized), or, when the IRC itself fails, a pseudo-IRC (0.3 bohr push both
             ways along the imaginary mode, both sides minimized); each end labelled R / P / other by
             labelled bonds + species.
  handoff_check  a method with a `fallback` (team42/handoff): when its refiner fails, the TS is not first
             order, or the verified ends leave the band's saddle (R+R, P+P, two new minima), that
             verification is relabelled handoff_check (the method's own check, counted with the method),
             the method continues its band (phase band) and the new guess is refined and verified again,
             once. A TS joining one end to a new minimum is not a fall-back (an intermediate: "step").
Scoring against the reference TSs is score.py's job (results here are raw: barrier, verdict, counts).

    python run_one.py REACTION METHOD SEED OUTDIR [--timeout S]
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

T_PROCESS = time.perf_counter()     # this module's import: the cold clock starts here (BRIEF wall-time rule)
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import HARTREE_TO_KCAL, LEVEL, end_label, load_end, numerics_epoch, reaction  # noqa: E402
from evaluate import Evaluator, counted_engine, install_pool_sites, summarize  # noqa: E402
from handoff_gate import after_refine  # noqa: E402
from methods import METHODS  # noqa: E402

IMAG_CUTOFF_CM = 10.0
PSEUDO_IRC_BOHR = 0.3


def _warm(R, P) -> None:
    """Load what a path search loads on first use, before the warm clock starts (BRIEF wall-time rule: imports
    and numba caches are a fresh process's cost, not a method's): mepd's path modules, ASE/Sella, and one
    geodesic interpolation of the reaction (numba-compiled), discarded. No engine call."""
    import ase.mep  # noqa: F401
    import mepd.msmep  # noqa: F401
    import sella  # noqa: F401
    from mepd.pathminimizers import fneb, fsm_ts, geometric_neb, gsm, neb_core  # noqa: F401

    from methods import _initial_chain, _run_inputs
    from mepd.msmep import MSMEP

    ri = _run_inputs("NEB", 0)
    MSMEP(inputs=ri)._create_interpolation(_initial_chain(R, P, ri))


class Timeout(BaseException):
    """BaseException: mepd's recursive search catches Exception per branch and would go on past the limit."""


def _alarm(signum, frame):
    raise Timeout()


class NotFirstOrder(RuntimeError):
    pass


def _verify(ts, eng, ev, R, P, e_r, res, outdir):
    """The common verification: frequencies (one imaginary mode), IRC (or the pseudo-IRC fallback), ends
    labelled R / P / other. Sets res's fields; raises NotFirstOrder."""
    import mepd

    with ev.in_phase("verify"):
        freqs = mepd.frequencies(ts, eng)
        mepd.energies([ts], eng)
        res["ts_energy"] = float(ts.energy)
        res["barrier_kcal"] = (float(ts.energy) - e_r) * HARTREE_TO_KCAL
        res["n_imag"] = int(freqs.n_imaginary(IMAG_CUTOFF_CM))
        res["imag_cm"] = [float(f) for f in freqs.lowest(2)]
        if res["n_imag"] != 1:
            raise NotFirstOrder(f"not a first-order saddle ({res['n_imag']} imaginary modes)")
        try:
            ends = list(mepd.irc(ts, eng).ends)
            res["verify_route"] = "irc"
        except mepd.ConvergenceError as exc:
            # BRIEF: IRC or mepd's pseudo-IRC. Pushed 0.3 bohr (largest atomic shift) both ways along
            # the imaginary mode, each side minimized (FSM-TS's pseudo-IRC, frequency-checked here).
            from mepd.discovery.vri import push_along_mode

            res["irc_failure"] = f"{type(exc).__name__}: {exc}"[:300]
            res["verify_route"] = "pseudo_irc"
            mode = np.asarray(freqs.modes[0], dtype=float)
            ends = [mepd.minimize(n, eng) for n in push_along_mode(ts, mode, PSEUDO_IRC_BOHR)]
        mepd.write_xyz(outdir / "irc_ends.xyz", ends)
        labels = [end_label(e, R, P) for e in ends]
        res["irc_ends"] = labels
        res["irc_end_energies_kcal"] = [(float(mepd.energies([e], eng)[0]) - e_r) * HARTREE_TO_KCAL for e in ends]
        res["connects"] = sorted(labels) == ["P", "R"]
        res["status"] = "verified" if res["connects"] else "not_connected"
def _ts_and_verify(guess, eng, ev, spec, e_r: float, A, B, outdir: Path, tag: str = "") -> dict:
    """Refine `guess` (phase ts_refine) and verify it (phase verify) as a step between minima A and B.
    Returns the step's record; raises with the phase in the message when a phase fails."""
    import mepd
    from mepd.inputs import TSInputs

    st = {"phase_wall_s": {}}
    t0 = time.perf_counter()
    with ev.in_phase("ts_refine"):
        try:
            ts = spec.refine(guess, eng) if spec.refine is not None else \
                mepd.find_ts(guess, eng, **TSInputs().find_ts_keywords(eng))
        except Exception as exc:
            raise StepError("ts_refine", exc) from exc
    st["phase_wall_s"]["ts_refine"] = time.perf_counter() - t0
    mepd.write_xyz(outdir / f"ts{tag}.xyz", [ts])
    t0 = time.perf_counter()
    with ev.in_phase("verify"):
        try:
            freqs = mepd.frequencies(ts, eng)
            mepd.energies([ts], eng)
            st["ts_energy"] = float(ts.energy)
            st["barrier_kcal"] = (float(ts.energy) - e_r) * HARTREE_TO_KCAL
            st["n_imag"] = int(freqs.n_imaginary(IMAG_CUTOFF_CM))
            st["imag_cm"] = [float(f) for f in freqs.lowest(2)]
            if st["n_imag"] != 1:
                raise RuntimeError(f"not a first-order saddle ({st['n_imag']} imaginary modes)")
            try:
                ends = list(mepd.irc(ts, eng).ends)
                st["verify_route"] = "irc"
            except mepd.ConvergenceError as exc:
                # BRIEF: IRC or mepd's pseudo-IRC. Pushed 0.3 bohr (largest atomic shift) both ways along
                # the imaginary mode, each side minimized (FSM-TS's pseudo-IRC, frequency-checked here).
                from mepd.discovery.vri import push_along_mode

                st["irc_failure"] = f"{type(exc).__name__}: {exc}"[:300]
                st["verify_route"] = "pseudo_irc"
                mode = np.asarray(freqs.modes[0], dtype=float)
                ends = [mepd.minimize(n, eng) for n in push_along_mode(ts, mode, PSEUDO_IRC_BOHR)]
        except Exception as exc:
            raise StepError("verify", exc, st) from exc
    st["phase_wall_s"]["verify"] = time.perf_counter() - t0
    mepd.write_xyz(outdir / f"irc_ends{tag}.xyz", ends)
    st["irc_ends"] = [end_label(e, A, B) for e in ends]
    st["irc_end_energies_kcal"] = [(float(mepd.energies([e], eng)[0]) - e_r) * HARTREE_TO_KCAL for e in ends]
    st["connects"] = sorted(st["irc_ends"]) == ["P", "R"]
    return st


class StepError(Exception):
    def __init__(self, phase, exc, partial=None):
        super().__init__(f"{phase}: {type(exc).__name__}: {exc}"[:500])
        self.phase, self.partial = phase, partial or {}


def run_route(rid: str, method: str, seed: int, outdir: Path, timeout_s: float = 3600.0) -> dict:
    """A multi-step reaction: the method's route (MSMEP's recursive splitting for the *_rec methods, the single
    band otherwise), then each step refined and verified between its own two minima. Raw facts only; score_ms.py
    judges the route against the reference."""
    import mepd

    from common import signature

    mepd.set_threads(1)
    install_pool_sites()
    outdir.mkdir(parents=True, exist_ok=True)
    meta = reaction(rid)
    R, P = load_end(rid, "reactant"), load_end(rid, "product")
    ev = Evaluator(R, spill=outdir / "spill.jsonl")
    eng = counted_engine(ev)
    spec = METHODS[method]
    res = {"reaction": rid, "part": "multi", "method": method, "seed": seed, "split": meta["split"], "cat": meta["cat"],
           "natoms": meta["natoms"], "settings": spec.settings(seed), "level": LEVEL, "epoch": numerics_epoch(),
           "cores": 1, "status": None, "failure": None, "phase_wall_s": {}, "steps_route": []}
    e_r = float(mepd.energies([R.copy()], counted_engine(Evaluator(R)))[0])
    res["e_reactant"] = e_r
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(timeout_s))
    _warm(R, P)
    res["cold_s"] = time.perf_counter() - T_PROCESS     # imports, engine set-up, warm-up: once per process
    t_all = time.perf_counter()
    try:
        t0 = time.perf_counter()
        with ev.in_phase("band"):
            leaves, info = spec.route(R, P, eng, seed, outdir)
        res["phase_wall_s"]["band"] = time.perf_counter() - t0
        res["route_info"] = info
        minima = []
        for k, lf in enumerate(leaves):
            step = {"k": k, "leaf_status": lf.status, "leaf": lf.info}
            if lf.start is not None:
                mepd.write_xyz(outdir / f"step{k}_ends.xyz", [lf.start, lf.end])
                with ev.in_phase("verify"):
                    mepd.energies([lf.start, lf.end], eng)
                step["start_kcal"] = (float(lf.start.energy) - e_r) * HARTREE_TO_KCAL
                step["end_kcal"] = (float(lf.end.energy) - e_r) * HARTREE_TO_KCAL
                step["start_is"] = end_label(lf.start, R, P)
                step["end_is"] = end_label(lf.end, R, P)
                step["start_sig"], step["end_sig"] = repr(signature(lf.start)), repr(signature(lf.end))
                minima.append((lf.start, lf.end))
            if lf.guess is None:
                step["status"] = "no_ts_guess"
            else:
                try:
                    step.update(_ts_and_verify(lf.guess, eng, ev, spec, e_r, lf.start, lf.end, outdir, tag=f"_{k}"))
                    step["status"] = "verified" if step["connects"] else "not_connected"
                except StepError as exc:
                    step.update(exc.partial)
                    step["status"] = f"failed_{exc.phase}"
                    step["failure"] = str(exc)
            res["steps_route"].append(step)
        # does the chain of steps run from R to P through shared minima?
        joins = []
        for (a0, a1), (b0, b1) in zip(minima, minima[1:]):
            joins.append(signature(a1) == signature(b0) and mepd.same_molecule(a1, b0))
        res["chain_joins"] = joins
        res["chain_connects"] = bool(minima) and end_label(minima[0][0], R, P) == "R" and \
            end_label(minima[-1][1], R, P) == "P" and all(joins) and len(minima) == len(leaves)
        ok = [s.get("status") == "verified" for s in res["steps_route"]]
        res["route_verified"] = bool(ok) and all(ok) and res["chain_connects"]
        if res["route_verified"]:
            res["rate_limiting_kcal"] = max(s["barrier_kcal"] for s in res["steps_route"])
        res["status"] = "verified" if res["route_verified"] else "not_verified"
    except Timeout:
        res["status"], res["failure"] = "timeout", f"wall limit {timeout_s:.0f} s"
    except Exception as exc:
        res["status"] = "failed"
        res["failure"] = f"band: {type(exc).__name__}: {exc}"[:500]
        (outdir / "traceback.txt").write_text(traceback.format_exc())
    finally:
        signal.alarm(0)
    res["wall_s"] = time.perf_counter() - t_all
    recs = ev.merged()
    res["counts"] = summarize(recs)
    res["steps"] = {"evaluate_batches": ev.batches}
    with open(outdir / "records.jsonl", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    (outdir / "result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def run(rid: str, method: str, seed: int, outdir: Path, timeout_s: float = 3600.0) -> dict:
    import mepd
    from mepd.inputs import TSInputs

    if reaction(rid).get("part") == "multi":
        return run_route(rid, method, seed, outdir, timeout_s)
    mepd.set_threads(1)
    install_pool_sites()
    outdir.mkdir(parents=True, exist_ok=True)
    meta = reaction(rid)
    R, P = load_end(rid, "reactant"), load_end(rid, "product")
    ev = Evaluator(R, spill=outdir / "spill.jsonl")
    eng = counted_engine(ev)
    spec = METHODS[method]
    res = {"reaction": rid, "method": method, "seed": seed, "split": meta["split"], "cat": meta["cat"],
           "natoms": meta["natoms"], "settings": spec.settings(seed), "level": LEVEL, "epoch": numerics_epoch(),
           "cores": 1, "status": None, "failure": None, "phase_wall_s": {}}
    e_r = float(mepd.energies([R.copy()], counted_engine(Evaluator(R)))[0])   # the floor: not counted, not this run
    res["e_reactant"] = e_r
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(int(timeout_s))
    _warm(R, P)
    res["cold_s"] = time.perf_counter() - T_PROCESS     # imports, engine set-up, warm-up: once per process
    t_all = time.perf_counter()
    phase = "band"
    ts = None
    try:
        t0 = time.perf_counter()
        with ev.in_phase("band"):
            band = spec.run_band(R, P, eng, seed, outdir)
        res["phase_wall_s"]["band"] = time.perf_counter() - t0
        res["band"] = band.info
        if band.chain is not None:
            mepd.write_xyz(outdir / "band.xyz", band.chain.nodes)
        if band.guess is None:
            raise RuntimeError("band gave no TS guess: " + str(band.info.get("error", ""))[:300])
        res["guess_energy_kcal"] = (float(band.guess.energy) - e_r) * HARTREE_TO_KCAL \
            if band.guess._cached_energy is not None else None

        attempts = []
        while True:
            i_verify, first_exc = None, None
            try:
                phase = "ts_refine"
                t0 = time.perf_counter()
                with ev.in_phase("ts_refine"):
                    if spec.refine is not None:
                        ts = spec.refine(band.guess, eng)
                    else:
                        ts = mepd.find_ts(band.guess, eng, **TSInputs().find_ts_keywords(eng))
                res["phase_wall_s"]["ts_refine"] = res["phase_wall_s"].get("ts_refine", 0.0) + time.perf_counter() - t0
                mepd.write_xyz(outdir / "ts.xyz", [ts])

                phase = "verify"
                i_verify = len(ev.records)
                t0 = time.perf_counter()
                _verify(ts, eng, ev, R, P, e_r, res, outdir)
                res["phase_wall_s"]["verify"] = time.perf_counter() - t0
                outcome = "verified"
            except Timeout:
                raise
            except Exception as exc:
                if spec.fallback is None or attempts or not (phase == "ts_refine" or isinstance(exc, NotFirstOrder)):
                    raise
                outcome = "refine_failed" if phase == "ts_refine" else "not_first_order"
                first_exc = exc
            decision = after_refine(outcome, res.get("irc_ends")) if spec.fallback is not None else "accept"
            if decision != "fallback" or attempts:
                break
            # The hand-off failed: the method continues its band (phase band) and the new guess is refined and
            # verified again; this attempt's verification was the method's own check (relabelled handoff_check,
            # counted with the method). A method with nothing to continue (fallback -> None) keeps this result.
            failed_phase, phase = phase, "band"
            i_fallback = len(ev.records)
            t0 = time.perf_counter()
            with ev.in_phase("band"):
                new_band = spec.fallback(band, eng, outdir)
            res["phase_wall_s"]["band"] += time.perf_counter() - t0
            if new_band is None or new_band.guess is None:
                phase = failed_phase
                if outcome != "verified":
                    raise first_exc
                break
            for r in ev.records[i_verify if i_verify is not None else i_fallback:i_fallback]:
                r["phase"] = "handoff_check"
            if i_verify is not None:
                res["phase_wall_s"]["handoff_check"] = res["phase_wall_s"].pop("verify", None)
            attempts.append({"outcome": outcome,
                             "failure": None if outcome == "verified" else f"{failed_phase}: {type(first_exc).__name__}: {first_exc}"[:500],
                             **{k: res.pop(k) for k in ("status", "barrier_kcal", "n_imag", "imag_cm", "irc_ends", "connects",
                                                         "verify_route", "irc_failure", "ts_energy",
                                                         "irc_end_energies_kcal") if k in res}})
            res["handoff_attempts"] = attempts
            band = new_band
            res["band"] = band.info
            if band.chain is not None:
                mepd.write_xyz(outdir / "band.xyz", band.chain.nodes)
            res["guess_energy_kcal"] = (float(band.guess.energy) - e_r) * HARTREE_TO_KCAL
    except Timeout:
        res["status"], res["failure"] = "timeout", f"{phase}: wall limit {timeout_s:.0f} s"
    except Exception as exc:
        res["status"] = "failed"
        res["failure"] = f"{phase}: {type(exc).__name__}: {exc}"[:500]
        (outdir / "traceback.txt").write_text(traceback.format_exc())
    finally:
        signal.alarm(0)
    res.setdefault("phase_wall_s", {}).setdefault(phase, None)
    res["wall_s"] = time.perf_counter() - t_all
    recs = ev.merged()
    res["counts"] = summarize(recs)
    res["steps"] = {"evaluate_batches": ev.batches, **(res.get("band") or {}).get("steps", {})}
    with open(outdir / "records.jsonl", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    (outdir / "result.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reaction")
    ap.add_argument("method")
    ap.add_argument("seed", type=int)
    ap.add_argument("outdir")
    ap.add_argument("--timeout", type=float, default=3600.0)
    a = ap.parse_args()
    out = Path(a.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)                      # methods that write files (geomeTRIC NEB) write them here
    res = run(a.reaction, a.method, a.seed, out, a.timeout)
    c = res["counts"]
    barrier = res.get("barrier_kcal", res.get("rate_limiting_kcal"))
    extra = f" steps={[s.get('status') for s in res['steps_route']]}" if res.get("part") == "multi" else ""
    print(f"{a.reaction} {a.method} s{a.seed}: {res['status']} {res.get('failure') or ''} "
          f"barrier={barrier} grad={c['grad']} hess={c['hess']} wall={res['wall_s']:.1f}s{extra}")


if __name__ == "__main__":
    main()
