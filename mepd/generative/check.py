"""mepd's check of a model's answers. An answer counts only when the calculation confirms it."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from mepd.generative.bundle import Request, Response

# status of a TS guess, in the order the check can stop
TS_STATUS = ("bad_answer", "ts_failed", "not_one_imaginary", "irc_failed", "other_ends", "pass")


def _rmsd(a, b) -> float | None:
    """Root-mean-square distance (Angstrom) between two structures in one atom order, after overlaying them."""
    try:
        from mepd.rigid_alignment import kabsch_align

        x, y = np.asarray(a.coords, float), np.asarray(b.coords, float)
        return round(float(np.sqrt(((kabsch_align(x, y) - y) ** 2).sum(axis=1).mean()) * 0.529177210903), 3)
    except Exception:
        return None


def _label(node) -> str | None:
    try:
        from mepd.web.chem import perceive_smiles

        return perceive_smiles(node.structure)
    except Exception:
        return None


def _write_energies(fp: Path, nodes, engine) -> None:
    """One energy (Hartree) per frame beside an xyz file (mepd's `.energies` sidecar), so a reader of the file
    gets the energy profile. Frames without a stored energy are computed; a failure leaves no file."""
    from mepd.compute import energies

    try:
        vals = [getattr(n, "_cached_energy", None) for n in nodes]
        missing = [i for i, v in enumerate(vals) if v is None]
        if missing:
            got = energies([nodes[i] for i in missing], engine)
            for i, v in zip(missing, got):
                vals[i] = float(v)
        np.savetxt(fp, np.asarray(vals, dtype=float))
    except Exception:
        fp.unlink(missing_ok=True)


def check_ts(request: Request, response: Response, engine, output: str | Path | None = None, *,
             stereo: bool = True) -> list[dict]:
    """TS optimization, one imaginary mode, IRC with minimized ends, and the ends on the request's pair, for every
    `ts_guess`. One row per answer: status (TS_STATUS), barrier_kcal above the pair's start as given (its energy
    with `engine`), imaginary_cm, guess_rmsd (guess to optimized TS, Angstrom), irc_ends (SMILES of the two minimized
    IRC ends: what the TS joins, also when it is not the pair), ts_energy (Hartree), wall_s, problem. With `output`,
    writes `<output>/check.json` and the confirmed TSs and IRCs under `<output>/checked/`."""
    from mepd.compare import connects
    from mepd.compute import energies, find_ts, irc
    from mepd.errors import ConvergenceError, UnsupportedOperation, WrongStationaryPointError
    from mepd.structures import load, write_xyz
    from mepd.units import HARTREE_TO_KCAL

    wrong = [a.kind for a in response.answers if a.kind != "ts_guess"]
    if wrong:
        raise ValueError(f"check_ts takes ts_guess answers (got {', '.join(sorted(set(wrong)))}).")
    pair = request.of_kind("pair")[0]
    start, end = request.piece(pair.data["start"]).node, request.piece(pair.data["end"]).node
    e0 = float(energies(start, engine)[0])
    out = Path(output) if output else None
    rows = []
    for k, a in enumerate(response.answers):
        row = {"answer": k, "file": a.file, "model_score": a.score, "status": "bad_answer", "barrier_kcal": None,
               "imaginary_cm": None, "guess_rmsd": None, "problem": None, "irc_ends": None,
               "ts_energy": None}
        t0 = time.time()
        try:
            try:
                guess = load(Path(response.folder) / a.file, charge=int(start.structure.charge),
                             multiplicity=int(start.structure.multiplicity))
                if list(guess.structure.symbols) != list(start.structure.symbols):
                    raise ValueError("the guess does not list the pair's atoms in the pair's order")
            except Exception as exc:
                row["problem"] = f"{type(exc).__name__}: {exc}"
                continue
            try:
                ts = find_ts(guess, engine)
            except WrongStationaryPointError as exc:
                row["status"], row["problem"] = "not_one_imaginary", str(exc)
                continue
            except (ConvergenceError, UnsupportedOperation) as exc:
                row["status"], row["problem"] = "ts_failed", str(exc)
                continue
            row["barrier_kcal"] = round((float(energies(ts, engine)[0]) - e0) * HARTREE_TO_KCAL, 2)
            row["guess_rmsd"] = _rmsd(guess, ts)
            freqs = getattr(ts, "frequencies", None)
            try:
                row["imaginary_cm"] = round(float(min(freqs.lowest())), 1) if freqs is not None else None
            except Exception:
                pass
            try:
                path = irc(ts, engine)
            except (ConvergenceError, UnsupportedOperation) as exc:
                row["status"], row["problem"] = "irc_failed", str(exc)
                continue
            hit = connects(path, start, end, stereo=stereo)
            row["irc_ends"] = [_label(x) for x in path.ends]   # what the TS joins, also when it is not the pair
            row["ts_energy"] = float(ts.energy)
            row["status"] = "pass" if hit else "other_ends"
            if not hit:
                row["problem"] = f"IRC ends: start {'matches' if hit.start else 'differs'}, " \
                                 f"end {'matches' if hit.end else 'differs'}"
            if out is not None:
                write_xyz(out / "checked" / f"ts_{k}.xyz", ts)
                write_xyz(out / "checked" / f"irc_{k}.xyz", path.nodes)
                _write_energies(out / "checked" / f"ts_{k}.energies", [ts], engine)
                _write_energies(out / "checked" / f"irc_{k}.energies", path.nodes, engine)
        finally:
            row["wall_s"] = round(time.time() - t0, 1)
            rows.append(row)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "check.json").write_text(json.dumps({"task": "ts", "rows": rows, "score": score_table(rows)},
                                                   indent=1))
    return rows


def score_table(rows: list[dict]) -> dict:
    """Answers given, answers that pass, the lowest confirmed barrier, and the time the check took."""
    ok = [r for r in rows if r["status"] == "pass"]
    return {"answers": len(rows), "pass": len(ok),
            "by_status": {s: sum(r["status"] == s for r in rows) for s in TS_STATUS if any(r["status"] == s for r in rows)},
            "lowest_barrier_kcal": min((r["barrier_kcal"] for r in ok), default=None),
            "check_wall_s": round(sum(r.get("wall_s") or 0 for r in rows), 1)}
