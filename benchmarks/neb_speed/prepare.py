"""Build set/ from sources.json: each reaction's two ends, minimized at the benchmark level.

For each candidate: the source's reactant and product (the last and first frames of a 3-frame trj
reactant/TS/product; the TS frame is never used), or mepd.reaction_structures for a reaction SMILES
(ends embedded and atom-mapped by mepd). Each end is minimized with mepd.minimize (qcopt, fmax
0.001 eV/A, frequency-checked, saddle escapes). Kept when each minimized end has the labelled bond
graph it started with and the two ends' graphs differ; otherwise dropped, with the reason, in
set/prepare_log.json. Writes set/<id>/{reactant,product}.xyz and set/set.json.

    python prepare.py [--only ID ...] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import HARTREE_TO_KCAL, LEVEL, SET_DIR, bonds, make_engine, numerics_epoch  # noqa: E402


def _frames(fp: Path) -> list[str]:
    lines = fp.read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i])
        out.append("\n".join([str(n), ""] + [" ".join(l.split()[:4]) for l in lines[i + 2:i + 2 + n]]) + "\n")
        i += 2 + n
    return out


SMILES_SEEDS = (11, 12, 13, 14, 15)   # reaction_pair's default seed is 11


def _ends(r: dict, seed: int = 11):
    from mepd.nodes.node import StructureNode
    from qcdata import Structure

    mult = int(r.get("multiplicity", 1))
    if "smiles" in r:
        from mepd.reaction_smiles import mol_to_structure, reaction_pair

        pair = reaction_pair(r["smiles"], seed=seed)
        return (StructureNode(structure=mol_to_structure(pair.reactant, r["charge"], mult)),
                StructureNode(structure=mol_to_structure(pair.product, r["charge"], mult)))
    fr = _frames(HERE / "sources" / r["file"])
    make = lambda xyz: StructureNode(structure=Structure.from_xyz(xyz, charge=r["charge"], multiplicity=mult))
    return make(fr[0]), make(fr[-1])


def prepare_one(r: dict) -> dict:
    """A SMILES reaction is built from each of SMILES_SEEDS' embeddings and the kept pair with the lowest
    E(reactant) + E(product) is used (one embedding can give a strained minimum: isoprene + methyl
    acrylate's seed-11 product sat 55 kcal/mol above an independently embedded one)."""
    if "smiles" not in r:
        return _prepare_seed(r, None)
    tries = [_prepare_seed(r, seed) for seed in SMILES_SEEDS]
    kept = [t for t in tries if t["status"] == "kept"]
    best = min(kept, key=lambda t: t["e_reactant"] + t["e_product"]) if kept else tries[0]
    best["seeds"] = [{k: t.get(k) for k in ("seed", "status", "e_reactant", "e_product", "reason")} for t in tries]
    if kept:
        _write(r["id"], best.pop("_mins"))
    for t in tries:
        t.pop("_mins", None)
    return best


def _write(rid, mins):
    import mepd

    d = SET_DIR / rid
    d.mkdir(parents=True, exist_ok=True)
    for which, m in zip(("reactant", "product"), mins):
        mepd.write_xyz(d / f"{which}.xyz", [m])


def _prepare_seed(r: dict, seed) -> dict:
    import mepd

    mepd.set_threads(1)
    t0 = time.time()
    out = {"id": r["id"], "status": "kept", "seed": seed}
    try:
        eng = make_engine()
        ends = _ends(r, seed) if seed is not None else _ends(r)
        mins = []
        for which, node in zip(("reactant", "product"), ends):
            m = mepd.minimize(node, eng, fmax=0.001)
            mepd.energies([m], eng)
            if bonds(m) != bonds(node):
                out.update(status="dropped", reason=f"{which} changed bonds on minimization: "
                           f"lost {sorted(bonds(node) - bonds(m))}, made {sorted(bonds(m) - bonds(node))}")
            mins.append(m)
        if out["status"] == "kept" and bonds(mins[0]) == bonds(mins[1]):
            out.update(status="dropped", reason="reactant and product have the same labelled bond graph")
        if out["status"] == "kept":
            if seed is None:
                _write(r["id"], mins)
            else:
                out["_mins"] = mins
            out.update(natoms=len(mins[0].symbols), e_reactant=float(mins[0].energy), e_product=float(mins[1].energy),
                       dE_kcal=(float(mins[1].energy) - float(mins[0].energy)) * HARTREE_TO_KCAL,
                       bonds_changed=len(bonds(mins[0]) ^ bonds(mins[1])),
                       saddle_escapes=[int(getattr(m, "saddle_escapes", 0)) for m in mins])
    except Exception as exc:
        out.update(status="dropped", reason=f"{type(exc).__name__}: {exc}"[:400])
    out["wall_s"] = round(time.time() - t0, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    src = json.loads((HERE / "sources.json").read_text())
    split = json.loads((HERE / "split.json").read_text())["split"]
    todo = [r for r in src["reactions"] if not a.only or r["id"] in a.only]
    SET_DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        logs = list(pool.map(prepare_one, todo))
    for lg in logs:
        print(json.dumps(lg))
    by_id = {lg["id"]: lg for lg in logs}
    reactions = []
    for r in src["reactions"]:
        lg = by_id.get(r["id"])
        if lg and lg["status"] == "kept":
            reactions.append({**r, "multiplicity": int(r.get("multiplicity", 1)), "split": split[r["id"]],
                              **{k: lg[k] for k in ("natoms", "e_reactant", "e_product", "dE_kcal", "bonds_changed")}})
    (SET_DIR / "set.json").write_text(json.dumps({"level": LEVEL, "epoch": numerics_epoch(), "citations": src["citations"],
                                                  "reactions": reactions}, indent=1) + "\n")
    (SET_DIR / "prepare_log.json").write_text(json.dumps(logs, indent=1) + "\n")
    print(f"kept {len(reactions)} of {len(todo)}")


if __name__ == "__main__":
    main()
