"""Draw the Transition1x part of the set by a fixed rule and write its ends as 3-frame trj files
(reactant, reference TS, product; the TS frame is never used by a run).

Rule (fixed before any run): from the 8,271 reactions the gxtb-ts-transition1x screen kept (its
t1x-search tasks.jsonl), those with at least 12 atoms, sorted by id; random.Random(42).sample(.., 3).

    python sample_t1x.py TRANSITION1X.h5 TASKS.jsonl OUTDIR
"""
import json
import random
import sys
from pathlib import Path

import h5py

SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O"}
ANGSTROM = 1.0  # Transition1x positions are Angstrom


def main(h5_path, tasks_path, out_dir, n=3, min_atoms=12, seed=42):
    kept = {json.loads(line)["id"].removeprefix("T1X_") for line in open(tasks_path) if line.strip()}
    f = h5py.File(h5_path, "r")["data"]
    where = {}
    for formula in f:
        for rxn in f[formula]:
            if rxn in kept:
                where[rxn] = formula
    pool = sorted(r for r, formula in where.items() if len(f[formula][r]["atomic_numbers"]) >= min_atoms)
    pick = random.Random(seed).sample(pool, n)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for rxn in pick:
        g = f[where[rxn]][rxn]
        z = list(g["atomic_numbers"][()])
        frames = [g[k]["positions"][()].reshape(-1, len(z), 3)[0] for k in ("reactant", "transition_state", "product")]
        text = ""
        for xyz in frames:
            text += f"{len(z)}\n\n" + "".join(f"{SYMBOLS[int(a)]} {x:.8f} {y:.8f} {w:.8f}\n" for a, (x, y, w) in zip(z, xyz))
        (out / f"{rxn}.trj").write_text(text)
        print(rxn, where[rxn], len(z))
    print(f"pool {len(pool)} of {len(kept)} kept")


if __name__ == "__main__":
    main(*sys.argv[1:4])
