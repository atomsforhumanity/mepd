"""Assemble the multi-step part of the set (set_ms/set.json) from ms_sources.json and ms_build.py's chains.

SMILES reactions are built and minimized exactly as prepare.py builds the single-step ones (5 embeddings,
lowest E(R)+E(P) kept, ends must keep their bonds); chains come from ms_build.py; from_single reactions copy
the single set's prepared ends and keep their single-set split. The split of the other categories is
split.py's rule (sha256("team42-split:" + id) order within each category, every third from position 0
held out), recorded in set_ms/split.json before any multi-step run.

    python ms_prepare.py [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import prepare  # noqa: E402
from common import HARTREE_TO_KCAL, LEVEL, MS_SET_DIR, SET_DIR, bonds, make_engine, numerics_epoch  # noqa: E402
from split import split  # noqa: E402

prepare.SET_DIR = MS_SET_DIR          # SMILES ends are written into set_ms/


def _energies(rid: str) -> dict:
    import mepd

    eng = make_engine()
    a, b = (mepd.load(MS_SET_DIR / rid / f"{w}.xyz", charge=0, multiplicity=1) for w in ("reactant", "product"))
    mepd.energies([a, b], eng)
    return {"natoms": len(a.symbols), "e_reactant": float(a.energy), "e_product": float(b.energy),
            "dE_kcal": (float(b.energy) - float(a.energy)) * HARTREE_TO_KCAL, "bonds_changed": len(bonds(a) ^ bonds(b))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    src = json.loads((HERE / "ms_sources.json").read_text())
    chains = json.loads((MS_SET_DIR / "chains_log.json").read_text())["chains"]
    single = {r["id"]: r for r in json.loads((SET_DIR / "set.json").read_text())["reactions"]}
    entries = [{"id": c["id"], "src": "ZM", "cat": "zm_chain", "charge": 0, "multiplicity": 1,
                "what": f"Zimmerman {c['a']} product -> shared reactant -> {c['b']} product",
                "dataset_intermediates": ["intermediate_dataset.xyz"]} for c in chains]
    smiles = [r for r in src["reactions"] if "smiles" in r]
    with ProcessPoolExecutor(a.workers) as pool:
        logs = list(pool.map(prepare.prepare_one, smiles))
    for r, lg in zip(smiles, logs):
        print(json.dumps({k: lg.get(k) for k in ("id", "status", "reason", "seed", "dE_kcal")}))
        if lg["status"] == "kept":
            entries.append({**r, "multiplicity": 1})
    for r in src["reactions"]:
        if "from" in r:
            d = MS_SET_DIR / r["id"]
            d.mkdir(parents=True, exist_ok=True)
            for w in ("reactant", "product"):
                shutil.copy(SET_DIR / r["from"] / f"{w}.xyz", d / f"{w}.xyz")
            entries.append({**r, "src": single[r["from"]]["src"], "charge": single[r["from"]]["charge"], "multiplicity": 1,
                            "split": single[r["from"]]["split"]})
    s = split([e for e in entries if e["cat"] != "from_single"])
    for e in entries:
        e.setdefault("split", s.get(e["id"]))
        e.update(_energies(e["id"]))
    (MS_SET_DIR / "split.json").write_text(json.dumps({"rule": "split.py within category; from_single keeps the single set's split",
                                                       "split": {e["id"]: e["split"] for e in entries}}, indent=1) + "\n")
    (MS_SET_DIR / "set.json").write_text(json.dumps({"level": LEVEL, "epoch": numerics_epoch(), "citations": src["citations"],
                                                     "reactions": entries}, indent=1) + "\n")
    (MS_SET_DIR / "prepare_log.json").write_text(json.dumps(logs, indent=1, default=str) + "\n")
    for e in entries:
        print(e["id"], e["cat"], e["split"], e["natoms"], round(e["dE_kcal"], 1))


if __name__ == "__main__":
    main()
