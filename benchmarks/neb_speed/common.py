"""Shared pieces of the NEB speed benchmark (team42): the level, the set, bond graphs, xyz I/O.

The level is fixed for every run: g-xTB 2.0.1 through axtb (in-process), the program's conventions,
1 thread per path. One engine per run (never two levels in one process: mepd's node caches carry
energies across levels, engines/modified.py)."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SET_DIR = HERE / "set"
REPO = HERE.parents[1]

# The level every run uses (recorded in every result as `level`).
LEVEL = {"engine": "gxtb", "backend": "axtb", "axtb_conventions": "gxtb", "n_threads": 1, "n_parallel": 1}
HARTREE_TO_KCAL = 627.509474


def numerics_epoch() -> dict:
    """What fixes the numbers a run produces: mepd's commit and dirty flag, axtb's version and
    the level. Two results compare only when these agree (a TS reference moves when they change)."""
    import axtb

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return None
    import mepd

    return {"mepd_commit": git("rev-parse", "HEAD"), "mepd_dirty": bool(git("status", "--porcelain", "mepd")),
            "mepd_file": mepd.__file__, "axtb_version": getattr(axtb, "__version__", None), "level": dict(LEVEL),
            "image": os.environ.get("AFH_IMAGE")}


def make_engine():
    """The g-xTB engine of every run, built the way mepd's profiles build it."""
    from mepd.engines.gxtb import GXTBCalculator

    return GXTBCalculator(backend=LEVEL["backend"], axtb_conventions=LEVEL["axtb_conventions"],
                          n_threads=LEVEL["n_threads"], n_parallel=LEVEL["n_parallel"])


def load_set() -> list[dict]:
    return json.loads((SET_DIR / "set.json").read_text())["reactions"]


def reaction(rid: str) -> dict:
    for r in load_set():
        if r["id"] == rid:
            return r
    raise KeyError(rid)


def load_end(rid: str, which: str):
    """The prepared (g-xTB-minimized) reactant or product of reaction `rid`, as a StructureNode."""
    import mepd

    meta = reaction(rid)
    return mepd.load(SET_DIR / rid / f"{which}.xyz", charge=meta["charge"], multiplicity=meta["multiplicity"])


def bonds(node) -> frozenset:
    """The labelled bond graph (atom index pairs) by mepd's own bond perception (node.graph,
    OpenBabel connectivity): the same mapping as the reaction's ends, so a degenerate reaction's
    product differs from its reactant."""
    from mepd.nodes.node import StructureNode

    if getattr(node, "graph", None) is None:
        node = StructureNode(structure=node.structure)
    return frozenset(tuple(sorted((int(i), int(j)))) for i, j in node.graph.edges)


def end_label(node, reactant, product, intermediates: dict | None = None) -> str:
    """'R', 'P', an intermediate's name, or 'other': labelled bonds equal and the same species
    (mepd.same_molecule, stereo included)."""
    import mepd

    b = bonds(node)
    for name, ref in (("R", reactant), ("P", product), *sorted((intermediates or {}).items())):
        if b == bonds(ref) and mepd.same_molecule(node, ref, stereo=True):
            return name
    return "other"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
