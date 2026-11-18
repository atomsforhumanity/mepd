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
MS_SET_DIR = HERE / "set_ms"          # the multi-step part (ms_prepare.py)
REPO = HERE.parents[1]

# The level every run uses (recorded in every result as `level`).
LEVEL = {"engine": "gxtb", "backend": "axtb", "axtb_conventions": "gxtb", "n_threads": 1, "n_parallel": 1}
HARTREE_TO_KCAL = 627.509474


def numerics_epoch() -> dict:
    """What fixes the numbers a run produces (the port's convention, OPEN_ISSUES 2026-11-17: per method,
    GSM build included, commit plus a diff-hash suffix for a dirty checkout): mepd's commit and the hash of
    `git diff HEAD -- mepd`, axtb's version, the level, the GSM binary's sha256. Two results compare only
    when their epochs agree; a reference TS table is per epoch."""
    import shutil

    import axtb
    import mepd

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=10).stdout
        except Exception:
            return ""
    commit = git("rev-parse", "HEAD").strip()
    diff = git("diff", "HEAD", "--", "mepd")
    stamp = REPO / "CODE_VERSION.json"          # a code snapshot without git (cluster runs): written at push
    if not commit and stamp.exists():
        v = json.loads(stamp.read_text())
        commit, diff = v["commit"], v.get("mepd_diff", "")
    gsm = shutil.which(os.environ.get("GSM_EXECUTABLE") or "gsm")
    gsm_sha = hashlib.sha256(Path(gsm).read_bytes()).hexdigest()[:16] if gsm else None
    tag = commit[:10] + (f"+{sha(diff)[:8]}" if diff else "")
    return {"epoch": f"{tag}/axtb-{getattr(axtb, '__version__', '?')}/{LEVEL['axtb_conventions']}",
            "mepd_commit": commit, "mepd_diff_sha": sha(diff)[:16] if diff else None, "mepd_file": mepd.__file__,
            "axtb_version": getattr(axtb, "__version__", None), "level": dict(LEVEL), "gsm_binary": gsm,
            "gsm_sha256": gsm_sha, "image": os.environ.get("AFH_IMAGE")}


def make_engine():
    """The g-xTB engine of every run, built the way mepd's profiles build it."""
    from mepd.engines.gxtb import GXTBCalculator

    return GXTBCalculator(backend=LEVEL["backend"], axtb_conventions=LEVEL["axtb_conventions"],
                          n_threads=LEVEL["n_threads"], n_parallel=LEVEL["n_parallel"])


def load_set() -> list[dict]:
    """The single-step reactions (part "single"), then the multi-step part (part "multi") if built."""
    out = [{"part": "single", **r} for r in json.loads((SET_DIR / "set.json").read_text())["reactions"]]
    if (MS_SET_DIR / "set.json").exists():
        out += [{"part": "multi", **r} for r in json.loads((MS_SET_DIR / "set.json").read_text())["reactions"]]
    return out


def reaction(rid: str) -> dict:
    for r in load_set():
        if r["id"] == rid:
            return r
    raise KeyError(rid)


def load_end(rid: str, which: str):
    """The prepared (g-xTB-minimized) reactant or product of reaction `rid`, as a StructureNode."""
    import mepd

    meta = reaction(rid)
    d = MS_SET_DIR if meta["part"] == "multi" else SET_DIR
    return mepd.load(d / rid / f"{which}.xyz", charge=meta["charge"], multiplicity=meta["multiplicity"])


def bonds(node) -> frozenset:
    """The labelled bond graph (atom index pairs) by mepd's own bond perception (node.graph,
    OpenBabel connectivity): the same mapping as the reaction's ends, so a degenerate reaction's
    product differs from its reactant."""
    from mepd.nodes.node import StructureNode

    if getattr(node, "graph", None) is None:
        node = StructureNode(structure=node.structure)
    return frozenset(tuple(sorted((int(i), int(j)))) for i, j in node.graph.edges)


def signature(node) -> tuple:
    """The mapping-aware identity of a minimum: bonds between heavy atoms by atom index, the number of H
    on each heavy atom, and the number of H-H bonds. Hydrogens on one atom are interchangeable (a methyl
    or methylene relabelled by a rotation is the same end), while a degenerate reaction's product (Cope,
    [1,5]-H shift) differs from its reactant."""
    sym = list(node.symbols)
    heavy, hcount, hh = set(), {}, 0
    for i, j in bonds(node):
        hi, hj = sym[i] == "H", sym[j] == "H"
        if hi and hj:
            hh += 1
        elif hi or hj:
            k = j if hi else i
            hcount[k] = hcount.get(k, 0) + 1
        else:
            heavy.add((i, j))
    return frozenset(heavy), tuple(sorted(hcount.items())), hh


def end_label(node, reactant, product, intermediates: dict | None = None) -> str:
    """'R', 'P', an intermediate's name, or 'other': the same mapped signature and the same species
    (mepd.same_molecule, stereo included)."""
    import mepd

    s = signature(node)
    for name, ref in (("R", reactant), ("P", product), *sorted((intermediates or {}).items())):
        if s == signature(ref) and mepd.same_molecule(node, ref, stereo=True):
            return name
    return "other"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
