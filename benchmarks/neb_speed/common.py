"""Shared pieces of the NEB speed benchmark (team42): the level, the set, bond graphs, xyz I/O.

The level is fixed for every run: g-xTB 2.0.1 through axtb (in-process), the program's conventions,
1 thread per path. One engine per run (never two levels in one process: mepd's node caches carry
energies across levels, engines/modified.py)."""
from __future__ import annotations

import hashlib
import json
import os
import re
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
    """What fixes the numbers a run produces. The epoch tag (coordinator, 2026-11-17) is the content hash of
    mepd/ (git's tree object of mepd/ at HEAD, plus the hash of `git diff HEAD -- mepd` for a dirty checkout)
    and axtb's version, not the commit: a commit that changes only the benchmark keeps the epoch. Recorded
    beside it: mepd's commit, the level, the GSM binary's sha256."""
    import shutil

    import axtb
    import mepd

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=10).stdout
        except Exception:
            return ""
    commit = git("rev-parse", "HEAD").strip()
    tree = git("rev-parse", "HEAD:mepd").strip()
    diff = git("diff", "HEAD", "--", "mepd")
    stamp = REPO / "CODE_VERSION.json"          # a code snapshot without git (cluster runs): written at push
    if not commit and stamp.exists():
        v = json.loads(stamp.read_text())
        commit, diff, tree = v["commit"], v.get("mepd_diff", ""), v.get("mepd_tree", "")
    gsm = shutil.which(os.environ.get("GSM_EXECUTABLE") or "gsm")
    gsm_sha = hashlib.sha256(Path(gsm).read_bytes()).hexdigest()[:16] if gsm else None
    return {"epoch": epoch_tag(tree, sha(diff)[:16] if diff else None, getattr(axtb, "__version__", None)),
            "mepd_tree": tree, "mepd_commit": commit, "mepd_diff_sha": sha(diff)[:16] if diff else None, "mepd_file": mepd.__file__,
            "axtb_version": getattr(axtb, "__version__", None), "level": dict(LEVEL), "gsm_binary": gsm,
            "gsm_sha256": gsm_sha, "image": os.environ.get("AFH_IMAGE")}


def epoch_tag(mepd_tree: str, mepd_diff_sha: str | None, axtb_version: str | None) -> str:
    return f"mepd-{(mepd_tree or '?')[:10]}" + (f"+{mepd_diff_sha[:8]}" if mepd_diff_sha else "") + \
        f"/axtb-{axtb_version or '?'}/{LEVEL['axtb_conventions']}"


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


# Stereo labels of 5- and 6-coordinate centres in RDKit SMILES: trigonal bipyramid (@TB1-20), octahedral (@OH1-30).
_TB_OH = re.compile(r"@(?:TB|OH)\d+")


def stereo_same(c) -> bool:
    """Same stereochemistry by a mepd.compare_structures Comparison, under the coordinator's rule (2026-11-17):
    trigonal-bipyramidal and octahedral labels at 5- and 6-coordinate centres are ignored (pseudorotamers, e.g.
    Berry pseudorotation at P(V), interconvert over small barriers); tetrahedral and double-bond stereo count.
    Only a difference in the stereo SMILES themselves can be forgiven: stereo False for another reason (e.g. a
    different count of twisted small-ring trans alkenes, with identical SMILES) stays different. Undecidable
    stereochemistry (c.stereo None) is not the same, as in mepd.same_molecule."""
    if c.same:
        return True
    if not c.graph or c.stereo is not False or not all(c.smiles) or c.smiles[0] == c.smiles[1]:
        return False
    return _TB_OH.sub("", c.smiles[0]) == _TB_OH.sub("", c.smiles[1])


def same_species(a, b) -> bool:
    """One species: the same mapped signature and the same stereochemistry (stereo_same)."""
    from mepd.compare import compare_structures

    return signature(a) == signature(b) and stereo_same(compare_structures(a, b))


def end_label(node, reactant, product, intermediates: dict | None = None) -> str:
    """'R', 'P', an intermediate's name, or 'other': the same species (same_species: mapped signature + stereo,
    5-/6-coordinate stereo labels ignored)."""
    for name, ref in (("R", reactant), ("P", product), *sorted((intermediates or {}).items())):
        if same_species(node, ref):
            return name
    return "other"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()
