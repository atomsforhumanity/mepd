"""The guided Reaction channels setup's data (ChannelsGuide.js, #/channels/new).

The page runs one `mepd channels --conformers-only --pairs-per-mechanism 0` job: both ends' conformer pools,
then every reactant x product conformer pair scored under every mechanism (pair_mechanisms.json). This reads
that job's output for the page: the conformers with their energies, the mechanisms with the atoms whose bonds
break and form (so they can be drawn), and the scored pairs, in conformer terms (start = the reactant pool's
index, end = the product pool's). The paths the visitor keeps then run as one channels job with those pools
(`pools_from`) and exactly those pairs (`--search-pairs`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

HARTREE_TO_KCAL = 627.5094740631
# What each end's conformer pool went through (stats.json "conformers"), for the page's "where these come from"
_FUNNEL_KEYS = ("backend", "n_generated", "n_in_window", "n_distinct", "n_kept", "selection", "n_minimized",
                "n_complex_degenerate_merged", "n_mirror_images_merged", "n_mirror_images_added", "n_kept_by_choice",
                "n_final", "reused_from", "n_reused")


def _frames(path: Path) -> list[tuple[list[str], list[list[float]]]]:
    """An xyz file's frames: (symbols, Angstrom coordinates)."""
    lines = path.read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        atoms = [ln.split() for ln in lines[i + 2:i + 2 + n]]
        out.append(([a[0] for a in atoms], [[round(float(x), 4) for x in a[1:4]] for a in atoms]))
        i += 2 + n
    return out


def _energies(path: Path) -> list[Optional[float]]:
    if not path.exists():
        return []
    out = []
    for tok in path.read_text().split():
        try:
            out.append(float(tok))
        except ValueError:
            out.append(None)
    return out


def _aligned(pool: list[dict], symbols: list[str]) -> list[dict]:
    """The pool turned, for display only, onto its lowest-energy conformer (Kabsch on the heavy atoms, all atoms
    when there are fewer than three), so stepping through conformers does not tumble the molecule."""
    import numpy as np

    if len(pool) < 2:
        return pool
    heavy = [k for k, s in enumerate(symbols) if s != "H"]
    idx = heavy if len(heavy) >= 3 else list(range(len(symbols)))
    es = [c["energy"] if c["energy"] is not None else float("inf") for c in pool]
    ref = np.asarray(pool[min(range(len(es)), key=es.__getitem__)]["xyz"], float)
    ref_c = ref[idx].mean(axis=0)
    out = []
    for c in pool:
        x = np.asarray(c["xyz"], float)
        cx = x[idx].mean(axis=0)
        h = (x[idx] - cx).T @ (ref[idx] - ref_c)
        u, _, vt = np.linalg.svd(h)
        d = np.sign(np.linalg.det(vt.T @ u.T))
        rot = vt.T @ np.diag([1, 1, d]) @ u.T
        y = (rot @ (x - cx).T).T + ref_c
        out.append({**c, "xyz": [[round(float(v), 4) for v in row] for row in y]})
    return out


def _pool(output: Path, side: str) -> Optional[list[dict]]:
    """One end's final pool (conformers/<side>.xyz, the numbering pair_mechanisms.json uses), each conformer
    with its energy (Hartree), or None before the pool is written."""
    xyz = output / "conformers" / f"{side}.xyz"
    if not xyz.exists():
        return None
    frames = _frames(xyz)
    es = _energies(xyz.with_suffix(".energies"))
    if len(es) < len(frames):
        # A final pool written without its energies (some of its structures had none): each conformer's from the
        # saved pool it came from, matched by its coordinates (the same structure, written at the same precision).
        saved = output / "conformers" / f"{side}_pool.xyz"
        if saved.exists():
            pe = _energies(saved.with_suffix(".energies"))
            by = {json.dumps(f[1]): (pe[k] if k < len(pe) else None) for k, f in enumerate(_frames(saved))}
            es = [es[k] if k < len(es) else by.get(json.dumps(f[1])) for k, f in enumerate(frames)]
    return [{"xyz": f[1], "energy": es[k] if k < len(es) else None} for k, f in enumerate(frames)]


def mechanism_atoms(symbols: list[str], xyz: list[list[float]], key: str, charge: int = 0) -> dict:
    """The atoms of a mechanism key ('break C13-O8 | form C10-C9': element + symmetry class in the reactant,
    mepd.atom_mapping.mechanism_key) on this reactant geometry: {"break": [[i, j], ...], "form": [...]}, the
    first atom pair of each named bond (a broken bond is one the reactant has, a formed one is not)."""
    from qcdata.models.structure import Structure

    from mepd.atom_mapping import _symmetry_ranks, structure_to_molecule

    bohr = 1 / 0.529177210903
    st = Structure(symbols=symbols, geometry=[[c * bohr for c in p] for p in xyz], charge=charge, multiplicity=1)
    ranks = _symmetry_ranks(st)
    names = [f"{s}{r}" for s, r in zip(symbols, ranks)]
    edges = {tuple(sorted((u, v))) for u, v in structure_to_molecule(st).edges()}
    out: dict[str, list] = {"break": [], "form": []}
    for side in key.split("|"):
        verb, _, bonds = side.strip().partition(" ")
        if verb not in out:
            continue
        used = set()
        for bond in bonds.split(","):
            if not bond or bond == "none" or "-" not in bond:
                continue
            x, y = bond.split("-", 1)
            n = len(symbols)
            found = next(((i, j) for i in range(n) for j in range(i + 1, n)
                          if {names[i], names[j]} == {x, y} and ((i, j) in edges) == (verb == "break")
                          and (i, j) not in used), None)
            if found is not None:
                out[verb].append(list(found))
                used.add(found)
    return out


def mechanism_svg(symbols: list[str], xyz: list[list[float]], atoms: dict, charge: int = 0,
                  width: int = 200, height: int = 140) -> Optional[str]:
    """The reactant drawn in 2D with the mechanism on it: bonds that break red, bonds that form green and
    dashed. Laid out as if the new bonds were there, so their ends sit together (a Claisen's [3,3] shift draws
    as a six-membered ring). Hydrogens are left out unless one moves. None when RDKit cannot read it."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem, rdDetermineBonds
    from rdkit.Chem.Draw import rdMolDraw2D

    block = f"{len(symbols)}\n\n" + "\n".join(f"{s} {x} {y} {z}" for s, (x, y, z) in zip(symbols, xyz))
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromXYZBlock(block)
            rdDetermineBonds.DetermineBonds(mol, charge=charge)
            moving = {a for pair in atoms.get("break", []) + atoms.get("form", []) for a in pair}
            for a in mol.GetAtoms():
                a.SetIntProp("orig", a.GetIdx())
            keep_h = any(mol.GetAtomWithIdx(a).GetAtomicNum() == 1 for a in moving)
            m = mol if keep_h else Chem.RemoveHs(mol, sanitize=False)
            idx = {a.GetIntProp("orig"): a.GetIdx() for a in m.GetAtoms()}
            rw = Chem.RWMol(m)
            new = []
            for i, j in atoms.get("form", []):
                if i in idx and j in idx and rw.GetBondBetweenAtoms(idx[i], idx[j]) is None:
                    new.append(rw.AddBond(idx[i], idx[j], Chem.BondType.SINGLE) - 1)
            tmp = rw.GetMol()
            tmp.UpdatePropertyCache(False)
            Chem.GetSymmSSSR(tmp)
            AllChem.Compute2DCoords(tmp)
            rw = Chem.RWMol(tmp)
            colors = {}
            for n in new:
                rw.GetBondWithIdx(n).SetBondType(Chem.BondType.ZERO)
                colors[n] = (0.18, 0.55, 0.33)
            for i, j in atoms.get("break", []):
                b = rw.GetBondBetweenAtoms(idx.get(i, -1), idx.get(j, -1)) if i in idx and j in idx else None
                if b is not None:
                    colors[b.GetIdx()] = (0.82, 0.27, 0.23)
            out = rw.GetMol()
            out.UpdatePropertyCache(False)
            draw = rdMolDraw2D.MolDraw2DSVG(width, height)
            opts = draw.drawOptions()
            opts.highlightBondWidthMultiplier = 8
            opts.clearBackground = False
            draw.DrawMolecule(out, highlightAtoms=[], highlightBonds=list(colors), highlightBondColors=colors)
            draw.FinishDrawing()
            return draw.GetDrawingText()
    except Exception:
        return None


def guide_view(output: Path, status: str, charge: int = 0, pools_only: bool = False) -> dict:
    """What the page shows of a conformers job (`pools_only`: --pools-only) or a pair-comparing one: its stage
    ("sampling" until both pools are written; then "pools" once a pools-only job is done, else "scoring" until
    the pair table is written, then "ready"; "failed" when the job ended short of that), the pools (turned onto
    each side's lowest conformer for display), the mechanisms, the scored pairs [start, end, mechanism index,
    score, wrong_face] in this job's numbering, and `keep`, the source pools' conformers it kept
    (--keep-conformers; None: all)."""
    start, end = _pool(output, "start"), _pool(output, "end")
    table_fp = output / "pair_mechanisms.json"
    table = []
    if table_fp.exists():
        try:
            table = json.loads(table_fp.read_text())
        except ValueError:
            table = []
    symbols = _frames(output / "conformers" / "start.xyz")[0][0] if start else []
    n_start = len(start or [])
    stage = "ready" if table and start and end else "scoring" if start and end else "sampling"
    if pools_only and start and end and status == "done":
        stage = "pools"
    elif status in ("failed", "cancelled") and stage != "ready":
        stage = "failed"
    keep = None
    try:
        keep = json.loads((output / "keep_conformers.json").read_text())
    except (OSError, ValueError):
        pass
    mechanisms, pairs = [], []
    if stage == "ready":
        keys = sorted({r["mechanism"] for r in table if r.get("mechanism") and not r.get("not_in_this_run")
                       and r["mechanism"] != "unmapped"})
        # drawn on the reactant pool's lowest conformer
        es = [c["energy"] if c["energy"] is not None else float("inf") for c in start]
        ref = start[min(range(len(es)), key=es.__getitem__)]["xyz"]
        for key in keys:
            atoms = mechanism_atoms(symbols, ref, key, charge)
            mechanisms.append({"key": key, "atoms": atoms,
                               "n_pairs": sum(1 for r in table if r.get("mechanism") == key)})
        index = {k: n for n, k in enumerate(keys)}
        for r in table:
            if r.get("not_in_this_run") or r.get("mechanism") not in index or r.get("score") is None:
                continue
            j = r.get("end_conformer", int(r["end_structure"]) - n_start)
            pairs.append([int(r["start_conformer"]), int(j), index[r["mechanism"]], round(float(r["score"]), 4),
                          bool(r.get("wrong_face"))])
    stats = {}
    try:
        stats = json.loads((output / "stats.json").read_text())
    except (OSError, ValueError):
        pass
    if start and end:
        start, end = _aligned(start, symbols), _aligned(end, symbols)
    funnel = {side: {k: v for k, v in ((stats.get("conformers") or {}).get(side) or {}).items()
                     if k in _FUNNEL_KEYS} for side in ("start", "end")}
    return {"stage": stage, "symbols": symbols, "start": start or [], "end": end or [], "keep": keep, "funnel": funnel,
            "mechanisms": mechanisms, "pairs": pairs,
            "seconds": stats.get("total_seconds"), "n_mirror_images_merged": {
                side: (stats.get("conformers", {}).get(side, {}) or {}).get("n_mirror_images_merged")
                for side in ("start", "end")}}
