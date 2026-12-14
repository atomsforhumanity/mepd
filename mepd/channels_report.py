"""A self-contained HTML report of a finished channel search (`mepd channels`).

`write_report(output)` writes `<output>/report.html`: one file that opens from
disk with no server and no network (3Dmol.js is inlined). It shows

1. the reaction (2D depictions of the lowest start and end conformers), the
   level of theory, mepd version, date, wall time, and what was searched;
2. the conformers of each end: how many were sampled and kept, their energies
   relative to that end's lowest, and a 3D viewer to step through them;
3. the channels found: an energy diagram and a table (barrier from the lowest
   start conformer, IRC ends, bonds that break and form, how many pair
   searches reached each), multistep routes and off-target exits;
4. per channel: the TS and the IRC in 3D with a slider, and the IRC's energy
   profile;
5. per channel, the "arrow pushing": the intrinsic bond orbitals (IBOs) that
   change along the IRC, followed frame to frame exactly as mepd web does
   (`mepd.bond_orbitals.follow`), drawn as the paths of their charge centres
   in 3D and as classic curly arrows on a 2D drawing of the reactant end, both
   from the same `follow` result;
6. what each file in the folder holds.

Every number comes from the folder's files. A section whose data is missing,
or whose computation fails, says so in one sentence; the rest is still
written. The page is written to a temporary file and renamed, so a reader
never sees half a report.
"""
from __future__ import annotations

import html
import json
import logging
import math
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

log = logging.getLogger("mepd.channels_report")

KCAL = 627.509474           # kcal/mol per Hartree
BOHR = 0.529177210903       # Angstrom
MAX_FRAMES = 400            # IRC frames per channel whose bond orbitals are built and followed (mepd web's limit;
#                            longer IRCs: this many, spread along the path)
MAX_DETAIL = 8              # channels (and multistep steps) drawn in full: 3D viewer, orbitals, 2D arrows
MAX_ARROWS = 6              # arrows drawn per channel, as mepd web draws at most six
MAX_CONFORMERS_3D = 60      # conformers per end carried into the 3D viewer
WORKERS = 4                 # frames whose bond orbitals are built at once

_e = html.escape


class ChannelsReportError(ValueError):
    """The folder is not the output of a channel search."""


# ------------------------------------------------------------------ reading the folder

def _read_xyz_frames(fp: Path) -> tuple[list, list]:
    """(symbols, [coords (n, 3) Angstrom]) of a (multi-frame) xyz file."""
    from mepd.orbital_path import read_frames

    return read_frames(Path(fp).read_text())


def _read_energies(fp: Path) -> Optional[np.ndarray]:
    try:
        e = np.atleast_1d(np.loadtxt(fp, dtype=float))
        return e if e.size else None
    except Exception:
        return None


def _numbered(folder: Path, prefix: str) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted((d for d in folder.glob(f"{prefix}_*") if d.is_dir() and d.name.rsplit("_", 1)[1].isdigit()),
                  key=lambda d: int(d.name.rsplit("_", 1)[1]))


def _xyz_text(symbols: list, coords: np.ndarray, comment: str = "") -> str:
    return f"{len(symbols)}\n{comment}\n" + "".join(
        f"{s} {x:.5f} {y:.5f} {z:.5f}\n" for s, (x, y, z) in zip(symbols, coords))


def _bonds(symbols: list, coords: np.ndarray, charge: int = 0) -> set:
    """The bond graph a geometry has (RDKit's connectivity from distances), as sorted index pairs."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdDetermineBonds

    with rdBase.BlockLogs():
        mol = Chem.MolFromXYZBlock(_xyz_text(symbols, coords))
        rdDetermineBonds.DetermineConnectivity(mol, charge=charge)
    return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}


def _bond_name(symbols: list, pair) -> str:
    i, j = sorted(pair)
    return f"{symbols[i]}{i + 1}–{symbols[j]}{j + 1}"


@dataclass(eq=False)
class _Step:
    folder: Path
    symbols: list
    ts: Optional[np.ndarray]
    ts_energy: Optional[float]
    frames: list                    # IRC frames, reactant side first (oriented)
    energies: Optional[np.ndarray]  # per IRC frame, Hartree
    members: list
    connects: str = ""
    reversed: bool = False
    oriented: bool = True           # False: neither end matched the side it should start from
    broken: list = field(default_factory=list)
    formed: list = field(default_factory=list)
    n_alternatives: int = 0
    orbitals: Optional[dict] = None  # the arrow-pushing data (see _orbital_paths)
    orbital_error: Optional[str] = None
    error: Optional[str] = None      # the step's files could not be read

    @property
    def pairs(self) -> set:
        return {m.split("_leaf")[0].removeprefix("ts_") for m in self.members if m.startswith("ts_pair_")}

    @property
    def ts_index(self) -> Optional[int]:
        """The IRC frame of the TS: its highest; without energies, the frame most like ts.xyz (by
        interatomic distances, so no alignment is needed)."""
        if not self.frames:
            return None
        if self.energies is not None and len(self.energies) == len(self.frames):
            return int(np.argmax(self.energies))
        if self.ts is None or len(self.ts) != len(self.frames[0]):
            return None
        d = lambda x: np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
        dt = d(self.ts)
        return int(np.argmin([np.abs(d(f) - dt).max() for f in self.frames]))


@dataclass(eq=False)
class _Route:
    kind: str                       # "direct", "multistep", "offtarget"
    folder: Path
    steps: list
    species: list = field(default_factory=list)
    number: int = 0                 # as shown: Channel 1, Route 1, Exit 1

    @property
    def name(self) -> str:
        return {"direct": "Channel", "multistep": "Route", "offtarget": "Exit"}[self.kind] + f" {self.number}"

    @property
    def ts_energy(self) -> Optional[float]:
        es = [s.ts_energy for s in self.steps if s.ts_energy is not None]
        return max(es) if es else None

    @property
    def pairs(self) -> set:
        return set().union(*(s.pairs for s in self.steps)) if self.steps else set()


def _read_step(folder: Path, prev_graph: Optional[set], charge: int) -> _Step:
    symbols, frames, ts = [], [], None
    if (folder / "ts.xyz").is_file():
        symbols, ts_frames = _read_xyz_frames(folder / "ts.xyz")
        ts = ts_frames[0]
    ts_e = _read_energies(folder / "ts.energies")
    energies = None
    if (folder / "irc.xyz").is_file():
        symbols, frames = _read_xyz_frames(folder / "irc.xyz")
        energies = _read_energies(folder / "irc.energies")
        if energies is not None and len(energies) != len(frames):
            energies = None
    members = (folder / "members.txt").read_text().splitlines() if (folder / "members.txt").is_file() else []
    connects = members[0].removeprefix("connects: ") if members and members[0].startswith("connects: ") else ""
    members = [m.strip() for m in members if m.strip() and not m.startswith("connects: ")]
    step = _Step(folder=folder, symbols=symbols, ts=ts, ts_energy=float(ts_e[0]) if ts_e is not None else None,
                 frames=frames, energies=energies, members=members, connects=connects,
                 n_alternatives=len(list(folder.glob("alternate_ts_*"))))
    if len(frames) >= 2:
        first, last = _bonds(symbols, frames[0], charge), _bonds(symbols, frames[-1], charge)
        # The reactant side is the end whose bonds are closer to the side the step starts from (the start, or
        # the previous step's product): IRCs are written in either direction.
        d_first = len(first ^ prev_graph) if prev_graph is not None else 0
        d_last = len(last ^ prev_graph) if prev_graph is not None else 0
        if d_last < d_first:
            step.frames = frames[::-1]
            step.energies = energies[::-1] if energies is not None else None
            step.reversed = True
            first, last = last, first
        step.oriented = prev_graph is None or d_first != d_last
        step.broken = sorted(first - last)
        step.formed = sorted(last - first)
    return step


def _safe_step(folder: Path, prev_graph: Optional[set], charge: int) -> _Step:
    """A step read from its folder; one whose files cannot be read carries the reason instead."""
    try:
        return _read_step(folder, prev_graph, charge)
    except Exception as exc:
        log.warning("could not read %s: %s", folder, exc)
        return _Step(folder=folder, symbols=[], ts=None, ts_energy=None, frames=[], energies=None, members=[],
                     error=f"{type(exc).__name__}: {exc}"[:200])


def _read_routes(output: Path, start_graph: Optional[set], charge: int) -> list[_Route]:
    routes = []
    for k, d in enumerate(_numbered(output / "channels", "channel"), start=1):
        routes.append(_Route("direct", d, [_safe_step(d, start_graph, charge)], number=k))
    for k, d in enumerate(_numbered(output / "alternate-channels", "alternate_channel"), start=1):
        lines = (d / "path.txt").read_text().splitlines() if (d / "path.txt").is_file() else []
        species = [ln.strip().removeprefix("-> ").strip() for ln in lines[1:]
                   if ln.startswith("  ") and not ln.strip().startswith("step_")]
        steps, prev = [], start_graph
        for s in _numbered(d, "step"):
            st = _safe_step(s, prev, charge)
            steps.append(st)
            prev = _bonds(st.symbols, st.frames[-1], charge) if st.frames else None
        routes.append(_Route("multistep", d, steps, species=species, number=k))
    for k, d in enumerate(_numbered(output / "offtarget-exit-channels", "offtarget_exit_channel"), start=1):
        routes.append(_Route("offtarget", d, [_safe_step(d, start_graph, charge)], number=k))
    return routes


@dataclass(eq=False)
class _Pool:
    side: str
    symbols: list
    frames: list
    energies: Optional[np.ndarray]


def _read_pool(output: Path, side: str) -> Optional[_Pool]:
    fp = output / "conformers" / f"{side}.xyz"
    if not fp.is_file():
        return None
    symbols, frames = _read_xyz_frames(fp)
    e = _read_energies(output / "conformers" / f"{side}.energies")
    return _Pool(side, symbols, frames, e if e is not None and len(e) == len(frames) else None)


def _json_file(fp: Path):
    try:
        return json.loads(Path(fp).read_text())
    except Exception:
        return None


def _charge_multiplicity(output: Path, charge, multiplicity) -> tuple[int, int]:
    if charge is not None and multiplicity is not None:
        return int(charge), int(multiplicity)
    try:
        from mepd.structures import load_structure

        first = next(fp for fp in (output / "conformers" / "start.xyz", output / "conformers" / "start_pool.xyz")
                     if fp.is_file())
        s = load_structure(first)
        return (int(charge) if charge is not None else int(s.charge),
                int(multiplicity) if multiplicity is not None else int(s.multiplicity))
    except Exception:
        return (int(charge) if charge is not None else 0, int(multiplicity) if multiplicity is not None else 1)


def _orbital_index(output: Path) -> list:
    fp = output / "orbitals" / "index.jsonl"
    if not fp.is_file():
        return []
    out = []
    with fp.open() as fh:
        for line in fh:
            try:
                e = json.loads(line)
                out.append({"method": e.get("method"), "label": e.get("label")})
            except ValueError:
                continue
    return out


def _level(prov: Optional[dict], index: list) -> tuple[str, Optional[str]]:
    """(level of theory as shown, the method of the orbitals' single points) from the run's own records: the
    label its kept SCFs carry, else the engine of its profile (recorded in provenance.json; none: mepd's
    default engine)."""
    from collections import Counter

    labels = Counter((e["label"], e["method"]) for e in index if e.get("label"))
    if labels:
        (label, method), _ = labels.most_common(1)[0]
        if method == "axtb" and label != "g-xTB":     # axtb single points here run g-xTB only
            method = "gfn2" if label == "GFN2-xTB" else None
        return label, method
    try:
        from mepd.inputs import RunInputs

        text = (prov or {}).get("profile_text")
        if text:
            with tempfile.TemporaryDirectory(prefix="mepd-report-") as tmp:
                fp = Path(tmp) / "profile.toml"
                fp.write_text(text)
                run_inputs = RunInputs.open(fp)
        else:
            run_inputs = RunInputs()
        engine = run_inputs.engine
        name = str(run_inputs.engine_name).lower()
    except Exception as exc:
        log.info("no engine from the run's profile: %s", exc)
        return "not recorded", None
    if name == "gxtb":
        gx = bool(getattr(engine, "add_gxtb_flag", True))
        label = "g-xTB" if gx else "GFN2-xTB"
        if getattr(engine, "backend", None) == "axtb" and gx:
            return label, "axtb"
        return label, "gxtb" if gx else "gfn2"
    if name == "terachem":
        from mepd import orbitals

        return orbitals.terachem_label(getattr(run_inputs, "terachem_engine_kwds", None) or {}), "terachem"
    return name, None


# ------------------------------------------------------------------ bond orbitals along an IRC

def _frame_orbitals(output: Path, symbols: list, xyz: np.ndarray, charge: int, multiplicity: int,
                    method: Optional[str]):
    """The BondOrbitals of one geometry: from the SCF the run kept at it (turned onto it when the run's
    frame was turned), else a single point at the run's level."""
    from mepd import bond_orbitals as bo
    from mepd import orbitals

    run = orbitals.find_run_orbitals([output / "orbitals"], symbols, xyz, None) \
        if (output / "orbitals" / "index.jsonl").is_file() else None
    if run is not None:
        text = (Path(run["dir"]) / run["file"]).read_text()
        return bo.BondOrbitals(text, run["method"], int(charge), list(symbols),
                               shown_A=xyz if run["align"] is not None else None, align=run["align"]), "kept"
    if method == "axtb":
        from types import SimpleNamespace

        from qcdata import Structure

        from mepd.engines import axtb_backend

        st = Structure(symbols=list(symbols), geometry=np.asarray(xyz) / BOHR, charge=int(charge),
                       multiplicity=int(multiplicity))
        out = axtb_backend.point(SimpleNamespace(structure=st), molden=True)
        if not out.get("molden"):
            raise orbitals.OrbitalError("axtb wrote no orbitals")
        return bo.BondOrbitals(out["molden"], "axtb", int(charge), list(symbols)), "single point"
    if method not in ("gxtb", "gfn2"):
        raise orbitals.OrbitalError(f"no orbitals kept at this frame, and no single point at this level ({method})")
    text = orbitals.run_molden(list(symbols), np.asarray(xyz), charge, multiplicity, method)
    return bo.BondOrbitals(text, method, int(charge), list(symbols)), "single point"


def _orbital_label(atoms: list, spin: str, symbols: list) -> str:
    """An orbital as mepd web names it (Viewer3D.js bondLabel): "O4 lone pair", "C1–C2", "C1–H5–O3 (3c)"."""
    if not atoms:
        return "?"
    names = [f"{symbols[a]}{a + 1}" for a, _ in sorted(atoms, key=lambda x: x[0])]
    sp = f" {spin}" if spin in ("α", "β") else ""
    if len(names) == 1:
        return f"{names[0]} {'radical' if spin == 'single' else 'lone pair'}{sp}"
    return "–".join(names) + (f" ({len(names)}c)" if len(names) > 2 else "") + (" (1e)" if spin == "single" else "") + sp


def _path_label(o: dict, symbols: list) -> str:
    """A followed orbital as mepd web names it (Viewer3D.js pathLabel): "C1–C2 → C1–C6"."""
    a = _orbital_label(o["start"], o["spin"], symbols)
    b = _orbital_label(o["end"], o["spin"], symbols)
    return f"{a} → {b}" if a != b else f"{a} (polarizes)"


def _length(centres: list) -> Optional[float]:
    known = [c for c in centres if c is not None]
    return float(np.linalg.norm(np.subtract(known[-1], known[0]))) if len(known) >= 2 else None


def _orbital_paths(output: Path, step: _Step, charge: int, multiplicity: int, method: Optional[str],
                   colors: list, say: Callable[[str], None], what: str) -> dict:
    """Bond orbitals of up to MAX_FRAMES IRC frames (spread along the path, ends and TS kept), followed
    from the reactant end (mepd.bond_orbitals.follow, as /api/bond-orbitals/path does)."""
    from mepd import bond_orbitals as bo
    from mepd.orbital_path import pick_frames

    picked = pick_frames(step.frames, MAX_FRAMES, step.ts_index)
    say(f"orbitals for {what} ({len(picked)} frames)")
    sources = []

    def one(i):
        try:
            B, src = _frame_orbitals(output, step.symbols, step.frames[i], charge, multiplicity, method)
            sources.append(src)
            return B
        except Exception as exc:
            log.info("no bond orbitals at frame %d of %s: %s", i, step.folder, exc)
            return None

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        built = list(pool.map(one, picked))
    if not any(built):
        raise RuntimeError("no frame of this IRC has orbitals (none kept by the run, and no single point ran)")
    F = bo.follow(built)
    arrows = []
    for k, t in enumerate(F["active"][:MAX_ARROWS]):
        o = F["orbitals"][t]
        arrows.append({"id": t, "name": _path_label(o, step.symbols), "color": colors[k % len(colors)],
                       "start": o["start"], "end": o["end"], "centre": o["centre"], "moved": o["moved"],
                       "max_moved": o["max_moved"], "matched": o["matched"], "length": _length(o["centre"]),
                       "polarizes": _orbital_label(o["start"], o["spin"], step.symbols)
                       == _orbital_label(o["end"], o["spin"], step.symbols)})
    return {"picked": picked, "arrows": arrows, "n_active": len(F["active"]), "n_orbitals": len(F["orbitals"]),
            "failed": [picked[i] for i, b in enumerate(built) if b is None],
            "kept": sources.count("kept"), "single_points": sources.count("single point")}


# ------------------------------------------------------------------ 2D curly arrows

def _arrows_2d_svg(symbols: list, coords: np.ndarray, charge: int, formed: list, broken: list, arrows: list,
                   width: int = 420, height: int = 300) -> str:
    """The reactant end in 2D, laid out as if the forming bonds were there (their ends sit together, a
    [3,3] shift as a six-membered ring), with each changing bond orbital as a curly arrow: tail where the
    electron pair sits at the first frame (a bond's midpoint, or just off an atom for a lone pair), head
    where it sits at the last. Atoms keep the 3D structure's numbers (as notes)."""
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem, rdDetermineBonds
    from rdkit.Chem.Draw import rdMolDraw2D

    with rdBase.BlockLogs():
        mol = Chem.MolFromXYZBlock(_xyz_text(symbols, coords))
        try:
            m2 = Chem.Mol(mol)
            rdDetermineBonds.DetermineBonds(m2, charge=charge)
            mol = m2
        except Exception:
            rdDetermineBonds.DetermineConnectivity(mol, charge=charge)
            for a in mol.GetAtoms():
                a.SetNoImplicit(True)
        for a in mol.GetAtoms():
            a.SetIntProp("orig", a.GetIdx())
        sites = {a for ar in arrows for a, _ in ar["start"] + ar["end"]} | {a for p in formed + broken for a in p}
        rw = Chem.RWMol(mol)
        for a in sorted((a for a in mol.GetAtoms() if a.GetAtomicNum() == 1 and a.GetIdx() not in sites
                         and a.GetDegree() == 1 and a.GetNeighbors()[0].GetAtomicNum() != 1),
                        key=lambda a: -a.GetIdx()):
            rw.RemoveAtom(a.GetIdx())
        m = rw.GetMol()
        idx = {a.GetIntProp("orig"): a.GetIdx() for a in m.GetAtoms()}
        tmp = Chem.RWMol(m)
        for i, j in formed:
            if i in idx and j in idx and tmp.GetBondBetweenAtoms(idx[i], idx[j]) is None:
                tmp.AddBond(idx[i], idx[j], Chem.BondType.SINGLE)
        t = tmp.GetMol()
        t.UpdatePropertyCache(False)
        Chem.GetSymmSSSR(t)
        AllChem.Compute2DCoords(t)
        conf = t.GetConformer()
        m.RemoveAllConformers()
        c2 = Chem.Conformer(m.GetNumAtoms())
        for k in range(m.GetNumAtoms()):
            c2.SetAtomPosition(k, conf.GetAtomPosition(k))
        m.AddConformer(c2, assignId=True)
        for a in m.GetAtoms():
            a.SetNoImplicit(True)
        m.UpdatePropertyCache(False)
        draw = rdMolDraw2D.MolDraw2DSVG(width, height)
        opts = draw.drawOptions()
        opts.clearBackground = False
        opts.padding = 0.2
        opts.bondLineWidth = 2
        draw.DrawMolecule(m)
        draw.FinishDrawing()
        svg = draw.GetDrawingText().replace("<?xml version='1.0' encoding='iso-8859-1'?>\n", "")
        P = {o: np.array([draw.GetDrawCoords(k).x, draw.GetDrawCoords(k).y]) for o, k in idx.items()}

    lens = [np.linalg.norm(P[m.GetAtomWithIdx(b.GetBeginAtomIdx()).GetIntProp("orig")]
                           - P[m.GetAtomWithIdx(b.GetEndAtomIdx()).GetIntProp("orig")]) for b in m.GetBonds()]
    L = float(np.median(lens)) if lens else 40.0
    L = min(L, 55.0)             # offsets, heads and labels in screen units, however large the drawing scales
    allp = np.array(list(P.values()))
    centre = allp.mean(axis=0)
    neighbors = {o: [] for o in idx}
    for b in m.GetBonds():
        u, v = (m.GetAtomWithIdx(b.GetBeginAtomIdx()).GetIntProp("orig"),
                m.GetAtomWithIdx(b.GetEndAtomIdx()).GetIntProp("orig"))
        neighbors[u].append(v)
        neighbors[v].append(u)

    def away_from_bonds(a: int) -> np.ndarray:
        away = P[a] - (np.mean([P[n] for n in neighbors[a]], axis=0) if neighbors[a] else centre)
        n = np.linalg.norm(away)
        return away / n if n > 1e-6 else np.array([0.0, -1.0])

    lone_uses: dict = {}

    def rot(v, deg):
        c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1]])

    def point(atoms: list) -> np.ndarray:
        atoms = [(a, w) for a, w in atoms if a in P]
        if not atoms:
            return centre
        if len(atoms) == 1:          # a lone pair: just off its atom, away from its bonds (several: fanned out)
            a = atoms[0][0]
            k = lone_uses.get(a, 0)
            lone_uses[a] = k + 1
            return P[a] + 0.45 * L * rot(away_from_bonds(a), (0, 38, -38, 76, -76)[k % 5])
        if len(atoms) == 2:
            return (P[atoms[0][0]] + P[atoms[1][0]]) / 2
        w = np.array([x for _, x in atoms])
        return (np.array([P[a] for a, _ in atoms]) * w[:, None]).sum(axis=0) / w.sum()

    def bez(p0, c, p2, n=24):
        s = np.linspace(0, 1, n)[:, None]
        return (1 - s) ** 2 * p0 + 2 * (1 - s) * s * c + s ** 2 * p2

    drawn_pts = []
    parts = []
    for ar in arrows:
        p0, p2 = point(ar["start"]), point(ar["end"])
        if ar["polarizes"] or np.linalg.norm(p2 - p0) < 0.12 * L:
            # the pair shifts within its bond toward the atom that gains a share of it
            s0 = {a: w for a, w in ar["start"]}
            gain = max(ar["end"], key=lambda x: x[1] - s0.get(x[0], 0.0))[0]
            if gain in P:
                p2 = p0 + 0.38 * (P[gain] - p0)
        d = p2 - p0
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            continue
        nrm = np.array([-d[1], d[0]]) / dist
        best = None
        for h in (0.45, 0.65, 0.3):
            for sgn in (1, -1):
                c = (p0 + p2) / 2 + sgn * nrm * max(h * dist, 0.32 * L)
                pts = bez(p0, c, p2)[2:-2]
                others = np.vstack([allp] + drawn_pts) if drawn_pts else allp
                clear = float(np.min(np.linalg.norm(pts[:, None, :] - others[None, :, :], axis=2)))
                # prefer the side away from the molecule's centre when equally clear
                score = clear + 0.05 * float(np.linalg.norm(c - centre))
                if best is None or score > best[0]:
                    best = (score, c)
        c = best[1]
        pts = bez(p0, c, p2)
        drawn_pts.append(pts)
        # arrowhead: a filled triangle along the curve's last tangent (no <marker>: ids would clash between SVGs)
        tang = p2 - c
        tang = tang / (np.linalg.norm(tang) or 1.0)
        side = np.array([-tang[1], tang[0]])
        hl, hw = 0.26 * L, 0.11 * L
        base = p2 - hl * tang
        tip = p2
        stem_end = p2 - 0.8 * hl * tang
        col = ar["color"]
        title = _e(ar["name"])
        parts.append(
            f'<g class="arrow2d"><title>{title}</title>'
            f'<path d="M{p0[0]:.1f},{p0[1]:.1f} Q{c[0]:.1f},{c[1]:.1f} {stem_end[0]:.1f},{stem_end[1]:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="2.4" stroke-linecap="round"/>'
            f'<polygon points="{tip[0]:.1f},{tip[1]:.1f} {base[0] + hw * side[0]:.1f},{base[1] + hw * side[1]:.1f} '
            f'{base[0] - hw * side[0]:.1f},{base[1] - hw * side[1]:.1f}" fill="{col}"/>'
            f'<circle cx="{p0[0]:.1f}" cy="{p0[1]:.1f}" r="2.6" fill="{col}"/></g>')
    # Atom numbers (as in the xyz files), each on the side of its atom clearest of bonds and arrows.
    busy = np.vstack([allp] + drawn_pts) if drawn_pts else allp
    for o, p in P.items():
        best = None
        for deg in range(0, 360, 30):
            d = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
            q = p + 0.36 * L * d
            others = [busy[np.linalg.norm(busy - p, axis=1) > 1e-6]]
            for n in neighbors[o]:     # points along each bond
                others.append(p + np.linspace(0.2, 0.8, 4)[:, None] * (P[n] - p))
            clear = float(np.min(np.linalg.norm(np.vstack(others) - q, axis=1))) if others else 1e9
            if best is None or clear > best[0] + 1e-6:
                best = (clear, q)
        q = best[1]
        parts.append(f'<text x="{q[0]:.1f}" y="{q[1] + 4:.1f}" text-anchor="middle" font-size="12" '
                     f'font-family="system-ui, sans-serif" fill="#77736c">{o + 1}</text>')
    svg = svg.replace("</svg>", "".join(parts) + "</svg>")
    return svg.replace("<svg ", '<svg role="img" aria-label="Curly arrows on the reactant end of the IRC" ', 1)


# ------------------------------------------------------------------ static plots (SVG)

_INK = 'fill="currentColor"'


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw)
    start = math.ceil(lo / step) * step
    return [round(start + k * step, 6) for k in range(int((hi - start) / step) + 1)]


def _strip_svg(pools: list, width: int = 640) -> str:
    """Each end's conformer energies (kcal/mol above that end's lowest) as dots on one shared axis."""
    rows = [p for p in pools if p is not None and p.energies is not None]
    if not rows:
        return ""
    rel = [(p, (p.energies - p.energies.min()) * KCAL) for p in rows]
    hi = max(float(r.max()) for _, r in rel)
    ticks = _ticks(0.0, max(hi, 1.0))
    if ticks[-1] < hi:
        ticks.append(round(ticks[-1] + (ticks[1] - ticks[0] if len(ticks) > 1 else 1.0), 6))
    x0, x1 = 70, width - 20
    top = max(ticks)
    x = lambda v: x0 + (x1 - x0) * v / top
    rh = 34
    height = 22 + rh * len(rel) + 30
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
           f'aria-label="Conformer energies per end, kcal/mol above each end\'s lowest" font-family="system-ui, sans-serif" '
           f'font-size="11">']
    yb = 22 + rh * len(rel)
    for t in ticks:
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="14" y2="{yb}" stroke="currentColor" stroke-opacity="0.12"/>'
                   f'<text x="{x(t):.1f}" y="{yb + 14}" text-anchor="middle" {_INK} fill-opacity="0.7">{t:g}</text>')
    out.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{yb + 28}" text-anchor="middle" {_INK} fill-opacity="0.7">'
               f'kcal/mol above the lowest conformer of that end</text>')
    for r, (p, vals) in enumerate(rel):
        y = 22 + rh * r + rh / 2
        out.append(f'<text x="{x0 - 10}" y="{y + 4:.1f}" text-anchor="end" {_INK}>{p.side}</text>')
        for k, v in enumerate(vals):
            out.append(f'<circle class="conf-dot" data-side="{p.side}" data-k="{k}" cx="{x(float(v)):.1f}" cy="{y:.1f}" r="5" '
                       f'fill="#2a78d6" fill-opacity="0.55" stroke="#2a78d6" stroke-width="1"><title>{p.side} conformer '
                       f'{k + 1}: +{float(v):.2f} kcal/mol</title></circle>')
    out.append("</svg>")
    return "".join(out)


def _profile_svg(step: _Step, ref: float, picked: Optional[list], uid: str, width: int = 600, height: int = 150) -> str:
    """The IRC's energy (kcal/mol from the lowest start conformer) along the frames, reactant end left;
    a marker the page's slider moves."""
    E = (step.energies - ref) * KCAL
    n = len(E)
    lo, hi = float(E.min()), float(E.max())
    ticks = _ticks(lo, hi, 4)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
    x0, x1, y0, y1 = 48, width - 10, 24, height - 28
    x = lambda i: x0 + (x1 - x0) * i / max(1, n - 1)
    y = lambda v: y1 - (y1 - y0) * (v - lo) / ((hi - lo) or 1)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
           f'aria-label="IRC energy profile, kcal/mol from the lowest start conformer" font-family="system-ui, sans-serif" font-size="11">']
    for t in ticks:
        out.append(f'<line x1="{x0}" x2="{x1}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="currentColor" stroke-opacity="0.1"/>'
                   f'<text x="{x0 - 6}" y="{y(t) + 4:.1f}" text-anchor="end" {_INK} fill-opacity="0.7">{t:g}</text>')
    pts = " ".join(f"{x(i):.1f},{y(float(v)):.1f}" for i, v in enumerate(E))
    out.append(f'<polyline points="{pts}" fill="none" stroke="currentColor" stroke-width="2"/>')
    ti = step.ts_index
    if ti is not None:
        out.append(f'<circle cx="{x(ti):.1f}" cy="{y(float(E[ti])):.1f}" r="4" fill="currentColor"><title>TS: '
                   f'{float(E[ti]):+.1f} kcal/mol</title></circle>'
                   f'<text x="{x(ti):.1f}" y="{y(float(E[ti])) - 8:.1f}" text-anchor="middle" {_INK} font-weight="600">'
                   f'TS {float(E[ti]):+.1f}</text>')
    out.append(f'<text x="{x0}" y="{height - 8}" {_INK} fill-opacity="0.7">reactant end</text>'
               f'<text x="{x1}" y="{height - 8}" text-anchor="end" {_INK} fill-opacity="0.7">product end</text>'
               f'<text x="{(x0 + x1) / 2:.1f}" y="{height - 8}" text-anchor="middle" {_INK} fill-opacity="0.7">IRC frame</text>')
    start = picked[0] if picked else 0
    out.append(f'<line class="frame-mark" id="{uid}-emark" x1="{x(start):.1f}" x2="{x(start):.1f}" y1="{y0}" y2="{y1}" '
               f'stroke="#c2410c" stroke-width="1.5" data-x0="{x0}" data-x1="{x1}" data-n="{n}"/>')
    out.append("</svg>")
    return "".join(out)


def _moved_svg(step: _Step, orb: dict, uid: str, width: int = 600, height: int = 130) -> str:
    """How much of each changing orbital has moved to other atoms, frame by frame (mepd web's "orbital change
    along the path" plot), on the same frame axis as the energy profile."""
    n = len(step.frames)
    picked = orb["picked"]
    top = max([0.5] + [a["max_moved"] for a in orb["arrows"]])
    top = math.ceil(top * 10) / 10
    x0, x1, y0, y1 = 48, width - 10, 16, height - 28
    x = lambda i: x0 + (x1 - x0) * i / max(1, n - 1)
    y = lambda v: y1 - (y1 - y0) * v / top
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
           f'aria-label="Share of each changing orbital moved to other atoms along the IRC" font-family="system-ui, sans-serif" font-size="11">']
    for t in _ticks(0, top, 4):
        out.append(f'<line x1="{x0}" x2="{x1}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="currentColor" stroke-opacity="0.1"/>'
                   f'<text x="{x0 - 6}" y="{y(t) + 4:.1f}" text-anchor="end" {_INK} fill-opacity="0.7">{round(t * 100):d} %</text>')
    ti = step.ts_index
    if ti is not None:
        out.append(f'<line x1="{x(ti):.1f}" x2="{x(ti):.1f}" y1="{y0}" y2="{y1}" stroke="currentColor" stroke-opacity="0.35" '
                   f'stroke-dasharray="3 3"/><text x="{x(ti):.1f}" y="{y0 + 2}" text-anchor="middle" {_INK} '
                   f'fill-opacity="0.6" dy="-1">TS</text>')
    for a in orb["arrows"]:
        pts = " ".join(f"{x(picked[k]):.1f},{y(v):.1f}" for k, v in enumerate(a["moved"]) if v is not None)
        out.append(f'<polyline points="{pts}" fill="none" stroke="{a["color"]}" stroke-width="2"><title>{_e(a["name"])}: '
                   f'{round(a["max_moved"] * 100)} % moved in all</title></polyline>')
    out.append(f'<text x="{x0}" y="{height - 8}" {_INK} fill-opacity="0.7">reactant end</text>'
               f'<text x="{x1}" y="{height - 8}" text-anchor="end" {_INK} fill-opacity="0.7">product end</text>'
               f'<text x="{(x0 + x1) / 2:.1f}" y="{height - 8}" text-anchor="middle" {_INK} fill-opacity="0.7">IRC frame</text>')
    out.append(f'<line class="frame-mark" id="{uid}-mmark" x1="{x(picked[0]):.1f}" x2="{x(picked[0]):.1f}" y1="{y0}" y2="{y1}" '
               f'stroke="#c2410c" stroke-width="1.5" data-x0="{x0}" data-x1="{x1}" data-n="{n}"/>')
    out.append("</svg>")
    return "".join(out)


def _swatch(color: str) -> str:
    return (f'<svg class="sw2" width="22" height="10" viewBox="0 0 22 10" aria-hidden="true"><line x1="1" y1="5" x2="14" '
            f'y2="5" stroke="{color}" stroke-width="2.4"/><path d="M13 1 L21 5 L13 9 Z" fill="{color}"/></svg>')


# ------------------------------------------------------------------ the page

_CSS = """
:root{--bg:#fbfaf7;--card:#fff;--ink:#1c1b19;--muted:#6b6862;--line:#e6e2da;--accent:#c2410c;--chip:#f3f0ea;
  color-scheme:light;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
@media (prefers-color-scheme:dark){:root{--bg:#161514;--card:#1f1e1c;--ink:#ece9e3;--muted:#a19d95;--line:#33312d;
  --accent:#fb923c;--chip:#2a2825;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink)}
main{max-width:1040px;margin:0 auto;padding:22px 18px 36px}
h1{font-size:1.4rem;margin:0 0 4px;line-height:1.3}
h2{font-size:1.05rem;margin:30px 0 8px;padding-top:6px;border-top:1px solid var(--line)}
h3{font-size:.95rem;margin:18px 0 6px}
p{margin:6px 0}.meta,.note{color:var(--muted);font-size:.85rem}.note{font-size:.8rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:8px 0}
.eq{display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px;margin:12px 0}
.sp{display:flex;flex-direction:column;align-items:center}.sp .img{background:#fff;border-radius:8px;padding:2px 6px}
.sp .img svg{display:block;width:180px;height:auto}.sp .nm{font-size:.8rem;font-family:ui-monospace,Menlo,monospace;color:var(--muted)}
.op{font-size:1.6rem;color:var(--muted)}
.stats{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}.stat{flex:1 1 150px;background:var(--card);
  border:1px solid var(--line);border-radius:10px;padding:8px 12px}.stat b{display:block;font-size:1.3rem;
  font-variant-numeric:tabular-nums}.stat span{font-size:.78rem;color:var(--muted)}
.plot{color:var(--ink)}.plot svg{display:block;width:100%;height:auto}
.diagram svg{max-width:760px;margin:0 auto}.strip svg{max-width:680px;margin:0 auto}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.85rem}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}th.num,td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
table.chan tr.main td{border-bottom:none;padding-bottom:1px}table.chan tr.sub td{padding-top:0}
td.nm{white-space:nowrap}code,.mono{font-family:ui-monospace,Menlo,monospace;font-size:.8rem}
.sw{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.badge{font-size:.7rem;background:var(--chip);border-radius:99px;padding:1px 7px;color:var(--muted)}
.grid2{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px}
@media (max-width:820px){.grid2{grid-template-columns:1fr}}
.confview{max-width:640px;margin:8px auto 0}.viewer{position:relative;width:100%;height:320px;border-radius:8px;overflow:hidden;background:var(--chip)}
.bar{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin-top:8px}.bar input[type=range]{flex:1;min-width:120px}
button,select{font:inherit;font-size:.85rem;border:1px solid var(--line);background:var(--card);color:var(--ink);
  border-radius:7px;padding:3px 10px;cursor:pointer}
button.on{background:var(--ink);color:var(--bg);border-color:var(--ink)}
.legend{list-style:none;padding:0;margin:6px 0;font-size:.85rem}.legend li{margin:2px 0}
.legend .sw2{vertical-align:middle;margin-right:6px}.mol2d{background:#fff;border-radius:8px;color:#1c1b19}
.mol2d svg{display:block;width:100%;max-width:440px;height:auto;margin:0 auto}
.missing{color:var(--muted);font-style:italic}dl.files dt{font-family:ui-monospace,Menlo,monospace;font-size:.82rem;margin-top:6px}
dl.files dd{margin:0 0 0 18px;font-size:.85rem;color:var(--muted)}footer{margin-top:28px;font-size:.75rem;color:var(--muted)}
.term{font-weight:600}
@media print{body{background:#fff}main{max-width:none;padding:0}.bar,.noprint{display:none!important}
  .card,section.ch{break-inside:avoid}.viewer{height:260px}.viewer:empty{display:none}h2{break-after:avoid}}
"""

_JS = r"""
(function(){
const D = JSON.parse(document.getElementById('data').textContent);
const have3d = typeof $3Dmol !== 'undefined';
if (!have3d) document.querySelectorAll('.viewer').forEach((el) => { el.outerHTML = '<p class="note">The 3D viewer did not load in this browser.</p>'; });
const pending = new Set();
function lazily(el, start){
  if (!el) return;
  if (!('IntersectionObserver' in window)) { start(); return; }
  let done = false;
  const go = () => { if (done) return; done = true; io.disconnect(); pending.delete(go); start(); };
  const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) go(); }, {rootMargin:'300px'});
  pending.add(go);
  io.observe(el);
}
// Printing: every viewer drawn, not only those scrolled to.
window.addEventListener('beforeprint', () => { [...pending].forEach((go) => go()); });
const style = {stick:{radius:0.14}, sphere:{scale:0.25}};
// Conformers: one viewer, a side selector, previous / next, and the dots of the strip plot.
const C = D.conformers;
const cv = document.getElementById('conf-viewer');
if (have3d && cv && C) lazily(cv, () => {
  const v = $3Dmol.createViewer(cv, {backgroundAlpha:0});
  const label = document.getElementById('conf-label');
  let side = Object.keys(C)[0], k = C[side].lowest || 0;
  function show(refit){
    const p = C[side]; if (!p || !p.xyz.length) return;
    k = (k + p.xyz.length) % p.xyz.length;
    v.removeAllModels(); v.addModel(p.xyz[k], 'xyz'); v.setStyle({}, style);
    if (refit) v.zoomTo(); v.render();
    const e = p.kcal[k];
    label.textContent = `${side} conformer ${k + 1} of ${p.total}` + (e != null ? ` · +${e.toFixed(2)} kcal/mol` : '');
    document.querySelectorAll('.conf-side').forEach((b) => b.classList.toggle('on', b.dataset.side === side));
    document.querySelectorAll('.conf-dot').forEach((c) => c.setAttribute('fill-opacity', c.dataset.side === side && +c.dataset.k === k ? '1' : '0.35'));
  }
  document.querySelectorAll('.conf-side').forEach((b) => { b.onclick = () => { side = b.dataset.side; k = C[side].lowest || 0; show(true); }; });
  document.getElementById('conf-prev').onclick = () => { k -= 1; show(false); };
  document.getElementById('conf-next').onclick = () => { k += 1; show(false); };
  document.querySelectorAll('.conf-dot').forEach((c) => { c.style.cursor = 'pointer'; c.onclick = () => {
    if (C[c.dataset.side] && +c.dataset.k < C[c.dataset.side].xyz.length) { side = c.dataset.side; k = +c.dataset.k; show(true); } }; });
  new ResizeObserver(() => { v.resize(); v.render(); }).observe(cv);
  show(true);
});
// Channels: the IRC frame by frame, the arrows (paths of the changing orbitals' centres) over it.
for (const S of D.steps) {
  const el = document.getElementById(S.uid + '-viewer');
  if (!have3d || !el) continue;
  lazily(el, () => {
    const v = $3Dmol.createViewer(el, {backgroundAlpha:0});
    const slider = document.getElementById(S.uid + '-slider'), label = document.getElementById(S.uid + '-label');
    const play = document.getElementById(S.uid + '-play'), arrowsBox = document.getElementById(S.uid + '-arrows');
    const marks = ['emark', 'mmark'].map((m) => document.getElementById(S.uid + '-' + m)).filter(Boolean);
    let k = S.ts_pos, timer = null, shapes = [];
    slider.max = S.xyz.length - 1;
    function arrows(){
      shapes.forEach((s) => { try { v.removeShape(s); } catch (e) {} }); shapes = [];
      if (!arrowsBox || !arrowsBox.checked) return;
      for (const a of S.arrows) {
        const pts = [];
        for (const c of a.centre) { if (!c) continue; const p = {x:c[0], y:c[1], z:c[2]}, q = pts[pts.length - 1];
          if (!q || Math.hypot(p.x - q.x, p.y - q.y, p.z - q.z) >= 0.08) pts.push(p); }
        const end = a.centre.filter(Boolean).pop(), last = pts[pts.length - 1];
        if (end && last && (end[0] !== last.x || end[1] !== last.y || end[2] !== last.z)) {
          if (pts.length > 1 && Math.hypot(end[0] - last.x, end[1] - last.y, end[2] - last.z) < 0.04) pts.pop();
          pts.push({x:end[0], y:end[1], z:end[2]}); }
        if (pts.length < 2) continue;
        if (pts.length === 2) pts.splice(1, 0, {x:(pts[0].x + pts[1].x) / 2, y:(pts[0].y + pts[1].y) / 2, z:(pts[0].z + pts[1].z) / 2});
        try {
          shapes.push(v.addCurve({points:pts, radius:0.05, color:a.color, toArrow:true, smooth:4}));
          const at = a.centre[k];
          if (at) shapes.push(v.addSphere({center:{x:at[0], y:at[1], z:at[2]}, radius:0.11, color:a.color}));
        } catch (e) { /* a degenerate curve */ }
      }
    }
    function draw(refit){
      v.removeAllModels(); v.addModel(S.xyz[k], 'xyz'); v.setStyle({}, style); arrows();
      if (refit) { v.zoomTo(); v.zoom(1.35); } v.render();
      slider.value = k;
      const e = S.kcal[k];
      label.textContent = `IRC frame ${S.frame[k] + 1} of ${S.n_frames}` + (e != null ? ` · ${e >= 0 ? '+' : ''}${e.toFixed(1)} kcal/mol` : '') + (k === S.ts_pos ? ' · TS' : '');
      for (const m of marks) { const x0 = +m.dataset.x0, x1 = +m.dataset.x1, n = +m.dataset.n;
        const x = (x0 + (x1 - x0) * S.frame[k] / Math.max(1, n - 1)).toFixed(1); m.setAttribute('x1', x); m.setAttribute('x2', x); }
    }
    function stop(){ clearInterval(timer); timer = null; play.textContent = 'Play'; }
    slider.oninput = () => { stop(); k = +slider.value; draw(false); };
    play.onclick = () => { if (timer) { stop(); return; } play.textContent = 'Pause';
      timer = setInterval(() => { k = (k + 1) % S.xyz.length; draw(false); }, 110); };
    document.getElementById(S.uid + '-ts').onclick = () => { stop(); k = S.ts_pos; draw(false); };
    if (arrowsBox) arrowsBox.onchange = () => draw(false);
    new ResizeObserver(() => { v.resize(); v.render(); }).observe(el);
    draw(true);
  });
}
})();
"""


def _hues() -> list:
    from mepd.web.reaction_export import _HUES_LIGHT

    return list(_HUES_LIGHT)


def _depict(symbols: list, coords: np.ndarray, charge: int, multiplicity: int) -> tuple[Optional[str], Optional[str]]:
    """(SMILES perceived from the geometry, its 2D depiction)."""
    from mepd.web.chem import depict_svg
    from mepd.web.reaction_export import _smiles_of

    smiles = _smiles_of(_xyz_text(symbols, coords), charge, multiplicity)
    return smiles, (depict_svg(smiles, 200, 140) if smiles else None)


def _kcal(v: Optional[float], sign: bool = True, digits: int = 1) -> str:
    if v is None:
        return "—"
    return f"{v:+.{digits}f}".replace("-", "−") if sign else f"{v:.{digits}f}"


def _section(title: str, anchor: str, build: Callable[[], str]) -> str:
    try:
        body = build()
    except Exception as exc:          # one plain sentence; the rest of the report is still written
        log.warning("report section %r failed: %s", title, exc, exc_info=True)
        body = f'<p class="missing">This section could not be built ({_e(type(exc).__name__)}: {_e(str(exc)[:200])}).</p>'
    return f'<section id="{anchor}"><h2>{_e(title)}</h2>{body}</section>'


def write_report(output: Path, *, charge: int | None = None, multiplicity: int | None = None,
                 progress: Callable[[str], None] | None = None) -> Path:
    """Write <output>/report.html for a finished channel search and return its path."""
    t0 = time.time()
    output = Path(output)
    if not output.is_dir() or not any((output / n).exists() for n in ("stats.json", "conformers", "channels",
                                                                      "pair_mechanisms.json")):
        raise ChannelsReportError(f"{output} is not the output folder of a channel search (no stats.json, "
                                  f"conformers/ or channels/ in it)")

    def say(msg: str) -> None:
        log.info(msg)
        if progress is not None:
            try:
                progress(msg)
            except Exception:
                pass

    say("reading the channel search")
    charge, multiplicity = _charge_multiplicity(output, charge, multiplicity)
    stats = _json_file(output / "stats.json") or {}
    prov = _json_file(output / "provenance.json") or {}
    index = _orbital_index(output)
    level, orb_method = _level(prov, index)
    pools, pool_errors = {}, {}
    for side in ("start", "end"):
        try:
            pools[side] = _read_pool(output, side)
        except Exception as exc:
            log.warning("could not read the %s conformers: %s", side, exc)
            pools[side], pool_errors[side] = None, f"{type(exc).__name__}: {exc}"[:200]
    ref = float(pools["start"].energies.min()) if pools["start"] and pools["start"].energies is not None else None
    end_ref = float(pools["end"].energies.min()) if pools["end"] and pools["end"].energies is not None else None
    start_low = int(np.argmin(pools["start"].energies)) if ref is not None else 0
    end_low = int(np.argmin(pools["end"].energies)) if end_ref is not None else 0
    try:
        start_graph = _bonds(pools["start"].symbols, pools["start"].frames[start_low], charge) if pools["start"] else None
    except Exception as exc:
        log.warning("no bond graph for the start: %s", exc)
        start_graph = None
    routes = _read_routes(output, start_graph, charge)
    rel = lambda e: None if e is None or ref is None else (e - ref) * KCAL
    hues = _hues()

    # Which steps are drawn in full, and their orbitals.
    detail: list[tuple[_Route, int, _Step]] = []
    for r in routes:
        if r.kind == "offtarget":
            continue
        for n, s in enumerate(r.steps):
            if len(s.frames) >= 2:
                detail.append((r, n, s))
    skipped_detail = max(0, len(detail) - MAX_DETAIL)
    detail = detail[:MAX_DETAIL]
    for r, n, s in detail:
        what = r.name.lower() + (f" step {n + 1}" if len(r.steps) > 1 else "")
        try:
            s.orbitals = _orbital_paths(output, s, charge, multiplicity, orb_method, hues, say, what)
        except Exception as exc:
            log.warning("no bond orbitals for %s: %s", s.folder, exc)
            s.orbital_error = str(exc)
    say("writing the report")

    # ---------------- header
    def header() -> str:
        sides = []
        for side in ("start", "end"):
            p = pools[side]
            if p is None:
                continue
            k = start_low if side == "start" else end_low
            smiles, svg = _depict(p.symbols, p.frames[k], charge, multiplicity)
            img = svg or f'<span class="mono">{_e(smiles or side)}</span>'
            sides.append(f'<div class="sp"><div class="img">{img}</div><div class="nm">{_e(smiles or "")}</div></div>')
        return '<span class="op">→</span>'.join(sides)

    start_smiles = end_smiles = None
    try:
        if pools["start"]:
            start_smiles = _depict(pools["start"].symbols, pools["start"].frames[start_low], charge, multiplicity)[0]
        if pools["end"]:
            end_smiles = _depict(pools["end"].symbols, pools["end"].frames[end_low], charge, multiplicity)[0]
    except Exception:
        pass
    title = f"{start_smiles or 'start'} → {end_smiles or 'end'}"
    direct = [r for r in routes if r.kind == "direct"]
    multi = [r for r in routes if r.kind == "multistep"]
    offt = [r for r in routes if r.kind == "offtarget"]
    reach = [r for r in direct + multi if r.ts_energy is not None]
    lowest = min(reach, key=lambda r: r.ts_energy) if reach else None

    def head_block() -> str:
        m = prov.get("mepd") or {}
        version = m.get("version") or _installed_version()
        commit = f" ({m['commit'][:8]}{', modified' if m.get('dirty') else ''})" if m.get("commit") else ""
        when = (prov.get("finished") or prov.get("started") or "").replace("T", " ").split("+")[0]
        wall = prov.get("wall_s") if prov.get("wall_s") is not None else stats.get("total_seconds")
        workers = stats.get("workers")
        meta = [f"Level of theory: <b>{_e(level)}</b>", f"mepd {_e(version)}{_e(commit)}"]
        if when:
            meta.append(f"run finished {_e(when)} UTC")
        if wall is not None:
            meta.append(f"wall time {float(wall):.0f} s")
        if workers:
            meta.append(f"{int(workers)} worker processes" + (f" on {_e(prov['host'])}" if prov.get("host") else ""))
        cs = stats.get("conformers") or {}
        bits = []
        for side in ("start", "end"):
            c = cs.get(side) or {}
            if c:
                bits.append(f"{c.get('n_generated', '?')} {side} conformers generated, {c.get('n_final', c.get('n_kept', '?'))} kept")
        search = []
        if bits:
            search.append("; ".join(bits))
        if stats.get("n_pairs") is not None:
            search.append(f"{stats['n_pairs']} start–end conformer pairs compared")
        if stats.get("n_mechanisms") is not None:
            search.append(f"{stats['n_mechanisms']} distinct bond changes (mechanisms) among them")
        if stats.get("n_path_searches") is not None:
            search.append(f"{stats['n_path_searches']} path searches run")
        sentence = ("Searched: " + ", ".join(search) + ".") if search else \
            '<span class="missing">The search statistics (stats.json) are missing.</span>'
        tiles = []
        if lowest is not None and rel(lowest.ts_energy) is not None:
            tiles.append((_kcal(rel(lowest.ts_energy), False), f"lowest barrier, kcal/mol ({lowest.name})"))
        tiles.append((str(len(direct)), "direct channels"))
        if multi:
            tiles.append((str(len(multi)), "multistep routes"))
        if offt:
            tiles.append((str(len(offt)), "off-target exits"))
        if ref is not None and end_ref is not None:
            tiles.append((_kcal((end_ref - ref) * KCAL), "reaction energy ΔE, kcal/mol (lowest end − lowest start)"))
        argv = prov.get("argv")
        cmd = f'<p class="note">Command: <code>{_e(" ".join(argv))}</code></p>' if argv else ""
        return (f'<div class="eq">{header()}</div><p class="meta">{" · ".join(meta)}</p><p>{sentence}</p>'
                f'<div class="stats">{"".join(f"<div class=stat><b>{_e(v)}</b><span>{_e(t)}</span></div>" for v, t in tiles)}</div>'
                f'{cmd}{defs}<p class="note"><span class="term">Energies</span> are {_e(level)} electronic energies (no zero-point or '
                f'thermal corrections) in kcal/mol, measured from the lowest start conformer unless a label says otherwise.</p>')

    # ---------------- conformers
    def conformers() -> str:
        if not any(pools.values()):
            return '<p class="missing">No conformers were written (conformers/start.xyz and end.xyz are missing).</p>'
        cs = stats.get("conformers") or {}
        rows = []
        for side in ("start", "end"):
            c = cs.get(side) or {}
            p = pools[side]
            span = (p.energies.max() - p.energies.min()) * KCAL if p is not None and p.energies is not None else None
            merged = [c.get(k) for k in ("n_same_minimum", "n_complex_degenerate_merged", "n_mirror_images_merged")]
            merged = sum(x for x in merged if isinstance(x, int)) if any(isinstance(x, int) for x in merged) else None
            dash = lambda v: "—" if v is None else v
            rows.append(f'<tr><td>{side}</td><td class="num">{dash(c.get("n_generated"))}</td>'
                        f'<td class="num">{dash(c.get("n_distinct"))}</td><td class="num">{dash(c.get("n_minimized"))}</td>'
                        f'<td class="num">{dash(merged)}</td><td class="num">{len(p.frames) if p else "—"}</td>'
                        f'<td class="num">{_kcal(span, False) if span is not None else "—"}</td></tr>')
        table = ('<div class="tablewrap"><table><thead><tr><th>End</th><th class="num">generated</th>'
                 '<th class="num">distinct</th><th class="num">minimized</th><th class="num">merged</th>'
                 '<th class="num">searched</th><th class="num">energy span, kcal/mol</th></tr></thead><tbody>'
                 + "".join(rows) + "</tbody></table></div>"
                 '<p class="note">Generated: embedded geometries; distinct: left after removing duplicates; minimized: '
                 f'optimized at {_e(level)}; merged: dropped after minimization as the same minimum as another, the '
                 'same molecules placed differently, or a mirror image (mirror images are merged on one side only); '
                 'searched: the conformers in conformers/start.xyz and end.xyz (stats.json, conformers).</p>')
        strip = _strip_svg([pools["start"], pools["end"]])
        buttons = "".join(f'<button class="conf-side" data-side="{s}">{s}</button>' for s in ("start", "end") if pools[s])
        viewer = (f'<div class="viewer" id="conf-viewer"></div><div class="bar noprint">{buttons}'
                  f'<button id="conf-prev">◀</button><button id="conf-next">▶</button><span class="note" id="conf-label"></span></div>')
        n_p, n_all = stats.get("n_pairs"), stats.get("n_pairs_possible")
        pairs = (f" The search compared {n_p} of the {n_all} possible start–end pairs, so the channels it finds "
                 f"depend on these sets." if n_p is not None and n_all is not None else "")
        broken_pools = "".join(f'<p class="missing">The {k} conformers could not be read ({_e(v)}).</p>'
                               for k, v in pool_errors.items())
        return (f'<p><span class="term">Conformers</span> are the different 3D shapes each end takes by rotating about '
                f'single bonds.{pairs}</p>{broken_pools}<div class="card">{table}</div>'
                f'<div class="card"><div class="plot strip">{strip or "<p class=missing>No conformer energies were written.</p>"}</div>'
                f'<p class="note">Each dot is one kept conformer, {_e(level)}; click one to show it below.</p>'
                f'<div class="confview">{viewer}</div></div>')

    # ---------------- channels
    def channel_table() -> str:
        if not routes:
            return ('<p class="missing">The search found no channel: no path search between the start and end '
                    'conformers reached a transition state whose IRC joins the two ends.</p>')
        out = []
        reached = [r for r in direct + multi if r.ts_energy is not None]
        if reached and ref is not None:
            from mepd.web.reaction_export import (
                MAX_DIAGRAM_CHANNELS,
                energy_diagram_svg,
            )

            b = {"ladder": {"reactants": 0.0, "products": (end_ref - ref) * KCAL if end_ref is not None else None},
                 "reactants": [{"count": 1}], "products": [{"count": 1}],
                 "channels": [{"id": f"r{k}", "name": r.name, "verified": True, "ts_kcal": rel(r.ts_energy), "n": k + 1}
                              for k, r in enumerate(reached)],
                 "lowest": f"r{reached.index(lowest)}" if lowest in reached else None}
            names = ", ".join(f"ch {k + 1} = {r.name}" for k, r in enumerate(reached[:MAX_DIAGRAM_CHANNELS])
                              if r.name != f"Channel {k + 1}")
            out.append(f'<div class="card plot diagram">{energy_diagram_svg(b)}</div>'
                       f'<p class="note">Energy diagram, {_e(level)}, kcal/mol. Zero is the lowest start conformer; the '
                       f'product level is the lowest end conformer; each channel\'s level is its transition state (a '
                       f'multistep route: its highest one).{(" " + _e(names) + ".") if names else ""}</p>')
        rows = []
        for k, r in enumerate(direct + multi + offt):
            first, last = r.steps[0], r.steps[-1]
            pos = next((i for i, x in enumerate(reached) if x is r), None)
            hue = hues[pos] if pos is not None and pos < len(hues) else "transparent"
            sw = f'<span class="sw" style="background:{hue}"></span>'
            r_end = rel(first.energies[0]) if first.energies is not None else None
            p_end = rel(last.energies[-1]) if last.energies is not None else None
            if len(r.steps) > 1:
                broken = "<br>".join(f"{n + 1}: " + _e(", ".join(_bond_name(s.symbols, x) for x in s.broken) or "none")
                                     for n, s in enumerate(r.steps))
                formed = "<br>".join(f"{n + 1}: " + _e(", ".join(_bond_name(s.symbols, x) for x in s.formed) or "none")
                                     for n, s in enumerate(r.steps))
            else:
                broken = _e(", ".join(_bond_name(first.symbols, x) for x in first.broken) or "none")
                formed = _e(", ".join(_bond_name(first.symbols, x) for x in first.formed) or "none")
            kind = {"direct": "direct", "multistep": f"{len(r.steps)} step{'s' if len(r.steps) > 1 else ''}", "offtarget": "off-target"}[r.kind]
            tag = ' <span class="badge">lowest</span>' if r is lowest else ""
            link = f'<a href="#{_uid(r, 0)}">{_e(r.name)}</a>' if any(x is r for x, _, _ in detail) else _e(r.name)
            notes = []
            if r_end is not None:
                notes.append(f"IRC reactant end {_kcal(r_end)} kcal/mol")
            for n, st in enumerate(r.steps):
                if st.error:
                    notes.append(f"step {n + 1} could not be read ({_e(st.error)})" if len(r.steps) > 1
                                 else f"its files could not be read ({_e(st.error)})")
            if r.kind == "multistep" and r.species:
                notes.append("via " + " → ".join(f'<span class="mono">{_e(x)}</span>' for x in r.species))
            if r.kind == "offtarget" and first.connects:
                notes.append(f'<span class="mono">{_e(first.connects)}</span>')
            if r.kind != "offtarget" and not all(s.oriented for s in r.steps):
                notes.append("its IRC ends are equally far from the side it starts from; shown as written")
            notes.append(f'<span class="mono">{_e(str(r.folder.relative_to(output)))}/</span>')
            rows.append(f'<tr class="main"><td class="nm">{sw}{link}{tag}</td><td>{kind}</td>'
                        f'<td class="num">{_kcal(rel(r.ts_energy))}</td>'
                        f'<td class="num">{_kcal(p_end)}</td>'
                        f'<td>{broken}</td><td>{formed}</td><td class="num">{len(r.pairs) or "—"}</td></tr>'
                        f'<tr class="sub"><td colspan="7" class="note">{" · ".join(notes)}</td></tr>')
        out.append('<div class="card tablewrap"><table class="chan"><thead><tr><th>Channel</th><th>Kind</th>'
                   '<th class="num">Barrier ΔE‡</th><th class="num">Reaction energy ΔE</th>'
                   '<th>Bonds that break</th><th>Bonds that form</th><th class="num">Pair searches</th>'
                   '</tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')
        out.append(f'<p class="note">kcal/mol from the lowest start conformer, {_e(level)}. Barrier: the channel\'s (highest) '
                   f'transition state. Reaction energy: the product end of its (last) IRC; the line below gives the reactant '
                   f'end, which can lie above zero when the IRC reaches another conformer. Atoms are numbered '
                   f'as in the folder\'s xyz files (from 1); bonds are read from interatomic distances at the IRC ends. '
                   f'Multistep routes list bonds per step (1:, 2:, ...). Pair searches: how many start–end conformer pairs '
                   f'led to this transition state (members.txt). The folder holds its files.'
                   + (" Off-target exits reach another product than the end asked for; they are listed, not drawn."
                      if offt else "") + "</p>")
        alts = sum(s.n_alternatives for r in multi for s in r.steps)
        if alts:
            out.append(f'<p class="note">{alts} further transition state(s) for steps of multistep routes are kept in '
                       f'their step_*/alternate_ts_*/ folders.</p>')
        return "".join(out)

    defs = ('<p><span class="term">Channel</span>: one transition state (TS) joining the start to the end, found by '
            'searching paths between start and end conformers; channels differ in which bonds change or in the TS\'s '
            'shape. <span class="term">IRC</span> (intrinsic reaction coordinate): the steepest-descent path down from '
            'the TS to the minimum on each side; its two ends show that the TS joins this start to this end.</p>')

    # ---------------- per channel
    def per_channel() -> str:
        from mepd import bond_orbitals as bo

        if not detail:
            return '<p class="missing">No channel has an IRC to show.</p>'
        out = ['<p><span class="term">Arrow pushing from the wavefunction.</span> Along the IRC, the filled orbitals are '
               'rotated into <span class="term">intrinsic bond orbitals</span> (IBOs, Knizia 2013): one orbital per bond '
               'and per lone pair, as in a Lewis structure. Each one is followed from frame to frame by its overlap with '
               f'the previous frame\'s. Most stay put; the few whose share on the atoms changes by {bo.ACTIVE:g} or more are the '
               'curly arrows of the mechanism (Knizia &amp; Klein 2015). An arrow runs from where the electron pair sits '
               'at the reactant end (tail) to where it sits at the product end (head). In 3D it is the path of the '
               'orbital\'s charge center; in 2D it is drawn on the reactant end. "Moved" is the share of the pair that '
               'has gone to other atoms. Arrows and names are computed as mepd web\'s Bonds view computes them.</p>']
        if skipped_detail:
            out.append(f'<p class="note">{skipped_detail} more channel step(s) are listed in the table only (this report '
                       f'draws the first {MAX_DETAIL}).</p>')
        for r, n, s in detail:
            out.append(_channel_card(r, n, s))
        return "".join(out)

    def _channel_card(r: _Route, n: int, s: _Step) -> str:
        from mepd import bond_orbitals as bo

        uid = _uid(r, n)
        title = r.name + (f", step {n + 1} of {len(r.steps)}" if len(r.steps) > 1 else "")
        sub = []
        if rel(s.ts_energy) is not None:
            sub.append(f"TS {_kcal(rel(s.ts_energy))} kcal/mol")
        if s.broken or s.formed:
            sub.append("breaks " + (", ".join(_bond_name(s.symbols, b) for b in s.broken) or "nothing")
                       + "; forms " + (", ".join(_bond_name(s.symbols, b) for b in s.formed) or "nothing"))
        if s.connects:
            sub.append(s.connects)
        if s.ts_energy is not None and s.energies is not None:
            gap = (float(s.energies.max()) - s.ts_energy) * KCAL
            if abs(gap) > 0.5:
                sub.append(f"the IRC's highest frame is {_kcal(gap)} kcal/mol from ts.energies")
        profile = _profile_svg(s, ref, s.orbitals["picked"] if s.orbitals else None, uid) \
            if s.energies is not None and ref is not None else '<p class="missing">This IRC has no energies.</p>'
        orb = s.orbitals
        has_arrows = bool(orb and orb["arrows"])
        check = (f'<label class="note"><input type="checkbox" id="{uid}-arrows" checked> arrows</label>'
                 if has_arrows else "")
        viewer = (f'<div class="viewer" id="{uid}-viewer"></div><div class="bar noprint"><button id="{uid}-play">Play</button>'
                  f'<button id="{uid}-ts">TS</button><input type="range" id="{uid}-slider" min="0" value="0">{check}'
                  f'<span class="note" id="{uid}-label"></span></div>')
        moved = ""
        if orb is None:
            arrow_block = f'<p class="missing">No bond orbitals for this channel: {_e(s.orbital_error or "not computed")}.</p>'
        elif not orb["arrows"]:
            arrow_block = (f'<p class="missing">No bond or lone pair changes by {bo.ACTIVE:g} or more along this IRC '
                           f'({orb["n_orbitals"]} orbitals followed).</p>')
        else:
            legend = "".join(
                f'<li>{_swatch(a["color"])}{_e(a["name"])} · {round(a["max_moved"] * 100)} % moved'
                + (f' <span class="note">(loosely followed: overlap down to {a["matched"]:.2f})</span>' if a["matched"] < 0.8 else "")
                + "</li>" for a in orb["arrows"])
            try:
                svg2d = _arrows_2d_svg(s.symbols, s.frames[0], charge, s.formed, s.broken, orb["arrows"])
                two_d = f'<div class="mol2d">{svg2d}</div>'
            except Exception as exc:
                log.warning("no 2D arrows for %s: %s", s.folder, exc)
                two_d = f'<p class="missing">The 2D drawing could not be made ({_e(str(exc)[:160])}).</p>'
            more = (f' {orb["n_active"] - len(orb["arrows"])} more changing orbital(s) are not drawn.'
                    if orb["n_active"] > len(orb["arrows"]) else "")
            src = []
            if orb["kept"]:
                src.append(f'{orb["kept"]} from the SCFs the run kept (orbitals/)')
            if orb["single_points"]:
                src.append(f'{orb["single_points"]} from single points at {_e(level)} made for this report')
            failed = f' No orbitals at {len(orb["failed"])} frame(s).' if orb["failed"] else ""
            if len(orb["picked"]) < len(s.frames) and any(a["matched"] < 0.8 for a in orb["arrows"]):
                failed += (" Some orbitals are loosely followed and not every frame was used: their names can "
                           "depend on the frames used.")
            moved = (f'<h3>Arrows</h3><ul class="legend">{legend}</ul><div class="plot">{_moved_svg(s, orb, uid)}</div>'
                     f'<p class="note">Share of each electron pair moved to other atoms along the IRC. Arrows that '
                     f'rise together change in step; one that rises earlier runs ahead within this elementary step. '
                     f'{len(orb["picked"])} of {len(s.frames)} IRC frames used, spread along the path '
                     f'({"; ".join(src)}).{failed}{more}</p>')
            arrow_block = (f'<div class="grid2"><div>{two_d}</div><div><h3>Curly arrows in 2D</h3><ul class="legend">'
                           f'{legend}</ul><p class="note">The reactant end of the IRC (hydrogens left out unless they '
                           f'take part), laid out with the forming bonds in place so their ends sit together. Small '
                           f'numbers are the atom numbers. Each arrow starts at a dot, where the pair sits at the '
                           f'reactant end (a bond\'s middle, or beside an atom for a lone pair), and ends where it sits at '
                           f'the product end. Same orbitals, names and colors as in 3D.</p></div></div>')
        spans = [a["length"] for a in (orb or {}).get("arrows", []) if a.get("length") is not None]
        length = (f" Arrows are short (here {min(spans):.1f}–{max(spans):.1f} Å from tail to head): zoom in."
                  if spans else "")
        return (f'<section class="ch" id="{uid}"><h3>{_e(title)}</h3><p class="note">{_e(" · ".join(sub))}</p>'
                f'<div class="card"><div class="grid2"><div>{viewer}<p class="note">The IRC in 3D, reactant end first, '
                f'opened at the TS. With the arrows on, each line is the path of a changing orbital\'s charge center, '
                f'and the dot is where its electron pair is at this frame.{length}</p></div>'
                f'<div><div class="plot">{profile}</div><p class="note">IRC energy, kcal/mol from the lowest start '
                f'conformer.</p>{moved}</div></div></div><div class="card">{arrow_block}</div></section>')

    # ---------------- files
    def files() -> str:
        items = [
            ("report.html", "This page."),
            ("channels/channel_k/ts.xyz", "The transition state of direct channel k+1 (open in any molecule viewer); "
             "ts.energies holds its energy in Hartree."),
            ("channels/channel_k/irc.xyz", "Its IRC, frame by frame, with irc.energies (Hartree). members.txt lists the "
             "TS searches (ts/…) that reached this channel."),
            ("alternate-channels/", "Multistep routes: path.txt names the intermediates; step_n/ holds each step's "
             "ts.xyz and irc.xyz."),
            ("offtarget-exit-channels/", "Transition states whose IRC leads to another product than the end asked for."),
            ("conformers/start.xyz, end.xyz", "The conformers of each end that were searched, with .energies (Hartree); "
             "*_pool.xyz: the pools before minimization."),
            ("ts/", "Every TS optimization and IRC the search ran, before they were grouped into channels."),
            ("pairs/", "Each path search between a start and an end conformer."),
            ("pair_mechanisms.json", "Which pairs were searched and the bond changes (mechanism) of each."),
            ("atom_mapping.json", "How the end's atoms were numbered to match the start's."),
            ("network.json", "The minima and transition states found, as a network for mepd web."),
            ("stats.json", "Counts and timings of the search."),
            ("provenance.json", "The command, mepd version, packages and programs of the run."),
            ("orbitals/", "Molden files of the run's SCFs (index.jsonl lists them); the bond orbitals here come from them."),
        ]
        present = []
        for name, what in items:
            probe = name.split(",")[0].replace("channel_k", "channel_0").rstrip("/")
            if name == "report.html" or (output / probe).exists():
                present.append(f"<dt>{_e(name)}</dt><dd>{_e(what)}</dd>")
        return f'<dl class="files">{"".join(present)}</dl>'

    # ---------------- assemble
    sections = [
        _section("The reaction", "reaction", head_block),
        _section("Conformers of each end", "conformers", conformers),
        _section("Channels found", "channels", channel_table),
        _section("Each channel: TS, IRC and arrow pushing", "detail", per_channel),
        _section("Files", "files", files),
    ]
    data = {"conformers": _conformer_data(pools), "steps": []}
    for r, n, s in detail:
        picked = s.orbitals["picked"] if s.orbitals else _even(len(s.frames), MAX_FRAMES, s.ts_index)
        ts_pos = picked.index(s.ts_index) if s.ts_index in picked else 0
        data["steps"].append({
            "uid": _uid(r, n), "n_frames": len(s.frames), "frame": picked, "ts_pos": ts_pos,
            "xyz": [_xyz_text(s.symbols, s.frames[i]) for i in picked],
            "kcal": [rel(float(s.energies[i])) if s.energies is not None else None for i in picked],
            "arrows": [{"name": a["name"], "color": a["color"], "centre": a["centre"]} for a in (s.orbitals or {}).get("arrows", [])],
        })
    try:
        from mepd.web.reaction_export import _VENDOR

        three = _VENDOR.read_text()
    except Exception:
        three = ""
    payload = json.dumps(data, separators=(",", ":"), default=float).replace("</", "<\\/")
    version = (prov.get("mepd") or {}).get("version") or _installed_version()   # provenance.json comes later
    took = time.time() - t0
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(title)} · mepd channels</title><meta name="generator" content="mepd {_e(version)}">
<style>{_CSS}</style></head><body><main>
<h1>Reaction channels: {_e(title)}</h1>
<p class="meta">A report of the <code>mepd channels</code> run in <code>{_e(output.name)}</code>.</p>
{"".join(sections)}
<footer>Written by mepd {_e(version)} (mepd.channels_report) in {took:.1f} s. 3D viewer: 3Dmol.js (BSD-3-Clause).
Bond orbitals: intrinsic bond orbitals (Knizia, J. Chem. Theory Comput. 2013, 9, 4834) followed along the IRC
(Knizia &amp; Klein, Angew. Chem. Int. Ed. 2015, 54, 5518).</footer>
</main>
<script type="application/json" id="data">{payload}</script>
<script>{three}</script>
<script>{_JS}</script>
</body></html>
"""
    dest = output / "report.html"
    fd, tmp = tempfile.mkstemp(prefix=".report-", suffix=".html.tmp", dir=output)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(page)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    say(f"report written ({time.time() - t0:.1f} s)")
    return dest


def _uid(r: _Route, n: int) -> str:
    return f"{r.kind}-{r.number}-{n + 1}"


def _even(n: int, count: int, keep: Optional[int]) -> list[int]:
    if n <= count:
        return list(range(n))
    picked = {int(round(x)) for x in np.linspace(0, n - 1, count)}
    if keep is not None:
        picked.add(keep)
    return sorted(picked)


def _conformer_data(pools: dict) -> dict:
    out = {}
    for side, p in pools.items():
        if p is None:
            continue
        rel = ((p.energies - p.energies.min()) * KCAL).tolist() if p.energies is not None else [None] * len(p.frames)
        keep = p.frames[:MAX_CONFORMERS_3D]
        low = int(np.argmin(p.energies)) if p.energies is not None else 0
        out[side] = {"xyz": [_xyz_text(p.symbols, f) for f in keep], "kcal": rel[:len(keep)], "total": len(p.frames),
                     "lowest": low if low < len(keep) else 0}
    return out


def _installed_version() -> str:
    try:
        from importlib.metadata import version

        return version("mepd")
    except Exception:
        return "unknown"
