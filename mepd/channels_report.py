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
SURFACE_POINTS = 40 ** 3    # grid points per orbital surface as stored (the browser meshes it refined, SURFACE_REFINE)
SURFACE_MARGIN_BOHR = 4.0   # grid beyond the outermost atoms
SURFACE_FRAMES = 21         # frames per channel with orbital surfaces (ends and TS always among them)
SURFACE_MIN_FRAMES = 7
SURFACE_BUDGET = 18_000_000  # bytes of surface data per report (base64); fewer frames per channel past it
SURFACE_REFINE = 2          # the browser refines each stored grid this many times per axis (trilinear) before
#                            meshing it: a dense wireframe at no cost in file size (Jan 2026-12-15: style H)
SURFACE_RANGE = 3.0         # stored values span +-this many times the surface value: the int8 levels are spent
#                            near the surface, not on the orbital's peak
DENSITY_PCT = 85            # a surface encloses this share of the orbital's density (mepd web's default)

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
            "kept": sources.count("kept"), "single_points": sources.count("single point"),
            "_built": built, "_F": F}


def _surfaces(step: _Step, orb: dict, count: int) -> dict:
    """The arrows' orbitals as grids for isosurfaces, at `count` of the followed frames (spread along the
    path; both ends and the TS kept): per frame its grid (bohr: origin, spacing, points per axis), per arrow
    and frame its values as int8 (base64) with their scale, the sign that keeps its phase along the path
    (as followed), and the |psi| enclosing DENSITY_PCT % of its density (as mepd web draws it)."""
    import base64

    from mepd import orbitals as om
    from mepd.orbital_path import pick_frames

    built, F = orb.pop("_built"), orb.pop("_F")
    picked = orb["picked"]
    ts_pos = picked.index(step.ts_index) if step.ts_index in picked else None
    positions = [p for p in pick_frames([step.frames[i] for i in picked], count, ts_pos) if built[p] is not None]
    grids, cubes = [], [[] for _ in orb["arrows"]]
    for p in positions:
        B = built[p]
        xyz = np.array([q for _, q in B.mol["atoms"]], dtype=float)
        origin, h, n = om.grid_for(xyz, margin=SURFACE_MARGIN_BOHR, max_points=SURFACE_POINTS)
        axes = [origin[i] + h * np.arange(n[i]) for i in range(3)]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        coefs, signs = [], []
        for a in orb["arrows"]:
            o = F["orbitals"][a["id"]]
            j = o["local"][p]
            coefs.append(B.C[j] if j is not None else np.zeros(B.C.shape[1]))
            signs.append(o["sign"][p] or 1)
        vals = om.evaluate(B.mol, coefs, pts, om.D_NORM[B.method], om.NORMALIZED_PRIMS[B.method])
        grids.append([round(float(x), 5) for x in origin] + [round(float(h), 6)] + [int(x) for x in n])
        for k, (v, sg) in enumerate(zip(vals, signs)):
            v = np.asarray(v, dtype=np.float64) * sg
            d = np.sort(v ** 2)[::-1]
            c = np.cumsum(d)
            iso = float(np.sqrt(d[min(int(np.searchsorted(c, DENSITY_PCT / 100 * c[-1])), len(d) - 1)]))
            top = (SURFACE_RANGE * iso) or float(np.abs(v).max()) or 1.0
            q = np.clip(np.round(v / top * 127), -127, 127).astype(np.int8)
            cubes[k].append({"q": base64.b64encode(q.tobytes()).decode(), "s": top / 127, "iso": round(iso, 5)})
    return {"pos": positions, "grid": grids, "cubes": cubes}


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


def _chain(route: _Route, rel: Callable) -> list[dict]:
    """A multistep route as mepd web's route view reads it: start -> TS 1 -> intermediate 1 -> ... -> end. An
    intermediate sits at the lower of its two geometries (the end of one step's IRC, the start of the next's), the
    start at 0 (the lowest start conformer), and each step's barrier is its TS minus the species before it. A species
    between steps that is the start or the end in another shape is named start′ / end′."""
    st = route.steps
    end_of = lambda s: rel(float(s.energies[-1])) if s.energies is not None else None
    start_of = lambda s: rel(float(s.energies[0])) if s.energies is not None else None
    levels = [0.0]
    for a, b in zip(st, st[1:]):
        x, y = end_of(a), start_of(b)
        levels.append(x if y is None else y if x is None else min(x, y))
    levels.append(end_of(st[-1]) if st else None)
    sp = route.species if len(route.species) == len(st) + 1 else [""] * (len(st) + 1)
    names, k = ["start"], 0
    for smi in sp[1:-1]:
        if smi and smi == sp[0]:
            names.append("start′")
        elif smi and smi == sp[-1]:
            names.append("end′")
        else:
            k += 1
            names.append(f"int. {k}")
    names.append("end")
    out = []
    for i, s in enumerate(st):
        ts = rel(s.ts_energy)
        out.append({"lo": levels[i], "hi": levels[i + 1], "ts": ts,
                    "barrier": ts - levels[i] if ts is not None and levels[i] is not None else None,
                    "from": names[i], "to": names[i + 1], "from_smiles": sp[i], "to_smiles": sp[i + 1]})
    return out


def _chain_svg(chain: list, color: str, links: list, width: int = 680, height: int = 210) -> str:
    """mepd web's route diagram (PathsOverview ChainDiagram): the minima as levels (start, intermediates, end), a TS
    between each pair; the highest TS bold. `links[i]`: the anchor of step i's card, or None."""
    vals = [v for c in chain for v in (c["lo"], c["ts"], c["hi"]) if v is not None] + [0.0]
    lo, hi = min(vals), max(vals)
    top, bottom = 26, 44
    y = lambda v: top + (hi - (v if v is not None else 0.0)) / ((hi - lo) or 1) * (height - top - bottom)
    n = len(chain)
    x0, x1 = 44, width - 44
    dx = (x1 - x0) / (2 * n)
    xs = lambda j: x0 + dx * j                       # even j: a minimum, odd j: a TS
    w = min(52.0, dx * 0.9)
    hard = max(range(n), key=lambda i: chain[i]["ts"] if chain[i]["ts"] is not None else -1e9)
    sk = lambda v: "–" if v is None else f"{v:+.1f}".replace("-", "−")
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
           f'aria-label="Energy along the route, kcal/mol from the lowest start conformer" '
           f'font-family="system-ui, sans-serif" font-size="11">']
    for i, c in enumerate(chain):
        a, b, t = xs(2 * i), xs(2 * i + 2), xs(2 * i + 1)
        if c["ts"] is None:
            out.append(f'<line x1="{a + w / 2:.1f}" y1="{y(c["lo"]):.1f}" x2="{b - w / 2:.1f}" y2="{y(c["hi"]):.1f}" '
                       f'stroke="currentColor" stroke-opacity="0.4" stroke-dasharray="4 3"/>')
            continue
        bold = i == hard and n > 1
        g = (f'<g><title>Step {i + 1}: {html.escape(c["from"])} → {html.escape(c["to"])}; TS {sk(c["ts"])} kcal/mol'
             + (f', {c["barrier"]:.1f} above {html.escape(c["from"])}' if c["barrier"] is not None else "") + '</title>'
             f'<path d="M{a + w / 2:.1f},{y(c["lo"]):.1f}L{t - 12:.1f},{y(c["ts"]):.1f}H{t + 12:.1f}'
             f'L{b - w / 2:.1f},{y(c["hi"]):.1f}" fill="none" stroke="{color}" stroke-width="{2.5 if bold else 1.6}"/>'
             f'<line x1="{t - 12:.1f}" x2="{t + 12:.1f}" y1="{y(c["ts"]):.1f}" y2="{y(c["ts"]):.1f}" stroke="{color}" '
             f'stroke-width="3" stroke-linecap="round"/>'
             f'<text x="{t:.1f}" y="{y(c["ts"]) - 7:.1f}" text-anchor="middle" {_INK}'
             f'{" font-weight=" + chr(34) + "700" + chr(34) if bold else ""}>{sk(c["ts"])}</text>'
             f'<text x="{t:.1f}" y="{height - 26}" text-anchor="middle" {_INK} fill-opacity="0.75">TS {i + 1}</text>'
             + (f'<text x="{t:.1f}" y="{height - 13}" text-anchor="middle" {_INK} font-weight="600">highest</text>'
                if bold else "") + '</g>')
        out.append(f'<a href="#{links[i]}">{g}</a>' if links[i] else g)
    for j in range(n + 1):
        v = chain[0]["lo"] if j == 0 else chain[j - 1]["hi"]
        name = chain[0]["from"] if j == 0 else chain[j - 1]["to"]
        x = xs(2 * j)
        if v is not None:
            out.append(f'<line x1="{x - w / 2:.1f}" x2="{x + w / 2:.1f}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
                       f'stroke="currentColor" stroke-width="3" stroke-linecap="round"/>'
                       f'<text x="{x:.1f}" y="{y(v) - 7:.1f}" text-anchor="middle" {_INK}>{sk(v)}</text>')
        out.append(f'<text x="{x:.1f}" y="{height - 26}" text-anchor="middle" {_INK} fill-opacity="0.75">'
                   f'{html.escape(name)}</text>')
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
.tip{border-bottom:1px dotted var(--muted);cursor:help}.q{display:inline-block;width:15px;height:15px;line-height:15px;
  text-align:center;border-radius:50%;background:var(--chip);color:var(--muted);font-size:.7rem;cursor:help;margin-left:4px}
.lead{margin:4px 0 6px}h3 .sub{font-weight:400;color:var(--muted);font-size:.8rem;margin-left:6px}
.keys{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:.8rem;color:var(--muted);margin-top:4px}
.keys svg{display:inline;width:12px;height:12px;vertical-align:-1px}table.small{font-size:.8rem;margin-bottom:6px}table.small td,table.small th{padding:3px 6px}
.legend button.pick{border:1px solid transparent;background:none;padding:1px 6px;text-align:left;font-size:.85rem}
.legend button.pick.on{border-color:var(--line);background:var(--chip);color:var(--ink)}
.bar label{font-size:.8rem;color:var(--muted);white-space:nowrap}
ul.files{list-style:none;padding:0;margin:0;columns:2;column-gap:24px;font-size:.82rem;color:var(--muted)}
ul.files li{margin:2px 0;break-inside:avoid}ul.files code{color:var(--ink)}
@media (max-width:700px){ul.files{columns:1}}
.rtabs{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 10px}.route.hide{display:none}
.scheme{display:flex;align-items:center;justify-content:safe center;gap:6px 4px;overflow-x:auto}
.scheme .sp .img svg{width:var(--w,130px)}.step-arrow{display:flex;flex-direction:column;align-items:center;font-size:.75rem;
  color:var(--muted);min-width:44px}.step-arrow .arr{font-size:1.4rem;line-height:1;color:var(--ink)}
td.via{color:var(--muted)}tr.rtab{cursor:pointer}tr.rtab.on td{background:var(--chip)}
tr.rtab:hover td{background:var(--chip)}table.steps td.nm{white-space:normal}
details.method{margin-top:22px;font-size:.85rem;color:var(--muted)}details.method summary{cursor:pointer}
@media print{body{background:#fff}main{max-width:none;padding:0}.bar,.noprint{display:none!important}
  .route.hide{display:block}.route{break-before:page}.card,section.ch{break-inside:avoid}.viewer{height:260px}.viewer:empty{display:none}h2{break-after:avoid}}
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
function showRoute(n){
  document.querySelectorAll('.rtab').forEach((b) => b.classList.toggle('on', b.dataset.route === n));
  document.querySelectorAll('.route').forEach((p) => p.classList.toggle('hide', p.dataset.route !== n));
}
document.querySelectorAll('.rtab').forEach((b) => { b.onclick = () => { showRoute(b.dataset.route);
  document.getElementById('route-' + b.dataset.route).scrollIntoView({behavior:'smooth', block:'start'}); }; });
document.querySelectorAll('a[data-route]').forEach((a) => { a.addEventListener('click', () => showRoute(a.dataset.route)); });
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
// Channels: the IRC frame by frame; the arrows (paths of the changing orbitals' centers) and the chosen
// orbital's lobes (blue +, red -) over it. The lobes come from the nearest frame with a stored grid.
function refine(v, n, f){
  // trilinear, f times per axis (n points -> (n - 1) f + 1, ends kept): a denser mesh from the same stored grid
  if (f <= 1) return {v, n};
  const m = n.map((k) => (k - 1) * f + 1), out = new Float32Array(m[0] * m[1] * m[2]);
  const at = (i, j, k) => (i * n[1] + j) * n[2] + k;
  let w = 0;
  for (let I = 0; I < m[0]; I += 1) { const x = I / f, i0 = Math.min(n[0] - 2, Math.floor(x)), fx = x - i0;
    for (let J = 0; J < m[1]; J += 1) { const y = J / f, j0 = Math.min(n[1] - 2, Math.floor(y)), fy = y - j0;
      for (let K = 0; K < m[2]; K += 1) { const z = K / f, k0 = Math.min(n[2] - 2, Math.floor(z)), fz = z - k0;
        const c00 = v[at(i0, j0, k0)] * (1 - fz) + v[at(i0, j0, k0 + 1)] * fz;
        const c01 = v[at(i0, j0 + 1, k0)] * (1 - fz) + v[at(i0, j0 + 1, k0 + 1)] * fz;
        const c10 = v[at(i0 + 1, j0, k0)] * (1 - fz) + v[at(i0 + 1, j0, k0 + 1)] * fz;
        const c11 = v[at(i0 + 1, j0 + 1, k0)] * (1 - fz) + v[at(i0 + 1, j0 + 1, k0 + 1)] * fz;
        out[w++] = (c00 * (1 - fy) + c01 * fy) * (1 - fx) + (c10 * (1 - fy) + c11 * fy) * fx; } } }
  return {v:out, n:m};
}
function cubeText(g, c){
  const [ox, oy, oz, h0, ...n0] = g, b = atob(c.q), raw = new Float32Array(b.length);
  for (let i = 0; i < b.length; i += 1) raw[i] = (b.charCodeAt(i) << 24 >> 24) * c.s;
  const f = D.refine || 1, r = refine(raw, n0, f), h = h0 / f, [nx, ny, nz] = r.n, out = [];
  out.push('mepd', 'bond orbital', `1 ${ox} ${oy} ${oz}`, `${nx} ${h} 0 0`, `${ny} 0 ${h} 0`, `${nz} 0 0 ${h}`, `1 0 ${ox} ${oy} ${oz}`);
  let row = [];
  for (let i = 0; i < r.v.length; i += 1) {
    row.push(r.v[i].toPrecision(3));
    if (row.length === 6 || (i + 1) % nz === 0) { out.push(row.join(' ')); row = []; }
  }
  return out.join('\n') + '\n';
}
for (const S of D.steps) {
  const el = document.getElementById(S.uid + '-viewer');
  if (!have3d || !el) continue;
  lazily(el, () => {
    const v = $3Dmol.createViewer(el, {backgroundAlpha:0});
    const slider = document.getElementById(S.uid + '-slider'), label = document.getElementById(S.uid + '-label');
    const play = document.getElementById(S.uid + '-play');
    const arrowsBox = document.getElementById(S.uid + '-arrows'), orbBox = document.getElementById(S.uid + '-orbitals');
    const marks = ['emark', 'mmark'].map((m) => document.getElementById(S.uid + '-' + m)).filter(Boolean);
    const picks = [...document.querySelectorAll(`.pick[data-uid="${S.uid}"]`)];
    const texts = new Map();
    let k = S.ts_pos, sel = 0, timer = null, shapes = [], lobes = [];
    slider.max = S.xyz.length - 1;
    function surfaces(){
      lobes.forEach((s) => { try { v.removeShape(s); } catch (e) {} }); lobes = [];
      const F = S.surf;
      if (!F || !F.pos.length || !orbBox || !orbBox.checked || !F.cubes[sel]) return;
      let best = 0;
      F.pos.forEach((p, i) => { if (Math.abs(S.frame[p] - S.frame[k]) < Math.abs(S.frame[F.pos[best]] - S.frame[k])) best = i; });
      const key = `${sel}|${best}`, c = F.cubes[sel][best];
      if (!texts.has(key)) texts.set(key, cubeText(F.grid[best], c));
      const look = {wireframe:true, linewidth:1, opacity:0.85, smoothness:1};
      lobes.push(v.addVolumetricData(texts.get(key), 'cube', {...look, isoval:c.iso, color:'#3d6fd0'}));
      lobes.push(v.addVolumetricData(texts.get(key), 'cube', {...look, isoval:-c.iso, color:'#d4524a'}));
    }
    function arrows(){
      shapes.forEach((s) => { try { v.removeShape(s); } catch (e) {} }); shapes = [];
      if (!arrowsBox || !arrowsBox.checked) return;
      S.arrows.forEach((a, i) => {
        const pts = [];
        for (const c of a.centre) { if (!c) continue; const p = {x:c[0], y:c[1], z:c[2]}, q = pts[pts.length - 1];
          if (!q || Math.hypot(p.x - q.x, p.y - q.y, p.z - q.z) >= 0.08) pts.push(p); }
        const end = a.centre.filter(Boolean).pop(), last = pts[pts.length - 1];
        if (end && last && (end[0] !== last.x || end[1] !== last.y || end[2] !== last.z)) {
          if (pts.length > 1 && Math.hypot(end[0] - last.x, end[1] - last.y, end[2] - last.z) < 0.04) pts.pop();
          pts.push({x:end[0], y:end[1], z:end[2]}); }
        if (pts.length < 2) return;
        if (pts.length === 2) pts.splice(1, 0, {x:(pts[0].x + pts[1].x) / 2, y:(pts[0].y + pts[1].y) / 2, z:(pts[0].z + pts[1].z) / 2});
        try {
          shapes.push(v.addCurve({points:pts, radius:i === sel ? 0.07 : 0.045, color:a.color, toArrow:true, smooth:4}));
          const at = a.centre[k];
          if (at) shapes.push(v.addSphere({center:{x:at[0], y:at[1], z:at[2]}, radius:i === sel ? 0.15 : 0.1, color:a.color}));
        } catch (e) { /* a degenerate curve */ }
      });
    }
    function draw(refit){
      v.removeAllModels(); v.addModel(S.xyz[k], 'xyz'); v.setStyle({}, style); surfaces(); arrows();
      if (refit) { v.zoomTo(); v.zoom(1.35); } v.render();
      slider.value = k;
      const e = S.kcal[k];
      label.textContent = `frame ${S.frame[k] + 1}/${S.n_frames}` + (e != null ? ` · ${e >= 0 ? '+' : '−'}${Math.abs(e).toFixed(1)}` : '') + (k === S.ts_pos ? ' · TS' : '');
      for (const m of marks) { const x0 = +m.dataset.x0, x1 = +m.dataset.x1, n = +m.dataset.n;
        const x = (x0 + (x1 - x0) * S.frame[k] / Math.max(1, n - 1)).toFixed(1); m.setAttribute('x1', x); m.setAttribute('x2', x); }
    }
    function choose(i){ sel = i; picks.forEach((b) => b.classList.toggle('on', +b.dataset.k === sel)); draw(false); }
    function stop(){ clearInterval(timer); timer = null; play.textContent = '▶'; }
    slider.oninput = () => { stop(); k = +slider.value; draw(false); };
    play.onclick = () => { if (timer) { stop(); return; } play.textContent = '❚❚';
      timer = setInterval(() => { k = (k + 1) % S.xyz.length; draw(false); }, 110); };
    document.getElementById(S.uid + '-ts').onclick = () => { stop(); k = S.ts_pos; draw(false); };
    if (arrowsBox) arrowsBox.onchange = () => draw(false);
    if (orbBox) orbBox.onchange = () => draw(false);
    picks.forEach((b) => { b.onclick = () => choose(+b.dataset.k); });
    new ResizeObserver(() => { v.resize(); v.render(); }).observe(el);
    picks.forEach((b) => b.classList.toggle('on', +b.dataset.k === sel));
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


DEF_CHANNEL = ("Channel: a transition state (TS) joining start and end, found from a path search between a start "
               "and an end conformer, and checked by its IRC (the steepest-descent path from the TS down to each side)")
DEF_ARROW = ("Each arrow is one electron pair (an intrinsic bond orbital) that changes along the IRC: the path of its "
             "charge center from the reactant end (tail) to the product end (head); the dot is where it is at this frame")
DEF_MOVED = "Moved: the share of each electron pair now on other atoms, along the IRC"


def _title(text: str) -> str:
    return f' title="{_e(text, quote=True)}"' if text else ""


def _tip(html_text: str, tip: str) -> str:
    return f'<span class="tip"{_title(tip)}>{html_text}</span>'


def _q(tip: str) -> str:
    return f' <span class="q"{_title(tip)}>?</span>'


def _guard(build: Callable[[], str]) -> str:
    try:
        return build()
    except Exception as exc:
        log.warning("report part failed: %s", exc, exc_info=True)
        return f'<p class="missing">Not available ({_e(type(exc).__name__)}: {_e(str(exc)[:160])}).</p>'


_METRIC_WORDS = {
    "snap-gi-xtb": ("start–end RMSD after alignment", "RMSD, Å"),
    "snap": ("start–end RMSD after alignment", "RMSD, Å"),
    "endpoint-rmsd": ("start–end RMSD after alignment", "RMSD, Å"),
    "rmsd-geodesic": ("geodesic path length", "path score"),
}


def _metric_words(prov: dict) -> tuple[str, str]:
    """(how the pairs were ranked, in plain words; the axis label) from the run's atom-mapping metric."""
    metric = None
    try:
        from mepd.inputs import RunInputs

        text = (prov or {}).get("profile_text")
        if text:
            with tempfile.TemporaryDirectory(prefix="mepd-report-") as tmp:
                fp = Path(tmp) / "profile.toml"
                fp.write_text(text)
                ri = RunInputs.open(fp)
        else:
            ri = RunInputs()
        metric = str(ri.atom_mapping_inputs.metric)
    except Exception as exc:
        log.info("no atom-mapping metric: %s", exc)
    return _METRIC_WORDS.get(metric, (f"score ({metric or 'not recorded'})", "score"))


def _pairs_data(rows: list, routes: list, pools: dict, charge: int, hue_of, candidates: Optional[list] = None) -> dict:
    """The searched pairs per mechanism: each a dot {pair, score, route, color}, best first; each mechanism
    named by its bond changes with atom numbers (from 1) on its first pair's start conformer. `candidates`
    (pair_candidates.json's rows): every scored (pair, mechanism); those not searched, matched by (start
    conformer, end conformer, mechanism), become each mechanism's `others` (scores), and `cutoff` the score
    between its K-th and (K+1)-th best candidate (K: pairs searched); None without candidates."""
    from mepd.web.channel_guide import mechanism_atoms

    reached = {}
    for r in sorted(routes, key=lambda r: (r.kind == "offtarget", r.ts_energy if r.ts_energy is not None else 1e9)):
        for p in r.pairs:
            reached.setdefault(p, r)
    groups = {}
    for row in rows:
        groups.setdefault(row["mechanism"], []).append(row)
    searched_keys = {(int(r.get("start_conformer", -1)), int(r["end_conformer"]) if r.get("end_conformer") is not None
                      else None, r["mechanism"]) for r in rows}
    others: dict = {}
    every: dict = {}
    for c in candidates or []:
        if c.get("score") is None:
            continue
        every.setdefault(c["mechanism"], []).append(float(c["score"]))
        key = (int(c["start_conformer"]), int(c["end_conformer"]), c["mechanism"])
        if key not in searched_keys:
            others.setdefault(c["mechanism"], []).append(float(c["score"]))
    for key in every:
        groups.setdefault(key, [])
    out = []
    start = pools.get("start")
    for key, mine in groups.items():
        mine.sort(key=lambda r: (r.get("score") is None, r.get("score") or 0.0))
        name = "no atom mapping" if key == "unmapped" else key
        if key != "unmapped" and start is not None:
            try:
                k = int(mine[0].get("start_conformer", 0)) if mine else 0
                xyz = start.frames[k if k < len(start.frames) else 0]
                atoms = mechanism_atoms(list(start.symbols), xyz.tolist(), key, charge)
                parts = [f"{verb} " + ", ".join(_bond_name(start.symbols, b) for b in atoms[verb])
                         for verb in ("break", "form") if atoms[verb]]
                name = " · ".join(parts) or name
            except Exception as exc:
                log.info("no atom numbers for mechanism %s: %s", key, exc)
        dots = []
        for row in mine:
            r = reached.get(row["pair"])
            color = (hue_of(r) if r is not None and r.kind != "offtarget" else None)
            dots.append({"pair": row["pair"], "score": row.get("score"), "route": r.name if r is not None else None,
                         "color": color, "offtarget": bool(r is not None and r.kind == "offtarget")})
        cutoff = None
        allk = sorted(every.get(key, []))
        if candidates is not None and 0 < len(dots) < len(allk):
            cutoff = (allk[len(dots) - 1] + allk[len(dots)]) / 2
        out.append({"key": key, "name": name, "dots": dots, "others": sorted(others.get(key, [])), "cutoff": cutoff,
                    "n_candidates": len(allk) if candidates is not None else None})
    out.sort(key=lambda g: min([d["score"] for d in g["dots"] if d["score"] is not None] + g["others"] or [1e9]))
    return {"groups": out}


def _pairs_svg(data: dict, axis: str, width: int = 680) -> str:
    """One row per mechanism: its searched pairs as dots along the score axis (lower is better), colored by
    the channel or route each reached (a ring: an off-target exit; grey: no route)."""
    groups = data["groups"]
    scores = [d["score"] for g in groups for d in g["dots"] if d["score"] is not None] + \
        [v for g in groups for v in g.get("others", [])]
    ranked = bool(scores)
    lo, hi = (min(scores), max(scores)) if scores else (0.0, 1.0)
    ticks = _ticks(lo, hi, 4)
    step = ticks[1] - ticks[0] if len(ticks) > 1 else 1.0
    lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
    if hi <= lo:
        hi = lo + step
    ticks = [round(lo + k * step, 6) for k in range(int(round((hi - lo) / step)) + 1)]
    dense = any(len(g.get("others", [])) > 20 for g in groups)
    x0, x1, rh, top = 250, width - 24, (44 if dense else 30), 10
    x = lambda v: x0 + (x1 - x0) * ((v - lo) / ((hi - lo) or 1))
    height = top + rh * len(groups) + 34
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="Searched '
           f'conformer pairs per mechanism by {_e(axis)}" font-family="system-ui, sans-serif" font-size="11">']
    yb = top + rh * len(groups)
    for t in ticks if ranked else []:
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{yb}" stroke="currentColor" stroke-opacity="0.12"/>'
                   f'<text x="{x(t):.1f}" y="{yb + 13}" text-anchor="middle" {_INK} fill-opacity="0.7">{t:g}</text>')
    if ranked:
        out.append(f'<text x="{x0}" y="{yb + 28}" {_INK} fill-opacity="0.7">← better</text>'
                   f'<text x="{x1}" y="{yb + 28}" text-anchor="end" {_INK} fill-opacity="0.7">{_e(axis)}</text>')
    for i, g in enumerate(groups):
        y = top + rh * i + rh / 2
        label = g["name"] if len(g["name"]) <= 38 else g["name"][:37] + "…"
        out.append(f'<text x="{x0 - 12}" y="{y + 4:.1f}" text-anchor="end" {_INK}><title>{_e(g["name"])}</title>'
                   f'{_e(label)}</text><line x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}" stroke="currentColor" '
                   f'stroke-opacity="0.15"/>')
        # pairs not searched: small hollow grey dots, spread up and down (golden-ratio jitter) to stay apart
        for j, v in enumerate(g.get("others", [])):
            jy = ((j * 0.618034) % 1 - 0.5) * (rh - 12)
            out.append(f'<circle cx="{x(v):.1f}" cy="{y + jy:.1f}" r="2.2" fill="none" stroke="#a8a49c" '
                       f'stroke-width="0.8"/>')
        if g.get("cutoff") is not None:
            cx = x(g["cutoff"])
            tip = f'{len(g["dots"])} best of {g["n_candidates"]} searched'
            out.append(f'<line class="cutoff" x1="{cx:.1f}" x2="{cx:.1f}" y1="{y - rh / 2 + 3:.1f}" y2="{y + rh / 2 - 3:.1f}" '
                       f'stroke="currentColor" stroke-opacity="0.55" stroke-width="1" stroke-dasharray="2 2">'
                       f'<title>{_e(tip)}</title></line>')
        for j, d in enumerate(g["dots"]):
            if d["score"] is None and ranked:
                continue
            cx = x(d["score"]) if ranked else x0 + 14 + 22 * j
            tip = (f'{d["pair"]}: {d["score"]:.3g}' if ranked else d["pair"]) + f' → {d["route"] or "no route"}'
            if d["color"]:
                mark = f'fill="{d["color"]}" stroke="var(--card, #fff)" stroke-width="1.5"'
            elif d["offtarget"]:
                mark = 'fill="none" stroke="#8a8780" stroke-width="2"'
            else:
                mark = 'fill="#b9b5ad" stroke="var(--card, #fff)" stroke-width="1.5"'
            out.append(f'<circle class="pair-dot" cx="{cx:.1f}" cy="{y:.1f}" r="6" {mark}><title>{_e(tip)}'
                       f'</title></circle>')
    out.append("</svg>")
    legend = []
    seen = {}
    for g in groups:
        for d in g["dots"]:
            key = d["route"] if d["color"] else ("off-target exit" if d["offtarget"] else "no route")
            seen.setdefault(key, d["color"] or ("ring" if d["offtarget"] else "#b9b5ad"))
    if any(g.get("others") for g in groups):
        seen["not searched"] = "hollow"
    for name, c in seen.items():
        dot = ('<svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.5" fill="none" stroke="#8a8780" '
               'stroke-width="2"/></svg>' if c == "ring" else
               '<svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="2.5" fill="none" stroke="#a8a49c" '
               'stroke-width="1"/></svg>' if c == "hollow" else
               f'<svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="5.5" fill="{c}"/></svg>')
        legend.append(f'<span class="key">{dot} {_e(name)}</span>')
    return "".join(out) + f'<div class="keys">{"".join(legend)}</div>'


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
    # Multistep routes as mepd web's route view reads them, lowest highest-TS first. Channels come first, then the
    # routes' steps in that order; a step two routes share (same TS) is drawn once and the other route links to it.
    chains = {id(r): _chain(r, rel) for r in routes if r.kind == "multistep"}
    by_barrier = lambda r: (r.ts_energy if r.ts_energy is not None else 1e9, len(r.steps), r.number)
    multi_order = sorted((r for r in routes if r.kind == "multistep"), key=by_barrier)
    detail: list[tuple[_Route, int, _Step]] = []
    drawn_as: dict[tuple[int, int], str] = {}        # (id(route), step) -> the uid of the card that draws it
    seen: dict[tuple, str] = {}
    for r in [r for r in routes if r.kind == "direct"] + multi_order:
        for n, s in enumerate(r.steps):
            if len(s.frames) < 2:
                continue
            key = (round(s.ts_energy, 6), tuple(s.broken), tuple(s.formed)) if s.ts_energy is not None else None
            if key is not None and key in seen:
                drawn_as[(id(r), n)] = seen[key]
                continue
            detail.append((r, n, s))
            if key is not None:
                seen[key] = _uid(r, n)
    # Past MAX_DETAIL cards the rest are listed only, but the lowest channel and the lowest route are always drawn
    # in full (every step, beyond the cap if need be).
    reached_all = [r for r in routes if r.kind != "offtarget" and r.ts_energy is not None]
    keep_whole = {id(r) for r in (min(reached_all, key=by_barrier) if reached_all else None,
                                  multi_order[0] if multi_order else None) if r is not None}
    need = {_uid(r, n) for r in routes if id(r) in keep_whole for n in range(len(r.steps))}
    need = {seen_uid for (rid, n), seen_uid in drawn_as.items() if rid in keep_whole} | need
    first = [d for d in detail if _uid(d[0], d[1]) in need]
    rest = [d for d in detail if _uid(d[0], d[1]) not in need][:max(0, MAX_DETAIL - len(first))]
    chosen = {id(d[2]) for d in first + rest}
    skipped_detail = len(detail) - len(chosen)
    detail = [d for d in detail if id(d[2]) in chosen]
    drawn = {_uid(r, n) for r, n, _ in detail}
    for r, n, _ in detail:
        drawn_as[(id(r), n)] = _uid(r, n)
    drawn_as = {k: v for k, v in drawn_as.items() if v in drawn}
    for r, n, s in detail:
        what = r.name.lower() + (f" step {n + 1}" if len(r.steps) > 1 else "")
        try:
            s.orbitals = _orbital_paths(output, s, charge, multiplicity, orb_method, hues, say, what)
        except Exception as exc:
            log.warning("no bond orbitals for %s: %s", s.folder, exc)
            s.orbital_error = str(exc)
    # Orbital surfaces: as many frames per channel as the size budget allows.
    n_arrows = sum(len(s.orbitals["arrows"]) for _, _, s in detail if s.orbitals)
    per_cube = SURFACE_POINTS * 4 / 3
    count = int(max(SURFACE_MIN_FRAMES, min(SURFACE_FRAMES, SURFACE_BUDGET // max(1.0, per_cube * n_arrows))))
    for r, n, s in detail:
        if not s.orbitals:
            continue
        try:
            if s.orbitals["arrows"]:
                say(f"orbital surfaces for {r.name.lower()}" + (f" step {n + 1}" if len(r.steps) > 1 else ""))
                s.orbitals["surf"] = _surfaces(s, s.orbitals, count)
        except Exception as exc:
            log.warning("no orbital surfaces for %s: %s", s.folder, exc)
        s.orbitals.pop("_built", None)
        s.orbitals.pop("_F", None)
    say("writing the report")

    # ---------------- header
    start_smiles = end_smiles = None
    drawings = []
    for side in ("start", "end"):
        p = pools[side]
        if p is None:
            continue
        try:
            smiles, svg = _depict(p.symbols, p.frames[start_low if side == "start" else end_low], charge, multiplicity)
        except Exception:
            smiles, svg = None, None
        if side == "start":
            start_smiles = smiles
        else:
            end_smiles = smiles
        img = svg or f'<span class="mono">{_e(smiles or side)}</span>'
        drawings.append(f'<div class="sp"><div class="img">{img}</div><div class="nm">{_e(smiles or "")}</div></div>')
    title = f"{start_smiles or 'start'} → {end_smiles or 'end'}"
    direct = [r for r in routes if r.kind == "direct"]
    multi = [r for r in routes if r.kind == "multistep"]
    offt = [r for r in routes if r.kind == "offtarget"]
    reached = [r for r in direct + multi if r.ts_energy is not None]
    lowest = min(reached, key=lambda r: r.ts_energy) if reached else None

    def hue_of(r) -> Optional[str]:
        pos = next((i for i, x in enumerate(reached) if x is r), None)
        return hues[pos] if pos is not None and pos < len(hues) else None

    def head_block() -> str:
        m = prov.get("mepd") or {}
        version = m.get("version") or _installed_version()
        when = (prov.get("finished") or prov.get("started") or "")[:10]
        wall = prov.get("wall_s") if prov.get("wall_s") is not None else stats.get("total_seconds")
        meta = [_tip(f"<b>{_e(level)}</b>", "Level of theory: electronic energies, no zero-point or thermal "
                     "corrections; kcal/mol from the lowest start conformer"),
                _tip(f"mepd {_e(version)}", f"commit {m['commit'][:8]}" if m.get("commit") else "mepd version")]
        if when:
            meta.append(_e(when))
        if wall is not None:
            meta.append(_tip(f"{float(wall):.0f} s", "wall time of the run"
                             + (f", {stats['workers']} workers" if stats.get("workers") else "")
                             + (f" on {prov['host']}" if prov.get("host") else "")))
        tiles = []
        if lowest is not None and rel(lowest.ts_energy) is not None:
            tiles.append((_kcal(rel(lowest.ts_energy), False), f"lowest ΔE‡ ({lowest.name})",
                          "Barrier: highest TS of the route minus the lowest start conformer, kcal/mol"))
        tiles.append((str(len(direct)), "channels", DEF_CHANNEL))
        if multi:
            tiles.append((str(len(multi)), "multistep routes", "Routes through intermediates (alternate-channels/)"))
        if offt:
            tiles.append((str(len(offt)), "off-target exits", "TSs whose IRC reaches another product"))
        if ref is not None and end_ref is not None:
            tiles.append((_kcal((end_ref - ref) * KCAL), "ΔE, kcal/mol", "lowest end conformer minus lowest start conformer"))
        argv = prov.get("argv")
        return (f'<p class="meta"{_title(" ".join(argv)) if argv else ""}>{" · ".join(meta)}</p>'
                f'<div class="eq">{"<span class=op>→</span>".join(drawings)}</div>'
                f'<div class="stats">{"".join(f"<div class=stat{_title(t)}><b>{_e(v)}</b><span>{_e(l)}</span></div>" for v, l, t in tiles)}</div>')

    # ---------------- conformers
    def conformers() -> str:
        if not any(pools.values()):
            return '<p class="missing">No conformers written.</p>'
        cs = stats.get("conformers") or {}
        rows = []
        for side in ("start", "end"):
            c = cs.get(side) or {}
            p = pools[side]
            merged = [c.get(k) for k in ("n_same_minimum", "n_complex_degenerate_merged", "n_mirror_images_merged")]
            merged = sum(x for x in merged if isinstance(x, int)) if any(isinstance(x, int) for x in merged) else None
            dash = lambda v: "—" if v is None else v
            err = f' <span class="missing">({_e(pool_errors[side])})</span>' if side in pool_errors else ""
            rows.append(f'<tr><td>{side}{err}</td><td class="num">{dash(c.get("n_generated"))}</td>'
                        f'<td class="num">{dash(c.get("n_distinct"))}</td><td class="num">{dash(c.get("n_minimized"))}</td>'
                        f'<td class="num">{dash(merged)}</td><td class="num"><b>{len(p.frames) if p else "—"}</b></td></tr>')
        heads = [("generated", "embedded geometries"), ("distinct", "after removing duplicates"),
                 ("minimized", f"optimized at {level}"),
                 ("merged", "dropped after minimization: same minimum, same molecules placed differently, or a "
                            "mirror image (merged on one side only)"),
                 ("searched", "conformers/start.xyz and end.xyz")]
        table = ('<table class="small"><thead><tr><th></th>' + "".join(f'<th class="num"{_title(t)}>{h}</th>'
                                                                  for h, t in heads)
                 + '</tr></thead><tbody>' + "".join(rows) + "</tbody></table>")
        strip = _strip_svg([pools["start"], pools["end"]], width=460)
        buttons = "".join(f'<button class="conf-side" data-side="{s}">{s}</button>' for s in ("start", "end") if pools[s])
        viewer = (f'<div class="viewer" id="conf-viewer"></div><div class="bar noprint">{buttons}'
                  f'<button id="conf-prev">◀</button><button id="conf-next">▶</button><span class="note" id="conf-label"></span></div>')
        return (f'<div class="card"><div class="grid2"><div>{table}<div class="plot strip">{strip}</div></div>'
                f'<div>{viewer}</div></div></div>')

    # ---------------- pairs searched
    def pairs_block() -> str:
        rows = [r for r in (_json_file(output / "pair_mechanisms.json") or []) if not r.get("not_in_this_run")]
        n_all = stats.get("n_pairs_possible") if stats.get("n_pairs_possible") is not None else stats.get("n_pairs")
        searched = sorted({r["pair"] for r in rows})
        if not searched and (output / "pairs").is_dir():
            searched = sorted(d.name for d in (output / "pairs").glob("pair_*") if d.is_dir())
        if not rows:
            if not searched:
                return '<p class="missing">No pair table (pair_mechanisms.json) written.</p>'
            return f'<p>{len(searched)}{f" of {n_all}" if n_all else ""} conformer pairs searched.</p>'
        cand_file = _json_file(output / "pair_candidates.json")
        cands = cand_file.get("rows") if isinstance(cand_file, dict) else None
        data = _pairs_data(rows, routes, pools, charge, hue_of, cands)
        per = sorted({len(g["dots"]) for g in data["groups"]})
        metric = _METRIC_WORDS.get(cand_file.get("metric")) if isinstance(cand_file, dict) else None
        metric = metric or _metric_words(prov)
        ranked = any(d["score"] is not None for g in data["groups"] for d in g["dots"])
        if not ranked:
            rule = ": no atom mapping, so the pairs are not ranked"
        elif len(per) == 1 and n_all and len(searched) < n_all:
            rule = f": the best {per[0]} per mechanism by {metric[0]}"
        else:
            rule = f", ranked per mechanism by {metric[0]}"
        why = _q("A pair: one start conformer with one end conformer. Each pair is numbered onto the start for "
                 "every mechanism (set of bond changes) it allows; the pairs that fit a mechanism best get a path "
                 "search. Only searched pairs are written to pair_mechanisms.json, so the others are counted, "
                 "not drawn.")
        of = f" of {n_all}" if n_all else ""
        line = f'<p class="lead"><b>{len(searched)}</b>{of} conformer pairs searched{_e(rule)}.{why}</p>'
        return line + f'<div class="card plot pairs">{_pairs_svg(data, metric[1])}</div>'

    # ---------------- channels
    def channel_table() -> str:
        if not routes:
            return '<p class="missing">No channel found: no path search reached a TS whose IRC joins start and end.</p>'
        out = []
        one_step = [r for r in reached if r.kind == "direct"]
        if not one_step and multi_order:
            best = multi_order[0]
            n_mid = sum(c["to"].startswith("int.") for c in chains[id(best)][:-1])
            out.append(f'<p class="lead">No single step joins start and end. The lowest route, '
                       f'<a href="#routes" data-route="{best.number}">{_e(best.name)}</a>, goes through '
                       + (f'{n_mid} intermediate{"s" if n_mid != 1 else ""}' if n_mid else f'{len(best.steps)} steps')
                       + (f'; its highest TS is {_kcal(rel(best.ts_energy), False)} kcal/mol' if rel(best.ts_energy) is not None else "")
                       + '.</p>')
        if one_step and ref is not None:
            from mepd.web.reaction_export import energy_diagram_svg

            b = {"ladder": {"reactants": 0.0, "products": (end_ref - ref) * KCAL if end_ref is not None else None},
                 "reactants": [{"count": 1}], "products": [{"count": 1}],
                 "channels": [{"id": f"r{k}", "name": r.name, "verified": True, "ts_kcal": rel(r.ts_energy),
                               "n": reached.index(r) + 1} for k, r in enumerate(one_step)],
                 "lowest": f"r{one_step.index(lowest)}" if lowest in one_step else None}
            out.append(f'<div class="card plot diagram"{_title("kcal/mol; 0 = lowest start conformer, product = lowest end conformer, one TS per channel; routes through intermediates are drawn below")}>'
                       f'{energy_diagram_svg(b)}</div>')
        if multi_order and one_step:
            out.append(f'<p class="note">Also {len(multi_order)} route{"s" if len(multi_order) != 1 else ""} through '
                       f'intermediates: <a href="#routes">below</a>.</p>')
        if not direct and not offt:
            return "".join(out)
        rows = []
        for r in direct + offt:
            first, last = r.steps[0], r.steps[-1]
            hue = hue_of(r) or "transparent"
            r_end = rel(first.energies[0]) if first.energies is not None else None
            p_end = rel(last.energies[-1]) if last.energies is not None else None
            if r.kind == "multistep":
                broken = formed = None
            else:
                broken = _e(", ".join(_bond_name(first.symbols, x) for x in first.broken) or "–")
                formed = _e(", ".join(_bond_name(first.symbols, x) for x in first.formed) or "–")
            kind = {"direct": "direct", "multistep": f"{len(r.steps)} step{'s' if len(r.steps) > 1 else ''}",
                    "offtarget": "off-target"}[r.kind]
            tag = ' <span class="badge">lowest</span>' if r is lowest else ""
            tip = str(r.folder.relative_to(output)) + "/" + (f"; IRC reactant end {_kcal(r_end)} kcal/mol" if r_end is not None else "")
            if r.kind == "multistep":
                link = f'<a href="#routes" data-route="{r.number}"{_title(tip)}>{_e(r.name)}</a>'
            else:
                link = (f'<a href="#{_uid(r, 0)}"{_title(tip)}>{_e(r.name)}</a>' if (id(r), 0) in drawn_as
                        else f'<span{_title(tip)}>{_e(r.name)}</span>')
            sub = []
            for n, st in enumerate(r.steps):
                if st.error:
                    sub.append(f"{'step ' + str(n + 1) + ' ' if len(r.steps) > 1 else ''}unreadable ({_e(st.error)})")
            if r.kind == "offtarget" and first.connects:
                sub.append(f'<span class="mono">{_e(first.connects)}</span>')
            rows.append(f'<tr class="main"><td class="nm"><span class="sw" style="background:{hue}"></span>{link}{tag}</td>'
                        f'<td>{kind}</td><td class="num">{_kcal(rel(r.ts_energy))}</td><td class="num">{_kcal(p_end)}</td>'
                        + (f'<td colspan="2" class="via">{" → ".join(_e(x) for x in [chains[id(r)][0]["from"]] + [c["to"] for c in chains[id(r)]])}</td>'
                           if broken is None else f'<td>{broken}</td><td>{formed}</td>')
                        + f'<td class="num">{len(r.pairs) or "—"}</td></tr>'
                        + (f'<tr class="sub"><td colspan="7" class="note">{" · ".join(sub)}</td></tr>' if sub else ""))
        heads = [("Channel", DEF_CHANNEL, ""), ("Kind", "", ""),
                 ("ΔE‡", "highest TS minus the lowest start conformer, kcal/mol", "num"),
                 ("ΔE", "product end of the (last) IRC minus the lowest start conformer, kcal/mol", "num"),
                 ("breaks", "bonds read from distances at the IRC ends; atoms numbered from 1 as in the xyz files", ""),
                 ("forms", "", ""), ("pairs", "conformer pairs whose search reached this TS (members.txt)", "num")]
        out.append('<div class="card tablewrap"><table class="chan"><thead><tr>'
                   + "".join(f'<th class="{c}"{_title(t)}>{h}</th>' for h, t, c in heads)
                   + '</tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>')
        return "".join(out)

    # ---------------- multistep routes (mepd web's route view)
    pictures: dict = {}

    def picture(step: _Step, end: int) -> str:
        if not step.frames:
            return ""
        xyz = step.frames[end]
        try:
            smi, svg = _depict(step.symbols, xyz, charge, multiplicity)
        except Exception:
            return ""
        if smi not in pictures:
            pictures[smi] = (svg or f'<span class="mono">{_e(smi or "")}</span>', smi or "")
        return smi

    def routes_block() -> str:
        tabs, panels = [], []
        for k, r in enumerate(multi_order):
            ch = chains[id(r)]
            hue = hue_of(r) or "currentColor"
            tops = [c["ts"] for c in ch if c["ts"] is not None]
            via = " → ".join(_e(x) for x in [ch[0]["from"]] + [c["to"] for c in ch])
            tag = ' <span class="badge">lowest</span>' if r is lowest else ""
            tabs.append(f'<tr class="rtab{" on" if k == 0 else ""}" data-route="{r.number}"><td class="nm">'
                        f'<span class="sw" style="background:{hue_of(r) or "transparent"}"></span>{_e(r.name)}{tag}</td>'
                        f'<td class="num">{len(ch)}</td><td class="num">{_kcal(max(tops), False) if tops else "—"}</td>'
                        f'<td class="num">{_kcal(ch[-1]["hi"])}</td><td class="via">{via}</td>'
                        f'<td class="num">{len(r.pairs) or "—"}</td></tr>')
            n_mid = sum(c["to"].startswith("int.") for c in ch[:-1])
            tiles = [(_kcal(max(tops), False) if tops else "—", "highest TS, kcal/mol",
                      "The route's highest TS minus the lowest start conformer"),
                     (str(len(ch)), "steps", "Each step is its own TS, with an IRC joining the species on either side"),
                     (str(n_mid), "intermediates", "Species between the steps that are neither start nor end"),
                     (_kcal(ch[-1]["hi"]), "ΔE, kcal/mol", "The route's last IRC end minus the lowest start conformer")]
            links = [drawn_as.get((id(r), n)) for n in range(len(ch))]
            # The species along the route, drawn: each level at the geometry its energy is read from.
            smis = [picture(r.steps[0], 0)]
            for n in range(1, len(r.steps)):
                a, b = r.steps[n - 1], r.steps[n]
                ea = float(a.energies[-1]) if a.energies is not None else None
                eb = float(b.energies[0]) if b.energies is not None else None
                smis.append(picture(a, -1) if eb is None or (ea is not None and ea <= eb) else picture(b, 0))
            smis.append(picture(r.steps[-1], -1))
            scheme = []
            for j, smi in enumerate(smis):
                name = ch[0]["from"] if j == 0 else ch[j - 1]["to"]
                img, label = pictures.get(smi, ("", ""))
                scheme.append(f'<div class="sp"{_title(label)}><div class="img">{img}</div><div class="nm">{_e(name)}</div></div>')
                if j < len(ch):
                    c = ch[j]
                    scheme.append(f'<div class="step-arrow"><span>TS {j + 1}</span><span class="arr">→</span>'
                                  f'<span>{_kcal(c["barrier"], False) if c["barrier"] is not None else "—"}</span></div>')
            hardest = max(range(len(ch)), key=lambda i: ch[i]["ts"] if ch[i]["ts"] is not None else -1e9)
            rows = []
            for n, (c, st) in enumerate(zip(ch, r.steps)):
                uid = links[n]
                same = (f' <span class="note">same TS as {_e(uid.split("-")[0].replace("multistep", "Route").replace("direct", "Channel"))} '
                        f'{uid.split("-")[1]}{" step " + uid.split("-")[2] if uid.startswith("multistep") else ""}</span>'
                        if uid and uid != _uid(r, n) else "")
                num = f'<a href="#{uid}">{n + 1}</a>' if uid else str(n + 1)
                tag = ' <span class="badge">highest TS</span>' if n == hardest and len(ch) > 1 else ""
                bonds = lambda xs: _e(", ".join(_bond_name(st.symbols, x) for x in xs) or "–")
                rows.append(f'<tr><td class="nm">{num}{tag}{same}</td>'
                            f'<td><span{_title(c["from_smiles"])}>{_e(c["from"])}</span> → <span{_title(c["to_smiles"])}>{_e(c["to"])}</span></td>'
                            f'<td>{bonds(st.broken)}</td><td>{bonds(st.formed)}</td>'
                            f'<td class="num">{_kcal(c["barrier"], False) if c["barrier"] is not None else "—"}</td>'
                            f'<td class="num">{_kcal(c["ts"])}</td>'
                            f'<td class="num">{_kcal(c["hi"] - c["lo"]) if c["hi"] is not None and c["lo"] is not None else "—"}</td></tr>')
            heads = [("Step", "click a step to see its TS, IRC and arrows", ""), ("From → to", "", ""),
                     ("breaks", "bonds read from distances at the IRC ends; atoms numbered from 1 as in the xyz files", ""),
                     ("forms", "", ""), ("ΔE‡", "TS minus the species the step starts from, kcal/mol", "num"),
                     ("TS", "TS minus the lowest start conformer, kcal/mol", "num"),
                     ("ΔE", "what the step gives minus what it starts from, kcal/mol", "num")]
            note = (f'No single step joins start and end: the reaction goes through {n_mid} intermediate{"s" if n_mid != 1 else ""}. '
                    if n_mid else "")
            climbs = [(i, c) for i, c in enumerate(ch) if c["barrier"] is not None and tops and c["barrier"] > max(tops) + 0.05]
            if climbs:
                i, c = max(climbs, key=lambda x: x[1]["barrier"])
                note += (f'Step {i + 1} climbs {_kcal(c["barrier"], False)} kcal/mol from {c["from"]}, which lies '
                         f'{_kcal(-c["lo"], False)} kcal/mol below the start: more than the highest TS above the start. ')
            panels.append(
                f'<div class="route{"" if k == 0 else " hide"}" data-route="{r.number}" id="route-{r.number}">'
                f'<div class="stats">{"".join(f"<div class=stat{_title(t)}><b>{_e(v)}</b><span>{_e(l)}</span></div>" for v, l, t in tiles)}</div>'
                f'<div class="card plot diagram"{_title("kcal/mol from the lowest start conformer; an intermediate at the lower of its two IRC ends")}>'
                f'{_chain_svg(ch, hue, links)}</div>'
                f'<div class="card scheme" style="--w:{max(96, min(130, (960 - 48 * len(ch)) // (len(ch) + 1) - 12))}px">{"".join(scheme)}</div>'
                f'<p class="note">{note}Under each arrow: the step\'s barrier from the species before it. Electronic energies, '
                f'kcal/mol. Click a TS or a step number to see it below.</p>'
                f'<div class="card tablewrap"><table class="steps"><thead><tr>'
                + "".join(f'<th class="{c}"{_title(t)}>{h}</th>' for h, t, c in heads)
                + f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></div>')
        lead = (f'<p class="lead"><b>{len(multi_order)}</b> route{"s" if len(multi_order) != 1 else ""} through intermediates, '
                'lowest highest TS first' + ('; click one to draw it.' if len(tabs) > 1 else '.') + '</p>')
        heads = [("Route", "routes whose steps join start and end through intermediates (alternate-channels/)", ""),
                 ("steps", "", "num"), ("highest TS", "the route's highest TS minus the lowest start conformer, kcal/mol", "num"),
                 ("ΔE", "the last IRC end minus the lowest start conformer, kcal/mol", "num"), ("via", "", ""),
                 ("pairs", "conformer pairs whose search reached one of the route's steps", "num")]
        table = ('<div class="card tablewrap rpick"><table class="chan"><thead><tr>'
                 + "".join(f'<th class="{c}"{_title(t)}>{h}</th>' for h, t, c in heads)
                 + f'</tr></thead><tbody>{"".join(tabs)}</tbody></table></div>')
        return lead + table + "".join(panels)

    # ---------------- per channel
    def per_channel() -> str:
        if not detail:
            return '<p class="missing">No channel has an IRC.</p>'
        more = f'<p class="note">+{skipped_detail} more in the table.</p>' if skipped_detail else ""
        return "".join(_channel_card(r, n, s) for r, n, s in detail) + more

    def _channel_card(r: _Route, n: int, s: _Step) -> str:
        from mepd import bond_orbitals as bo

        uid = _uid(r, n)
        title = r.name
        sub = []
        if r.kind == "multistep":
            c = chains[id(r)][n]
            title += f" · step {n + 1} of {len(r.steps)}: {c['from']} → {c['to']}"
            if c["barrier"] is not None:
                sub.append(f"ΔE‡ {_kcal(c['barrier'], False)} from {c['from']}")
            also = sorted({x.number for x in multi_order for m in range(len(x.steps))
                           if drawn_as.get((id(x), m)) == uid and x is not r})
            if also:
                sub.append(f"also in Route{'s' if len(also) > 1 else ''} " + ", ".join(map(str, also)))
        if rel(s.ts_energy) is not None:
            sub.append(f"TS {_kcal(rel(s.ts_energy))} kcal/mol")
        if s.broken or s.formed:
            sub.append("breaks " + (", ".join(_bond_name(s.symbols, b) for b in s.broken) or "–")
                       + " · forms " + (", ".join(_bond_name(s.symbols, b) for b in s.formed) or "–"))
        if s.connects and r.kind != "multistep":
            sub.append(s.connects)
        orb = s.orbitals
        frames_tip = ""
        if orb:
            src = [f'{orb["kept"]} from kept SCFs' if orb["kept"] else "",
                   f'{orb["single_points"]} single points' if orb["single_points"] else ""]
            frames_tip = (f'{len(orb["picked"])} of {len(s.frames)} IRC frames followed ({", ".join(x for x in src if x)})'
                          + (f'; surfaces at {len(orb["surf"]["pos"])} frames' if orb.get("surf") else "")
                          + (f'; no orbitals at {len(orb["failed"])} frames' if orb["failed"] else ""))
        if s.ts_energy is not None and s.energies is not None:
            gap = (float(s.energies.max()) - s.ts_energy) * KCAL
            if abs(gap) > 0.5:
                sub.append(f"IRC top {_kcal(gap)} kcal/mol from ts.energies")
        profile = _profile_svg(s, ref, orb["picked"] if orb else None, uid) \
            if s.energies is not None and ref is not None else '<p class="missing">No IRC energies.</p>'
        has_arrows = bool(orb and orb["arrows"])
        toggles = ""
        if has_arrows:
            toggles = (f'<label{_title("the chosen orbital as blue (+) and red (−) lobes, from the nearest frame with a stored grid")}>'
                       f'<input type="checkbox" id="{uid}-orbitals"{" checked" if orb.get("surf") else " disabled"}> orbitals</label>'
                       f'<label{_title(DEF_ARROW)}><input type="checkbox" id="{uid}-arrows" checked> arrows</label>')
        viewer = (f'<div class="viewer" id="{uid}-viewer"></div><div class="bar noprint"><button id="{uid}-play" '
                  f'title="play">▶</button><button id="{uid}-ts">TS</button><input type="range" id="{uid}-slider" min="0" '
                  f'value="0">{toggles}<span class="note" id="{uid}-label"></span></div>')
        right = f'<div class="plot"{_title("IRC energy, kcal/mol from the lowest start conformer")}>{profile}</div>'
        two_d = ""
        if orb is None:
            right += f'<p class="missing">No bond orbitals ({_e(s.orbital_error or "not computed")}).</p>'
        elif not orb["arrows"]:
            right += f'<p class="missing">No orbital changes by {bo.ACTIVE:g} or more.</p>'
        else:
            def legend(cls: str) -> str:
                return "".join(
                    f'<li><button class="pick" data-uid="{uid}" data-k="{k}"'
                    + _title(f'{round(a["max_moved"] * 100)} % moved; overlap down to {a["matched"]:.2f}'
                             + (" (loosely followed)" if a["matched"] < 0.8 else "") + "; click to draw its lobes")
                    + f'>{_swatch(a["color"])}{_e(a["name"])}{" ⚠" if a["matched"] < 0.8 else ""}</button></li>'
                    for k, a in enumerate(orb["arrows"]))
            more = (f'<li class="note">+{orb["n_active"] - len(orb["arrows"])} more changing</li>'
                    if orb["n_active"] > len(orb["arrows"]) else "")
            right += (f'<ul class="legend">{legend("3d")}{more}</ul>'
                      f'<div class="plot"{_title(DEF_MOVED + ". " + frames_tip)}>{_moved_svg(s, orb, uid)}</div>')
            try:
                svg2d = _arrows_2d_svg(s.symbols, s.frames[0], charge, s.formed, s.broken, orb["arrows"])
                tip2d = _title("reactant end of the IRC; small numbers: atoms; dot: tail, triangle: head")
                two_d = (f'<div class="card"><div class="grid2"><div class="mol2d"{tip2d}>{svg2d}</div>'
                         f'<div><ul class="legend">{legend("2d")}</ul></div></div></div>')
            except Exception as exc:
                log.warning("no 2D arrows for %s: %s", s.folder, exc)
                two_d = f'<p class="missing">No 2D drawing ({_e(str(exc)[:120])}).</p>'
        return (f'<section class="ch" id="{uid}"><h3>{_e(title)} <span class="sub">{_e(" · ".join(sub))}</span></h3>'
                f'<div class="card"><div class="grid2"><div>{viewer}</div><div>{right}</div></div></div>{two_d}</section>')

    # ---------------- files
    def files() -> str:
        items = [
            ("channels/", "channel_k/ts.xyz, irc.xyz (+ .energies, Hartree)"),
            ("alternate-channels/", "multistep routes: path.txt, step_n/ts.xyz, irc.xyz"),
            ("offtarget-exit-channels/", "TSs leading elsewhere"),
            ("conformers/", "start.xyz, end.xyz (+ .energies)"),
            ("ts/", "every TS and IRC computed"),
            ("pairs/", "each path search"),
            ("pair_mechanisms.json", "searched pairs and their bond changes"),
            ("atom_mapping.json", "end numbered onto the start"),
            ("network.json", "for mepd web"),
            ("stats.json", "counts and timings"),
            ("provenance.json", "command, versions, programs"),
            ("orbitals/", "Molden files of the run's SCFs"),
        ]
        present = [f"<li><code>{_e(n)}</code> {_e(w)}</li>" for n, w in items if (output / n.rstrip("/")).exists()]
        return f'<ul class="files">{"".join(present)}</ul>'

    def method() -> str:
        from mepd import bond_orbitals as bo

        return ('<details class="method"><summary>How the arrows are computed</summary><p>At each followed IRC frame the '
                'filled orbitals are localized into intrinsic bond orbitals (IBOs; Knizia, J. Chem. Theory Comput. 2013, '
                '9, 4834): one per bond and lone pair. Each is matched to the previous frame\'s by overlap (Knizia &amp; '
                f'Klein, Angew. Chem. Int. Ed. 2015, 54, 5518). Those whose atomic populations change by {bo.ACTIVE:g} or more '
                'are drawn: in 3D as the path of the orbital\'s charge center from the reactant end (tail) to the product '
                'end (head), in 2D from their atoms at the first frame to those at the last. "Moved" is the share of the '
                'pair now on other atoms. Same computation as mepd web\'s Bonds view; orbitals from the run\'s kept SCFs, '
                f'else single points at {_e(level)}.</p></details>')

    # ---------------- assemble
    sections = [
        f'<section id="reaction">{_guard(head_block)}</section>',
        _section("Conformers", "conformers", conformers),
        _section("Pairs searched", "pairs", pairs_block),
        _section("Channels", "channels", channel_table),
        _section("Routes through intermediates", "routes", routes_block) if multi_order else "",
        _section("TS, IRC and arrows", "detail", per_channel),
        _section("Files", "files", files),
        method(),
    ]
    data = {"conformers": _conformer_data(pools), "steps": [], "refine": SURFACE_REFINE}
    for r, n, s in detail:
        picked = s.orbitals["picked"] if s.orbitals else _even(len(s.frames), MAX_FRAMES, s.ts_index)
        ts_pos = picked.index(s.ts_index) if s.ts_index in picked else 0
        data["steps"].append({
            "uid": _uid(r, n), "n_frames": len(s.frames), "frame": picked, "ts_pos": ts_pos,
            "xyz": [_xyz_text(s.symbols, s.frames[i]) for i in picked],
            "kcal": [rel(float(s.energies[i])) if s.energies is not None else None for i in picked],
            "arrows": [{"name": a["name"], "color": a["color"], "centre": a["centre"]} for a in (s.orbitals or {}).get("arrows", [])],
            "surf": (s.orbitals or {}).get("surf"),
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
<h1>{_e(title)}</h1>
{"".join(sections)}
<footer>mepd {_e(version)} · report written in {took:.1f} s · 3D: 3Dmol.js (BSD-3-Clause)</footer>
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
