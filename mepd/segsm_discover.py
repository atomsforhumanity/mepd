"""Single-ended GSM discovery: split first, remap, fill later (`mepd segsm`).

For a reactant and a product, every (conformer, mechanism, direction) run drives single-ended GSM strings
(molecularGSM's SSM mode, mepd/pathminimizers/segsm.py) from its start toward the other end:

1. Driving coordinates from the bond graphs: BREAK for every bond the structure at hand has and the target lacks,
   ADD for every target bond it lacks. The target is the other end renumbered by an atom mapping (a mechanism).
2. One string. molecularGSM grows it from the start and stops once it is past one barrier.
3. Split point: the string's first interior minimum (a drop of `drop_kcal` on both sides), minimized, when it is not
   the start's molecule; else the string's last node, minimized. No TS optimization or IRC runs here.
4. The pair (structure the string started from, split point) is a discovered step. The run goes on from the split
   point; with `remap`, the target is re-mapped from it first (the fewest-edit mechanism to the other end).

A split point of the start's molecule is a return (the next string starts there, at most `max_returns` times); one of
the target's molecule ends the run. Each discovered step is searched and checked later by an ordinary path search
(in mepd web: the proposed reactions this run adds to Explore). Opt-in; nothing else calls this module.

This follows the split-first recursion of ASNEB / mepd's MSMEP: minima found along a path become new endpoints, and
TS searches run only on elementary pieces.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

KCAL = 627.509474


# ------------------------------------------------------------------ bond graphs and mappings

def bonds(structure) -> frozenset:
    """The bonded atom pairs (i < j, atoms from 0) of a structure, as SLAPMapper sees them."""
    from mepd.qcdata_structure_helpers import structure_to_molecule

    return frozenset(tuple(sorted((int(u), int(v)))) for u, v in structure_to_molecule(structure).edges())


def drive_toward(now, target) -> dict:
    """The driving coordinates from one bond graph to another: {"break": [...], "add": [...]}."""
    return {"break": sorted(set(now) - set(target)), "add": sorted(set(target) - set(now))}


def renumbered(atom_map, start_structure, end_structure):
    """`end_structure` in `start_structure`'s atom order under `atom_map`."""
    from mepd.atom_mapping import reorder_structure

    return reorder_structure(end_structure, [int(v) for v in atom_map.as_order()])


def mechanisms(start_structure, end_structure, run_inputs) -> list[dict]:
    """The distinct mechanisms from one structure to another: SLAPMapper's candidate mappings plus
    `atom_mapping_inputs.explore_mechanisms` more, one per set of bond edits (`_EditCount.same_mechanism`),
    fewest edits first. Each: {"map", "order", "edits"}."""
    from mepd.atom_mapping import _EditCount, check_atom_mapping
    from mepd.cli_common import _candidate_atom_maps

    atom_map = check_atom_mapping(start_structure, end_structure)
    if atom_map is None:
        return []
    ec = _EditCount(start_structure, end_structure)
    a_bonds, b_bonds = bonds(start_structure), bonds(end_structure)

    def edits(order):
        # The bond changes in the start's numbering (some mepd versions' _EditCount has no same_mechanism)
        mapped = {tuple(sorted((order.index(i), order.index(j)))) for i, j in b_bonds}
        return frozenset(a_bonds - mapped), frozenset(mapped - a_bonds)

    out: list[dict] = []
    maps = None
    if getattr(run_inputs.atom_mapping_inputs, "mapper", "slap") == "mappa":
        # MAPPA's mappings, one per mechanism (as `mepd channels --atom-mapping-mapper mappa`); none: SLAPMapper's
        from mepd.atom_mapping import _mappa_bases

        maps = _mappa_bases(start_structure, end_structure,
                            int(getattr(run_inputs.atom_mapping_inputs, "mappa_event_slack", 2)))
    if not maps:
        maps = _candidate_atom_maps(start_structure, end_structure, atom_map, run_inputs)
    for m in maps:
        order = tuple(int(v) for v in m.as_order())
        same = getattr(ec, "same_mechanism", None)
        if any((same(e["order"], order) if same else edits(list(e["order"])) == edits(list(order))) for e in out):
            continue
        out.append({"map": m, "order": order, "edits": int(ec.cost(order))})
    out.sort(key=lambda e: e["edits"])
    return out


class _Identity:
    """The identity atom mapping (`as_order` is all `renumbered` needs)."""

    def __init__(self, n: int):
        self.n = n

    def as_order(self):
        return list(range(self.n))


def first_interior_minimum(energies: list, drop_kcal: float) -> Optional[int]:
    """The first image below both a higher image before it and one after it by at least `drop_kcal`."""
    e = [x * KCAL for x in energies]
    for k in range(1, len(e) - 1):
        if max(e[:k]) - e[k] >= drop_kcal and max(e[k + 1:]) - e[k] >= drop_kcal and e[k] <= min(e[k - 1], e[k + 1]):
            return k
    return None



# ------------------------------------------------------------------ live view

class LiveWalk:
    """One run's walk for a live viewer (kind "segsm", mepd web's SegsmLive): every string so far with its
    driving coordinates, its energies on the run's scale (kcal/mol above `e_ref`), the driven bonds' lengths at
    each node, and where it split; the newest string grows while molecularGSM runs. The viewer's x axis is the path
    length: `arc` (Angstrom at each node, also per growth snapshot) and `split.relax` (how far the split point moved
    when it was minimized). Display only; no-op without a live viewer (MEPD_DRIVE_CHAIN_DIR)."""

    KEEP_FRAMES = 4      # strings whose geometries are kept (older ones keep energies and distances only)
    KEEP_DETAIL = 24     # strings whose driven-bond lengths and growth are kept (older ones: energies and arc only)

    def __init__(self, stream: str, *, tag: str, direction: str, mechanism: int, symbols: list, e_ref: Optional[float],
                 start_label: str, target_label: str):
        from mepd.progress import live_viewer_attached

        self.on = live_viewer_attached()
        self.stream = stream
        self.e_ref = e_ref
        self.data = {"tag": tag, "direction": direction, "mechanism": mechanism, "symbols": [str(x) for x in symbols],
                     "start_label": start_label, "target_label": target_label, "status": "starting", "stop": None,
                     "e_ref_hartree": None if e_ref is None else float(e_ref), "strings": []}
        self._t = 0.0
        # MSMEP searches split branches in threads (up to 4, one walk per pair): each string is its own entry, and
        # every change goes through this lock (before: all wrote to "the newest string", and one branch's growth
        # overwrote another's finished string)
        import threading

        self._lock = threading.RLock()

    def _entry(self, entry):
        return entry if entry is not None else (self.data["strings"][-1] if self.data["strings"] else None)

    def _kcal(self, e_hartree):
        return None if e_hartree is None or self.e_ref is None else round((float(e_hartree) - self.e_ref) * KCAL, 3)

    def _write(self, force: bool = False) -> None:
        with self._lock:
            self._write_locked(force)

    def _write_locked(self, force: bool) -> None:
        if not self.on or (not force and time.time() - self._t < 0.4):
            return
        from mepd.progress import write_live_state

        self._t = time.time()
        strings = self.data["strings"]
        for st in strings[:-self.KEEP_FRAMES]:
            st["frames"] = None
            for g in st.get("growth") or []:
                g.pop("arc", None)
        for st in strings[:-self.KEEP_DETAIL]:     # a long run: its old strings keep their energies and lengths only
            st.pop("dist", None)
            st.pop("growth", None)
        write_live_state(self.stream, "segsm", self.data)

    @staticmethod
    def _arc(frames_ang: list) -> list:
        """Path length (Angstrom) at each node: the viewer's x axis (plain Cartesian, consecutive nodes superposed)."""
        from mepd.pathminimizers.segsm import arc_lengths

        try:
            return [round(x, 3) for x in arc_lengths(frames_ang)]
        except Exception:  # noqa: BLE001   (display only)
            return None

    @staticmethod
    def _dists(drive: dict, frames_ang: list) -> dict:
        import math

        out = {}
        for kind in ("break", "add"):
            for i, j in drive.get(kind) or []:
                out[f"{i}-{j}"] = [round(math.dist(f[3 * i:3 * i + 3], f[3 * j:3 * j + 3]), 3) for f in frames_ang]
        return out

    def begin(self, index: Optional[int], drive: dict, node, came: str) -> dict:
        """A new string: its entry, which the string's other calls pass back (`entry=`)."""
        with self._lock:
            return self._begin(index, drive, node, came)

    def _begin(self, index, drive, node, came) -> dict:
        b = 0.529177210903
        if index is None:
            index = len(self.data["strings"])
        flat = [round(float(c) * b, 4) for r in node.structure.geometry for c in r]
        e0 = self._kcal(getattr(node, "_cached_energy", None))
        self.data["status"] = "growing"
        st = {"index": index, "came": came, "drive": {k: [list(p) for p in v] for k, v in drive.items()},
              "e0": e0, "energies": [e0], "frames": [flat], "arc": [0.0],
              "dist": self._dists(drive, [flat]), "split": None, "outcome": None, "gsm": None}
        self.data["strings"].append(st)
        self._write(force=True)
        return st

    def grow(self, blocks, entry: Optional[dict] = None) -> None:
        frames = [[round(float(c), 4) for xyz in coords for c in xyz] for _, coords in blocks]
        arc = self._arc(frames)
        with self._lock:
            st = self._entry(entry)
            if st is None or st.get("done"):     # a finished string keeps its final nodes
                return
            e0 = st["e0"] or 0.0
            st["energies"] = [round(e0 + float(v), 3) for v, _ in blocks]
            st["frames"] = frames
            st["arc"] = arc
            st["dist"] = self._dists(st["drive"], frames)
            self._write()

    def string_done(self, energies_hartree: list, nodes, gsm_stop: Optional[str], growth: Optional[list] = None,
                    arc: Optional[list] = None, jumps: Optional[list] = None, entry: Optional[dict] = None) -> None:
        """`arc`: each node's path length when the string was thinned (a windowed string keeps a sample of its nodes;
        the lengths come from all of them), else measured from `nodes`. `jumps`: node i to i + 1 is not a computed
        path (a conformer change on the way up): the view draws a gap there."""
        b = 0.529177210903
        frames = [[round(float(c) * b, 4) for r in n.structure.geometry for c in r] for n in nodes]
        arc = list(arc) if arc is not None and len(arc) == len(frames) else self._arc(frames)
        with self._lock:
            self._string_done(self._entry(entry), energies_hartree, frames, arc, gsm_stop, growth, jumps)

    def _string_done(self, st, energies_hartree, frames, arc, gsm_stop, growth, jumps) -> None:
        if st is None:
            return
        st.update(energies=[self._kcal(e) for e in energies_hartree], frames=frames, arc=arc,
                  dist=self._dists(st["drive"], frames), gsm=gsm_stop, done=True)
        st.pop("jumps", None)
        if jumps:
            st["jumps"] = [int(j) for j in jumps if 0 <= int(j) < len(frames) - 1]
        if growth:
            st["growth"] = [{"e": [self._kcal(x) for x in g["energies"]], "tip": g["tip"],
                             **({"arc": [round(x, 2) for x in g["arc"]]} if g.get("arc") else {})} for g in growth]
        self.data["status"] = "splitting"
        self._write(force=True)

    def split(self, label: str, image: int, energy_hartree, outcome: str, smiles: str = "",
              entry: Optional[dict] = None) -> None:
        with self._lock:
            st = self._entry(entry)
            if st is None:
                return
            self._split(st, label, image, energy_hartree, outcome, smiles)

    def _split(self, st, label, image, energy_hartree, outcome, smiles) -> None:
        st["split"] = {"label": label, "image": int(image), "energy": self._kcal(energy_hartree), "smiles": smiles}
        if outcome == "another conformer":
            st["split"]["conformer"] = True       # the start's molecule, another conformer: a split, not a return
        st["outcome"] = outcome
        self._write(force=True)

    def failed(self, why: str, entry: Optional[dict] = None) -> None:
        with self._lock:
            st = self._entry(entry)
            if st is not None:
                st["outcome"] = why
            self._write(force=True)

    def note(self, entry: Optional[dict], **fields) -> None:
        """Extra fields on a string's entry (e.g. its step check)."""
        with self._lock:
            st = self._entry(entry)
            if st is not None:
                st.update(fields)
            self._write(force=True)

    def finish(self, stop: Optional[str], reached: bool) -> None:
        self.data.update(status="done", stop=stop, reached=bool(reached))
        if self.on:
            from mepd.progress import _atomic_json_write, _stream_path

            fp = _stream_path(self.stream)
            if fp is not None:
                try:
                    _atomic_json_write(fp, {"kind": "segsm", "stream": self.stream, "label": self.stream,
                                            "data": self.data, "updated": time.time(), "finished": True})
                except Exception:  # noqa: BLE001
                    pass


# ------------------------------------------------------------------ one run

def discover_route(start, target, engine, *, ssm: dict, chain_parameters, remap: Optional[Callable] = None,
                   on_pair: Optional[Callable] = None, max_continuations: int = 4, max_returns: int = 2,
                   drop_kcal: float = 0.5, keep_strings: bool = True, live: Optional[LiveWalk] = None) -> dict:
    """One run from `start` (a minimum) toward `target` (the other end in `start`'s atom order).

    `ssm`: the string's parameters (SEGSM's). `remap(node) -> (new target | None, record)`: re-maps a new endpoint.
    `on_pair(pair)`: called for every discovered step as it is found (live display).
    Returns {"steps", "pairs", "stop", "reached", "grad_calls", "wall_s"}."""
    from mepd.chain import Chain
    from mepd.compare import same_molecule
    from mepd.compute import minimize
    from mepd.conformer_changes import same_conformer
    from mepd.pathminimizers.segsm import MAX_DRIVE, SEGSM, SSMFailed

    cutoff = float(ssm.get("conformer_rmsd_cutoff") or 0.1)

    def label(node, ref) -> str:
        return "A" if same_molecule(node, ref) else "B" if same_molecule(node, target) else "new"

    def energy(node):
        try:
            return float(node.energy)
        except Exception:  # noqa: BLE001
            return None

    def plain(node) -> dict:
        s = node.structure
        return {"symbols": [str(x) for x in s.symbols], "geometry": [list(map(float, r)) for r in s.geometry],
                "charge": int(s.charge), "multiplicity": int(s.multiplicity)}

    target_bonds = bonds(target.structure)
    steps, pairs, seen = [], [], set()
    visited = [start]          # minima the route has stood on: a conformer split back onto one of them ends it
    node, came, node_key = start, "start", "start"
    n_cont = n_ret = grad_calls = 0
    stop, reached = None, False
    t0 = time.time()
    while True:
        now = bonds(node.structure)
        drive = drive_toward(now, target_bonds)
        if not drive["break"] and not drive["add"]:
            reached = same_molecule(node, target)
            stop = "target reached" if reached else "the target's bond graph, another stereoisomer"
            break
        if came not in ("returned", "conformer"):
            if now in seen:
                stop = "a bond graph repeats"
                break
            seen.add(now)
        if len(drive["break"]) > MAX_DRIVE or len(drive["add"]) > MAX_DRIVE:
            stop = f"more than {MAX_DRIVE} bonds to break or form"
            break
        rec: dict = {"index": len(steps), "from": came, "drive": drive}
        steps.append(rec)
        chain = Chain.model_validate({"nodes": [node, node], "parameters": chain_parameters})
        s = SEGSM(initial_chain=chain, engine=engine, parameters=SimpleNamespace(**ssm), drive=drive)
        if live is not None:
            if getattr(node, "_cached_energy", None) is None:
                try:
                    node._cached_energy = float(engine.compute_energies([node])[0])
                except Exception:  # noqa: BLE001
                    pass
            live.begin(rec["index"], drive, node, came)
            s.on_live = live.grow
            s.keep_growth = live.on
        try:
            s.optimize_chain()
        except SSMFailed as exc:
            rec["ssm"] = dict(exc.record)
            grad_calls += int(exc.record.get("grad_calls") or 0)
            stop = f"no string: {exc}"
            if live is not None:
                live.failed(stop)
            break
        except Exception as exc:  # noqa: BLE001
            rec["ssm"] = {"problem": f"{type(exc).__name__}: {exc}"[:300]}
            stop = f"no string: {type(exc).__name__}"
            if live is not None:
                live.failed(stop)
            break
        string = s.optimized
        e = [float(n.energy) for n in string.nodes]
        if live is not None:
            live.string_done(e, string.nodes, s.record.get("stop"), s.record.pop("growth", None),
                             arc=s.record.get("arc"), jumps=(s.record.get("descent") or {}).get("jumps"))
        rec["ssm"] = dict(s.record)
        grad_calls += int(s.record.get("grad_calls") or 0)
        irc_ok = "ts_kcal" in (s.record.get("descent") or {})      # down by the TS's IRC to a minimized end
        rec["string"] = {"energies": e}
        if keep_strings:
            rec["string"]["structures"] = [plain(n) for n in string.nodes]

        # split point: the first interior minimum of another molecule, else the minimized last node
        x_node, x_image, y_node, y_image = node, 0, None, len(e) - 1
        try:
            k = first_interior_minimum(e, drop_kcal)
            if k is not None:
                mid = minimize(string.nodes[k], engine, check_frequencies=False)
                rec["interior_minimum"] = {"image": k, "label": label(mid, node)}
                if rec["interior_minimum"]["label"] == "A":
                    x_node, x_image = mid, k
                else:
                    y_node, y_image = mid, k
            if y_node is None:
                y_node = string.nodes[-1] if irc_ok else minimize(string.nodes[-1], engine, check_frequencies=False)
        except Exception as exc:  # noqa: BLE001
            rec["split"] = {"problem": f"{type(exc).__name__}: {exc}"[:300]}
            stop = "the split point did not minimize"
            if live is not None:
                live.failed(stop)
            break
        y_label = label(y_node, node)
        # down by IRC to another conformer of the start's molecule: a step of its own, split there
        conformer = (irc_ok and y_label == "A" and y_image == len(e) - 1
                     and not same_conformer(y_node, node, cutoff))
        rec["split"] = {"x_image": x_image, "y_image": y_image, "label": y_label, "energy": energy(y_node)}
        if conformer:
            rec["split"]["conformer"] = True
        if live is not None:
            smi = ""
            try:
                from mepd.web.chem import perceive_smiles

                smi = perceive_smiles(y_node.structure) or ""
            except Exception:  # noqa: BLE001
                pass
            live.split(y_label, y_image, energy(y_node), "another conformer" if conformer else
                       {"A": "returned", "B": "reached the other end"}.get(y_label, "new intermediate"), smi)
        if conformer and any(same_conformer(y_node, v, cutoff) for v in visited):
            rec["outcome"] = "back to a conformer already on the route"
            stop = "a conformer repeats"
            break
        if y_label == "A" and not conformer:
            rec["outcome"] = "returned"
            if n_ret >= max_returns:
                stop = "the strings return to their start's molecule"
                break
            n_ret += 1
            node, came = y_node, "returned"
            continue
        pair = {"step": rec["index"], "from_key": node_key, "x": plain(x_node), "y": plain(y_node),
                "e_x": energy(x_node), "e_y": energy(y_node), "label": y_label,
                "string_top": max(e[x_image:y_image + 1])}
        if conformer:
            pair["conformer"] = True
        pairs.append(pair)
        if on_pair is not None:
            pair["key"] = on_pair(pair)
        rec["outcome"] = ("split to the target" if y_label == "B" else "split at another conformer" if conformer
                          else "split to a new molecule")
        if y_label == "B":
            reached, stop = True, "target reached"
            break
        if n_cont >= max_continuations:
            stop = "continuation limit"
            break
        n_cont += 1
        node, came, node_key = y_node, "conformer" if conformer else "split point", pair.get("key") or node_key
        visited.append(node)
        if remap is not None:
            try:
                new_target, info = remap(node)
                rec["remap"] = info
                if live is not None and live.data["strings"]:
                    live.data["strings"][-1]["remap"] = {k: info.get(k) for k in ("n_mechanisms", "edits")}
                if new_target is not None:
                    target_bonds = bonds(new_target.structure)
            except Exception as exc:  # noqa: BLE001
                rec["remap"] = {"problem": f"{type(exc).__name__}: {exc}"[:300]}
    if live is not None:
        live.finish(stop, reached)
    return {"steps": steps, "pairs": pairs, "stop": stop, "reached": bool(reached), "grad_calls": grad_calls,
            "wall_s": round(time.time() - t0, 2)}


# ------------------------------------------------------------------ the scan

def _node(plain: dict):
    import numpy as np
    from qcdata import Structure

    from mepd.nodes.node import StructureNode

    return StructureNode(structure=Structure(symbols=plain["symbols"], geometry=np.asarray(plain["geometry"], float),
                                             charge=plain["charge"], multiplicity=plain["multiplicity"]))


def _xyz(plain: dict, comment: str = "") -> str:
    b = 0.529177210903
    lines = [str(len(plain["symbols"])), comment]
    lines += [f"{s} {x * b:.8f} {y * b:.8f} {z * b:.8f}" for s, (x, y, z) in zip(plain["symbols"], plain["geometry"])]
    return "\n".join(lines) + "\n"


def _run_job(job: dict) -> dict:
    """One run in a worker process: writes runs/<tag>.json and returns a short summary."""
    from mepd.inputs import RunInputs
    from mepd.progress import append_live_event

    out = Path(job["out"])
    ri = RunInputs.open(job["inputs"]) if job.get("inputs") else RunInputs()
    if job.get("explore_mechanisms") is not None:
        ri.atom_mapping_inputs.explore_mechanisms = int(job["explore_mechanisms"])
    if job.get("mapper"):
        ri.atom_mapping_inputs.mapper = str(job["mapper"])
    engine = ri.engine
    start, target, other = _node(job["start"]), _node(job["target"]), _node(job["other"])
    rec = {k: job[k] for k in ("tag", "direction", "conformer", "mechanism")}
    e_ref = job.get("e_ref")

    def remap(node):
        found = mechanisms(node.structure, other.structure, ri)
        if not found:
            return None, {"n_mechanisms": 0}
        best = found[0]
        return _node(_plain(renumbered(best["map"], node.structure, other.structure))), \
            {"n_mechanisms": len(found), "edits": best["edits"], "edits_all": [m["edits"] for m in found]}

    def on_pair(pair):
        k = f"{job['tag']}s{pair['step']}"
        rel = None if (pair.get("e_y") is None or e_ref is None) else round((pair["e_y"] - e_ref) * KCAL, 2)
        append_live_event({"event": "species", "index": k, "parent": pair["from_key"] if pair["from_key"] != "start"
                           else job["start_key"], "xyz": _xyz(pair["y"], f"{job['tag']} step {pair['step']}"),
                           "energy_hartree": pair.get("e_y"), "rel_energy_kcal": rel,
                           "caption": f"SE-GSM {job['tag']}, string {pair['step']}"})
        if pair["label"] == "B":
            append_live_event({"event": "reaction", "source": k, "target": job["target_key"]})
        return k

    ends = ("reactant", "product") if job["direction"] == "forward" else ("product", "reactant")
    live = LiveWalk(f"segsm_{job['tag']}", tag=job["tag"], direction=job["direction"], mechanism=job["mechanism"],
                    symbols=job["start"]["symbols"], e_ref=e_ref, start_label=ends[0], target_label=ends[1])
    t0 = time.time()
    try:
        res = discover_route(start, target, engine, ssm=job["ssm"], chain_parameters=ri.chain_inputs,
                             remap=remap if job["remap"] else None, on_pair=on_pair, live=live,
                             max_continuations=job["max_continuations"], max_returns=job["max_returns"])
        rec.update(res)
    except Exception as exc:  # noqa: BLE001
        import traceback

        rec["error"] = f"{type(exc).__name__}: {exc}"[:500]
        rec["traceback"] = traceback.format_exc()[-3000:]
    rec["wall_s"] = round(time.time() - t0, 2)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "runs" / f"{job['tag']}.json").write_text(json.dumps(rec))
    return {"tag": job["tag"], "stop": rec.get("stop"), "error": rec.get("error"), "n_pairs": len(rec.get("pairs") or []),
            "n_strings": len(rec.get("steps") or []), "grad_calls": rec.get("grad_calls"), "wall_s": rec["wall_s"]}


def _plain(structure) -> dict:
    return {"symbols": [str(x) for x in structure.symbols], "geometry": [list(map(float, r)) for r in structure.geometry],
            "charge": int(structure.charge), "multiplicity": int(structure.multiplicity)}


def scan(start, end, run_inputs, *, output: Path, inputs_path: Optional[Path] = None, pools=None,
         directions: str = "both", remap: bool = False, ssm: Optional[dict] = None, workers: int = 1,
         max_continuations: int = 4, max_returns: int = 2, max_mechanisms: int = 0,
         explore_mechanisms: Optional[int] = None, given_mapping: bool = False, log=print) -> dict:
    """Every (conformer, mechanism, direction) run for the pair `start` -> `end` (minima, same atoms).
    `pools`: (reactant conformers, product conformers), each lowest first; default: the two ends themselves.
    Writes runs/<tag>.json, pairs.xyz and summary.json into `output`."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pools = pools or ([start], [end])
    if given_mapping:
        # The two ends' own atom order: the bond changes between them as given (ends mapped by the user).
        from mepd.atom_mapping import _EditCount

        order = tuple(range(len(start.structure.symbols)))
        mechs = [{"map": _Identity(len(order)),
                  "order": order, "edits": int(_EditCount(start.structure, end.structure).cost(order))}]
    else:
        mechs = mechanisms(start.structure, end.structure, run_inputs)
    if max_mechanisms:
        mechs = mechs[:max_mechanisms]
    if not mechs:
        raise ValueError("no atom mapping between the two ends (are they the same atoms?)")
    log(f"{len(mechs)} mechanism(s), edits {[m['edits'] for m in mechs]}; pools {len(pools[0])} + {len(pools[1])}")
    e_ref = min(float(n.energy) for n in pools[0])
    ssm = dict(ssm or {})
    jobs = []
    for k, m in enumerate(mechs):
        fwd = _plain(renumbered(m["map"], start.structure, end.structure))
        inv = [0] * len(m["order"])
        for i, o in enumerate(m["order"]):
            inv[o] = i
        from mepd.atom_mapping import reorder_structure

        back = _plain(reorder_structure(start.structure, inv))
        common = {"out": str(output), "inputs": str(inputs_path) if inputs_path else None, "ssm": ssm, "remap": remap,
                  "max_continuations": max_continuations, "max_returns": max_returns, "e_ref": e_ref, "mechanism": k,
                  "explore_mechanisms": explore_mechanisms,
                  "mapper": getattr(run_inputs.atom_mapping_inputs, "mapper", "slap")}
        for c, conf in enumerate(pools[0]):
            jobs.append({**common, "tag": f"f{c}m{k}", "direction": "forward", "conformer": c,
                         "start": _plain(conf.structure), "target": fwd, "other": _plain(end.structure),
                         "start_key": "0", "target_key": "1"})
        if directions == "both":
            for c, conf in enumerate(pools[1]):
                jobs.append({**common, "tag": f"b{c}m{k}", "direction": "backward", "conformer": c,
                             "start": _plain(conf.structure), "target": back, "other": _plain(start.structure),
                             "start_key": "1", "target_key": "0"})
    log(f"{len(jobs)} run(s), {workers} worker(s)")
    summaries = []
    t0 = time.time()
    if workers <= 1:
        for j in jobs:
            summaries.append(_run_job(j))
            log(_line(summaries[-1], len(summaries), len(jobs)))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_job, j) for j in jobs]
            for f in as_completed(futs):
                summaries.append(f.result())
                log(_line(summaries[-1], len(summaries), len(jobs)))
    runs = [json.loads((output / "runs" / f"{s['tag']}.json").read_text()) for s in summaries]
    pairs = [{"run": r["tag"], **p} for r in runs for p in r.get("pairs") or []]
    with open(output / "pairs.xyz", "w") as fh:
        for p in pairs:
            for side in ("x", "y"):
                e = p.get("e_" + side)
                fh.write(_xyz(p[side], f"{p['run']} step {p['step']} {side} energy_hartree={e}"))
    summary = {"n_mechanisms": len(mechs), "mechanism_edits": [m["edits"] for m in mechs],
               "pools": [len(pools[0]), len(pools[1])], "directions": directions, "remap": remap,
               "n_runs": len(runs), "n_strings": sum(len(r.get("steps") or []) for r in runs),
               "n_pairs": len(pairs), "grad_calls": sum(int(r.get("grad_calls") or 0) for r in runs),
               "wall_s": round(time.time() - t0, 1), "e_ref_hartree": e_ref,
               "stops": _count(r.get("stop") or r.get("error") for r in runs),
               "runs": [{k: r.get(k) for k in ("tag", "direction", "conformer", "mechanism", "stop", "error",
                                                 "reached", "grad_calls", "wall_s")} | {"n_pairs": len(r.get("pairs") or [])}
                        for r in runs]}
    (output / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _count(items) -> dict:
    out: dict = {}
    for x in items:
        out[str(x)] = out.get(str(x), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _line(s: dict, i: int, n: int) -> str:
    return (f"[{i}/{n}] {s['tag']}: {s['error'] or s['stop']}; {s['n_strings']} string(s), {s['n_pairs']} step(s) found, "
            f"{s['grad_calls']} gradient calls, {s['wall_s']} s")
