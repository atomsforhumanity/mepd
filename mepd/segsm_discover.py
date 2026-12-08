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
    out: list[dict] = []
    for m in _candidate_atom_maps(start_structure, end_structure, atom_map, run_inputs):
        order = tuple(int(v) for v in m.as_order())
        if any(ec.same_mechanism(e["order"], order) for e in out):
            continue
        out.append({"map": m, "order": order, "edits": int(ec.cost(order))})
    out.sort(key=lambda e: e["edits"])
    return out


def first_interior_minimum(energies: list, drop_kcal: float) -> Optional[int]:
    """The first image below both a higher image before it and one after it by at least `drop_kcal`."""
    e = [x * KCAL for x in energies]
    for k in range(1, len(e) - 1):
        if max(e[:k]) - e[k] >= drop_kcal and max(e[k + 1:]) - e[k] >= drop_kcal and e[k] <= min(e[k - 1], e[k + 1]):
            return k
    return None


# ------------------------------------------------------------------ one run

def discover_route(start, target, engine, *, ssm: dict, chain_parameters, remap: Optional[Callable] = None,
                   on_pair: Optional[Callable] = None, max_continuations: int = 4, max_returns: int = 2,
                   drop_kcal: float = 0.5, keep_strings: bool = True) -> dict:
    """One run from `start` (a minimum) toward `target` (the other end in `start`'s atom order).

    `ssm`: the string's parameters (SEGSM's). `remap(node) -> (new target | None, record)`: re-maps a new endpoint.
    `on_pair(pair)`: called for every discovered step as it is found (live display).
    Returns {"steps", "pairs", "stop", "reached", "grad_calls", "wall_s"}."""
    from mepd.chain import Chain
    from mepd.compare import same_molecule
    from mepd.compute import minimize
    from mepd.pathminimizers.segsm import MAX_DRIVE, SEGSM, SSMFailed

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
        if came != "returned":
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
        try:
            s.optimize_chain()
        except SSMFailed as exc:
            rec["ssm"] = dict(exc.record)
            grad_calls += int(exc.record.get("grad_calls") or 0)
            stop = f"no string: {exc}"
            break
        except Exception as exc:  # noqa: BLE001
            rec["ssm"] = {"problem": f"{type(exc).__name__}: {exc}"[:300]}
            stop = f"no string: {type(exc).__name__}"
            break
        string = s.optimized
        e = [float(n.energy) for n in string.nodes]
        rec["ssm"] = dict(s.record)
        grad_calls += int(s.record.get("grad_calls") or 0)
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
                y_node = minimize(string.nodes[-1], engine, check_frequencies=False)
        except Exception as exc:  # noqa: BLE001
            rec["split"] = {"problem": f"{type(exc).__name__}: {exc}"[:300]}
            stop = "the split point did not minimize"
            break
        y_label = label(y_node, node)
        rec["split"] = {"x_image": x_image, "y_image": y_image, "label": y_label, "energy": energy(y_node)}
        if y_label == "A":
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
        pairs.append(pair)
        if on_pair is not None:
            pair["key"] = on_pair(pair)
        rec["outcome"] = "split to the target" if y_label == "B" else "split to a new molecule"
        if y_label == "B":
            reached, stop = True, "target reached"
            break
        if n_cont >= max_continuations:
            stop = "continuation limit"
            break
        n_cont += 1
        node, came, node_key = y_node, "split point", pair.get("key") or node_key
        if remap is not None:
            try:
                new_target, info = remap(node)
                rec["remap"] = info
                if new_target is not None:
                    target_bonds = bonds(new_target.structure)
            except Exception as exc:  # noqa: BLE001
                rec["remap"] = {"problem": f"{type(exc).__name__}: {exc}"[:300]}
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

    t0 = time.time()
    try:
        res = discover_route(start, target, engine, ssm=job["ssm"], chain_parameters=ri.chain_inputs,
                             remap=remap if job["remap"] else None, on_pair=on_pair,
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
         directions: str = "both", remap: bool = True, ssm: Optional[dict] = None, workers: int = 1,
         max_continuations: int = 4, max_returns: int = 2, max_mechanisms: int = 0,
         explore_mechanisms: Optional[int] = None, log=print) -> dict:
    """Every (conformer, mechanism, direction) run for the pair `start` -> `end` (minima, same atoms).
    `pools`: (reactant conformers, product conformers), each lowest first; default: the two ends themselves.
    Writes runs/<tag>.json, pairs.xyz and summary.json into `output`."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pools = pools or ([start], [end])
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
                  "explore_mechanisms": explore_mechanisms}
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
