"""Deep channels: the ASNEB recursion at the level of `mepd channels` (opt-in, `mepd deep-channels`).

A *decision* is an unordered pair of species. Searching it in full is one `mepd channels` call between them
(conformers of both, mechanisms, built pairs, a path search per chosen pair, TS + IRC per path), with every
split left to this driver (`defer_split_pieces`, split depth 0): the root call searches all its pairs, deeper
calls the top `per_mechanism` pairs of each mechanism. What a call finds opens new decisions, as ASNEB's
minima splits open new bands:

- every piece a path search split off (its band ends, minimized here), unless both ends are one species;
- every verified step whose two species are not the decision's own (ASNEB re-runs the piece that holds it).

A piece of a call at lineage depth d is at depth d + 1. A pair not yet searched in full is searched in full
there (when d + 1 <= `max_depth`, -1 = no limit); a pair already searched gets the piece's own geometries
searched as found ("candidate 0"), at most `as_found` times per pair. Species are told apart by their bond
graph (`species_key`, which leaves out bonds to alkali and alkaline-earth ions), and each species samples its conformers once for the whole run.

Depth by depth; within a depth the calls run in parallel (`workers` cores shared between them) and register in
decision order. The run ends when nothing is left to open or at `budget` path searches (a run that hits the
budget says so: it cannot tell that it found everything). The answer is the route from start to end through
verified steps whose highest TS is lowest (`minmax_rounds.bottleneck`), measured from the lowest reactant
conformer found.

Layout of `output`: species/ (registry.json, representatives.xyz, <sid>/pool.xyz), decisions/d<k>/ (full/ and
cand0_<j>/ are `mepd channels` folders; decision.json), calls.jsonl, edges.jsonl, levels.jsonl, run.json,
log.txt.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Callable, Optional

KCAL = 627.509474
ALL_PAIRS = 10 ** 6       # --atom-mapping-candidates for "search every built pair"


# ---------------------------------------------------------------- species
class SpeciesRegistry:
    """Species ids (s0, s1, ...) by bond graph (species_key: bonds to alkali and alkaline-earth ions left
    out), with one representative geometry each."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.by_key: dict[str, str] = {}
        self.reps: dict[str, object] = {}
        self.labels: dict[str, str] = {}

    def id(self, node) -> str:
        from mepd.minmax_rounds import species_label

        key = species_key(node)
        sid = self.by_key.get(key)
        if sid is None:
            sid = f"s{len(self.reps)}"
            self.by_key[key], self.reps[sid] = sid, node
            try:
                self.labels[sid] = species_label(node)
            except Exception:
                self.labels[sid] = "?"
            self.save()
        return sid

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        ids = list(self.reps)
        # one xyz block per species, each with its own elements (species come in different atom orders; a Chain
        # would write every frame with the first one's elements)
        text = "".join(self.reps[i].structure.to_xyz().rstrip("\n") + "\n" for i in ids)
        (self.folder / "representatives.xyz").write_text(text)
        (self.folder / "registry.json").write_text(json.dumps(
            {"ids": ids, "labels": self.labels, "keys": {v: k for k, v in self.by_key.items()}}, indent=1))


# Alkali and alkaline-earth ions: where one sits on a molecule (and its waters) does not make another species.
# Bonds to transition metals are kept (they are the chemistry in organometallic steps).
IONS = {"Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba"}


def _graph(node):
    """The bond graph, without bonds to IONS."""
    import networkx as nx

    types = node.graph.atom_types
    g = nx.Graph()
    for i, el in types.items():
        g.add_node(i, el=el)
    g.add_edges_from((u, v) for u, v in node.graph.edges() if types[u] not in IONS and types[v] not in IONS)
    return g


def species_key(node) -> str:
    """The same for two geometries of one species, whatever their atom numbering, conformation or where an
    alkali or alkaline-earth ion sits (minmax_rounds.species_key, without bonds to IONS)."""
    import networkx as nx

    return nx.weisfeiler_lehman_graph_hash(_graph(node), node_attr="el", iterations=4)


def map_pool(pool: list, node, cap: int = 500) -> Optional[list]:
    """`pool` (conformers of one species, one numbering) renumbered to `node`'s atoms: the bond-graph
    isomorphism (at most `cap` tried) under which the pool's first conformer lies closest to `node` (aligned
    RMSD). Energies are kept. None when the graphs are not isomorphic."""
    import itertools

    import numpy as np
    from networkx.algorithms import isomorphism as iso
    from qcdata import Structure

    from mepd.nodes.node import StructureNode

    gm = iso.GraphMatcher(_graph(node), _graph(pool[0]), node_match=lambda a, b: a["el"] == b["el"])
    target = np.asarray(node.structure.geometry, float)
    ref = np.asarray(pool[0].structure.geometry, float)
    best = None
    for m in itertools.islice(gm.isomorphisms_iter(), cap):
        perm = [m[i] for i in range(len(target))]          # node atom i <- pool atom perm[i]
        a, b = ref[perm] - ref[perm].mean(0), target - target.mean(0)
        u, _, vt = np.linalg.svd(a.T @ b)
        d = np.sign(np.linalg.det(u @ vt))
        rmsd = float(np.sqrt((((a @ (u @ np.diag([1, 1, d]) @ vt)) - b) ** 2).sum(1).mean()))
        if best is None or rmsd < best[0]:
            best = (rmsd, perm)
    if best is None:
        return None
    s0, out = node.structure, []
    for c in pool:
        n = StructureNode(structure=Structure(symbols=[str(x) for x in s0.symbols],
                                              geometry=np.asarray(c.structure.geometry, float)[best[1]],
                                              charge=s0.charge, multiplicity=s0.multiplicity))
        e = getattr(c, "_cached_energy", None)
        if e is not None:
            n._cached_energy = float(e)
        out.append(n)
    return out


def _write_nodes(nodes: list, fp: Path) -> None:
    from mepd.chain import Chain
    from mepd.inputs import ChainInputs

    fp.parent.mkdir(parents=True, exist_ok=True)
    Chain.model_validate({"nodes": list(nodes), "parameters": ChainInputs()}).write_to_disk(fp)


def _read_nodes(fp: Path, charge: int, multiplicity: int) -> list:
    from mepd.chain import Chain
    from mepd.inputs import ChainInputs

    return list(Chain.from_xyz(fp, ChainInputs(), charge=charge, spinmult=multiplicity).nodes)


def _node_from_xyz(text: str, charge: int, multiplicity: int):
    from qcdata import Structure

    from mepd.nodes.node import StructureNode

    try:                                   # Structure.to_xyz writes charge and multiplicity into the comment
        s = Structure.from_xyz(text)
    except Exception:
        s = Structure.from_xyz(text, charge=charge, multiplicity=multiplicity)
    return StructureNode(structure=s)


def _same_geometry(p, q) -> bool:
    import numpy as np

    try:
        return all(np.allclose(np.asarray(a.structure.geometry), np.asarray(b.structure.geometry), atol=1e-4)
                   for a, b in zip(p, q))
    except Exception:
        return False


# ---------------------------------------------------------------- one call
def _call(job: dict, ctx: dict) -> dict:
    """One `mepd channels` call (in a forked worker): runs it, then reads what it found. Returns the call's
    record: its path searches, its verified steps (IRC ends as xyz, TS energy) and its pieces (band ends,
    minimized here, with energies)."""
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from mepd.channel_search import ChannelSearchError, channels
    from mepd.compute import minimize
    from mepd.minmax_rounds import ts_edges
    from mepd.qcdata_structure_helpers import read_multiple_structure_from_file

    folder = Path(job["folder"])
    live = os.environ.get("MEPD_STREAM_LIVE", "").strip()
    if live:    # --stream-results: this call's path searches show their current bands (a forked worker: local)
        os.environ["MEPD_DRIVE_CHAIN_DIR"] = str(Path(live) / folder.parent.name / folder.name)
    q, m = ctx["charge"], ctx["multiplicity"]
    spent = ctx["spent"]
    rec = {"decision": job["decision"], "kind": job["kind"], "folder": str(folder), "depth": job["depth"],
           "seq": job["seq"]}
    with spent.get_lock():
        left = ctx["budget"] - spent.value
    if left <= 0:
        return rec | {"status": "skipped_budget", "path_searches": 0}
    profile = copy.deepcopy(ctx["run_inputs"])
    profile.path_min_inputs.defer_split_pieces = True
    profile.path_min_inputs.recursive_split_max_depth = 0
    a, b = (_node_from_xyz(x, q, m) for x in job["ends_xyz"])
    # the remaining budget shared by the calls that run at once (each would otherwise take all of it); one
    # process per path search (no branch pools: a call's splits are deferred anyway), so a depth's calls use
    # about `workers` cores together
    opts = dict(job["options"], max_path_searches=max(1, int(left) // max(1, int(job["at_once"]))),
                workers=int(job["width"]), parallel=False)
    t0 = time.perf_counter()
    try:
        channels(a, b, output=folder, profile=profile, **opts)
        rec["status"] = "done"
    except ChannelSearchError as exc:          # e.g. every pair split: the pieces are still on disk
        rec.update(status="no_channels", error=str(exc)[:300])
    except Exception as exc:
        rec.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:300])
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    try:
        st = json.loads((folder / "stats.json").read_text())
    except (OSError, ValueError):
        st = {}
    n = st.get("path_searches", st.get("n_path_searches"))
    if n is None:
        n = len(list((folder / "pairs").glob("*/tree")))
    rec["path_searches"] = int(n or 0)
    with spent.get_lock():
        spent.value += rec["path_searches"]
    rec["pools"] = {}
    for side in ("start", "end"):
        for name in (f"{side}_pool.xyz", f"{side}.xyz"):   # before the mirror merge when it was written
            if (folder / "conformers" / name).exists():
                rec["pools"][side] = str(folder / "conformers" / name)
                break
    try:
        rec["steps"] = [{"ts_e": e["ts_e"], "ends_xyz": e["ends_xyz"], "kind": e["kind"], "dir": e["dir"]}
                        for e in ts_edges(folder, q, m)]
    except Exception as exc:
        rec.update(steps=[], steps_error=f"{type(exc).__name__}: {exc}"[:300])
    pieces = []
    engine = profile.engine
    for fp in sorted(folder.glob("pairs/*/tree/node_*_deferred_*.xyz")):
        try:
            frames = read_multiple_structure_from_file(fp, charge=q, spinmult=m)
        except Exception:
            continue
        if len(frames) < 2:
            continue
        ends = []
        for s in (frames[0], frames[-1]):
            from mepd.nodes.node import StructureNode

            node = StructureNode(structure=s)
            try:
                node = minimize(node, engine)
                e = float(node.energy)
            except Exception:
                e = None
            ends.append({"xyz": node.structure.to_xyz(), "energy": e})
        pieces.append({"file": str(fp), "ends": ends})
    rec["pieces"] = pieces
    return rec


# ---------------------------------------------------------------- the driver
def run_deep_channels(start, end, *, output, profile=None, budget: int = 2000, per_mechanism: int = 3,
                      as_found: int = 3, max_depth: int = -1, workers: int = 6,
                      log: Optional[Callable[[str], None]] = None,
                      progress: Optional[Callable[[str, dict], None]] = None, **channel_options) -> dict:
    """Deep channels between `start` and `end` (StructureNodes, same atoms) into `output`. `profile`: a .toml
    path or RunInputs. `budget`: path searches over the run. `per_mechanism`: pairs per mechanism below the
    root (the root searches all). `as_found`: as-found searches per species pair. `max_depth`: deepest lineage
    depth searched in full (-1: no limit). `workers`: cores shared by the calls of a depth.
    `channel_options`: `ChannelsOptions` fields every call gets (n_conformers, explore_mechanisms, pair_from,
    atom_mapping_mapper, ...). `progress(event, info)`: "depth" when a depth's calls start ({depth, calls,
    pairs, as_found, spent, budget}), "depth_done" when they end (levels.jsonl's record). Returns run.json's
    record."""
    import multiprocessing

    from mepd.cli_common import _fork_map
    from mepd.inputs import RunInputs
    from mepd.minmax_rounds import bottleneck, path_to

    out = Path(output)
    if (out / "run.json").exists():
        raise FileExistsError(f"{out} holds an earlier deep-channels run (resuming one is not supported yet).")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a")

    def say(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        logf.write(line + "\n")
        logf.flush()
        (log or print)(line)

    ri = profile if isinstance(profile, RunInputs) else (RunInputs.open(profile) if profile else RunInputs())
    q, m = int(start.structure.charge), int(start.structure.multiplicity)
    base_opts = {"explore_mechanisms": 5, "pair_from": "start+end", **channel_options}
    for k in ("workers", "max_path_searches", "start_pool", "end_pool", "pairs_per_mechanism", "output",
              "atom_mapping_candidates", "built_cap_per_mechanism", "parallel"):
        base_opts.pop(k, None)
    reg = SpeciesRegistry(out / "species")
    r_id, p_id = reg.id(start), reg.id(end)
    if r_id == p_id:
        raise ValueError("start and end are one species (same bond graph): nothing for deep channels to connect.")
    ctx = {"run_inputs": ri, "charge": q, "multiplicity": m, "budget": int(budget),
           "spent": multiprocessing.get_context("fork").Value("i", 0)}
    run = {"status": "running", "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "start_species": r_id,
           "end_species": p_id, "caps": {"budget": budget, "per_mechanism": per_mechanism, "as_found": as_found,
                                         "max_depth": max_depth, "workers": workers},
           "channel_options": {k: str(v) for k, v in base_opts.items()}}
    (out / "run.json").write_text(json.dumps(run, indent=1))

    decisions: dict[tuple, dict] = {}
    pools: dict[str, Path] = {}             # sid -> species/<sid>/pool.xyz
    edges: list[dict] = []
    floor = [math.inf]
    files = {k: open(out / f"{k}.jsonl", "a") for k in ("calls", "edges", "levels")}
    seq = [0]

    def pool_for(sid: str, node) -> Optional[Path]:
        """The species' stored pool renumbered to `node`, written beside the call; None if it has none yet."""
        fp = pools.get(sid)
        if fp is None:
            return None
        try:
            mapped = map_pool(_read_nodes(fp, q, m), node)
        except Exception:
            mapped = None
        if not mapped:
            return None
        return mapped

    def store_pool(sid: str, fp: Optional[str]) -> None:
        if sid in pools or not fp:
            return
        try:
            nodes = _read_nodes(Path(fp), q, m)
        except Exception:
            return
        if nodes:
            dest = out / "species" / sid / "pool.xyz"
            _write_nodes(nodes, dest)
            pools[sid] = dest
            if sid == r_id:
                es = [float(n._cached_energy) for n in nodes if getattr(n, "_cached_energy", None) is not None]
                if es:
                    floor[0] = min(floor[0], min(es))

    pending = [((r_id, p_id), (start, end), None, 0)]
    depth, budget_hit = 0, False
    t_run = time.perf_counter()
    while pending and not budget_hit:
        jobs: list[dict] = []
        n_full = n_af = n_skip = 0
        for ids, (x, y), parent, d in pending:
            key = tuple(sorted(ids))
            rec = decisions.get(key)
            if rec is None:
                rec = {"id": f"d{len(decisions)}", "ids": list(key), "labels": [reg.labels[i] for i in key],
                       "depth": d, "parents": [], "full": False, "n_as_found": 0, "_cand0": []}
                decisions[key] = rec
                if max_depth < 0 or d <= max_depth:
                    rec["full"] = True
                    folder = out / "decisions" / rec["id"] / "full"
                    # built pairs (--pair-from start+end) are capped by --atom-mapping-candidates, not by
                    # pairs_per_mechanism: every built pair at the root, the lowest per_mechanism of each mechanism
                    # below it
                    opts = dict(base_opts, pairs_per_mechanism=0 if d == 0 else int(per_mechanism),
                                atom_mapping_candidates=ALL_PAIRS if d == 0 else int(per_mechanism),
                                built_cap_per_mechanism=d > 0)
                    for side, sid, node in (("start", ids[0], x), ("end", ids[1], y)):
                        mapped = pool_for(sid, node)
                        if mapped:
                            fp = out / "decisions" / rec["id"] / f"{side}_pool.xyz"
                            _write_nodes(mapped, fp)
                            opts[f"{side}_pool"] = fp
                    jobs.append({"decision": rec["id"], "kind": "full", "folder": str(folder), "depth": d,
                                 "ids": list(ids), "ends_xyz": [x.structure.to_xyz(), y.structure.to_xyz()],
                                 "options": opts})
                    n_full += 1
            if parent is not None:
                rec["parents"].append(parent)
                if rec["n_as_found"] >= as_found or any(_same_geometry((x, y), g) for g in rec["_cand0"]):
                    n_skip += 1
                    continue
                k = rec["n_as_found"]
                rec["n_as_found"] += 1
                rec["_cand0"].append((x, y))
                folder = out / "decisions" / rec["id"] / f"cand0_{k}"
                sp, ep = folder.parent / f"cand0_{k}_start.xyz", folder.parent / f"cand0_{k}_end.xyz"
                _write_nodes([x], sp)
                _write_nodes([y], ep)
                opts = dict(base_opts, pair_from="both", atom_mapping=False, explore_mechanisms=0,
                            pairs_per_mechanism=0, start_pool=sp, end_pool=ep)
                jobs.append({"decision": rec["id"], "kind": "as_found", "folder": str(folder), "depth": d,
                             "ids": list(ids), "ends_xyz": [x.structure.to_xyz(), y.structure.to_xyz()],
                             "options": opts})
                n_af += 1
        # as-found searches first (each one path search), then the full calls, in decision order
        jobs.sort(key=lambda j: (j["kind"] != "as_found", int(j["decision"][1:]), j["folder"]))
        n_calls = len(jobs)
        each = max(1, workers // max(1, n_calls)) if n_calls else 1
        at_once = max(1, min(n_calls, workers // each))
        for j in jobs:
            seq[0] += 1
            j["seq"], j["width"], j["at_once"] = seq[0], (1 if j["kind"] == "as_found" else each), at_once
        say(f"depth {depth}: {n_full} pairs searched in full, {n_af} as-found searches, {n_skip} as-found skipped "
            f"(cap or same geometry); {n_calls} calls, {at_once} at a time "
            f"({ctx['spent'].value} of {budget} path searches spent)")
        if progress is not None:
            progress("depth", {"depth": depth, "calls": n_calls, "pairs": n_full, "as_found": n_af,
                               "spent": ctx["spent"].value, "budget": budget})
        results = _fork_map(lambda j: _call(j, ctx), jobs, at_once) if jobs else []
        # ---- register in decision order
        nxt, n_open, n_fail = [], 0, 0
        by_id = {r["id"]: r for r in decisions.values()}
        for j, res in sorted(zip(jobs, results), key=lambda t: (int(t[0]["decision"][1:]), t[0]["folder"])):
            res = res or {"status": "failed", "path_searches": 0}
            rec = by_id[j["decision"]]
            if res.get("status") == "skipped_budget":
                budget_hit = True
            if res.get("status") == "failed":
                n_fail += 1
            if j["kind"] == "full":
                for side, sid in zip(("start", "end"), j["ids"]):
                    store_pool(sid, (res.get("pools") or {}).get(side))
            dset = set(rec["ids"])
            opened = []
            for st in res.get("steps") or []:
                ends = [_node_from_xyz(t, q, m) for t in st["ends_xyz"]]
                ids = [reg.id(n) for n in ends]
                if ids[0] == ids[1]:
                    continue
                e = {"ids": ids, "ts_e": float(st["ts_e"]), "kind": st["kind"], "dir": st["dir"],
                     "decision": rec["id"], "call": j["kind"], "seq": j["seq"], "depth": j["depth"]}
                edges.append(e)
                files["edges"].write(json.dumps(e) + "\n")
                if set(ids) != dset:
                    nxt.append((tuple(ids), tuple(ends), {"decision": rec["id"], "kind": "step_pair"}, j["depth"] + 1))
                    opened.append(ids)
            for pc in res.get("pieces") or []:
                ends = [_node_from_xyz(x["xyz"], q, m) for x in pc["ends"]]
                for n, x in zip(ends, pc["ends"]):
                    if x.get("energy") is not None:
                        n._cached_energy = x["energy"]
                ids = [reg.id(n) for n in ends]
                if r_id in ids:
                    for sid, n, x in zip(ids, ends, pc["ends"]):
                        if sid == r_id and x.get("energy") is not None and float(x["energy"]) < floor[0]:
                            floor[0] = float(x["energy"])
                            _write_nodes([n], out / "species" / r_id / "floor.xyz")   # the report's reference
                if ids[0] == ids[1]:
                    continue                          # a conformer change
                nxt.append((tuple(ids), tuple(ends), {"decision": rec["id"], "kind": "piece"}, j["depth"] + 1))
                opened.append(ids)
            n_open += len(opened)
            files["calls"].write(json.dumps({k: v for k, v in res.items() if k not in ("steps", "pieces")}
                                            | {"n_steps": len(res.get("steps") or []),
                                               "n_pieces": len(res.get("pieces") or []), "opened": opened}) + "\n")
        for f in files.values():
            f.flush()
        for rec in decisions.values():
            folder = out / "decisions" / rec["id"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "decision.json").write_text(json.dumps({k: v for k, v in rec.items() if not k.startswith("_")},
                                                             indent=1))
        best_kcal, route = _route(edges, r_id, p_id, floor[0], bottleneck, path_to)
        lv = {"depth": depth, "path_searches": ctx["spent"].value, "calls": n_calls, "failed": n_fail,
              "opened": n_open, "species": len(reg.reps), "pairs": len(decisions), "best_kcal": best_kcal,
              "route": route, "floor_hartree": floor[0], "seconds": round(time.perf_counter() - t_run, 1)}
        if progress is not None:
            progress("depth_done", lv)
        files["levels"].write(json.dumps(lv) + "\n")
        files["levels"].flush()
        say(f"depth {depth} done: {n_open} pieces opened, {n_fail} calls failed; {len(reg.reps)} species, "
            f"{len(decisions)} pairs; best route {_fmt(best_kcal)} kcal/mol via {route}")
        if ctx["spent"].value >= budget:
            budget_hit = True
        pending = nxt
        depth += 1
    best_kcal, route = _route(edges, r_id, p_id, floor[0], bottleneck, path_to)
    route_steps = _route_steps(edges, route, floor[0], reg.labels)
    run.update(route_steps=route_steps, status="budget" if budget_hit or pending else "closed", finished=time.strftime("%Y-%m-%dT%H:%M:%S"),
               path_searches=ctx["spent"].value, pairs=len(decisions), species=len(reg.reps),
               best_route_kcal=best_kcal, route=route, route_labels=[reg.labels[s] for s in route],
               floor_hartree=floor[0], depth_reached=depth, openings_left=len(pending),
               seconds=round(time.perf_counter() - t_run, 1))
    (out / "run.json").write_text(json.dumps(run, indent=1))
    say(f"{run['status']}: {run['path_searches']} path searches, {len(decisions)} pairs, best route "
        f"{_fmt(best_kcal)} kcal/mol via {' -> '.join(run['route_labels']) or 'none'}, {len(pending)} openings left")
    for f in files.values():
        f.close()
    logf.close()
    return run


def _route(edges, r_id, p_id, floor, bottleneck, path_to) -> tuple:
    """(highest TS of the best route in kcal/mol above `floor`, its species ids)."""
    if not edges or not math.isfinite(floor):
        return None, []
    best = bottleneck([{"keys": e["ids"], "ts_e": e["ts_e"]} for e in edges], r_id)
    if p_id not in best:
        return None, []
    steps = path_to(best, p_id)
    return round((best[p_id][0] - floor) * KCAL, 3), [r_id] + [s[2] for s in steps]


def _route_steps(edges, route, floor, labels) -> list:
    """Each step of `route`: its two species, the lowest TS between them (kcal/mol above `floor`) and the
    channels folder that holds it (ts.xyz, irc.xyz)."""
    out = []
    for a, b in zip(route, route[1:]):
        cands = [e for e in edges if set(e["ids"]) == {a, b}]
        if not cands:
            continue
        e = min(cands, key=lambda e: e["ts_e"])
        out.append({"from": a, "to": b, "from_label": labels.get(a, "?"), "to_label": labels.get(b, "?"),
                    "ts_kcal": round((e["ts_e"] - floor) * KCAL, 2), "folder": e["dir"]})
    return out


def _fmt(x) -> str:
    return "none" if x is None else f"{x:.2f}"


# ---------------------------------------------------------------- the channels-shaped results folder

def _edge_folder(out: Path, d: str) -> Path:
    """An edge's step folder, wherever the run was started from (edges.jsonl keeps it as given)."""
    k = str(d).find("decisions/")
    return out / str(d)[k:] if k >= 0 else Path(d)


def _copy_step(src: Path, dest: Path, decision: str) -> None:
    """A step folder's files (ts, irc, energies) into `dest`. Its members name the decision's own pairs, so they
    are prefixed with it (the report links ts_pair_* members to the root's pair table)."""
    import shutil

    dest.mkdir(parents=True, exist_ok=True)
    for fp in src.iterdir():
        if fp.is_file() and fp.name != "members.txt":
            shutil.copy2(fp, dest / fp.name)
    mf = src / "members.txt"
    if mf.is_file():
        lines = mf.read_text().splitlines()
        if decision != "d0":
            lines = [ln if (ln.startswith("connects:") or not ln.strip()) else f"{decision}/{ln.strip()}"
                     for ln in lines]
        (dest / "members.txt").write_text("\n".join(lines) + "\n")


def write_channels_folder(output) -> dict:
    """Lay a finished deep-channels run out as `mepd channels` lays out its results, so the channels report and
    summary read it: conformers/ (the reactant's and product's pools; the reactant's with the geometry the
    energies are measured from), channels/ (every step found between the reactant and product species, lowest
    first), alternate-channels/alternate_channel_0 (the lowest multistep route, when it has more than one step),
    offtarget-exit-channels/ (the lowest step from the reactant to each other species), and the root search's
    stats, pair tables and provenance. Earlier copies are replaced. Returns what it wrote."""
    import shutil

    out = Path(output)
    run = json.loads((out / "run.json").read_text())
    r_id, p_id = run["start_species"], run["end_species"]
    rx = json.loads((out / "reaction.json").read_text()) if (out / "reaction.json").is_file() else {}
    edges = [json.loads(ln) for ln in (out / "edges.jsonl").read_text().splitlines() if ln.strip()] \
        if (out / "edges.jsonl").is_file() else []
    labels = json.loads((out / "species" / "registry.json").read_text()).get("labels", {}) \
        if (out / "species" / "registry.json").is_file() else {}
    for name in ("conformers", "channels", "alternate-channels", "offtarget-exit-channels"):
        if (out / name).is_dir():
            shutil.rmtree(out / name)

    # conformers: the species pools; the reactant's lowest geometry first if a split found one below its pool
    q, m = int(rx.get("charge", 0)), int(rx.get("multiplicity", 1))
    for side, sid in (("start", r_id), ("end", p_id)):
        nodes = []
        for fp in (out / "species" / sid / "floor.xyz", out / "species" / sid / "pool.xyz"):
            if fp.is_file():
                nodes += _read_nodes(fp, q, m)
        if nodes:
            _write_nodes(nodes, out / "conformers" / f"{side}.xyz")

    root = out / "decisions" / "d0" / "full"
    for name in ("pair_mechanisms.json", "pair_candidates.json", "atom_mapping.json"):
        if (root / name).is_file():
            shutil.copy2(root / name, out / name)
    if (root / "provenance.json").is_file() and not (out / "provenance.json").is_file():
        shutil.copy2(root / "provenance.json", out / "provenance.json")
    stats = json.loads((root / "stats.json").read_text()) if (root / "stats.json").is_file() else {}
    for k in ("n_pairs_possible", "n_pairs"):     # the root's pairs are not the run's; no "searched X of Y"
        stats.pop(k, None)
    stats["n_path_searches"] = run.get("path_searches")
    stats["deep_channels"] = {k: run.get(k) for k in ("status", "caps", "pairs", "species", "depth_reached",
                                                       "openings_left", "best_route_kcal", "route_labels")}
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    def lowest(es):
        """Lowest first, one per step folder."""
        seen, keep = set(), []
        for e in sorted(es, key=lambda e: e["ts_e"]):
            f = _edge_folder(out, e["dir"])
            if f.is_dir() and f not in seen:
                seen.add(f)
                keep.append(e)
        return keep

    direct = lowest([e for e in edges if set(e["ids"]) == {r_id, p_id}])
    for k, e in enumerate(direct):
        _copy_step(_edge_folder(out, e["dir"]), out / "channels" / f"channel_{k}", e["decision"])
    route_steps = run.get("route_steps")
    if route_steps is None and run.get("route") and run.get("floor_hartree") is not None:    # older runs
        route_steps = _route_steps(edges, run["route"], run["floor_hartree"], labels)
    route_steps = route_steps or []
    multistep = len(route_steps) > 1
    if multistep:
        d = out / "alternate-channels" / "alternate_channel_0"
        lines = [labels.get(r_id, r_id)]
        for k, st in enumerate(route_steps):
            e = next((x for x in edges if str(_edge_folder(out, x["dir"])) == str(_edge_folder(out, st["folder"]))),
                     {"decision": "?"})
            _copy_step(_edge_folder(out, st["folder"]), d / f"step_{k}", e["decision"])
            lines += [f"  step_{k}", f"  -> {st['to_label']}"]
        (d / "path.txt").write_text("\n".join(lines) + "\n")
    exits = {}
    for e in sorted(edges, key=lambda e: e["ts_e"]):
        if r_id in e["ids"] and p_id not in e["ids"]:
            other = next(i for i in e["ids"] if i != r_id)
            if other not in exits and _edge_folder(out, e["dir"]).is_dir():
                exits[other] = e
    for k, e in enumerate(exits.values()):
        _copy_step(_edge_folder(out, e["dir"]), out / "offtarget-exit-channels" / f"offtarget_exit_channel_{k}",
                   e["decision"])
    return {"channels": len(direct), "multistep_routes": int(multistep), "offtarget_exits": len(exits)}
