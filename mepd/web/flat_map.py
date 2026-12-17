"""The map (Reactivity's Map): the workspace's species on a plane, and the reaction channels found between them.

One spot per species, however many conformers of it were sampled; one link per pair of species, holding the distinct
transition states found between them (the channels, lowest first). What a Reaction channels run does on the way is
kept as numbers on those: how many conformers a species has, how many TS searches ended in a channel, how many path
searches are still going. The detail stays in the run's own results page.

Which species a geometry is: its bonds as RDKit perceives them from the distances (connectivity only, no bond orders
or charges), written as a canonical string. Two geometries with the same bonds are one species.

Where a species sits: species of the same atoms are compared by the RMS difference of the sorted interatomic
distances (per element pair) of their lowest conformers (`channels_pes._fingerprint`: the same for any atom
numbering), placed by classical multidimensional scaling and then spread until they clear each other: distances on
the map are relative, not to scale. Species of other atoms are another island: no distance exists between them.

Only computed things are in it: minimized geometries, TSs and IRC energies. Nothing is interpolated.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

from mepd.web.channels_pes import _fingerprint, _frame, _read_multiframe

KCAL = 627.5094740631
SAME = 0.12       # Angstrom (RMS of sorted distances): closer than this is the same conformer (or the same TS)
PROFILE = 41      # points kept of an IRC's energies
LIVE_S = 45       # a path search whose stream was written this recently is running

_KEYS: dict = {}
_DRAWN: dict = {}


def _energies(fp: Path) -> list[float]:
    try:
        return [float(x) for x in fp.read_text().split()]
    except (OSError, ValueError):
        return []


def _rms(f, g) -> float:
    return float(np.sqrt(np.mean((f - g) ** 2)))


def _block(xyz: str) -> str:
    lines = xyz.strip().splitlines()
    return f"{lines[0].strip()}\n\n" + "\n".join(lines[2:]) + "\n"


def species_key(xyz: str) -> str:
    """The species a geometry is: its connectivity, canonical. Falls back to the atoms when RDKit cannot read it."""
    if xyz not in _KEYS:
        try:
            from rdkit import Chem, RDLogger
            from rdkit.Chem import rdDetermineBonds

            RDLogger.DisableLog("rdApp.*")
            mol = Chem.MolFromXYZBlock(_block(xyz))
            rdDetermineBonds.DetermineConnectivity(mol)
            key = Chem.MolToSmiles(mol)
        except Exception:      # noqa: BLE001
            key = "?" + "".join(sorted(_frame(xyz)[0]))
        if len(_KEYS) > 20000:
            _KEYS.clear()
        _KEYS[xyz] = key
    return _KEYS[xyz]


def _drawing(xyz: str) -> str:
    """A SMILES for a species' 2D drawing only (bond orders perceived, neutral); '' when there is none."""
    if xyz not in _DRAWN:
        try:
            from rdkit import Chem, RDLogger
            from rdkit.Chem import rdDetermineBonds

            RDLogger.DisableLog("rdApp.*")
            mol = Chem.MolFromXYZBlock(_block(xyz))
            rdDetermineBonds.DetermineBonds(mol, charge=0)
            out = Chem.MolToSmiles(Chem.RemoveHs(mol))
        except Exception:      # noqa: BLE001
            out = ""
        if len(_DRAWN) > 4000:
            _DRAWN.clear()
        _DRAWN[xyz] = out
    return _DRAWN[xyz]


class _Species:
    def __init__(self, key: str, atoms: str):
        self.key, self.atoms = key, atoms
        self.conformers: list[dict] = []
        self.name = self.sid = self.smiles = self.role = ""
        self.named = self.end = False      # a workspace molecule; an end of a run
        self.sampling = False
        self.changes = 0                   # TSs found between its own conformers

    def add(self, xyz: str, energy: Optional[float]) -> None:
        f = _fingerprint(*_frame(xyz))
        for c in self.conformers:
            if _rms(f, c["f"]) < SAME:
                if energy is not None and (c["e"] is None or energy < c["e"]):
                    c.update(e=energy, xyz=xyz)
                return
        self.conformers.append({"f": f, "e": energy, "xyz": xyz})

    def best(self) -> dict:
        known = [c for c in self.conformers if c["e"] is not None]
        return min(known, key=lambda c: c["e"]) if known else self.conformers[0]

    def floor(self) -> Optional[float]:
        return self.best()["e"]


class _Map:
    def __init__(self):
        self.species: dict[str, _Species] = {}
        self.channels: dict[tuple, list[dict]] = {}     # (key a, key b) sorted -> distinct TSs
        self.searching: Counter = Counter()
        self.waiting: Counter = Counter()

    def at(self, xyz: str, energy: Optional[float] = None) -> _Species:
        key = species_key(xyz)
        sp = self.species.get(key)
        if sp is None:
            sp = self.species[key] = _Species(key, "".join(sorted(_frame(xyz)[0])))
        sp.add(xyz, energy)
        return sp

    def ts(self, a: _Species, b: _Species, frames: list[str], es: list[float], job: str, name: str,
           start: Optional[_Species]) -> None:
        if a is b:
            a.changes += 1
            return
        top = int(np.argmax(es))
        flip = a.key > b.key
        if flip:      # stored the way the pair is keyed
            a, b, frames, es, top = b, a, frames[::-1], es[::-1], len(es) - 1 - top
        f = _fingerprint(*_frame(frames[top]))
        found = self.channels.setdefault((a.key, b.key), [])
        for c in found:
            if abs(c["e_ts"] - es[top]) * KCAL < 0.3 and _rms(f, c["f"]) < SAME:
                c["n"] += 1
                return
        keep = sorted({int(round(x)) for x in np.linspace(0, len(es) - 1, PROFILE)} | {top})
        found.append({"f": f, "e_ts": es[top], "profile": [es[k] for k in keep], "ts": frames[top], "job": job,
                      "name": name, "n": 1, "flip": flip, "from": start.key if start in (a, b) else None})


def _add_run(m: _Map, run: dict) -> None:
    out, job = Path(run["out"]), run["id"]
    conf = out / "conformers"
    start = None
    for side in ("start", "end"):
        fp = conf / f"{side}.xyz"
        if not fp.exists():
            continue
        frames, es = _read_multiframe(fp), _energies(conf / f"{side}.energies")
        seen = [m.at(xyz, es[k] if k < len(es) else None) for k, xyz in enumerate(frames)]
        for sp in seen:
            sp.end = True
        if seen:
            Counter(seen).most_common(1)[0][0].asked = True      # what the search was asked to join: always shown
        if side == "start" and seen:
            start = Counter(seen).most_common(1)[0][0]
    for fp in sorted((out / "ts").glob("*_irc.xyz")) if (out / "ts").is_dir() else []:
        frames, es = _read_multiframe(fp), _energies(fp.with_suffix(".energies"))
        if len(frames) < 3 or len(es) != len(frames):
            continue
        m.ts(m.at(frames[0], es[0]), m.at(frames[-1], es[-1]), frames, es, job, fp.name.removesuffix("_irc.xyz"), start)
    if not run.get("live"):
        return
    now = time.time()
    for fp in sorted((out.parent / "live").glob("pair_*.json")):      # its path searches still going
        try:
            d = json.loads(fp.read_text())
            if d.get("finished"):
                continue
            mons = [x for x in (d.get("monitors") or {}).values() if x and (x.get("geometry") or {}).get("frames")]
            mon = next((x for x in mons if x.get("active")), mons[-1] if mons else d)
            frames = (mon.get("geometry") or {}).get("frames") or []
            if len(frames) < 2:
                continue
            a, b = species_key(frames[0]), species_key(frames[-1])
            if a == b or a not in m.species or b not in m.species:
                continue
            (m.searching if now - float(d.get("updated") or 0) < LIVE_S else m.waiting)[tuple(sorted((a, b)))] += 1
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            continue


_PLACED: dict = {}     # atoms -> {species key: position}: a redrawn island keeps its species where they were


def _layout(atoms: str, group: list[_Species]) -> np.ndarray:
    n = len(group)
    size = [float(np.linalg.norm((X := _frame(s.best()["xyz"])[1]) - X.mean(axis=0), axis=1).max()) for s in group]
    room = max(13.0, 2.0 * max(size) + 7.0)      # centre to centre: two molecules, their names and a link between them
    if n == 1:
        P = np.zeros((1, 2))
    else:
        F = [s.best()["f"] for s in group]
        D = np.array([[_rms(a, b) for b in F] for a in F])
        J = np.eye(n) - 1.0 / n
        w, v = np.linalg.eigh(-0.5 * J @ (D ** 2) @ J)
        top = np.argsort(w)[::-1][:2]
        P = v[:, top] * np.sqrt(np.clip(w[top], 0, None))
        d = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(n) * 1e9
        near = float(d.min())
        P = P * (room / near if near > 1e-6 else 1.0)
        far = float(np.abs(P).max())
        most = max(1.0, 0.6 * n ** 0.5) * room      # compact: one distant species does not push the rest off the map
        if far > most:
            P = P * (most / far)
        rng = np.random.default_rng(0)
        for _ in range(300):
            moved = False
            for i in range(n):
                for j in range(i + 1, n):
                    u = P[j] - P[i]
                    r = float(np.linalg.norm(u))
                    if r >= room - 1e-9:
                        continue
                    u = u / r if r > 1e-6 else rng.normal(size=2) / 1.4
                    P[i] -= u * (room - r) / 2
                    P[j] += u * (room - r) / 2
                    moved = True
            if not moved:
                break
    old = _PLACED.get(atoms) or {}
    common = [k for k, s in enumerate(group) if s.key in old]
    if len(common) >= 2:      # turn (and mirror) the new layout onto where those species were
        a = P[common] - P[common].mean(axis=0)
        b = np.array([old[group[k].key] for k in common])
        u, _, vt = np.linalg.svd(a.T @ (b - b.mean(axis=0)))
        P = (P - P[common].mean(axis=0)) @ (u @ vt) + b.mean(axis=0)
    elif len(common) == 1:
        P = P - P[common[0]] + np.array(old[group[common[0]].key])
    else:
        P = P - P.mean(axis=0)
    _PLACED[atoms] = {s.key: P[k].tolist() for k, s in enumerate(group)}
    return P


def _lowest_route(height: dict, a: str, b: str) -> list:
    """The species from a to b along the path whose highest TS is lowest; [] with no path. `height`: species pair ->
    its lowest TS energy."""
    import heapq

    near: dict = {}
    for (x, y), e in height.items():
        near.setdefault(x, []).append((y, e))
        near.setdefault(y, []).append((x, e))
    best, back, heap = {a: float("-inf")}, {}, [(float("-inf"), a)]
    while heap:
        top, x = heapq.heappop(heap)
        if x == b:
            path = [b]
            while path[-1] != a:
                path.append(back[path[-1]])
            return path[::-1]
        if top > best.get(x, float("inf")):
            continue
        for y, e in near.get(x, []):
            if max(top, e) < best.get(y, float("inf")):
                best[y], back[y] = max(top, e), x
                heapq.heappush(heap, (best[y], y))
    return []


def _apart(isl: dict, rows: list) -> list:
    """One island for each reaction that was asked for (its two molecules, or the molecules of its route, in a
    row), and one for the molecules in none, so the page can set reactions side by side or one under another as
    the screen allows. A molecule of two reactions stands in both."""
    joined = lambda a, b: any({x["a"], x["b"]} == {a, b} and x["channels"] and not x["extra"] for x in isl["links"])      # noqa: E731
    units: list = []
    for a, b in isl["asked"]:
        way = [a, b] if joined(a, b) else next((w if w[0] == a else w[::-1] for w in isl["routes"] if {w[0], w[-1]} == {a, b}), [a, b])
        if not any(set(u) == set(way) for u in units):
            units.append(way)
    if not units:      # searches that did not say what they were asked: the rows as laid out
        lone = [k for row in rows if not any(k in (x["a"], x["b"]) and x["channels"] and not x["extra"] for x in isl["links"] for k in row) for k in row]
        units = [row for row in rows if not set(row) & set(lone)]
    taken = {k for u in units for k in u}
    lone = [q["id"] for q in isl["nodes"] if q["id"] not in taken]
    if len(units) + bool(lone) < 2:
        return [isl]
    xs = sorted({q["x"] for q in isl["nodes"]})
    step = min([b - a for a, b in zip(xs, xs[1:]) if b - a > 1.0] or [13.0])
    out = []
    for n, part in enumerate(units + ([lone] if lone else [])):
        new = {old: k for k, old in enumerate(part)}
        both = lambda pair: all(k in new for k in pair)      # noqa: E731
        nodes = [{**isl["nodes"][old], "id": new[old]} for old in part]
        if n < len(units):      # a reaction: in a row, in its order
            nodes = [{**q, "x": round((k - (len(nodes) - 1) / 2) * step, 3), "y": 0.0} for k, q in enumerate(nodes)]
        else:
            x0, y0 = sum(q["x"] for q in nodes) / len(nodes), max(q["y"] for q in nodes)
            nodes = [{**q, "x": round(q["x"] - x0, 3), "y": round(q["y"] - y0, 3)} for q in nodes]
        links = [{**x, "a": new[x["a"]], "b": new[x["b"]],
                  "channels": [{**c, "from": new.get(c["from"])} for c in x["channels"]]}
                 for x in isl["links"] if both((x["a"], x["b"]))]
        on = sum(1 for q in nodes if q["running"]) > 1 or (n == len(units) and any(q["running"] for q in nodes))
        out.append({**isl, "nodes": nodes, "links": links,
                    "routes": [[new[k] for k in way] for way in isl["routes"] if both(way)],
                    "hidden": isl["hidden"] if n == 0 else 0, "side": isl["side"] if n == 0 else 0,
                    "searching": isl["searching"] if on else 0, "waiting": isl["waiting"] if on else 0,
                    "checking": bool(isl["checking"] and on),
                    **{f: [[new[a], new[b]] for a, b in isl[f] if both((a, b))] for f in ("nothing", "asked", "live")}})
    return out


def flat_map(runs: list[dict], species: Optional[list[dict]] = None, side: bool = False) -> dict:
    """`runs`: [{"id", "out" (output folder), "live" (still running), "targets" (workspace ids of its ends)}].
    `species`: the workspace's own molecules [{"id", "name", "xyz", "energy", "smiles", "role"}]: on the map
    before any search. Barriers in kcal/mol above the lowest conformer of the species the run started from (of the
    lower end, for a channel that does not touch it).

    Shown: the workspace's molecules, the channels between them, and for a searched pair with no channel of its own
    the species on its lowest route (the one whose highest TS is lowest). Everything else a search came by is a side
    product: counted in `hidden`, shown only with `side`."""
    m = _Map()
    asked: list = []      # (species key, species key, still running) of every search
    checking: set = set()
    by_sid: dict = {}
    for sp in species or []:
        try:
            node = m.at(sp["xyz"], sp.get("energy"))
        except (ValueError, IndexError, KeyError):
            continue
        by_sid[sp.get("id")] = node
        better = sp.get("role") != "complex" or not node.named      # a molecule names its species before a complex
        if better:
            node.name, node.sid, node.role = sp.get("name") or "", sp.get("id") or "", sp.get("role") or "minimum"
            node.smiles = sp.get("smiles") or node.smiles
        node.named = True
    for run in runs:
        try:
            _add_run(m, run)
        except (OSError, ValueError, IndexError):
            continue
        ends = [by_sid[sid] for sid in run.get("targets") or [] if sid in by_sid]
        if len(ends) == 2 and ends[0].key != ends[1].key:
            asked.append((ends[0].key, ends[1].key, bool(run.get("live"))))
        if run.get("live"):
            for sp in ends:
                sp.sampling = True
            checking |= {k for pair, cs in m.channels.items() if any(c["job"] == run["id"] for c in cs) for k in pair}
    linked = {k for pair in list(m.channels) + list(m.searching) + list(m.waiting) for k in pair}
    islands: dict = {}
    for sp in m.species.values():
        # a complex that is no end of anything is not shown: its molecules are already there
        if sp.role == "complex" and not sp.end and sp.key not in linked and not sp.sampling:
            continue
        islands.setdefault(sp.atoms, []).append(sp)
    result = []
    for atoms, everyone in islands.items():
        inside = {s.key for s in everyone}
        pairs = [p for p in sorted(set(m.channels) | set(m.searching) | set(m.waiting)) if p[0] in inside and p[1] in inside]
        # the lowest route of every searched pair that has no channel of its own
        height = {p: min(c["e_ts"] for c in m.channels[p]) for p in pairs if m.channels.get(p)}
        route: set = set()
        routes: list = []
        reads: dict = {}      # pair -> the species its barriers are read from: the reactant that was asked about
        primary: set = set()      # the pairs that answer what was asked: a searched pair's own channels, or the steps of its route
        for a, b, _ in asked:
            if a not in inside or b not in inside:
                continue
            if tuple(sorted((a, b))) in height:
                primary.add(tuple(sorted((a, b))))
                reads.setdefault(tuple(sorted((a, b))), a)
                continue
            way = _lowest_route(height, a, b)
            route |= set(way)
            primary |= {tuple(sorted(p)) for p in zip(way, way[1:])}
            for x, y in zip(way, way[1:]):
                reads.setdefault(tuple(sorted((x, y))), x)
            if len(way) > 2 and way not in routes and way[::-1] not in routes:
                routes.append(way)
        if not primary:      # searches that did not say what they were asked: every channel answers
            primary = set(height)
        shown = [s for s in everyone if side or s.named or s.sampling or s.key in route or getattr(s, "asked", False)]
        if not shown:
            continue
        group = shown
        P = _layout(atoms, group)
        index = {s.key: k for k, s in enumerate(group)}
        rows: list = []
        if len(group) > 1:
            # in rows, each beside what it reacts to, so every barrier stands on one baseline
            beside: dict = {k: [] for k in range(len(group))}
            for x, y in pairs:
                if x in index and y in index and m.channels.get((x, y)) and (x, y) in primary:
                    beside[index[x]].append(index[y])
                    beside[index[y]].append(index[x])
            # one row for each reaction (molecules joined by channels); lone molecules share the last
            seen: set = set()
            minor = [k for k, sp in enumerate(group) if side and not (sp.named or sp.sampling or sp.key in route or getattr(sp, "asked", False))]
            for start in sorted(set(beside) - set(minor), key=lambda k: (len(beside[k]) != 1, k)):      # from an end of a chain
                if start in seen:
                    continue
                row, stack = [], [start]
                while stack:
                    k = stack.pop()
                    if k not in seen:
                        seen.add(k)
                        row.append(k)
                        stack.extend(sorted(beside[k], reverse=True))
                if len(row) == 1 and rows and all(not beside[k] for k in rows[-1]) and len(rows[-1]) < 3:
                    rows[-1].append(row[0])
                else:
                    rows.append(row)
            rows += [minor[q:q + 3] for q in range(0, len(minor), 3)]      # side products: in rows of their own, below
            d = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(len(group)) * 1e9
            step = max(13.0, float(d.min()))
            down = 0.0
            for row in rows:
                for at, k in enumerate(row):
                    P[k] = [(at - (len(row) - 1) / 2) * step, -down]
                down += step + (4.0 if side and row[0] in minor else 22.0)      # side products stand closer
        links = []
        for pair in pairs:
            if pair[0] not in index or pair[1] not in index:
                continue
            a, b = m.species[pair[0]], m.species[pair[1]]
            chans = []
            for c in sorted(m.channels.get(pair, []), key=lambda c: c["e_ts"]):
                first = reads.get(pair)      # asked one way: read that way, whichever way it was found
                src = m.species.get(first or c["from"]) if (first or c["from"]) else None
                floors = [x for x in ((src.floor(),) if src else (a.floor(), b.floor())) if x is not None]
                floor = min(floors) if floors else c["profile"][0]
                back = (first or c["from"]) == pair[1]      # read from the pair's second molecule: the stored order, turned
                chans.append({"barrier": round((c["e_ts"] - floor) * KCAL, 2), "from": index.get(first or c["from"]),
                              "profile": [round((e - floor) * KCAL, 2) for e in (c["profile"][::-1] if back else c["profile"])], "ts": c["ts"],
                              "job": c["job"], "name": c["name"], "searches": c["n"], "rev": bool(c.get("flip")) != back})
            links.append({"a": index[pair[0]], "b": index[pair[1]], "channels": chans, "extra": bool(chans and pair not in primary),
                          "searching": m.searching.get(pair, 0), "waiting": m.waiting.get(pair, 0)})
        searching = sum(m.searching.get(p, 0) for p in pairs)
        waiting = sum(m.waiting.get(p, 0) for p in pairs)
        above: dict = {}      # a molecule on a route: its energy above the route's start, kcal/mol
        for way in routes:
            f0 = m.species[way[0]].floor() if way[0] in m.species else None
            for key in way[1:]:
                f = m.species[key].floor() if key in m.species else None
                if f0 is not None and f is not None:
                    above.setdefault(key, round((f - f0) * KCAL, 1))
        nodes = []
        for k, s in enumerate(group):
            best = s.best()
            nodes.append({"id": k, "name": s.name, "sid": s.sid, "role": s.role, "smiles": s.smiles or _drawing(best["xyz"]),
                          "xyz": best["xyz"], "conformers": len(s.conformers), "changes": s.changes,
                          "known": bool(s.named or s.key in route or getattr(s, "asked", False)), "sampling": bool(s.sampling and not (searching or waiting)),
                          "running": bool(s.sampling), "via": bool(not s.named and s.key in route), "above": above.get(s.key), "x": round(float(P[k, 0]), 3), "y": round(float(P[k, 1]), 3)})
        joined = {tuple(sorted((x["a"], x["b"]))) for x in links if x["channels"]}
        nothing = [[index[a], index[b]] for a, b, live in asked
                   if not live and a in index and b in index and tuple(sorted((index[a], index[b]))) not in joined
                   and not (route & inside)]
        whole = ({"formula": atoms, "nodes": nodes, "links": links, "routes": [[index[k] for k in way] for way in routes if all(k in index for k in way)], "hidden": len(everyone) - len(shown) if not side else 0,
                       "side": sum(1 for s in everyone if not (s.named or s.sampling or s.key in route or getattr(s, "asked", False))),
                       "searching": searching, "waiting": waiting, "checking": bool(checking & inside), "nothing": nothing,
                       "asked": [[index[a], index[b]] for a, b, _ in asked if a in index and b in index],
                       "live": [[index[a], index[b]] for a, b, on in asked if on and a in index and b in index]})
        result.extend([whole] if side else _apart(whole, rows))
    return {"islands": result}


def ghost(fp: Path, rev: bool, a: str = "", b: str = "", n: int = 72) -> dict:
    """One path as `n` evenly spaced frames from reactant to product, each centred, for the map's moving
    molecule. The first frame is turned onto `a` and the last onto `b` (the two molecules as the map draws
    them), the turn blended along the way, so the molecule leaves one and arrives on the other; an end whose
    atoms are in another order is left as the path has it."""
    from scipy.spatial.transform import Rotation, Slerp

    frames = _read_multiframe(fp)
    if rev:
        frames = frames[::-1]
    symbols = list(_frame(frames[0])[0])
    X = np.array([_frame(f)[1] for f in frames], dtype=float)
    X -= X.mean(axis=1, keepdims=True)

    def onto(P, xyz):
        if not xyz:
            return None
        try:
            sym, Q = _frame(xyz)
        except Exception:
            return None
        if list(sym) != symbols:
            return None
        Q = np.asarray(Q, dtype=float)
        return Rotation.align_vectors(Q - Q.mean(axis=0), P)[0]

    r0, r1 = onto(X[0], a), onto(X[-1], b)
    keep = np.linspace(0, len(X) - 1, max(2, n))
    lo = np.floor(keep).astype(int)
    hi = np.minimum(lo + 1, len(X) - 1)
    w = (keep - lo)[:, None, None]
    Y = X[lo] * (1 - w) + X[hi] * w
    if r0 is not None or r1 is not None:
        r0, r1 = (r1 if r0 is None else r0), (r0 if r1 is None else r1)
        turns = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))(np.linspace(0.0, 1.0, len(Y)))
        Y = np.array([t.apply(y) for t, y in zip(turns, Y)])
    return {"symbols": symbols, "frames": np.round(Y, 3).tolist()}
