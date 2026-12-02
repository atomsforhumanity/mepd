"""Rounds after a MINMAX search: look for a route whose highest TS is lower (Jan, 2026-11-28).

MINMAX path-minimizes one built pair per elementary step, the one whose GI + GFN2-xTB peak is lowest; that score
often misranks pairs (on 32 KAIST reactions where every built pair was searched, the lowest-scored was the best
in 23, the best within the top 5 in 30). Rounds look further, one search at a time:

* Every TS a search found (route steps and off-target exits, of the MINMAX run and of every round) is an edge
  between the species at its IRC ends; species are molecular graphs without atom labels. The best route is the
  path from the reactant to the product whose highest TS is lowest (a bottleneck shortest path).
* A round first completes the network, as `mepd run --network-completion` does (Jan, 2026-11-28): one MINMAX
  search between two species found, never searched as a pair and not joined by a TS. `linear` (the default) pairs
  every species with the reactant and with the product; `all-to-all` pairs any two. A split route leaves such
  pairs behind: when A -> B splits at C and A -> C again at D, only C -> B was searched to the product, never
  D -> B; an off-target exit's far end was never searched onward at all. A pair is searched only if a route
  through it could be lower: the reactant reached one end and the other reaches the product without crossing a TS
  as high as the best route's highest. The pair with the lowest such bound goes first, searched from its
  reactant side.
* With no such pair, a round re-chooses: the best route's highest step, the MINMAX decisions above it (tree nodes that
  chose a built pair), and the next pair down one decision's ranked list (rank order, taking turns between the
  decisions, the innermost first; a pair scoring exactly as one tried is a duplicate and skipped), searched
  from that pair as given (`--minmax-root-as-given`; pieces below still choose).
* Rounds stop after `rounds`, or once no pair is left and `patience` re-choices in a row found nothing lower.

Each round's search is a `mepd channels --method minmax` run of its own, in <output>/rounds/round_<k>/out, with the
first run's settings. A lower route is written into <output> as one more channel (one step) or alternate channel
(several), its steps copied from wherever they were found, so results pages read it like any other.
State: <output>/rounds/network_rounds.json (`mepd minmax-more` continues from it).
"""
from __future__ import annotations

import heapq
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

HARTREE_TO_KCAL = 627.509474
TOL_KCAL = 0.5                      # lower by more than this, or it is the same route
STATE = "network_rounds.json"
_LEAF = re.compile(r"ts_pair_minmax_leaf_(\d+)")
# Flags a round's own search takes from the round, not from the first run.
_DROP_WITH_VALUE = {"--start", "--end", "--output", "-o", "--workers", "-j", "--minmax-rounds", "--minmax-patience",
                    "--minmax-completion", "--reaction", "--start-pool", "--end-pool"}
COMPLETION = ("linear", "all-to-all")
_DROP_FLAG = {"--minmax-root-as-given", "--minimize-ends", "--no-minimize-ends"}


def _log(message: str = "") -> None:
    from mepd.channel_search import _log as log

    log(message)


# ---------------------------------------------------------------- species and edges
def _floats(path: Path) -> list[float]:
    try:
        return [float(x) for x in path.read_text().split()]
    except (OSError, ValueError):
        return []


def _members(d: Path) -> tuple[str, list[str]]:
    try:
        lines = [x.strip() for x in (d / "members.txt").read_text().splitlines() if x.strip()]
    except OSError:
        return "", []
    connects = lines[0].removeprefix("connects:").strip() if lines and lines[0].startswith("connects:") else ""
    return connects, [x for x in lines if not x.startswith("connects:")]


def _frames(path: Path, charge: int, multiplicity: int) -> list:
    from mepd.nodes.node import StructureNode
    from mepd.structures import read_frames

    return [x if isinstance(x, StructureNode) else StructureNode(structure=x)
            for x in read_frames(path, charge=charge, multiplicity=multiplicity)]


def species_key(node) -> str:
    """The same for two geometries of one species, whatever their atom numbering or conformation."""
    import networkx as nx

    g = nx.Graph()
    for i, el in node.graph.atom_types.items():
        g.add_node(i, el=el)
    g.add_edges_from(node.graph.edges())
    return nx.weisfeiler_lehman_graph_hash(g, node_attr="el", iterations=4)


def species_label(node) -> str:
    """A SMILES for logs and route summaries (a box of ions named fragment by fragment, as the live labels are)."""
    try:
        from mepd import progress

        class _Two:
            nodes = [node, node]

        smiles = progress._endpoint_smiles_for_chain(_Two())[0]
        if smiles and smiles != "N/A":
            return smiles
    except Exception:
        pass
    try:
        from mepd.channel_search import _species_label

        return _species_label(node)
    except Exception:
        return "?"


def finished(folder: Path) -> bool:
    try:
        return json.loads((folder / "provenance.json").read_text()).get("returncode") == 0
    except (OSError, ValueError):
        return False


def ts_edges(folder: Path, charge: int, multiplicity: int) -> list[dict]:
    """Every classified TS of a channels output, as an edge between the species at its IRC ends."""
    out = []
    dirs = [("route", d) for d in sorted((folder / "channels").glob("channel_*"))]
    dirs += [("route", sd) for a in sorted((folder / "alternate-channels").glob("alternate_channel_*"))
             for sd in sorted(a.glob("step_*"))]
    dirs += [("offtarget", d) for d in sorted((folder / "offtarget-exit-channels").glob("offtarget_exit_channel_*"))]
    for kind, d in dirs:
        ts_e = _floats(d / "ts.energies")
        if not ts_e or not (d / "irc.xyz").exists():
            continue
        try:
            irc = _frames(d / "irc.xyz", charge, multiplicity)
        except Exception:
            continue
        ends = (irc[0], irc[-1])
        keys = [species_key(n) for n in ends]
        if keys[0] == keys[1]:
            continue                                   # a conformer change, not a reaction
        connects, members = _members(d)
        leaf = next((int(m.group(1)) for x in members if (m := _LEAF.fullmatch(x))), None)
        out.append({"kind": kind, "dir": str(d), "folder": str(folder), "leaf": leaf, "ts_e": ts_e[0],
                    "keys": keys, "labels": [species_label(n) for n in ends], "connects": connects,
                    "ends_xyz": [n.structure.to_xyz() for n in ends]})
    return out


def pair_key(a: str, b: str) -> list[str]:
    return sorted((a, b))


def searched_pairs(folder: Path, charge: int, multiplicity: int) -> set[tuple[str, str]]:
    """The species pairs a search in `folder` path-searched: the two ends of every MSMEP piece. A piece split at
    intermediates searched only its parts: A -> B split at C and A -> C again at D searched (A, B), (A, C), (C, B),
    (A, D), (D, C), never (D, B)."""
    tree = Path(folder) / "pairs" / "pair_minmax" / "tree"
    try:
        nodes = json.loads((tree / "tree.json").read_text())["nodes"]
    except (OSError, ValueError, KeyError):
        return set()
    out = set()
    for n in nodes:
        try:
            chain = _frames(tree / f"node_{n['index']}.xyz", charge, multiplicity)
        except Exception:
            continue                                   # a piece that failed before it had a path
        if len(chain) >= 2:
            out.add(tuple(pair_key(species_key(chain[0]), species_key(chain[-1]))))
    return out


def bottleneck(edges: list[dict], source: str) -> dict:
    """For every species reachable from `source`: (the lowest highest-TS energy of a path to it, the edge index it
    is reached by, the species before it)."""
    adj: dict[str, list] = {}
    for i, e in enumerate(edges):
        a, b = e["keys"]
        adj.setdefault(a, []).append((b, i))
        adj.setdefault(b, []).append((a, i))
    best = {source: (-math.inf, None, None)}
    heap = [(-math.inf, source)]
    while heap:
        cost, u = heapq.heappop(heap)
        if cost > best[u][0]:
            continue
        for v, i in adj.get(u, []):
            c = max(cost, edges[i]["ts_e"])
            if v not in best or c < best[v][0]:
                best[v] = (c, i, u)
                heapq.heappush(heap, (c, v))
    return best


def path_to(best: dict, target: str) -> list[tuple[int, str, str]]:
    """The edges of the best path to `target`, in order: (edge index, from species, to species)."""
    out, k = [], target
    while k in best and best[k][1] is not None:
        out.append((best[k][1], best[k][2], k))
        k = best[k][2]
    return list(reversed(out))


# ---------------------------------------------------------------- MINMAX decisions
def _tree_parents(folder: Path) -> dict:
    tree = json.loads((folder / "pairs" / "pair_minmax" / "tree" / "tree.json").read_text())
    return {int(n["index"]): n.get("parent") for n in tree["nodes"]}


def _decisions_of(folder: Path) -> set:
    return {int(d.name[1:]) for d in (folder / "minmax").glob("n*")
            if (d / "built_pairs" / "built_pairs.json").exists()}


def decision_chain(folder: str, leaf, contexts: dict) -> list:
    """The MINMAX decisions above a step, outermost first: those that led to its folder, then its folder's tree
    nodes above it that chose a built pair."""
    f = Path(folder)
    inherited = [list(x) for x in contexts.get(folder, [])]
    try:
        parents, chosen = _tree_parents(f), _decisions_of(f)
    except (OSError, ValueError):
        return inherited
    up, k = [], leaf
    while k is not None:
        up.append(k)
        k = parents.get(k)
    return inherited + [[folder, i] for i in reversed(up) if i in chosen]


def _entries(decision) -> list:
    folder, i = decision
    return json.loads((Path(folder) / "minmax" / f"n{i}" / "built_pairs" / "built_pairs.json").read_text())["entries"]


def round_args(argv: list[str]) -> list[str]:
    """The first run's `mepd channels` arguments a round repeats (everything but its ends, output, workers and
    rounds)."""
    args = list(argv[argv.index("channels") + 1:]) if "channels" in argv else list(argv)
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a in _DROP_WITH_VALUE:
            i += 2
            continue
        if a in _DROP_FLAG or a.split("=")[0] in _DROP_WITH_VALUE:
            i += 1
            continue
        out.append(a)
        i += 1
    return out


# ---------------------------------------------------------------- the rounds
class Rounds:
    def __init__(self, output: Path):
        self.output = Path(output).resolve()
        self.state_file = self.output / "rounds" / STATE
        self.state: Optional[dict] = json.loads(self.state_file.read_text()) if self.state_file.exists() else None
        if self.state is not None:
            self._recount()

    # -- setup
    def start(self, args: list[str], charge: int, multiplicity: int, workers: int, completion: str = "linear") -> None:
        from mepd.web.results import collect_channels

        floor = collect_channels(self.output, charge, multiplicity).get("barrier_floor_hartree")
        start = _frames(self.output / "conformers" / "start.xyz", charge, multiplicity)[0]
        end = _frames(self.output / "conformers" / "end.xyz", charge, multiplicity)[0]
        self.state = {"args": round_args(args), "charge": charge, "multiplicity": multiplicity, "workers": workers,
                      "floor": floor, "reactant": species_key(start), "product": species_key(end),
                      "reactant_label": species_label(start), "product_label": species_label(end),
                      "reactant_xyz": start.structure.to_xyz(), "product_xyz": end.structure.to_xyz(),
                      "completion": completion, "edges": [], "folders": [], "searched_pairs": [],
                      "pairs_followed": [pair_key(species_key(start), species_key(end))], "contexts": {}, "tried": {},
                      "written": [], "records": []}
        self._add(self.output)
        best, peak = self.best()
        self.state["best_peak"] = peak
        self.state["records"].append({"round": 0, "move": "MINMAX", "best_peak_kcal": self.kcal(peak)})
        self.save()

    def save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(self.state, indent=1) + "\n")

    def kcal(self, e) -> Optional[float]:
        if e is None or e == math.inf or self.state.get("floor") is None:
            return None
        return round((e - self.state["floor"]) * HARTREE_TO_KCAL, 2)

    def _add(self, folder: Path) -> list[dict]:
        edges = ts_edges(folder, self.state["charge"], self.state["multiplicity"])
        self.state["edges"] += edges
        self.state["folders"].append(str(folder))
        done = {tuple(x) for x in self.state["searched_pairs"]}
        done |= searched_pairs(folder, self.state["charge"], self.state["multiplicity"])
        self.state["searched_pairs"] = sorted(list(x) for x in done)
        return edges

    def _recount(self) -> None:
        """Which pairs were searched, from the searches themselves. Rounds saved before completion (2026-11-28)
        counted every species of a route as searched onward (`searched_onward`); their leads were searched to the
        product, and are recovered from the rounds' start files."""
        st = self.state
        charge, mult = st["charge"], st["multiplicity"]
        st.setdefault("completion", "linear")
        if "reactant_xyz" not in st:
            try:
                st["reactant_xyz"] = _frames(self.output / "conformers" / "start.xyz", charge, mult)[0].structure.to_xyz()
            except Exception:
                pass
        old = st.pop("searched_onward", None)
        if "pairs_followed" not in st:
            followed = [pair_key(st["reactant"], st["product"])]
            if old is not None:
                for rec in st.get("records", []):
                    if rec.get("move") != "lead":
                        continue
                    try:
                        node = _frames(self.output / "rounds" / f"round_{rec['round']}" / "start.xyz", charge, mult)[0]
                    except Exception:
                        continue
                    followed.append(pair_key(species_key(node), st["product"]))
            st["pairs_followed"] = followed
        done = set()
        for f in st.get("folders", []):
            done |= searched_pairs(Path(f), charge, mult)
        st["searched_pairs"] = sorted(list(x) for x in done)

    def best(self) -> tuple[dict, float]:
        b = bottleneck(self.state["edges"], self.state["reactant"])
        p = self.state["product"]
        return b, (b[p][0] if p in b else math.inf)

    def candidates(self, peak: float) -> list[dict]:
        """Pairs to complete, best first: two species found, not searched as a pair and not joined by a TS, such that
        the reactant reaches one (`a`) and the other (`b`) reaches the product without crossing a TS within 0.5
        kcal/mol of `peak`. `bound`: the lowest highest-TS a route through the pair could have."""
        st = self.state
        R, P = st["reactant"], st["product"]
        bR, bP = bottleneck(st["edges"], R), bottleneck(st["edges"], P)
        tol = TOL_KCAL / HARTREE_TO_KCAL
        done = {tuple(x) for x in st["searched_pairs"]} | {tuple(x) for x in st["pairs_followed"]}
        done |= {tuple(pair_key(*e["keys"])) for e in st["edges"]}
        inf = (math.inf, None, None)
        if st.get("completion", "linear") == "all-to-all":
            species = sorted(set(bR) | set(bP))
            pairs = [(x, y) for i, x in enumerate(species) for y in species[i + 1:]]
        else:
            pairs = [(R, y) for y in sorted(bP) if y not in (R, P)] + [(x, P) for x in sorted(bR) if x not in (R, P)]
        out = []
        for x, y in pairs:
            if tuple(pair_key(x, y)) in done:
                continue
            (bound, a, b) = min((max(bR.get(a, inf)[0], bP.get(b, inf)[0]), a, b) for a, b in ((x, y), (y, x)))
            if bound < peak - tol:
                out.append({"bound": bound, "a": a, "b": b})
        out.sort(key=lambda c: (c["bound"], c["a"], c["b"]))
        # Unique pairs (linear lists (R, y) and (x, P) separately; one pair can be both).
        seen, uniq = set(), []
        for c in out:
            k = tuple(pair_key(c["a"], c["b"]))
            if k not in seen:
                seen.add(k)
                uniq.append(c)
        return uniq

    def _species(self, key: str, side: str) -> tuple[str, str, str]:
        """(label, xyz, how it was found) for one end of a pair: `side` "R" for one the reactant reached, "P" for one
        that reaches the product."""
        st = self.state
        if key == st["reactant"]:
            return st["reactant_label"], st["reactant_xyz"], "the reactant"
        if key == st["product"]:
            return st["product_label"], st["product_xyz"], "the product"
        b = bottleneck(st["edges"], st["reactant"] if side == "R" else st["product"])
        edge = st["edges"][b[key][1]]
        i = edge["keys"].index(key)
        return edge["labels"][i], edge["ends_xyz"][i], ("off-target exit" if edge["kind"] == "offtarget"
                                                         else "route intermediate")

    # -- one search
    def _run(self, sub: Path, start_xyz: str, end_xyz: str, extra: list[str]) -> tuple[int, float, Path]:
        sub.mkdir(parents=True, exist_ok=True)
        for name, xyz in (("start.xyz", start_xyz), ("end.xyz", end_xyz)):
            (sub / name).write_text(xyz if xyz.endswith("\n") else xyz + "\n")
        out = sub / "out"
        cmd = [sys.executable, "-m", "mepd.cli", "channels", *self.state["args"], "--start", str(sub / "start.xyz"),
               "--end", str(sub / "end.xyz"), *extra, "--workers", str(self.state["workers"]), "--output", str(out)]
        (sub / "command.txt").write_text(" ".join(cmd) + "\n")
        t0 = time.time()
        with open(sub / "log.txt", "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        return rc, round(time.time() - t0, 1), out

    def one_round(self) -> dict:
        b, peak = self.best()
        k = 1
        while (self.output / "rounds" / f"round_{k}").exists():
            k += 1
        sub = self.output / "rounds" / f"round_{k}"
        rec: dict = {"round": k, "best_peak_before_kcal": self.kcal(peak)}
        cands = self.candidates(peak)
        if cands:
            c = cands[0]
            la, xa, how_a = self._species(c["a"], "R")
            lb, xb, how_b = self._species(c["b"], "P")
            rec.update(move="pair", species=la, to=lb, via=", ".join(h for h in (how_a, how_b) if not h.startswith("the "))
                       or None, bound_kcal=self.kcal(c["bound"]), n_pairs=len(cands))
            _log(f"MINMAX round {k}: completing {la} -> {lb}, never searched as a pair (a route through it could peak at "
                 f"{self.kcal(c['bound']):.1f} kcal/mol, below the best route's "
                 f"{self.kcal(peak) if peak < math.inf else '-'}).")
            self.state["pairs_followed"].append(pair_key(c["a"], c["b"]))
            rc, secs, out = self._run(sub, xa, xb, [])
        else:
            picked = self._next_choice(b, peak)
            if picked is None:
                rec["move"] = "nothing left"
                return rec
            chain, d, e, gap = picked
            rec.update(move="re-choose", decision=d, alternative=e["label"], mechanism=e.get("mechanism_text") or
                       e["mechanism"], score_above_chosen_kcal=round(gap, 2))
            _log(f"MINMAX round {k}: no pair left to complete; re-choosing at node {d[1]} of "
                 f"{Path(d[0]).name}: {e['label']} ({e.get('mechanism_text') or e['mechanism']}; scored "
                 f"{gap:+.1f} kcal/mol from the pair chosen), searched as given.")
            bp = Path(d[0]) / "minmax" / f"n{d[1]}" / "built_pairs"
            charge, mult = self.state["charge"], self.state["multiplicity"]
            s = _frames(bp / "start.xyz", charge, mult)[e["rank"]]
            t = _frames(bp / "end.xyz", charge, mult)[e["rank"]]
            rc, secs, out = self._run(sub, s.structure.to_xyz(), t.structure.to_xyz(),
                                      ["--minmax-root-as-given", "--no-minimize-ends"])
            self.state["contexts"][str(out)] = chain[:chain.index(d) + 1]
        rec.update(seconds=secs, returncode=rc)
        try:
            rec["scf_fallbacks"] = (sub / "log.txt").read_text(errors="replace").count("did not converge; converged with")
        except OSError:
            pass
        if rc != 0 or not finished(out):
            rec["outcome"] = "the search failed"
            _log(f"MINMAX round {k}: the search failed (exit {rc}); see {sub / 'log.txt'}.")
            return rec
        new = self._add(out)
        b2, peak2 = self.best()
        tol = TOL_KCAL / HARTREE_TO_KCAL
        rec.update(new_ts=len(new), lowest_new_ts_kcal=self.kcal(min((x["ts_e"] for x in new), default=None)),
                   best_peak_after_kcal=self.kcal(peak2), improved=bool(peak2 < peak - tol),
                   pairs_left=len(self.candidates(peak2)))
        if rec["improved"]:
            where = self._write_route(b2, k)
            rec["written_to"] = where
            _log(f"MINMAX round {k}: a lower route, highest TS {self.kcal(peak2):.1f} kcal/mol "
                 f"(was {self.kcal(peak) if peak < math.inf else 'no route'}): {where}.")
        else:
            _log(f"MINMAX round {k}: {len(new)} TS(s) found, none making a lower route "
                 f"(best {self.kcal(peak2) if peak2 < math.inf else 'none'}; {rec['pairs_left']} pair(s) left to complete).")
        self.state["best_peak"] = peak2
        return rec

    def _next_choice(self, b: dict, peak: float):
        """(decision chain, decision, entry, score above the chosen pair) for the next re-choice, or None."""
        if peak == math.inf:
            target_folder, target_leaf = str(self.output), 0
        else:
            idx = max((i for i, _, _ in path_to(b, self.state["product"])), key=lambda i: self.state["edges"][i]["ts_e"])
            target_folder, target_leaf = self.state["edges"][idx]["folder"], self.state["edges"][idx]["leaf"]
        chain = decision_chain(target_folder, target_leaf, self.state["contexts"])
        options = []
        for depth, d in enumerate(chain):
            key = f"{d[0]}::{d[1]}"
            done = set(self.state["tried"].get(key, ["built_0"]))
            entries = _entries(d)
            tried_scores = [e["score"] for e in entries if e["label"] in done]
            for e in entries:
                if e["label"] in done:
                    continue
                if any(abs(e["score"] - s) < 1e-6 for s in tried_scores):
                    done.add(e["label"])               # scored exactly as a tried pair: the same pair again
                    continue
                options.append((len(done), -depth, d, e, entries[0]["score"]))
                break
            self.state["tried"][key] = sorted(done)
        if not options:
            return None
        _, _, d, e, chosen = min(options, key=lambda o: (o[0], o[1]))
        key = f"{d[0]}::{d[1]}"
        self.state["tried"][key] = sorted(set(self.state["tried"][key]) | {e["label"]})
        return chain, d, e, e["score"] - chosen

    def _write_route(self, b: dict, k: int) -> str:
        """The best route into <output> as one more channel (one step) or alternate channel (several)."""
        steps = path_to(b, self.state["product"])
        charge, mult = self.state["charge"], self.state["multiplicity"]
        if len(steps) == 1:
            parent = self.output / "channels"
            n = 0
            while (parent / f"channel_{n}").exists():
                n += 1
            dirs = [parent / f"channel_{n}"]
        else:
            parent = self.output / "alternate-channels"
            n = 0
            while (parent / f"alternate_channel_{n}").exists():
                n += 1
            dirs = [parent / f"alternate_channel_{n}" / f"step_{j}" for j in range(len(steps))]
        labels = [self.state["reactant_label"]]
        for (i, a, z), d in zip(steps, dirs):
            e = self.state["edges"][i]
            src = Path(e["dir"])
            d.mkdir(parents=True, exist_ok=True)
            for name in ("ts.xyz", "ts.energies"):
                if (src / name).exists():
                    shutil.copyfile(src / name, d / name)
            frames = _frames(src / "irc.xyz", charge, mult)
            energies = _floats(src / "irc.energies")
            if e["keys"][0] != a:                      # the IRC as the route goes: from `a` to `z`
                frames, energies = frames[::-1], energies[::-1]
            from mepd.structures import write_xyz

            write_xyz(d / "irc.xyz", frames)
            if energies:
                (d / "irc.energies").write_text("\n".join(f"{x:.12f}" for x in energies) + "\n")
            la, lz = e["labels"] if e["keys"][0] == a else e["labels"][::-1]
            _, members = _members(src)
            (d / "members.txt").write_text(f"connects: {la} <-> {lz}\n" + "".join(f"{m}\n" for m in members))
            labels.append(lz)
        if len(steps) > 1:
            (parent / f"alternate_channel_{n}" / "path.txt").write_text(
                f"{len(steps)} step(s), {len(steps) - 1} intermediate(s), found by MINMAX round {k}\n  {labels[0]}\n"
                + "".join(f"  -> {x}\n" for x in labels[1:]))
        where = str(dirs[0] if len(steps) == 1 else dirs[0].parent)
        self.state["written"].append({"round": k, "folder": where})
        return where


def run_rounds(output: Path, *, rounds: int, patience: int = 2, args: Optional[list[str]] = None,
               charge: int = 0, multiplicity: int = 1, workers: int = 1,
               completion: Optional[str] = None) -> Optional[dict]:
    """Up to `rounds` rounds after the MINMAX run in `output` (or after the rounds already there). `args`: the
    run's `mepd channels` arguments, needed the first time only. `completion`: linear or all-to-all (default: what
    the rounds already there used, else linear)."""
    if completion is not None and completion not in COMPLETION:
        raise ValueError(f"completion is one of {', '.join(COMPLETION)}, not {completion!r}")
    from mepd import search_control

    r = Rounds(output)
    if r.state is None:
        if args is None:
            raise ValueError(f"{output} has no {STATE} yet: the first rounds need the run's arguments")
        r.start(args, charge, multiplicity, workers, completion or "linear")
    else:
        if workers:
            r.state["workers"] = workers
        if completion:
            r.state["completion"] = completion
    _log(f"MINMAX rounds: best route's highest TS {r.kcal(r.state['best_peak']) if r.state['best_peak'] < math.inf else '(no route yet)'}"
         f" kcal/mol; up to {rounds} round(s) ({r.state['completion']} completion), stopping early once no pair is "
         f"left to complete and {patience} re-choice(s) in a row find nothing lower.")
    misses = 0
    for _ in range(max(0, int(rounds))):
        if search_control.stop_requested():
            _log("MINMAX rounds: stop requested.")
            break
        rec = r.one_round()
        r.state["records"].append(rec)
        r.save()
        if rec.get("move") == "nothing left":
            _log("MINMAX rounds: no pair to complete and no untried pair at the decisions above the best route's "
                 "highest step.")
            break
        misses = 0 if rec.get("improved") or rec.get("move") in ("pair", "lead") else misses + 1
        if misses >= patience and not rec.get("pairs_left"):
            _log(f"MINMAX rounds: {misses} re-choice(s) in a row found nothing lower and no pair is left to "
                 "complete: done.")
            break
    return r.state


def minmax_more(
    output: Path,
    rounds: int = 3,
    patience: int = 2,
    workers: int = 0,
    completion: Optional[str] = None,
) -> None:
    """More rounds after a finished MINMAX run (`mepd channels --method minmax`): each one more MINMAX search
    looking for a route whose highest TS is lower (see mepd.minmax_rounds). Continues the rounds already in
    OUTPUT/rounds, or starts them from the run's recorded command line."""
    import typer

    from mepd.cli_common import print_log_on_stdout

    output = Path(output)
    print_log_on_stdout()
    r = Rounds(output)
    args = None
    charge, multiplicity = 0, 1
    if r.state is None:
        try:
            argv = json.loads((output / "provenance.json").read_text())["argv"]
        except (OSError, ValueError, KeyError):
            raise typer.BadParameter(f"{output}: no provenance.json with the run's command line")
        if not any(a == "--method" and b == "minmax" for a, b in zip(argv, argv[1:])):
            raise typer.BadParameter(f"{output} is not a MINMAX run (--method minmax)")
        args = argv
        for flag, value in zip(argv, argv[1:]):
            if flag == "--charge":
                charge = int(value)
            elif flag == "--multiplicity":
                multiplicity = int(value)
    from mepd.cpus import available_cpus

    if completion is not None and completion not in COMPLETION:
        raise typer.BadParameter(f"--completion is one of {', '.join(COMPLETION)}")
    run_rounds(output, rounds=rounds, patience=patience, args=args, charge=charge, multiplicity=multiplicity,
               workers=int(workers) or available_cpus(), completion=completion)
