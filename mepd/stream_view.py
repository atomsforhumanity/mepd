"""`--stream-results`: a window that shows a channel search as it runs.

`start(output, kind)` writes `<output>/stream.html` and starts a helper process (`python -m mepd.stream_view`)
that reads the run folder every 2 s, the way a person would look at it, and writes what it sees to
`<output>/stream/timeline.js`; the page reloads that file and redraws. The helper writes only under
`<output>/stream/` and `<output>/stream.html`. The one thing `start` changes in the search is that every path
search and its follow-ups (TS optimizations, IRCs) report their current chains to `<output>/stream/live/` (mepd.progress's live files, as `mepd web` has them;
no number changes); the helper removes that folder when the run ends.

What the helper reads (a plain `mepd channels` folder, or every call folder under a deep run's `decisions/`):
  pairs/<pair>/                 a path search started (the folder appears when the search starts)
  pairs/<pair>/tree/adj_matrix.txt   that search ended
  stream/live/<pair>.json       a running search's current band or string (any path method), rewritten each
                                step: its highest image and its height (deep: stream/live/<decision>/<call>/)
  stream/live/trees/<pair>/     what each node of a search's split tree concluded (mepd.tree_log): an elementary
                                step is drawn between its band's two ends as soon as it is found, before its TS
                                and IRC (dashed; its height is the band's highest image)
  ts/ts_<pair>_leaf_<k>_irc.xyz      a TS with its IRC done: its two ends are named by mepd's bond graph
                                (deep_channels.species_key: atom order, conformation and where an ion sits
                                do not matter), its height is the TS energy above the lowest start conformer
  channels/                     the run has reached classify
  summary.json (channels), run.json (deep)   the run has ended
Times are when the helper first saw each file (to within 2 s), counted from when the helper started; anything
already there when it started (a continued run) is at 0. Each first sighting is also appended to
`<output>/stream/events.jsonl`.

When the run ends, or the process that started the helper is gone (Ctrl-C, a crash), the helper writes the last
timeline into `stream.html` itself, so the file opens later on its own as a replay, and exits.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

HARTREE_KCAL = 627.509474
TICK = 2.0
PAGE = Path(__file__).with_name("stream_view.html")
TS_FILE = re.compile(r"^ts_(.+)_leaf_(\d+)_irc\.xyz$")
SPECTATORS = {"[Na+]": "Na⁺", "[K+]": "K⁺", "[Li+]": "Li⁺", "O": "H₂O"}


# ----------------------------------------------------------------------------- reading files
def _floats(fp: Path) -> list:
    try:
        return [float(x) for x in fp.read_text().split()]
    except (OSError, ValueError):
        return []


def _jload(fp: Path):
    try:
        return json.loads(fp.read_text())
    except (OSError, ValueError):
        return None


def _first_frame(fp: Path) -> Optional[str]:
    try:
        lines = fp.read_text().splitlines()
        n = int(lines[0].split()[0])
        return "\n".join(lines[:n + 2]) + "\n" if len(lines) >= n + 2 else None
    except (OSError, ValueError, IndexError):
        return None


def _end_nodes(fp: Path) -> list:
    """The first and last frame of an xyz file as StructureNodes ([] while the file is incomplete)."""
    from mepd.nodes.node import StructureNode
    from mepd.structures import read_frames

    try:
        fr = read_frames(fp, charge=0, multiplicity=1)
    except Exception:
        return []
    if not fr:
        return []
    fr = [fr[0], fr[-1]]
    return [x if isinstance(x, StructureNode) else StructureNode(structure=x) for x in fr]


def _depiction(smiles: str, strip: bool):
    from mepd.web.chem import depict_svg

    parts = smiles.split(".")
    shown = [p for p in parts if not (strip and p in SPECTATORS)]
    extra: dict = {}
    if strip:
        for p in parts:
            if p in SPECTATORS:
                extra[SPECTATORS[p]] = extra.get(SPECTATORS[p], 0) + 1
    draw = ".".join(shown) or smiles
    try:
        svg = depict_svg(draw, 220, 160)
        svg = re.sub(r"<rect[^>]*?/>", "", svg, count=1) if svg else None
    except Exception:
        svg = None
    return draw, svg, " ".join(f"{n if n > 1 else ''}{k}" for k, n in extra.items())


# ----------------------------------------------------------------------------- the helper
class Watcher:
    def __init__(self, output: Path, kind: str, *, title: str = "", level: str = "", budget: Optional[int] = None,
                 once: bool = False):
        self.once = once
        self.out, self.kind, self.title, self.level, self.budget = Path(output), kind, title, level, budget
        self.dir = self.out / "stream"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.seen: dict = {}                 # what -> seconds after t0 when first seen
        self.first_scan = True
        self.species: dict = {}              # species key -> entry
        self.keys: dict = {}                 # (file, mtime) -> [key, key]
        self.ts: dict = {}                   # irc file -> leaf (without kind)
        self.mech: dict = {}                 # folder -> (mtime, {pair: mechanism})
        self.ends: dict = {}                 # call folder -> [key, key]
        self.band_cache: dict = {}           # tree folder -> its elementary steps found while running
        self.given: dict = {}                # side -> the end as given, drawn (before its conformers exist)
        self.version = 0
        self._event({"event": "session", "pid": os.getpid(), "kind": kind})

    # -- events
    def _event(self, ev: dict) -> None:
        line = json.dumps({"t": round(time.time(), 2), **ev}, default=str) + "\n"
        fd = os.open(self.dir / "events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode())
        finally:
            os.close(fd)

    def _see(self, what: str, ev: Optional[dict] = None) -> float:
        if what not in self.seen:
            self.seen[what] = 0.0 if self.first_scan else round(time.time() - self.t0, 1)
            if ev is not None:
                self._event(ev)
        return self.seen[what]

    # -- species
    def _species(self, node, key: str) -> str:
        if key not in self.species:
            try:
                from mepd.minmax_rounds import species_label

                smiles = species_label(node)
            except Exception:
                smiles = "?"
            draw, svg, spect = _depiction(smiles, self.kind == "deep")
            sid = f"s{len(self.species)}"
            self.species[key] = {"id": sid, "smiles": smiles, "draw": draw, "key": key, "svg": svg, "spect": spect,
                                 "t": None, "anchor": None, "twin": 0}
            self._event({"event": "species", "species": sid, "smiles": smiles})
        return self.species[key]["id"]

    def _keys(self, fp: Path) -> Optional[list]:
        """[(key, node)] of the first and last frame of `fp`, cached by mtime."""
        try:
            ck = (str(fp), fp.stat().st_mtime)
        except OSError:
            return None
        if ck not in self.keys:
            from mepd.deep_channels import species_key

            nodes = _end_nodes(fp)
            if len(nodes) < 2:
                return None
            try:
                self.keys[ck] = [(species_key(n), n) for n in nodes]
            except Exception:
                return None
        return self.keys[ck]

    def _given(self, side: str, label: str) -> dict:
        """An end before its conformers exist, drawn from its structure as the run was given it
        (stream/given.json, written by `start`); its label as text until then."""
        if side not in self.given:
            smiles = (_jload(self.dir / "given.json") or {}).get(side)
            if not smiles:
                return {"smiles": label, "draw": label, "svg": None, "spect": ""}
            draw, svg, spect = _depiction(smiles, self.kind == "deep")
            self.given[side] = {"smiles": smiles, "draw": draw if svg else label, "svg": svg, "spect": spect}
        return self.given[side]

    def _ends(self, call: Path) -> Optional[list]:
        """The species ids of a call folder's start and end (its first start and end conformer)."""
        if str(call) in self.ends:
            return self.ends[str(call)]
        got = []
        for side in ("start", "end"):
            fp = next((call / "conformers" / n for n in (f"{side}_pool.xyz", f"{side}.xyz")
                       if (call / "conformers" / n).is_file()), None)
            kk = self._keys(fp) if fp else None
            if not kk:
                return None
            got.append(self._species(kk[0][1], kk[0][0]))
        self.ends[str(call)] = got
        return got

    def _band_steps(self, folder: Path, sid: str, floor: float) -> list:
        """The elementary steps a search's split tree has found so far (mepd.tree_log's nodes.jsonl): each node
        that ended as one step, between its band's two ends, at its band's highest image. Before their TS + IRC."""
        fp = folder / "nodes.jsonl"
        try:
            lines = fp.read_text().splitlines()
        except OSError:
            return self.band_cache.get(str(folder), [])     # the live folder is removed at the end
        out = []
        for line in lines:
            try:
                r = json.loads(line)
            except ValueError:
                continue                 # being written
            if not isinstance(r, dict) or r.get("event") != "finished" or r.get("outcome") != "elementary":
                continue
            band = folder / f"node_{r.get('key')}.xyz"
            key = f"band:{band}"
            if key not in self.ts:
                en, kk = _floats(band.with_suffix(".energies")), self._keys(band) if band.is_file() else None
                if not en or not kk:
                    continue             # still being written; next tick
                a, b = (self._species(n, k) for k, n in kk)
                self.ts[key] = {"a": a, "b": b, "kcal": round((max(en) - floor) * HARTREE_KCAL, 2), "search": sid,
                                "from_a": round((max(en) - en[0]) * HARTREE_KCAL, 2),
                                "from_b": round((max(en) - en[-1]) * HARTREE_KCAL, 2)}
                self._see(key, {"event": "band_step", "search": sid, "a": a, "b": b, "hartree": max(en)})
            out.append(dict(self.ts[key], t=self.seen[key]))
        self.band_cache[str(folder)] = out
        return out

    @staticmethod
    def _live(folder: Path, name: str, floor: Optional[float]) -> dict:
        """A running search's current band or string (mepd.progress's live files): its highest image, its height
        above the run's floor, and its profile; {} before the first step. NEB, FSM-TS, GSM and the other chain
        methods write <name>.json (the chain now); SE-GSM writes segsm_<name>.json (its walk: the newest string)."""
        if floor is None:
            return {}
        d = _jload(folder / f"{name}.json") or {}
        plot, geo = d.get("plot") or {}, d.get("geometry") or {}
        y, ref, frames, k = plot.get("y") or [], plot.get("energy_ref_hartree"), geo.get("frames") or [], geo.get("ts_index")
        caption = str(plot.get("caption") or "")
        if d.get("finished") or not y or ref is None:
            w = _jload(folder / f"segsm_{name}.json") or {}
            data = w.get("data") or {}
            st = (data.get("strings") or [None])[-1] or {}
            y = [v for v in st.get("energies") or [] if v is not None]
            ref = data.get("e_ref_hartree")
            if w.get("finished") or not y or ref is None or len(y) != len(st.get("energies") or []):
                return {}
            sym, flat = data.get("symbols") or [], st.get("frames") or []
            frames = [f"{len(sym)}\n\n" + "\n".join(f"{s} {f[3 * i]} {f[3 * i + 1]} {f[3 * i + 2]}"
                                                       for i, s in enumerate(sym)) for f in flat] \
                if flat and len(flat) == len(y) and all(len(f) == 3 * len(sym) for f in flat) else []
            k, caption, d = None, f"string {len(data.get('strings') or [])} · {data.get('status') or ''}", w
        base = (float(ref) - floor) * HARTREE_KCAL
        if k is None or not 0 <= k < len(frames):
            k = max(range(len(y)), key=lambda i: y[i]) if len(frames) == len(y) else None
        return {"peakxyz": frames[k] if k is not None and k < len(frames) else None,
                "band": {"kcal": [round(base + float(v), 1) for v in y], "peak": round(base + max(map(float, y)), 1),
                         "caption": caption[:160],
                         "age": round(max(0.0, time.time() - float(d.get("updated") or time.time())), 1)}}

    def _mechanisms(self, call: Path) -> dict:
        fp = call / "pair_mechanisms.json"
        try:
            mt = fp.stat().st_mtime
        except OSError:
            return {}
        if self.mech.get(str(call), (None,))[0] != mt:
            rows = _jload(fp)
            self.mech[str(call)] = (mt, {r["pair"]: r.get("mechanism") for r in rows or [] if isinstance(r, dict)
                                         and "pair" in r})
        return self.mech[str(call)][1]

    # -- one folder of a channel search
    def _call(self, call: Path, prefix: str, floor: Optional[float], depth: int, D: dict) -> None:
        ends = self._ends(call)
        if ends is None:
            return
        mechs = self._mechanisms(call)
        if (call / "pairs").is_dir():
            for p in sorted((call / "pairs").iterdir()):
                if not p.is_dir():
                    continue
                sid = prefix + p.name
                t0 = self._see("search:" + sid, {"event": "search_started", "search": sid})
                t1 = None
                if (p / "tree" / "adj_matrix.txt").exists():
                    failed = (p / "tree" / "node_0_failed.xyz").exists()
                    t1 = self._see("done:" + sid, {"event": "search_done", "search": sid,
                                                    "status": "failed" if failed else "done"})
                m = mechs.get(p.name)
                s = {"id": sid, "pair": list(ends), "t0": t0, "t1": t1, "depth": depth,
                     "label": sid.replace("_", " "), "mechstr": m, "peakxyz": None, "outcome": "none", "steps": []}
                if t1 is None:
                    s.update(self._live(self.out / "stream" / "live" / prefix, p.name, floor))
                D["searches"].append(s)
                if floor is not None:
                    D["band_steps"] += self._band_steps(self.out / "stream" / "live" / prefix / "trees" / p.name,
                                                        sid, floor)
        if floor is None or not (call / "ts").is_dir():
            return
        for fp in sorted((call / "ts").glob("ts_*_leaf_*_irc.xyz")):
            m = TS_FILE.match(fp.name)
            if not m:
                continue
            key = str(fp)
            if key not in self.ts:
                tsfp = fp.with_name(fp.name.removesuffix("_irc.xyz") + ".xyz")
                en = _floats(tsfp.with_suffix(".energies"))
                kk = self._keys(fp)
                if not en or not kk:
                    continue         # still being written; next tick
                a, b = (self._species(n, k) for k, n in kk)
                self.ts[key] = {"a": a, "b": b, "e": en[0], "search": prefix + m.group(1),
                                "tsxyz": _first_frame(tsfp), "broken": [], "formed": []}
                irc = _floats(fp.with_suffix(".energies"))
                if irc:                  # the barrier from each IRC end, kcal/mol
                    self.ts[key].update(from_a=round((en[0] - irc[0]) * HARTREE_KCAL, 2),
                                        from_b=round((en[0] - irc[-1]) * HARTREE_KCAL, 2))
                self._see("irc:" + key, {"event": "irc_done", "search": prefix + m.group(1), "ts": fp.name,
                                         "hartree": en[0], "a": a, "b": b})
            leaf = {k: v for k, v in self.ts[key].items() if k != "e"}
            leaf.update(t=self.seen["irc:" + key], kcal=round((self.ts[key]["e"] - floor) * HARTREE_KCAL, 2))
            leaf["kind"] = "direct" if {leaf["a"], leaf["b"]} == set(ends) else "offtarget"
            D["leaves"].append(leaf)

    # -- the whole run, as the page reads it
    def scan(self) -> dict:
        D = {"kind": "channels" if self.kind == "channels" else "deep", "title": self.title,
             "subtitle": "deep channels" if self.kind == "deep" else "channels", "level": self.level,
             "species": {}, "searches": [], "steps": [], "pieces": [], "leaves": [], "open_pairs": [],
             "band_steps": [],
             "mechs": [], "budget": self.budget, "live": True, "done": False, "t_classify": None,
             "dropped_at_classify": 0}
        phases = [{"t": 0, "label": "conformers"}]
        if self.kind == "channels":
            calls = [(self.out, "", 0)]
            root = self.out
        else:
            # a decision's depth is in its decision.json, written when its depth ends; the decisions without
            # one belong to the depth running now
            calls, decs = [], []
            for d in sorted((self.out / "decisions").glob("d*"), key=lambda x: int(x.name[1:]) if x.name[1:].isdigit() else 0):
                if d.is_dir():
                    decs.append((d, (_jload(d / "decision.json") or {}).get("depth")))
            now = max([k for _, k in decs if k is not None], default=-1) + 1
            for d, depth in decs:
                for c in sorted(d.iterdir()):
                    if c.is_dir() and ((c / "conformers").is_dir() or (c / "pairs").is_dir()):
                        calls.append((c, f"{d.name}/{c.name}/", now if depth is None else depth))
            root = self.out / "decisions" / "d0" / "full"
        en = _floats(root / "conformers" / "start.energies") or _floats(root / "conformers" / "start_pool.energies")
        levels = []
        if self.kind == "deep":
            # the run's floor: a lower start conformer found later (a split piece's end) lowers it
            try:
                levels = [json.loads(x) for x in (self.out / "levels.jsonl").read_text().splitlines() if x.strip()]
            except (OSError, ValueError):
                levels = []
            en += [x["floor_hartree"] for x in levels if x.get("floor_hartree") is not None]
            en += [x for x in [(_jload(self.out / "run.json") or {}).get("floor_hartree")] if x is not None]
        floor = min(en) if en else None
        depth_seen = set()
        for call, prefix, depth in calls:
            if self.kind == "deep" and depth not in depth_seen:
                depth_seen.add(depth)
                phases.append({"t": self._see(f"depth:{depth}", {"event": "depth_started", "depth": depth}),
                               "label": f"depth {depth}"})
            self._call(call, prefix, floor, depth, D)
        # deep: the best route as the run itself states it at the end of each depth
        D["levels"] = [{"t": self._see(f"level:{x.get('depth')}", {"event": "depth_done", "depth": x.get("depth"),
                                                                    "best_kcal": x.get("best_kcal")}),
                        "kcal": x.get("best_kcal"), "depth": x.get("depth")} for x in levels]
        starts = [s["t0"] for s in D["searches"]]
        if self.kind == "channels" and starts:
            phases.append({"t": min(starts), "label": "path searches"})
        if self.kind == "channels" and any((self.out / n).is_dir() for n in
                                            ("channels", "alternate-channels", "offtarget-exit-channels")):
            D["t_classify"] = self._see("classify", {"event": "classify"})
            phases.append({"t": D["t_classify"], "label": "classify"})
        ends = self._ends(root)
        D["start"], D["end"] = ends if ends else ("s_start", "s_end")
        if not ends:     # before the conformers exist: the two ends as given
            for sid, side, lab in zip(("s_start", "s_end"), ("start", "end"),
                                      (self.title.split(" → ") + ["", ""])[:2]):
                D["species"][sid] = dict(self._given(side, lab), id=sid, key=sid, t=0, anchor=None, twin=0)
        for s in self.species.values():
            ts = [l["t"] for l in D["leaves"] if s["id"] in (l["a"], l["b"])]
            D["species"][s["id"]] = dict(s, t=0 if s["id"] in (D["start"], D["end"]) else (min(ts) if ts else 0))
        drawn: dict = {}
        for s in D["species"].values():
            drawn[s["draw"]] = drawn.get(s["draw"], 0) + 1
            s["twin"] = drawn[s["draw"]] - 1
        done_steps = {}
        for l in D["leaves"]:
            done_steps.setdefault(l["search"], set()).add(f"{l['a']}|{l['b']}")
        for s in D["searches"]:
            s["outcome"] = "step" if s["id"] in done_steps else "none"
        D["mechs"] = sorted({s["mechstr"] for s in D["searches"] if s["mechstr"]})
        for s in D["searches"]:
            s["mech"] = D["mechs"].index(s["mechstr"]) if s["mechstr"] in D["mechs"] else 0
        stats = _jload(root / "stats.json") or {}
        D["planned"] = stats.get("n_path_searches") if self.kind == "channels" else None
        D["spent"] = sum(1 for s in D["searches"] if s["t1"] is not None)
        D["conformers"] = {side: ((stats.get("conformers") or {}).get(side) or {}).get("n_final")
                           for side in ("start", "end")}
        # a continued run's folder already holds the last run's summary: only a newer one counts
        fin = self.out / ("summary.json" if self.kind == "channels" else "run.json")
        try:
            finished = (fin.stat().st_mtime >= self.t0 or self.once) and \
                (self.kind == "channels" or "finished" in (_jload(fin) or {}))
        except OSError:
            finished = False
        D["phases"] = sorted(phases, key=lambda p: p["t"])
        D["T"] = round(time.time() - self.t0, 1)
        D["done"] = bool(finished)
        D["stop"] = (_jload(self.out / "run.json") or {}).get("status") if self.kind == "deep" else None
        self.first_scan = False
        return D

    def write(self, D: dict) -> None:
        import hashlib

        self.version += 1
        stable = {k: v for k, v in D.items() if k not in ("T", "version", "sig", "searches")}
        stable["searches"] = [{k: v for k, v in s.items() if k not in ("band", "peakxyz")} for s in D["searches"]]
        D["sig"] = hashlib.md5(json.dumps(stable, sort_keys=True, default=str).encode()).hexdigest()[:12]
        D["version"] = self.version
        body = "window.mepdStream && window.mepdStream(" + json.dumps(D, separators=(",", ":")) + ");\n"
        fd, tmp = tempfile.mkstemp(prefix=".timeline-", suffix=".js.tmp", dir=self.dir)
        with os.fdopen(fd, "w") as f:
            f.write(body)
        os.replace(tmp, self.dir / "timeline.js")

    def final(self, D: dict) -> Path:
        D = dict(D, live=False, searches=[{k: v for k, v in s.items() if k != "band"} | {"peakxyz": None}
                                          for s in D["searches"]])
        shutil.rmtree(self.dir / "live", ignore_errors=True)
        page = write_page(self.out, D)
        self._event({"event": "end", "done": D.get("done", False)})
        return page


def write_page(output: Path, data: Optional[dict] = None) -> Path:
    """<output>/stream.html: live (reads stream/timeline.js) when `data` is None, else a replay of `data`."""
    src = PAGE.read_text()
    try:
        from mepd.web.reaction_export import _VENDOR

        three = _VENDOR.read_text().replace("</script", "<\\/script")
    except Exception:
        three = ""
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/") if data is not None else "null"
    html = src.replace("/*__3DMOL__*/", three, 1).replace("__DATA__", blob, 1)
    dest = Path(output) / "stream.html"
    fd, tmp = tempfile.mkstemp(prefix=".stream-", suffix=".html.tmp", dir=output)
    with os.fdopen(fd, "w") as f:
        f.write(html)
    os.replace(tmp, dest)
    return dest


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def watch(output: Path, kind: str, *, parent: int, title: str = "", level: str = "",
          budget: Optional[int] = None) -> None:
    w = Watcher(output, kind, title=title, level=level, budget=budget)
    stop = {"now": False}

    def _stop(*_):
        stop["now"] = True
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    D = None
    while True:
        try:
            D = w.scan()
            w.write(D)
        except Exception as exc:          # a half-written file we did not expect: try again next tick
            print(f"{time.strftime('%H:%M:%S')} scan: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if stop["now"] or (D is not None and D["done"]) or not _alive(parent):
            break
        for _ in range(int(TICK / 0.25)):
            if stop["now"]:
                break
            time.sleep(0.25)
    try:
        D = w.scan()
        w.write(D)
    except Exception:
        pass
    if D is not None:
        w.final(D)


# ----------------------------------------------------------------------------- the CLI side
def start(output: Path, kind: str, *, title: str = "", level: str = "", budget: Optional[int] = None,
          open_browser: bool = True, ends: Optional[tuple] = None) -> subprocess.Popen:
    """Write the live page and start the helper; returns its process (pass it to `stop`). `ends`: the run's two
    end structures (Structure or StructureNode), drawn before their conformers exist."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "stream").mkdir(exist_ok=True)
    # every path search reports its current chain here (what the page draws for a running search), and
    # mepd.tree_log what each node of its split tree concluded (each node's final band, without its step history:
    # the elementary steps found before the search ends). A deep run's calls each get a folder.
    live = output / "stream" / "live"
    os.environ["MEPD_STREAM_LIVE" if kind == "deep" else "MEPD_DRIVE_CHAIN_DIR"] = str(live)
    os.environ["MEPD_DRIVE_TREES"] = "light"
    if ends is not None:
        try:
            from mepd.minmax_rounds import species_label
            from mepd.nodes.node import StructureNode

            given = {side: species_label(x if isinstance(x, StructureNode) else StructureNode(structure=x))
                     for side, x in zip(("start", "end"), ends)}
            (output / "stream" / "given.json").write_text(json.dumps(given))
        except Exception:
            pass
    page = write_page(output)
    cmd = [sys.executable, "-m", "mepd.stream_view", str(output), "--kind", kind, "--parent", str(os.getpid()),
           "--title", title, "--level", level] + (["--budget", str(budget)] if budget is not None else [])
    log = open(output / "stream" / "helper.log", "ab")
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                            env=dict(os.environ, OMP_NUM_THREADS="1"))
    log.close()
    if open_browser and _has_display():
        import webbrowser

        try:
            webbrowser.open(page.as_uri())
        except Exception:
            pass
    return proc


def _has_display() -> bool:
    return sys.platform in ("darwin", "win32") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def stop(proc: Optional[subprocess.Popen], timeout: float = 60) -> None:
    """Have the helper write the final stream.html, and wait for it."""
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m mepd.stream_view", description=__doc__.splitlines()[0])
    ap.add_argument("output", type=Path)
    ap.add_argument("--kind", choices=("channels", "deep"), default="channels")
    ap.add_argument("--parent", type=int, default=0, help="stop when this process is gone (0: one pass, a replay)")
    ap.add_argument("--title", default="")
    ap.add_argument("--level", default="")
    ap.add_argument("--budget", type=int)
    a = ap.parse_args(argv)
    if a.parent:
        watch(a.output, a.kind, parent=a.parent, title=a.title, level=a.level, budget=a.budget)
    else:
        w = Watcher(a.output, a.kind, title=a.title, level=a.level, budget=a.budget, once=True)
        print(w.final(w.scan()))


if __name__ == "__main__":
    main()
