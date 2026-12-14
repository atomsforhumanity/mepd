"""What `mepd channels` shows in the terminal: one line per stage of the
search, live while it runs and a checkmark with what it found once it is
done, then what the run found and where the files are.

Everything the search prints (and its worker processes and the programs they
run) goes to <output>/mepd.log instead, at the file-descriptor level. Stage
boundaries come from `mepd.stages`; the counts on each line come from the
files the search writes as it goes (stats.json, pairs/, ts/), the way mepd
web follows a job. On a terminal the lines update in place; piped (an agent,
CI, mepd web's job log) each stage prints one plain line when it ends, with
a progress line now and then for long stages, and warnings print as they
come.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

KCAL = 627.509474
STAGES = [
    ("endpoints", "Endpoints"),
    ("conformers", "Conformers"),
    ("pairs", "Pairs"),
    ("search", "Path searches"),
    ("ts", "Transition states"),
    ("channels", "Channels"),
    ("report", "Report"),
]
HEARTBEAT_S = 30.0
# Notices the search logs at warning level that the stage lines already say (the Pairs line names
# how many pairs are searched).
NOT_WARNINGS = ("Path searches:",)       # piped output: a progress line this often during a long stage
FILES = [               # what the summary lists, if present
    ("report.html", "the reaction report: open it in a browser"),
    ("summary.json", "what was found, for scripts and agents"),
    ("channels/", "one folder per channel: ts.xyz and irc.xyz"),
    ("alternate-channels/", "multistep routes, one folder per step"),
    ("offtarget-exit-channels/", "steps that lead to other products"),
    ("conformers/", "the conformers of each end"),
    ("mepd.log", "everything this run printed"),
]


@dataclass
class _Stage:
    key: str
    title: str
    state: str = "waiting"         # waiting, running, done, failed, skipped
    started: Optional[float] = None
    ended: Optional[float] = None
    note: str = ""
    final: bool = False            # the note says what the stage found (read from its files)
    printed: bool = False          # piped: its line is out

    def seconds(self) -> Optional[float]:
        if self.started is None:
            return None
        return (self.ended or time.monotonic()) - self.started


def _fmt_s(s: Optional[float]) -> str:
    if s is None:
        return ""
    if s < 60:
        return f"{s:.1f} s"
    m, sec = divmod(int(round(s)), 60)
    return f"{m} min {sec:02d} s" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def _n(k: int, one: str, many: Optional[str] = None) -> str:
    return f"{k} {one if k == 1 else (many or one + 's')}"


class _ToLog:
    """Point file descriptors 1 and 2 at the log (so forked workers and the
    programs they run write there too) and keep a stream to the terminal."""

    def __init__(self, log_path: Path):
        self.log_path = log_path

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self.saved = (os.dup(1), os.dup(2))
        self.log = open(self.log_path, "ab", buffering=0)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        self.log.write(f"\n===== mepd {' '.join(sys.argv[1:])}  ({stamp}) =====\n".encode("utf-8", "replace"))
        os.dup2(self.log.fileno(), 1)
        os.dup2(self.log.fileno(), 2)
        self.term = os.fdopen(os.dup(self.saved[0]), "w", buffering=1, encoding="utf-8", errors="replace")
        self.isatty = os.isatty(self.saved[0])
        return self

    def __exit__(self, *exc):
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os.dup2(self.saved[0], 1)
        os.dup2(self.saved[1], 2)
        for fd in self.saved:
            os.close(fd)
        self.log.close()
        self.term.flush()
        self.term.close()
        return False


class _Warnings(logging.Handler):
    """The progress loggers' warnings, for the view (this process only)."""

    def __init__(self, sink: Callable[[str, str], None]):
        super().__init__(level=logging.WARNING)
        self.sink, self.pid = sink, os.getpid()

    def emit(self, record):
        if os.getpid() != self.pid:
            return
        try:
            raw = record.getMessage().strip()
            text = raw
            for prefix in ("WARNING:", "Warning:"):
                text = text.removeprefix(prefix).strip()
            if text and not text.startswith(NOT_WARNINGS):
                self.sink(text, raw)
        except Exception:
            pass


class ChannelsView:
    """`with ChannelsView(output, ...) as view: run_channels(...)`, then
    `view.finish(...)`. See the module docstring."""

    def __init__(self, output: Path, *, start: str, end: str, level: str, cpus: int,
                 endpoints_from_smiles: int):
        self.output = Path(output)
        self.start_label, self.end_label = start, end
        self.level, self.cpus = level, cpus
        self.from_smiles = endpoints_from_smiles
        self.stages = {k: _Stage(k, t) for k, t in STAGES}
        self.warnings: list[str] = []
        self.t0 = time.time()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._last_beat = time.monotonic()
        self._live = None
        self._console = None

    # ------------------------------------------------------------ set-up
    def __enter__(self):
        from mepd import stages
        from mepd.cli_common import PROGRESS_LOGGERS

        self.output.mkdir(parents=True, exist_ok=True)
        self.redirect = _ToLog(self.output / "mepd.log").__enter__()
        try:
            return self._start(stages, PROGRESS_LOGGERS)
        except BaseException:
            stages.listen(None)
            self.redirect.__exit__(None, None, None)
            raise

    def _start(self, stages, PROGRESS_LOGGERS):
        self.plain = not self.redirect.isatty
        if not self.plain:
            from rich.console import Console

            self._console = Console(file=self.redirect.term, force_terminal=True, highlight=False)
        self._handler = _Warnings(self._warn)
        self._loggers = [logging.getLogger(n) for n in PROGRESS_LOGGERS]
        for log in self._loggers:
            log.addHandler(self._handler)
        self._header()
        self._begin("endpoints")
        stages.listen(self._enter)
        if not self.plain:
            from rich.live import Live

            # redirect_stdout/stderr off: rich would otherwise print the search's own output (and that of
            # the workers it forks, which inherit sys.stdout) above the stage lines instead of into the log
            self._live = Live(self._render(), console=self._console, refresh_per_second=8, transient=False,
                              redirect_stdout=False, redirect_stderr=False)
            self._live.__enter__()
        self._thread = threading.Thread(target=self._loop, name="mepd-channels-view", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        from mepd import stages

        stages.listen(None)
        self._stop.set()
        self._thread.join(timeout=2)
        self._observe()
        if exc_type is not None:
            failed = KeyboardInterrupt if exc_type is KeyboardInterrupt else None
            with self._lock:
                for st in self.stages.values():
                    if st.state == "running":
                        st.state, st.ended = "failed", time.monotonic()
                        if failed:
                            st.note = (st.note + "; " if st.note else "") + "stopped"
                self._flush_plain(force=True)
        self._close_live()
        for log in self._loggers:
            log.removeHandler(self._handler)
        self.redirect.__exit__(None, None, None)
        return False

    def _close_live(self):
        if self._live is not None:
            self._live.update(self._render())
            self._live.__exit__(None, None, None)
            self._live = None

    # ------------------------------------------------------------ events
    def _enter(self, name: str) -> None:
        order = {"conformers": ["endpoints"], "pairs": ["conformers"], "search": ["pairs"],
                 "classify": ["search"]}
        with self._lock:
            self._observe()
            for k in order.get(name, []):
                self._end(k)
            if name == "classify":
                self._begin("channels")
            else:
                self._begin(name)
                if name == "search":
                    self._begin("ts")       # TS optimizations and IRCs start as each search finishes

    def _begin(self, key: str) -> None:
        st = self.stages[key]
        if st.state in ("waiting", "skipped"):
            st.state, st.started = "running", time.monotonic()
        self._refresh()

    def _end(self, key: str, state: str = "done", note: Optional[str] = None) -> None:
        st = self.stages[key]
        if st.state not in ("running", "waiting"):
            return
        if st.started is None:
            st.started = time.monotonic()
        st.state, st.ended = state, time.monotonic()
        if note is not None:
            st.note, st.final = note, True
        self._refresh()

    def _warn(self, text: str, raw: str) -> None:
        with self._lock:
            if text in self.warnings:
                return
            self.warnings.append(text)
            if self.plain:     # as logged: mepd web picks warnings out of a job's stdout by their words
                self._out(f"  ! {raw}")
            self._refresh()

    # ------------------------------------------------------------ files
    def _fresh_json(self, name: str) -> Optional[dict]:
        fp = self.output / name
        try:
            if fp.stat().st_mtime < self.t0 - 1:
                return None
            return json.loads(fp.read_text())
        except (OSError, ValueError):
            return None

    def _observe(self) -> None:
        """Update each running stage's note from the files."""
        out = self.output
        stats = self._fresh_json("stats.json") or {}
        with self._lock:
            st = self.stages["endpoints"]
            if st.state in ("running", "done") and not st.note:
                st.note = "embedding from SMILES and minimizing" if self.from_smiles else "reading the structures"
            if st.state == "done" or self.stages["conformers"].state != "waiting":
                st.note, st.final = self._endpoints_note(), True
            conf = stats.get("conformers") or {}
            st = self.stages["conformers"]
            if st.state == "running":
                st.note = "sampling and minimizing"
            if all("n_final" in (conf.get(s) or {}) for s in ("start", "end")):
                st.note, st.final = self._conformers_note(conf), True
            st = self.stages["pairs"]
            if st.state == "running":
                st.note = "matching the atoms of each pair"
            if "n_path_searches" in stats:
                st.note, st.final = self._pairs_note(stats), True
            n_search = stats.get("n_path_searches")
            pairs_dir = out / "pairs"
            if self.stages["search"].state != "waiting" and pairs_dir.is_dir():
                done = failed = 0
                for p in pairs_dir.iterdir():
                    tree = p / "tree"
                    if (tree / "adj_matrix.txt").exists():
                        done += 1
                        failed += (tree / "node_0_failed.xyz").exists()
                total = f" of {n_search}" if n_search else ""
                note = f"{done}{total} done"
                if failed:
                    note += f", {failed} failed"
                self.stages["search"].note = note
                if n_search and done >= int(n_search) and self.stages["search"].state == "running":
                    self._end("search")       # the last searches' TS work goes on under Transition states
                self.stages["search"].final = self.stages["search"].state != "running"
            ts_dir = out / "ts"
            if self.stages["ts"].state != "waiting" and ts_dir.is_dir():
                n_ts = n_irc = n_fail = 0
                for fp in ts_dir.iterdir():
                    name = fp.name
                    if name.endswith("_tsopt_failed.txt"):
                        n_fail += 1
                    elif name.endswith("_irc.xyz"):
                        n_irc += 1
                    elif name.startswith("ts_") and name.endswith(".xyz"):
                        n_ts += 1
                note = f"{n_ts} optimized, {_n(n_irc, 'IRC')}"
                if n_fail:
                    note += f", {n_fail} failed"
                self.stages["ts"].note = note if (n_ts or n_irc or n_fail) else "waiting for the first search"
                self.stages["ts"].final = self.stages["ts"].state != "running"
            self._flush_plain()

    def _endpoints_note(self) -> str:
        note = {0: "read from the xyz files as given",
                1: f"the SMILES end embedded in 3D; both ends minimized at {self.level}",
                }.get(self.from_smiles, f"embedded from SMILES and minimized at {self.level}")
        mapping = self._fresh_json("atom_mapping.json")
        if mapping and mapping.get("n_candidates"):
            k = int(mapping["n_candidates"])
            note += f"; atom mapping: best of {k} candidates" if k > 1 else "; atoms mapped"
        return note

    @staticmethod
    def _conformers_note(conf: dict) -> str:
        s, e = conf.get("start") or {}, conf.get("end") or {}

        def sampled(side):
            for k in ("n_reused", "n_kept", "n_distinct", "n_generated"):
                if side.get(k):
                    return int(side[k])
            return None

        note = f"{s.get('n_final', 0)} reactant, {e.get('n_final', 0)} product"
        a, b = sampled(s), sampled(e)
        if "reused_from" in s or "reused_from" in e:
            note += " (saved pools)"
        elif a and b and (a, b) != (s.get("n_final"), e.get("n_final")):
            note += f" (of {a} and {b} sampled)"
        return note

    @staticmethod
    def _pairs_note(stats: dict) -> str:
        n_pairs = stats.get("n_pairs_possible") or stats.get("n_pairs")
        parts = []
        if n_pairs:
            parts.append(_n(int(n_pairs), "conformer pair"))
        if stats.get("n_mechanisms"):
            parts.append(_n(int(stats["n_mechanisms"]), "mechanism"))
        note = ", ".join(parts) + f" → {_n(int(stats['n_path_searches']), 'path search', 'path searches')}"
        per = set((stats.get("path_searches_per_mechanism") or {}).values())
        if len(per) == 1 and n_pairs and int(stats["n_path_searches"]) < int(n_pairs):
            note += f" (best {per.pop()} per mechanism)"
        return note

    # ------------------------------------------------------------ output
    def _out(self, line: str = "") -> None:
        if self._console is not None:
            self._console.print(line, markup=False, highlight=False)
        else:
            self.redirect.term.write(line + "\n")
            self.redirect.term.flush()

    def _header(self) -> None:
        line = f"mepd channels  {self.start_label}  →  {self.end_label}"
        meta = f"{self.level} · {_n(self.cpus, 'CPU')} · results in {self._rel(self.output)}/"
        if self._console is not None:
            from rich.text import Text

            self._console.print(Text(line, style="bold"))
            self._console.print(Text(meta, style="dim"))
            self._console.print()
        else:
            self._out(line)
            self._out(meta)
            self._out()

    @staticmethod
    def _rel(p: Path) -> str:
        try:
            return os.path.relpath(p)
        except ValueError:
            return str(p)

    def _flush_plain(self, force: bool = False) -> None:
        """Piped: print each ended stage's line, in order, once its note is final (or `force`)."""
        if not self.plain:
            return
        for st in self.stages.values():
            if st.printed or st.state == "skipped":
                continue
            if st.state not in ("done", "failed") or not (st.final or force):
                return
            self._print_stage(st)
            st.printed = True

    def _print_stage(self, st: _Stage) -> None:
        mark = {"done": "✓", "failed": "✗", "skipped": "-"}.get(st.state, " ")
        self._out(f"{mark} {st.title:<18} {st.note}" + (f"  ({_fmt_s(st.seconds())})" if st.seconds() else ""))

    def _render(self):
        from rich.console import Group
        from rich.spinner import Spinner
        from rich.table import Table
        from rich.text import Text

        grid = Table.grid(padding=(0, 1))
        grid.add_column(width=2)
        grid.add_column(min_width=18, no_wrap=True)
        grid.add_column(ratio=1)
        grid.add_column(justify="right", no_wrap=True)
        for st in self.stages.values():
            if st.state == "skipped":
                continue
            if st.state == "running":
                icon = Spinner("dots", style="cyan")
                title = Text(st.title, style="bold")
                note = Text(st.note)
            elif st.state == "done":
                icon, title, note = Text("✓", style="bold green"), Text(st.title), Text(st.note)
            elif st.state == "failed":
                icon, title, note = Text("✗", style="bold red"), Text(st.title), Text(st.note, style="red")
            else:
                icon, title, note = Text("·", style="dim"), Text(st.title, style="dim"), Text("")
            grid.add_row(icon, title, note, Text(_fmt_s(st.seconds()), style="dim"))
        parts = [grid]
        if self.warnings:
            shown = self.warnings[-4:]
            more = len(self.warnings) - len(shown)
            w = Text()
            for text in shown:
                w.append("  ! ", style="yellow")
                w.append(text[:160] + ("…" if len(text) > 160 else "") + "\n", style="yellow")
            if more:
                w.append(f"  (+{more} more in mepd.log)\n", style="dim")
            parts.append(w)
        return Group(*parts)

    def _refresh(self) -> None:
        if self._live is not None:
            self._live.update(self._render())

    def _loop(self) -> None:
        while not self._stop.wait(0.25):
            try:
                self._observe()
                self._refresh()
                if self.plain and time.monotonic() - self._last_beat > HEARTBEAT_S:
                    self._last_beat = time.monotonic()
                    with self._lock:
                        for st in self.stages.values():
                            if st.state == "running" and st.note:
                                self._out(f"  … {st.title}: {st.note}  ({_fmt_s(st.seconds())})")
            except Exception:
                pass

    # ------------------------------------------------------------ the end
    def stage(self, key: str, fn: Callable[[Callable[[str], None]], str]) -> None:
        """Run `fn(progress)` as stage `key` (e.g. the report); its return
        value is the stage's note. A failure marks the stage, never raises."""
        with self._lock:
            self._begin(key)

        def progress(text: str) -> None:
            with self._lock:
                self.stages[key].note = text
                self._refresh()

        try:
            note = fn(progress)
        except Exception as exc:
            logging.getLogger("mepd.channel_search").exception("report failed")
            with self._lock:
                self._end(key, "failed", f"not written ({type(exc).__name__}: {exc}); see mepd.log")
            return
        with self._lock:
            self._end(key, "done", note)

    def search_done(self, result, error: Optional[str] = None) -> None:
        """The search returned (or raised ChannelSearchError, `error`)."""
        with self._lock:
            self._observe()
            for key in ("endpoints", "conformers", "pairs", "search", "ts"):
                st = self.stages[key]
                if st.state == "running":
                    self._end(key, "failed" if (error and key != "ts") else "done")
                elif st.state == "waiting":
                    st.state = "skipped"
            ch = self.stages["channels"]
            if error:
                self._end("channels", "failed", error) if ch.state == "running" else None
                if ch.state == "waiting":
                    ch.state, ch.note, ch.final = "failed", error, True
            elif result is not None:
                d, m, o = len(result.direct), len(result.multistep), len(result.offtarget)
                note = f"{_n(d, 'channel')}, {_n(m, 'multistep route')}, {_n(o, 'off-target exit')}"
                if ch.state == "waiting":
                    ch.state, ch.started = "running", time.monotonic()
                self._end("channels", "done", note)
            else:
                if ch.state == "waiting":
                    ch.state = "skipped"
                elif ch.state == "running":
                    self._end("channels", "done", "")

    def skip(self, key: str) -> None:
        """A stage the run stopped before (--pools-only stops as Pairs begins)."""
        with self._lock:
            st = self.stages[key]
            if st.state in ("waiting", "running") and not st.final:
                st.state = "skipped"

    def close_stages(self) -> None:
        """Stop the live lines (before the final summary prints below them)."""
        with self._lock:
            for st in self.stages.values():
                if st.state == "waiting":
                    st.state = "skipped"
            self._observe()
            self._flush_plain(force=True)
        self._close_live()

    def print_summary(self, summary: dict) -> None:
        for line in summary_lines(summary, self._rel(self.output)):
            if self._console is not None:
                self._console.print(line, highlight=False)
            else:
                from rich.text import Text

                self._out(Text.from_markup(line).plain)


# ---------------------------------------------------------------- summary

def _atom(symbols: list, i: int) -> str:
    return f"{symbols[i]}{i + 1}"


def _bond_text(symbols: list, bonds: list) -> list[str]:
    return [f"{_atom(symbols, a)}–{_atom(symbols, b)}" for a, b in bonds]


def build_summary(output: Path, *, start: str, end: str, level: str, wall_s: float,
                  report: Optional[Path] = None) -> dict:
    """What the run found, from its folder (mepd.read_channels): written to
    summary.json and printed at the end."""
    import mepd
    from mepd.mapping_report import _edges, bond_changes

    output = Path(output)
    res = mepd.read_channels(output)
    stats = res.stats or {}
    floor = None
    es = [float(n.energy) for n in res.start_conformers if getattr(n, "_cached_energy", None) is not None]
    if es:
        floor = min(es)
    before_keep = (stats.get("conformers", {}).get("start") or {}).get("lowest_energy_before_keep")
    if before_keep is not None:
        floor = min(floor, float(before_keep)) if floor is not None else float(before_keep)
    end_es = [float(n.energy) for n in res.end_conformers if getattr(n, "_cached_energy", None) is not None]
    # the reactant's bonds (every start conformer has the same): which end of an IRC is the reactant side
    start_edges = {frozenset(_edges(n.structure)) for n in res.start_conformers[:1]}

    def kcal(e):
        return None if (e is None or floor is None) else round((float(e) - floor) * KCAL, 2)

    def energy(node):
        try:
            return float(node.energy)
        except Exception:
            return None

    def rel(p: Path) -> str:
        return str(Path(p).relative_to(output))

    def step_entry(step) -> dict:
        symbols = list(step.ts.structure.symbols)
        broken, formed = [], []
        if step.irc is not None:
            nodes = list(step.irc.path.nodes)
            first, last = nodes[0].structure, nodes[-1].structure
            if frozenset(_edges(last)) in start_edges and frozenset(_edges(first)) not in start_edges:
                first, last = last, first
            broken, formed = bond_changes(first, last)
        members = []
        mf = Path(step.folder) / "members.txt"
        if mf.exists():
            members = [ln for ln in mf.read_text().splitlines() if ln.strip() and not ln.startswith("connects:")]
        return {
            "folder": rel(step.folder),
            "ts": rel(Path(step.folder) / "ts.xyz"),
            "irc": rel(Path(step.folder) / "irc.xyz") if step.irc is not None else None,
            "ts_energy_hartree": energy(step.ts),
            "ts_kcal": kcal(energy(step.ts)),
            "broken": _bond_text(symbols, broken),
            "formed": _bond_text(symbols, formed),
            "found_by": len(members),
        }

    def channel_entry(ch) -> dict:
        steps = [step_entry(s) for s in ch.steps]
        top = max((s["ts_kcal"] for s in steps if s["ts_kcal"] is not None), default=None)
        name = Path(ch.folder).name
        number = int(name.rsplit("_", 1)[1]) + 1 if name.rsplit("_", 1)[-1].isdigit() else 0
        label = {"direct": "Channel", "multistep": "Route", "offtarget": "Exit"}.get(ch.kind, "Channel")
        e = {"name": name, "label": f"{label} {number}", "kind": ch.kind, "folder": rel(ch.folder),
             "barrier_kcal": top, "steps": steps}
        if ch.species:
            e["via"] = ch.species
        return e

    direct = sorted((channel_entry(c) for c in res.direct),
                    key=lambda c: (c["barrier_kcal"] is None, c["barrier_kcal"] or 0.0))
    multistep = sorted((channel_entry(c) for c in res.multistep),
                       key=lambda c: (c["barrier_kcal"] is None, c["barrier_kcal"] or 0.0))
    offtarget = [channel_entry(c) for c in res.offtarget]
    conf = stats.get("conformers") or {}
    files = {name: what for name, what in FILES if (output / name.rstrip("/")).exists()}
    if report is not None and report.exists():
        files.setdefault("report.html", dict(FILES)["report.html"])
    return {
        "reaction": {"start": start, "end": end},
        "level": level,
        "mepd": _version(),
        "wall_seconds": round(wall_s, 1),
        "conformers": {"start": len(res.start_conformers), "end": len(res.end_conformers),
                       "sampled": {s: (conf.get(s) or {}).get("n_kept") for s in ("start", "end")}},
        "path_searches": stats.get("n_path_searches"),
        "conformer_pairs": stats.get("n_pairs_possible") or stats.get("n_pairs"),
        "energies": {
            "unit": "kcal/mol",
            "reference": "lowest reactant conformer",
            "reference_hartree": floor,
            "reaction_kcal": kcal(min(end_es)) if end_es else None,
        },
        "channels": direct,
        "multistep_routes": multistep,
        "offtarget_exits": offtarget,
        "files": files,
    }


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("mepd")
    except Exception:
        return "unknown"


def write_summary(output: Path, summary: dict) -> Path:
    fp = Path(output) / "summary.json"
    tmp = fp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(fp)
    return fp


def _f(x: Optional[float], sign: bool = False) -> str:
    if x is None:
        return "–"
    return f"{x:+.1f}" if sign else f"{x:.1f}"


def summary_lines(s: dict, folder: str) -> list[str]:
    """The summary as rich-markup lines (plain text with markup stripped)."""
    lines = [""]
    d, m, o = s["channels"], s["multistep_routes"], s["offtarget_exits"]
    rxn = f"{s['reaction']['start']} → {s['reaction']['end']}"
    if not d and not m:
        lines.append(f"[bold]No route found[/bold] from {rxn}.")
        if o:
            lines.append(f"  {_n(len(o), 'step')} from the reactant lead to other products (off-target exits).")
        lines.append("  More conformer pairs (--pairs-per-mechanism) or conformers (--n-conformers) search wider.")
    else:
        what = ([_n(len(d), "channel")] if d else []) + ([_n(len(m), "multistep route")] if m else [])
        lines.append(f"[bold]Found {' and '.join(what)}[/bold]  {rxn}  [dim]({_fmt_s(s.get('wall_seconds'))})[/dim]")
        lines.append("")
        rows = [("", "barrier", "bonds broken", "bonds formed", "found by", "TS")]
        for c in d:
            st = c["steps"][0]
            rows.append((c["label"], _f(c["barrier_kcal"]), ", ".join(st["broken"]) or "–",
                         ", ".join(st["formed"]) or "–", _n(st["found_by"], "search", "searches"), st["ts"]))
        for c in m:
            via = " → ".join(c.get("via") or []) or f"{len(c['steps'])} steps"
            rows.append((c["label"], _f(c["barrier_kcal"]), f"via {via}", "", "", c["folder"] + "/"))
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        for k, r in enumerate(rows):
            cells = [r[i].ljust(widths[i]) if i != 1 else r[i].rjust(widths[i]) for i in range(len(r))]
            text = "  " + "   ".join(cells).rstrip()
            lines.append(f"[dim]{text}[/dim]" if k == 0 else text)
        lines.append("")
        e = s["energies"]
        n_start = s["conformers"]["start"]
        note = (f"  Barriers in kcal/mol at {s['level']}, from the lowest of "
                f"{_n(n_start, 'reactant conformer')}")
        if e.get("reaction_kcal") is not None:
            note += f"; reaction energy {_f(e['reaction_kcal'], sign=True)} kcal/mol"
        lines.append(f"[dim]{note}.[/dim]")
        searched, pairs = s.get("path_searches"), s.get("conformer_pairs")
        if searched and pairs and searched < pairs:
            lines.append(f"[dim]  Searched {searched} of {pairs} conformer pairs; more (--pairs-per-mechanism) "
                         "can find lower channels.[/dim]")
        same = {(tuple(c["steps"][0]["broken"]), tuple(c["steps"][0]["formed"])) for c in d}
        if len(d) > 1 and len(same) == 1:
            lines.append("[dim]  Every channel breaks and forms the same bonds: they are TS conformers of one "
                         "mechanism.[/dim]")
        if o:
            lines.append(f"[dim]  {_n(len(o), 'off-target exit')} (steps to other products): "
                         "offtarget-exit-channels/[/dim]")
    lines.append("")
    lines.append(f"[bold]Results[/bold]  {folder}/")
    names = list(s["files"])
    width = max((len(n) for n in names), default=0)
    for name in names:
        lines.append(f"  {name.ljust(width)}   [dim]{s['files'][name]}[/dim]")
    return lines
