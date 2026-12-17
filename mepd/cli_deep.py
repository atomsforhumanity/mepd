"""`mepd deep-channels START END`: channel searches as deep as a budget allows (mepd.deep_channels).

Shaped like `mepd channels`: the ends by position (xyz files or SMILES, or one `A>>B`), one line per depth on
the terminal, everything else in <output>/mepd.log, summary.json for scripts, a default folder named after the
reaction.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import typer

from mepd.cli_channels_view import ChannelsView, _n, _Stage

FILES = [               # beside the channels files the summary lists
    ("decisions/", "one folder per species pair; each search a `mepd channels` folder"),
    ("species/", "every species found, with its conformers"),
    ("levels.jsonl", "one line per depth: pairs, species, best route so far"),
    ("edges.jsonl", "every step found, with its TS energy"),
]


class DeepView(ChannelsView):
    """The `mepd channels` terminal view with deep channels' stages: Endpoints, one line per depth, Report."""

    def __init__(self, output: Path, *, start: str, end: str, level: str, cpus: int):
        super().__init__(output, start=start, end=end, level=level, cpus=cpus, endpoints_from_smiles=0)
        self.stages = {"endpoints": _Stage("endpoints", "Endpoints"), "report": _Stage("report", "Report")}

    def _start(self, stages, PROGRESS_LOGGERS):
        view = super()._start(stages, PROGRESS_LOGGERS)
        stages.listen(None)          # the channel searches run in worker processes; their stages are not ours
        return view

    def _header(self) -> None:
        line = f"mepd deep-channels  {self.start_label}  →  {self.end_label}"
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

    def _observe(self) -> None:      # the stage notes come from the run's progress events
        pass

    def _key(self, depth: int) -> str:
        return f"depth{depth}"

    def note(self, key: str, text: str) -> None:
        with self._lock:
            self._begin(key)
            self.stages[key].note = text
            self._refresh()

    def done(self, key: str, text: str) -> None:
        with self._lock:
            self._begin(key)
            self._end(key, "done", text)
            self._flush_plain()

    def fail(self, text: str) -> None:
        with self._lock:
            running = [st for st in self.stages.values() if st.state == "running"]
            for st in running or [self.stages["endpoints"]]:
                st.state, st.ended, st.note, st.final = "failed", time.monotonic(), text, True
            self._flush_plain(force=True)
            self._refresh()

    def depth_begins(self, depth: int, text: str) -> None:
        key = self._key(depth)
        with self._lock:
            report = self.stages.pop("report")
            self.stages[key] = _Stage(key, f"Depth {depth}")
            self.stages["report"] = report
            self.note(key, text)

    def depth_ends(self, depth: int, text: str) -> None:
        self.done(self._key(depth), text)


def _shown(text: str) -> str:
    return Path(text).name if Path(text).is_file() else text


def _finished(output: Path) -> bool:
    try:
        return json.loads((output / "run.json").read_text()).get("status") in ("budget", "closed")
    except (OSError, ValueError):
        return False


def _finish(view: DeepView, output: Path, run: dict, *, labels: tuple, level: str, wall_s: float) -> dict:
    """The channels-shaped folder, report.html and summary.json, as `mepd channels` writes them."""
    import importlib.util

    from mepd.cli_channels_view import build_summary, write_summary
    from mepd.deep_channels import write_channels_folder

    write_channels_folder(output)
    report = None
    if importlib.util.find_spec("mepd.channels_report") is not None:
        def make(progress):
            from mepd.channels_report import write_report

            return write_report(output, progress=progress).name
        view.stage("report", make)
        report = output / "report.html"
    summary = build_summary(output, start=labels[0], end=labels[1], level=level, wall_s=wall_s, report=report)
    for name, what in FILES:
        if (output / name.rstrip("/")).exists():
            summary["files"][name] = what
    if "mepd.log" in summary["files"]:          # last, as channels lists it
        summary["files"]["mepd.log"] = summary["files"].pop("mepd.log")
    summary["deep_channels"] = {k: run.get(k) for k in ("status", "caps", "path_searches", "pairs", "species",
                                                        "depth_reached", "openings_left", "best_route_kcal",
                                                        "route_labels", "route_steps")}
    write_summary(output, summary)
    return summary


def _deep_lines(run: dict) -> list[str]:
    """What only deep channels adds to the channels summary: how far it searched."""
    n = f"{_n(run.get('path_searches') or 0, 'path search', 'path searches')} over " \
        f"{_n(run.get('pairs') or 0, 'species pair')} and {_n(max(1, run.get('depth_reached') or 0), 'depth')}"
    left = run.get("openings_left") or 0
    if left:
        return [f"  {n}; stopped at the budget with {_n(left, 'pair')} left. A larger --budget may find a "
                "lower route."]
    return [f"  {n}; nothing left to search."]


def _print_summary(view: DeepView, summary: dict, run: dict) -> None:
    """The channels summary, with how far deep channels searched above its Results block."""
    from rich.text import Text

    from mepd.cli_channels_view import summary_lines

    lines = summary_lines(summary, view._rel(view.output))
    at = next((i for i, ln in enumerate(lines) if ln.startswith("[bold]Results")), len(lines)) - 1
    lines[at:at] = [f"[dim]{ln}[/dim]" for ln in _deep_lines(run)]
    for line in lines:
        if view._console is not None:
            view._console.print(line, highlight=False)
        else:
            view._out(Text.from_markup(line).plain)


def _report_only(output: Path, inputs: Optional[Path]) -> None:
    """A finished run's folder: write its report and summary again (no new searches)."""
    from mepd.cli_channels import _level_name

    run = json.loads((output / "run.json").read_text())
    rx = json.loads((output / "reaction.json").read_text()) if (output / "reaction.json").is_file() else {}
    given = rx.get("given") or {}
    view = DeepView(output, start=_shown(given.get("start", "start")), end=_shown(given.get("end", "end")),
                    level=_level_name(inputs), cpus=int((run.get("caps") or {}).get("workers") or 1))
    with view:
        view.done("endpoints", f"finished run ({run['status']}); writing its report again")
        summary = _finish(view, output, run, labels=(view.start_label, view.end_label), level=view.level,
                          wall_s=float(run.get("seconds") or 0))
        view.close_stages()
        _print_summary(view, summary, run)



def deep_channels(
    start_arg: Optional[str] = typer.Argument(
        None, metavar="START", show_default=False,
        help="The reactant: an xyz file or a SMILES string (or one reaction SMILES, 'A>>B')."),
    end_arg: Optional[str] = typer.Argument(
        None, metavar="END", show_default=False, help="The product: an xyz file or a SMILES string."),
    budget: int = typer.Option(300, "--budget", rich_help_panel="How wide to search",
                               help="Path searches over the whole run. The run stops after the depth that "
                               "reaches it."),
    n_conformers: int = typer.Option(50, "--n-conformers", rich_help_panel="How wide to search",
                                     help="Conformers sampled per species (once per species)."),
    workers: int = typer.Option(6, "--workers", rich_help_panel="How wide to search",
                                help="Cores shared by the searches of a depth."),
    inputs: Optional[Path] = typer.Option(None, "--inputs", "-i", rich_help_panel="Molecules",
                                          help="Profile TOML (level of theory, path search)."),
    charge: Optional[int] = typer.Option(None, "--charge", rich_help_panel="Molecules",
                                         help="Molecular charge (default: from the input)."),
    multiplicity: Optional[int] = typer.Option(None, "--multiplicity", rich_help_panel="Molecules",
                                               help="Spin multiplicity (default: from the input)."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", rich_help_panel="Results",
                                          help="Folder to write into (default: <start>_to_<end>_deep)."),
    # the rest: the algorithm's caps and the channel-search settings each call gets
    per_mechanism: int = typer.Option(3, "--per-mechanism", hidden=True,
                                      help="Built pairs per mechanism for each species pair below the root."),
    as_found: int = typer.Option(3, "--as-found", hidden=True,
                                 help="Searches of a piece's own geometries per species pair."),
    max_depth: int = typer.Option(-1, "--max-depth", hidden=True,
                                  help="Deepest split level searched in full (-1: no limit)."),
    explore_mechanisms: int = typer.Option(5, "--explore-mechanisms", hidden=True,
                                           help="Mechanisms beyond SLAPMapper's fewest-edit ones."),
    mapper: Optional[str] = typer.Option(None, "--atom-mapping-mapper", hidden=True, help="'slap' or 'mappa'."),
    pair_from: str = typer.Option("start+end", "--pair-from", hidden=True, help="As `mepd channels`."),
    stream_results: bool = typer.Option(False, "--stream-results", rich_help_panel="Results",
                                        help="Open a window that shows the search as it runs: the species found so far, the steps joining them and the best route. Writes <output>/stream.html, which opens later as a replay."),
) -> None:
    """Find the lowest route between two molecules, splitting as deep as the budget allows.

    Every species pair gets a channel search of its own. Each intermediate a path search splits at, and each step it finds to other molecules, opens a new pair at the next depth. Shows the route whose highest barrier is lowest, measured from the lowest reactant conformer.

    Example: mepd deep-channels start.xyz end.xyz --budget 300
    """
    from mepd.cli_channels import _endpoint_inputs, _input_identity, _reaction_sides, _side_name
    from mepd.cli_channels import _level_name
    from mepd.cli_common import _load_structure_from_smiles_or_xyz, _reaction_endpoints
    from mepd.nodes.node import StructureNode

    start, end, reaction = _endpoint_inputs(start_arg, end_arg, None, None, None)
    if start is None and reaction is None:
        raise typer.BadParameter("Give START and END, each an xyz file or a SMILES string, "
                                 "e.g. mepd deep-channels start.xyz end.xyz")
    if mapper is not None and mapper not in ("slap", "mappa"):
        raise typer.BadParameter("--atom-mapping-mapper is 'slap' or 'mappa'")
    for name, v in (("--budget", budget), ("--workers", workers), ("--n-conformers", n_conformers)):
        if v < 1:
            raise typer.BadParameter(f"{name} must be 1 or more")
    a_text, b_text = _reaction_sides(start, end, reaction)
    if output is None:
        output = Path(f"{_side_name(a_text)}_to_{_side_name(b_text)}_deep")
    if (output / "run.json").exists() and _finished(output):
        _report_only(output, inputs)
        return
    if (output / "run.json").exists():
        raise typer.BadParameter(f"{output} already holds a deep-channels run, and continuing one is not supported "
                                 "yet. Use another --output, or delete that folder.")
    if reaction is not None:
        sa, sb = _reaction_endpoints(reaction, charge, multiplicity)
        guesses = True
    else:
        guesses = not Path(start).is_file() or not Path(end).is_file()
        sa = _load_structure_from_smiles_or_xyz(start, charge, multiplicity)
        sb = _load_structure_from_smiles_or_xyz(end, charge, multiplicity)
    from mepd.cli_common import check_same_atoms
    from mepd.errors import InputsError

    try:
        check_same_atoms(sa.symbols, sb.symbols)
    except InputsError as exc:
        raise typer.BadParameter(str(exc))
    a, b = StructureNode(structure=sa), StructureNode(structure=sb)
    output.mkdir(parents=True, exist_ok=True)
    (output / "reaction.json").write_text(json.dumps(
        {"start": _input_identity(a_text), "end": _input_identity(b_text), "charge": int(sa.charge),
         "multiplicity": int(sa.multiplicity), "given": {"start": a_text, "end": b_text},
         "command": "deep-channels"}, indent=2) + "\n")
    opts = {"n_conformers": n_conformers, "explore_mechanisms": explore_mechanisms, "pair_from": pair_from}
    if mapper is not None:
        opts["atom_mapping_mapper"] = mapper

    level = _level_name(inputs)
    view = DeepView(output, start=_shown(a_text), end=_shown(b_text), level=level, cpus=workers)
    t_run = time.monotonic()
    run = None
    helper = None
    if stream_results:
        from mepd import stream_view

        helper = stream_view.start(output, "deep", title=f"{view.start_label} → {view.end_label}", level=level,
                                   budget=budget, ends=(sa, sb))
        typer.echo(f"Live view: {output.resolve() / 'stream.html'}")
    try:
        with view:
            def progress(event: str, info: dict) -> None:
                if event == "depth":
                    what = [_n(info["pairs"], "new pair")]
                    if info["as_found"]:
                        what.append(_n(info["as_found"], "as-found search", "as-found searches"))
                    view.depth_begins(info["depth"], f"{', '.join(what)}; {info['spent']} of {info['budget']} "
                                                     "path searches spent")
                else:
                    best = info.get("best_kcal")
                    view.depth_ends(info["depth"], f"{_n(info['species'], 'species', 'species')}, "
                                                   f"{_n(info['opened'], 'piece')} opened; best route "
                                                   f"{'none yet' if best is None else f'{best:.1f} kcal/mol'}")

            try:
                if guesses:
                    view.note("endpoints", "minimizing the ends (given as SMILES)")
                    from mepd.compute import minimize
                    from mepd.inputs import RunInputs

                    ri = RunInputs.open(inputs) if inputs else RunInputs()
                    a, b = minimize(a, ri.engine), minimize(b, ri.engine)
                    view.done("endpoints", "minimized from SMILES")
                else:
                    view.done("endpoints", "from xyz files")
                from mepd.deep_channels import run_deep_channels

                run = run_deep_channels(a, b, output=output, profile=inputs, budget=budget, per_mechanism=per_mechanism,
                                        as_found=as_found, max_depth=max_depth, workers=workers, log=print,
                                        progress=progress, **opts)
            except Exception as exc:
                import traceback

                traceback.print_exc()          # into mepd.log
                view.fail(f"failed: {type(exc).__name__}: {exc}")
            summary = _finish(view, output, run, labels=(view.start_label, view.end_label), level=level,
                              wall_s=time.monotonic() - t_run) if run is not None else None
            view.close_stages()
            if summary is not None:
                _print_summary(view, summary, run)
            else:
                view._out(f"\nThe full log is in {output}/mepd.log.")
    except KeyboardInterrupt:
        typer.echo(f"\nStopped. What was found so far is in {output}/ (levels.jsonl, edges.jsonl); continuing a "
                   "run is not supported yet.", err=True)
        raise typer.Exit(code=130)
    finally:
        if helper is not None:
            from mepd import stream_view

            stream_view.stop(helper)
    if run is None:
        raise typer.Exit(code=1)
