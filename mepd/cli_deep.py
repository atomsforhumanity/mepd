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

FILES = [
    ("summary.json", "the best route and its steps, for scripts and agents"),
    ("levels.jsonl", "one line per depth: pairs, species, best route so far"),
    ("edges.jsonl", "every verified step found, with its TS energy"),
    ("decisions/", "one folder per species pair; each search a `mepd channels` folder"),
    ("species/", "every species found, with its conformers"),
    ("mepd.log", "everything this run printed"),
]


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
) -> None:
    """Find the lowest route between two molecules, splitting as deep as the budget allows.

    Every species pair gets a channel search of its own. Each intermediate a path search splits at, and each step it finds to other molecules, opens a new pair at the next depth. Shows the route whose highest barrier is lowest, measured from the lowest reactant conformer.

    Example: mepd deep-channels start.xyz end.xyz --budget 300
    """
    from mepd.cli_channels import _endpoint_inputs, _input_identity, _reaction_sides, _side_name
    from mepd.cli_channels_view import _ToLog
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
    a, b = StructureNode(structure=sa), StructureNode(structure=sb)
    output.mkdir(parents=True, exist_ok=True)
    (output / "reaction.json").write_text(json.dumps(
        {"start": _input_identity(a_text), "end": _input_identity(b_text), "charge": int(sa.charge),
         "multiplicity": int(sa.multiplicity), "given": {"start": a_text, "end": b_text},
         "command": "deep-channels"}, indent=2) + "\n")
    opts = {"n_conformers": n_conformers, "explore_mechanisms": explore_mechanisms, "pair_from": pair_from}
    if mapper is not None:
        opts["atom_mapping_mapper"] = mapper

    with _ToLog(output / "mepd.log") as tl:
        term = tl.term

        def label(t: str) -> str:
            return Path(t).name if Path(t).is_file() else t

        term.write(f"mepd deep-channels  {label(a_text)} → {label(b_text)}\n"
                   f"  budget {budget} path searches, {workers} cores; writing to {output}/\n\n")
        t0 = {"run": time.time(), "depth": time.time()}

        def progress(event: str, info: dict) -> None:
            if event == "depth":
                t0["depth"] = time.time()
                what = [f"{info['pairs']} new pair{'s' * (info['pairs'] != 1)}"]
                if info["as_found"]:
                    what.append(f"{info['as_found']} as-found search{'es' * (info['as_found'] != 1)}")
                term.write(f"  … depth {info['depth']}: {', '.join(what)} "
                           f"({info['spent']} of {info['budget']} searches spent)\n")
            else:
                best = info.get("best_kcal")
                term.write(f"  ✓ depth {info['depth']}: {info['species']} species, {info['opened']} pieces opened; "
                           f"best route {'none yet' if best is None else f'{best:.1f} kcal/mol'}  "
                           f"[{_secs(time.time() - t0['depth'])}]\n")
            term.flush()

        try:
            if guesses:
                term.write("  … minimizing the ends (given as SMILES)\n")
                from mepd.compute import minimize
                from mepd.inputs import RunInputs

                ri = RunInputs.open(inputs) if inputs else RunInputs()
                a, b = minimize(a, ri.engine), minimize(b, ri.engine)
            from mepd.deep_channels import run_deep_channels

            run = run_deep_channels(a, b, output=output, profile=inputs, budget=budget, per_mechanism=per_mechanism,
                                    as_found=as_found, max_depth=max_depth, workers=workers, log=print,
                                    progress=progress, **opts)
        except KeyboardInterrupt:
            term.write(f"\n  ✗ stopped. What was found so far is in {output}/ (levels.jsonl, edges.jsonl); "
                       "continuing a run is not supported yet.\n")
            raise typer.Exit(130)
        except Exception as exc:
            term.write(f"\n  ✗ failed: {type(exc).__name__}: {exc}\n  details: {output}/mepd.log\n")
            import traceback

            traceback.print_exc()          # into mepd.log
            raise typer.Exit(1)
        summary = {k: run.get(k) for k in ("status", "best_route_kcal", "route_labels", "route_steps",
                                           "path_searches", "pairs", "species", "depth_reached", "openings_left",
                                           "seconds")}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        term.write("\n")
        if run.get("best_route_kcal") is None:
            term.write("  No route from start to end yet.\n")
        else:
            steps = run["route_steps"]
            term.write(f"  Lowest route: highest barrier {run['best_route_kcal']:.1f} kcal/mol, "
                       f"{len(steps)} step{'s' * (len(steps) != 1)}\n")
            for k, st in enumerate(steps, 1):
                term.write(f"    {k}. {st['from_label']} → {st['to_label']}   TS {st['ts_kcal']:.1f}\n")
        if run["status"] == "budget":
            term.write(f"\n  Stopped at the budget with {run['openings_left']} pairs left to search; a larger "
                       "--budget may find a lower route.\n")
        else:
            term.write("\n  Closed: nothing left to search.\n")
        term.write(f"\n  Results in {output}/  [{_secs(time.time() - t0['run'])}]\n")
        for name, what in FILES:
            if (output / name.rstrip("/")).exists():
                term.write(f"    {name:<14}{what}\n")


def _secs(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else (f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h")
