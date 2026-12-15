"""`mepd deep-channels`: the ASNEB recursion at the level of `mepd channels` (mepd.deep_channels)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer


def deep_channels(
    start: str = typer.Option(..., "--start", help="Reactant: an xyz file or a SMILES string."),
    end: str = typer.Option(..., "--end", help="Product: an xyz file or a SMILES string (same atoms)."),
    inputs: Optional[Path] = typer.Option(None, "--inputs", "-i", help="RunInputs TOML (level of theory, path search)."),
    charge: Optional[int] = typer.Option(None, "--charge", help="Override the molecular charge."),
    multiplicity: Optional[int] = typer.Option(None, "--multiplicity", help="Override the spin multiplicity."),
    budget: int = typer.Option(2000, "--budget", help="Path searches over the whole run. The run stops at the first "
                               "depth that reaches it (a run that stops here cannot tell it found everything). Calls that run "
                               "at once share what is left, so the last depth can go over by up to that remainder."),
    per_mechanism: int = typer.Option(3, "--per-mechanism", help="Built pairs searched per mechanism for each species "
                                      "pair below the root (the root searches all of them)."),
    as_found: int = typer.Option(3, "--as-found", help="Searches of a piece's own geometries per species pair, once "
                                 "that pair has been searched in full."),
    max_depth: int = typer.Option(-1, "--max-depth", help="Deepest split level whose new species pairs are searched "
                                  "in full (-1: no limit; the budget ends the run)."),
    n_conformers: int = typer.Option(50, "--n-conformers", help="Conformers sampled per species (once per species)."),
    explore_mechanisms: int = typer.Option(5, "--explore-mechanisms",
                                           help="Mechanisms beyond SLAPMapper's fewest-edit ones (as `mepd channels`)."),
    mapper: Optional[str] = typer.Option(None, "--atom-mapping-mapper", help="'slap' or 'mappa' (as `mepd channels`)."),
    pair_from: str = typer.Option("start+end", "--pair-from", help="How conformer pairs are made (as `mepd channels`): "
                                  "start+end builds each mechanism's partner from both pools."),
    workers: int = typer.Option(6, "--workers", help="Cores shared by the channel searches of a depth."),
    output: Path = typer.Option(Path("mepd_deep_channels_output"), "--output", "-o", help="Directory to write into."),
) -> None:
    """Search every route between two species, splitting as deep as the budget allows.

    Runs `mepd channels` between the two ends with every split left over: each piece a path search splits off,
    and each verified step to other species, opens a new species pair at the next depth. A new pair gets a full
    channel search of its own (its own conformers, mechanisms and built pairs); a pair already searched gets the
    piece's own geometries searched. The answer is the route through verified steps whose highest TS is lowest,
    from the lowest reactant conformer found. Writes run.json, edges.jsonl, levels.jsonl, calls.jsonl, species/
    and decisions/ (each search a `mepd channels` folder).
    """
    from mepd.cli_common import _load_structure_from_smiles_or_xyz
    from mepd.deep_channels import run_deep_channels
    from mepd.nodes.node import StructureNode

    if mapper is not None and mapper not in ("slap", "mappa"):
        raise typer.BadParameter("--atom-mapping-mapper is 'slap' or 'mappa'")
    for name, v in (("--budget", budget), ("--workers", workers)):
        if v < 1:
            raise typer.BadParameter(f"{name} must be 1 or more")
    a = StructureNode(structure=_load_structure_from_smiles_or_xyz(start, charge, multiplicity))
    b = StructureNode(structure=_load_structure_from_smiles_or_xyz(end, charge, multiplicity))
    opts = {"n_conformers": n_conformers, "explore_mechanisms": explore_mechanisms, "pair_from": pair_from}
    if mapper is not None:
        opts["atom_mapping_mapper"] = mapper
    run = run_deep_channels(a, b, output=output, profile=inputs, budget=budget, per_mechanism=per_mechanism,
                            as_found=as_found, max_depth=max_depth, workers=workers, log=typer.echo, **opts)
    typer.echo(json.dumps({k: run.get(k) for k in ("status", "best_route_kcal", "route_labels", "path_searches",
                                                   "pairs", "species", "openings_left")}))
