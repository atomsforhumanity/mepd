"""`mepd segsm`: single-ended GSM discovery between a reactant and a product (mepd.segsm_discover)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import typer


def segsm(
    start: str = typer.Option(..., "--start", help="Reactant: an xyz file or a SMILES string."),
    end: str = typer.Option(..., "--end", help="Product: an xyz file or a SMILES string (same atoms)."),
    inputs: Optional[Path] = typer.Option(None, "--inputs", "-i", help="RunInputs TOML (level of theory)."),
    charge: Optional[int] = typer.Option(None, "--charge", help="Override the molecular charge."),
    multiplicity: Optional[int] = typer.Option(None, "--multiplicity", help="Override the spin multiplicity."),
    n_conformers: int = typer.Option(
        1, "--n-conformers", help="Conformers per end to start runs from (RDKit, minimized at the --inputs level, "
        "lowest first). 1 = the given geometries only."),
    directions: str = typer.Option("both", "--directions", help="'both' (from the reactant and from the product) "
                                   "or 'forward' (from the reactant only)."),
    remap: bool = typer.Option(False, "--remap/--no-remap", help="Re-map every new intermediate to the other end "
                               "(fewest bond edits) before driving the next string. Off: the mechanism's own atom "
                               "mapping is kept for the whole run."),
    mapping: str = typer.Option(
        "explore", "--mapping", help="'explore': every mechanism SLAPMapper and --explore-mechanisms find; 'given': only "
        "the bond changes between the two structures as given (same atom order: ends you mapped yourself)."),
    explore_mechanisms: int = typer.Option(
        5, "--explore-mechanisms", help="Mechanisms beyond SLAPMapper's fewest-edit ones (as `mepd channels`)."),
    mapper: Optional[str] = typer.Option(None, "--mapper", help="Which atom mapper proposes the mechanisms: 'slap' (SLAPMapper "
                               "plus --explore-mechanisms) or 'mappa' (MAPPA's mappings, one per mechanism; needs "
                               "the optional mappa package). Default: the profile's [atom_mapping_inputs] mapper, else slap."),
    max_mechanisms: int = typer.Option(0, "--max-mechanisms", help="Use at most this many mechanisms, fewest "
                                       "edits first (0 = all)."),
    max_continuations: int = typer.Option(4, "--max-continuations", help="Most new intermediates one run goes on from."),
    max_returns: int = typer.Option(2, "--max-returns", help="Most strings a run may drive again after one comes back "
                                    "to its start's molecule."),
    nnodes: int = typer.Option(
        30, "--nnodes", help="Most nodes one single-ended string may grow. Past 150 (all one molecularGSM run can grow) a "
        "string grows in runs of 50 nodes, each from the last one's tip, so memory stays bounded however large this "
        "is; with a small --ssm-dqmax a string can take thousands."),
    ssm_dqmax: Optional[float] = typer.Option(
        None, "--ssm-dqmax", help="How far each new node goes from the last (molecularGSM's SSM_DQMAX, internal "
        "coordinates; the smallest step is a quarter of it). Default: the profile's [path_min_inputs] ssm_dqmax, "
        "else molecularGSM's 0.8. Smaller: closer nodes, more of them (raise --nnodes with it)."),
    descent: Optional[str] = typer.Option(
        None, "--descent", help="Past a string's top: irc stops it there, optimizes the TS and follows its IRC down "
        "to the next minimum (steps as long as the climb's; a run starts again there, also from a new conformer); "
        "gsm lets molecularGSM optimize the whole string. Default: the profile's [path_min_inputs] descent, else irc."),
    max_opt_iters: int = typer.Option(500, "--max-opt-iters", help="molecularGSM's iteration limit per string."),
    minimize_ends: bool = typer.Option(True, "--minimize-ends/--no-minimize-ends",
                                       help="Minimize the two ends at the --inputs level first."),
    workers: int = typer.Option(1, "--workers", help="Runs at once (each one process, one thread)."),
    output: Path = typer.Option(Path("mepd_segsm_output"), "--output", "-o", help="Directory to write results into."),
) -> None:
    """Discover the steps between two minima with single-ended GSM, split first.

    Every (conformer, mechanism, direction) run drives single-ended GSM strings (molecularGSM's SSM mode) from its
    start toward the other end, with BREAK/ADD coordinates from the atom mapping. Where a string stops, its end (or
    its first intermediate minimum) is minimized and becomes a new endpoint: the run splits there and goes on, after
    re-mapping to the other end (--remap). No TS optimization or IRC runs here: every discovered step (a pair of
    minima) is written to pairs.xyz and runs/<tag>.json for an ordinary path search to connect (mepd web adds them
    to Explore as proposed reactions as they are found).

    Needs a molecularGSM built with -DGSM_ENABLE_ASE=1 ([path_min_inputs] gsm_inputs.executable, $GSM_EXECUTABLE,
    or `gsm` on PATH). Writes summary.json, pairs.xyz and runs/.
    """
    from mepd.cli_common import _load_structure_from_smiles_or_xyz
    from mepd.compute import minimize
    from mepd.inputs import RunInputs
    from mepd.nodes.node import StructureNode
    from mepd.segsm_discover import scan

    if mapping not in ("explore", "given"):
        raise typer.BadParameter("--mapping must be 'explore' or 'given'")
    if directions not in ("both", "forward"):
        raise typer.BadParameter("--directions must be 'both' or 'forward'")
    ri = RunInputs.open(inputs) if inputs else RunInputs()
    ri.atom_mapping_inputs.explore_mechanisms = int(explore_mechanisms)
    if mapper is not None:
        if mapper not in ("slap", "mappa"):
            raise typer.BadParameter("--mapper is 'slap' or 'mappa'")
        ri.atom_mapping_inputs.mapper = mapper
    output.mkdir(parents=True, exist_ok=True)
    a = StructureNode(structure=_load_structure_from_smiles_or_xyz(start, charge, multiplicity))
    b = StructureNode(structure=_load_structure_from_smiles_or_xyz(end, charge, multiplicity))
    engine = ri.engine
    if minimize_ends:
        typer.echo("minimizing the two ends")
        a, b = minimize(a, engine), minimize(b, engine)
    for n in (a, b):     # ends handed over as minima (--no-minimize-ends) still need their energies
        if getattr(n, "_cached_energy", None) is None:
            n._cached_energy = float(engine.compute_energies([n])[0])
    pools = [[a], [b]]
    if n_conformers > 1:
        pools = [_pool(n, n_conformers, engine) for n in (a, b)]
    gsm = dict(vars(ri.path_min_inputs).get("gsm_inputs") or {}) if hasattr(ri.path_min_inputs, "__dict__") else {}
    ssm = {"nnodes": nnodes, "max_opt_iters": max_opt_iters, "node_threads": 1, "timeout_s": 3600,
           "executable": gsm.get("executable") or os.environ.get("GSM_EXECUTABLE") or "gsm",
           "workdir_root": str(output / "work"), "keep_workdirs": False}
    pmi = vars(ri.path_min_inputs) if hasattr(ri.path_min_inputs, "__dict__") else {}
    for k in ("conv_tol", "ssm_dqmax", "product_limit", "step_opt_iters", "final_opt", "window_nodes", "descent",
              "conformer_rmsd_cutoff"):
        if k in gsm:
            ssm[k] = gsm[k]
        elif ri.path_min_method in ("GSM", "SE-GSM") and k in pmi:
            ssm[k] = pmi[k]
    if ssm_dqmax is not None:
        ssm["ssm_dqmax"] = float(ssm_dqmax)
    if descent is not None:
        if descent.lower() not in ("irc", "gsm"):
            raise typer.BadParameter(f"--descent is irc or gsm, not {descent!r}")
        ssm["descent"] = descent.lower()
    summary = scan(a, b, ri, output=output, inputs_path=inputs.resolve() if inputs else None, pools=pools,
                   directions=directions, remap=remap, ssm=ssm, workers=workers,
                   max_continuations=max_continuations, max_returns=max_returns, max_mechanisms=max_mechanisms,
                   explore_mechanisms=explore_mechanisms, given_mapping=mapping == "given", log=typer.echo)
    for side, pool in zip(("start", "end"), pools):
        (output / f"{side}_pool.xyz").write_text("".join(
            _xyz_text(n, f"{side} conformer {i} energy_hartree={float(n.energy)}") for i, n in enumerate(pool)))
    typer.echo(f"{summary['n_runs']} runs, {summary['n_strings']} strings, {summary['n_pairs']} steps found, "
               f"{summary['grad_calls']} gradient calls in the strings; results in {output}")
    typer.echo(json.dumps(summary["stops"]))


def _xyz_text(node, comment: str) -> str:
    b = 0.529177210903
    s = node.structure
    return "\n".join([str(len(s.symbols)), comment] + [f"{e} {x * b:.8f} {y * b:.8f} {z * b:.8f}"
                                                       for e, (x, y, z) in zip(s.symbols, s.geometry)]) + "\n"


def _pool(node, n: int, engine) -> list:
    """Up to `n` conformers of `node`'s molecule, minimized, same bond graph, lowest first (the node itself kept)."""
    from mepd.compute import minimize
    from mepd.conformers import ConformerInputs, generate_conformers
    from mepd.segsm_discover import bonds

    want = bonds(node.structure)
    found = [node]
    for c in generate_conformers(node, ConformerInputs(backend="rdkit", n_conformers=max(n * 2, n)))[1:]:
        try:
            m = minimize(c, engine, check_frequencies=False)
        except Exception:  # noqa: BLE001
            continue
        if bonds(m.structure) != want:
            continue
        if any(abs(float(m.energy) - float(f.energy)) * 627.509474 < 0.05 for f in found):
            continue
        found.append(m)
    found.sort(key=lambda x: float(x.energy))
    return found[:n]
