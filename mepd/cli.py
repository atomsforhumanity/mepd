"""Minimal command-line interface for mepd.

This is intentionally a thin CLI, scoped to what this package currently
supports: running a single- or multi-step nudged-elastic-band (NEB)
optimization between two endpoint structures (including recursive
autosplitting via MSMEP, serial or parallel), transition-state
optimization, and network-completion (building/completing a reaction
network graph from already-computed MSMEP/IRC results).

Shared run/endpoint/TS-guess/MSMEP-pair-search plumbing lives in
`mepd.cli_common`; `channels` (by far the largest single command) lives in
`mepd.cli_channels` and is registered onto `app` below.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

import typer

from mepd.addons import pip_install
from mepd.atom_mapping_selection import METRICS as _ATOM_MAPPING_METRICS
from mepd.atom_mapping_metrics import HELP as _MAPPING_HELP, OFFERED as _OFFERED_METRICS
from mepd.chain import Chain
from mepd.cli_channels import channels
from mepd.cli_common import print_log_on_stdout

print_log_on_stdout()   # commands print mepd's progress log, as they always printed it
from mepd.cli_conformers import conformers
from mepd.cli_segsm import segsm
from mepd.cli_deep import deep_channels
from mepd.cli_solvent import solvent
from mepd.cli_force import force
from mepd.cli_substituents import substituents
from mepd.cli_variant import variant
from mepd.cli_complex import complex_
from mepd.cli_orbitals import orbitals_
from mepd.cli_common import (
    _check_endpoint_atom_mapping,
    _map_and_build_pair,
    _collect_ts_guess_tasks,
    _completed_tree_dirs,
    _connectivity_matches,
    _echo_run_inputs_summary,
    _geometry_optimizer_keywords,
    _load_endpoint,
    _check_endpoint_options,
    _load_structure_from_smiles_or_xyz,
    _reaction_endpoints,
    _minimize_endpoints,
    _open_run_inputs,
    _optimize_ts_and_irc,
    _run_msmep_pairs,
)
from mepd.inputs import DEFAULT_PATH_METHOD, NetworkInputs, RunInputs


def _teardown_live_display(*_args, **_kwargs) -> None:
    """Tear down the progress printer's live display after every command.

    `ProgressPrinter` starts a rich `Live` lazily (`_render_live_monitors`) and
    only stops it when something else needs the terminal. Without this, a
    command returns with the Live still running: rich leaves the cursor hidden,
    and the stdout redirection it installed on start is only unwound later --
    against whatever stream happens to be current by then.
    """
    from mepd.progress import stop_status

    stop_status()


def _keep_orbitals(argv) -> bool:
    """A run with an --output folder keeps every SCF's orbitals in <output>/orbitals (mepd.orbitals),
    unless something above it (the web app's job) already chose where. True when it set the folder
    (the caller unsets it when the command ends)."""
    import os

    from mepd.orbitals import ORBITALS_ENV
    from mepd.provenance import _flag_value

    try:
        out = _flag_value(list(argv), "--output", "-o")
    except Exception:
        out = None
    if out and not os.environ.get(ORBITALS_ENV):
        os.environ[ORBITALS_ENV] = str(Path(out) / "orbitals")
        return True
    return False


class _MepdApp(typer.Typer):
    def __call__(self, *args, **kwargs):
        import datetime as _dt

        from mepd.errors import InputsError
        from mepd.provenance import record_cli_run

        started, code = _dt.datetime.now(_dt.timezone.utc), 1
        set_orbitals = _keep_orbitals(kwargs.get("args") or (args[0] if args else sys.argv[1:]))
        import os

        import mepd.cli_channels

        # `mepd channels` shows its stage view, except under mepd web: its jobs read the full stream from
        # stdout (warnings among it) and set $MEPD_DRIVE_PROGRESS_LOG.
        mepd.cli_channels.COMMAND_LINE = not os.environ.get("MEPD_DRIVE_PROGRESS_LOG")
        try:
            result = super().__call__(*args, **kwargs)
            code = 0
            return result
        except InputsError as exc:      # says what to change: no traceback
            typer.echo(f"Error: {exc}", err=True)
            code = 2
            raise SystemExit(2)
        except ImportError as exc:      # an add-on the default install leaves out: say which
            from mepd.addons import missing_addon

            line = missing_addon(exc)
            if line is None:
                raise
            typer.echo(f"Error: {line}", err=True)
            code = 2
            raise SystemExit(2)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
            raise
        finally:
            if set_orbitals:
                import os

                from mepd.orbitals import ORBITALS_ENV

                os.environ.pop(ORBITALS_ENV, None)
            # provenance.json next to the outputs (see mepd.provenance)
            record_cli_run(kwargs.get("args") or (args[0] if args else sys.argv[1:]), started, code)


app = _MepdApp(
    help="mepd: minimum-energy-path discovery tools.",
    result_callback=_teardown_live_display,
)



def _normalized_path_method(method: str) -> str:
    # The same names and aliases RunInputs accepts (e.g. DLFIND, GEOMETRIC, FSM).
    from mepd.inputs import _normalized_path_method as _normalized

    return _normalized(method)


def _build_path_minimizer(initial_chain: Chain, run_inputs: RunInputs):
    """Dispatch to the path minimizer selected by `run_inputs.path_min_method`.

    Mirrors the (much larger) dispatch in the source neb-dynamics MSMEP class,
    trimmed to only the path minimizers this package actually ports in Phase 1.
    """
    from mepd.neb import NEB
    from mepd.pathminimizers.fneb import FreezingNEB
    from mepd.pathminimizers.nebdlf import DLFindNEB
    from mepd.pathminimizers.geometric_neb import GeometricNEB

    method = _normalized_path_method(run_inputs.path_min_method)
    if method == "NEB":
        return NEB(
            initial_chain=initial_chain,
            parameters=run_inputs.path_min_inputs,
            optimizer=run_inputs.optimizer,
            engine=run_inputs.engine,
        )
    if method == "FNEB":
        return FreezingNEB(
            initial_chain=initial_chain,
            engine=run_inputs.engine,
            parameters=run_inputs.path_min_inputs,
            optimizer=run_inputs.optimizer,
            gi_inputs=run_inputs.gi_inputs,
        )
    if method == "FSM-TS":
        import copy

        from mepd.pathminimizers.fsm_ts import FSMTS

        return FSMTS(
            initial_chain=initial_chain,
            engine=run_inputs.engine,
            parameters=run_inputs.path_min_inputs,
            optimizer=run_inputs.optimizer,
            neb_optimizer=copy.deepcopy(run_inputs.optimizer),
            gi_inputs=run_inputs.gi_inputs,
        )
    if method == "MODEL-TS":
        import copy

        from mepd.pathminimizers.model_ts import ModelTS

        return ModelTS(
            initial_chain=initial_chain,
            engine=run_inputs.engine,
            parameters=run_inputs.path_min_inputs,
            optimizer=run_inputs.optimizer,
            neb_optimizer=copy.deepcopy(run_inputs.optimizer),
            gi_inputs=run_inputs.gi_inputs,
        )
    if method == "NEB-DLF":
        return DLFindNEB(
            initial_chain=initial_chain,
            engine=run_inputs.engine,
            parameters=run_inputs.path_min_inputs,
        )
    if method == "GEOMETRIC-NEB":
        return GeometricNEB(
            initial_chain=initial_chain,
            engine=run_inputs.engine,
            parameters=run_inputs.path_min_inputs,
        )
    if method == "GSM":
        from mepd.pathminimizers.gsm import GSM

        return GSM(
            initial_chain=initial_chain,
            engine=run_inputs.engine,
            parameters=run_inputs.path_min_inputs,
            gi_inputs=run_inputs.gi_inputs,
        )
    if method == "MLPGI":
        from mepd.pathminimizers.mlpgi import MLPGI

        return MLPGI(
            initial_chain=initial_chain,
            engine=run_inputs.engine,
            parameters=run_inputs.path_min_inputs,
        )
    raise typer.BadParameter(
        f"Unsupported path_min_method '{run_inputs.path_min_method}'. "
        "This build supports: NEB, FNEB, FSM-TS, MODEL-TS, NEB-DLF, GEOMETRIC-NEB, GSM, MLPGI."
    )


def _run_network_completion(
    *,
    output: Path,
    initial_tree: Path,
    start_node,
    end_node,
    run_inputs: RunInputs,
    mode: str,
    max_followups: int,
    parallel: bool,
    parallel_workers: Optional[int],
) -> None:
    """Auto-generate and run follow-up NEB/MSMEP requests connecting
    newly-discovered intermediates, then build the completed reaction network.

    Resumable: see `_run_msmep_pairs`. Re-running the exact same command
    against the same --output picks up wherever a prior run left off.
    """
    from mepd.NetworkBuilder import NetworkBuilder

    completion_dir = output / "network_completion"
    completion_dir.mkdir(parents=True, exist_ok=True)

    def _tree_dirs() -> list[Path]:
        return [initial_tree, *_completed_tree_dirs(completion_dir)]

    builder = NetworkBuilder(data_dir=output, network_inputs=NetworkInputs())
    structures, edges = builder._load_network_data(_tree_dirs())
    # Tree xyz files carry no charge or spin: every structure read back is
    # neutral singlet. Follow-up searches of a charged system ran at charge 0
    # (a -3 Suzuki flask: endpoints 689 kcal/mol off). They are the root's.
    q, mult = int(start_node.structure.charge), int(start_node.structure.multiplicity)
    for node in structures:
        st = node.structure
        if int(st.charge) != q or int(st.multiplicity) != mult:
            node.structure = st.model_copy(update={"charge": q, "multiplicity": mult})

    def _index(node):
        try:
            return int(builder._get_ind_td(ref_list=structures, td=node))
        except AssertionError:
            return None

    start_ind, end_ind = _index(start_node), _index(end_node)
    if end_ind is None or start_ind is None:
        # Network-aware search: the route was cut before it reached this end
        # (every piece touching it lay above the barrier cutoff).
        typer.echo(f"The {'product' if end_ind is None else 'reactant'} is not in the searched network: no route "
                   "to it within the barrier cutoff was searched (see network_aware.jsonl). Completing what was "
                   "found.")

    def _has_edge(i: int, j: int) -> bool:
        return f"{i}-{j}" in edges or f"{j}-{i}" in edges

    if mode == "linear":
        ends = [k for k in (start_ind, end_ind) if k is not None]
        others = [k for k in range(len(structures)) if k not in ends]
        candidates = ([(start_ind, k) for k in others] if start_ind is not None else []) + \
                     ([(k, end_ind) for k in others] if end_ind is not None else [])
    else:  # all-to-all
        candidates = [
            (i, j) for i in range(len(structures)) for j in range(i + 1, len(structures))
        ]
    candidates = [(i, j) for i, j in candidates if not _has_edge(i, j)]

    from mepd.network_aware import log_event, rel_kcal, resolve_cutoff

    cutoff = resolve_cutoff(run_inputs.path_min_inputs)
    floor = getattr(run_inputs.path_min_inputs, "network_floor_hartree", None)
    if cutoff is not None and floor is not None:
        def _rel(k):
            e = getattr(structures[k], "energy", None)
            return rel_kcal(e, floor) if e is not None else None

        kept = []
        for i, j in candidates:
            high = [(k, _rel(k)) for k in (i, j) if _rel(k) is not None and _rel(k) > cutoff]
            if high:
                log_event({"event": "completion_pruned", "pair": [int(i), int(j)],
                           "above_floor_kcal": {int(k): round(e, 2) for k, e in high}, "cutoff_kcal": cutoff})
            else:
                kept.append((i, j))
        if len(kept) < len(candidates):
            typer.echo(f"Network-aware: {len(candidates) - len(kept)} follow-up pair(s) not run (an end lies more "
                       f"than {cutoff:.1f} kcal/mol above the floor).")
        candidates = kept

    if len(candidates) > max_followups:
        typer.echo(
            f"{len(candidates)} candidate follow-up pairs found, capping at "
            f"--network-max-followups={max_followups}."
        )
        candidates = candidates[:max_followups]
    if not candidates:
        typer.echo("No new candidate pairs for --network-completion.")

    _run_msmep_pairs(
        structures, candidates, completion_dir, run_inputs,
        parallel=parallel, parallel_workers=parallel_workers,
    )

    builder = NetworkBuilder(data_dir=output, network_inputs=NetworkInputs())
    try:
        pot = builder.create_rxn_network_from_paths(_tree_dirs())
    except Exception as exc:
        typer.echo(f"Network construction failed: {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1)

    network_path = output / "network.json"
    pot.write_to_disk(network_path)
    typer.echo(
        f"Wrote completed network to {network_path} "
        f"({pot.number_of_nodes} nodes, {pot.graph.number_of_edges()} edges)"
    )


def _verified_fsm_ts(leaf, tree_path: Optional[Path] = None):
    """The TS FSM-TS optimized and verified for an elementary leaf, or None.
    In memory it is the minimizer's `ts_node`; for a tree read back from disk,
    the middle of the leaf's final [reactant, TS, product] chain when tree.json
    records the pseudo-IRC verdict "elementary" for it."""
    data = getattr(leaf, "data", None)
    ts = getattr(data, "ts_node", None)
    if ts is not None:
        return ts
    record = None
    if tree_path is not None and (Path(tree_path) / "tree.json").exists():
        import json

        try:
            nodes = json.loads((Path(tree_path) / "tree.json").read_text()).get("nodes", [])
            record = next((n for n in nodes if int(n.get("index", -1)) == int(leaf.index)), None)
        except Exception:
            record = None
    if not record or (record.get("pseudo_irc") or {}).get("verdict") != "elementary":
        return None
    chain = data.chain_trajectory[-1] if data is not None and data.chain_trajectory else None
    return chain[1] if chain is not None and len(chain) == 3 else None


def _ts_guess(chain, run_inputs):
    """The TS guess of a converged path: its highest image, or, for a QM/MM
    system, the interpolated maximum with the path's tangent there as the
    direction to climb (an unguided TS search in a solvent cage slides off
    into soft solvent and conformer modes)."""
    if getattr(run_inputs, "qmmm", None):
        from mepd.nodes.node import StructureNode
        from mepd.qmmm_path import peak_guess

        try:
            structure, tangent = peak_guess(list(chain.nodes))
        except Exception:
            structure = None
        if structure is not None:
            return StructureNode(structure=structure), tangent
    return chain.get_ts_node(), None


@app.command("run")
def run(
    start: Optional[str] = typer.Option(
        None, "--start", help="Path to the start-structure xyz file, or a SMILES string (or use --reaction)."),
    end: Optional[str] = typer.Option(
        None, "--end", help="Path to the end-structure xyz file, or a SMILES string (or use --reaction)."),
    reaction: Optional[str] = typer.Option(
        None, "--reaction",
        help="Both endpoints as one reaction SMILES, 'reactants>>products' (agents, as in "
        "'reactants>agents>products', are ignored). Atom map numbers ([CH3:1]...) are used when every "
        "heavy atom has one; otherwise SLAPMapper maps the reaction. Instead of --start/--end.",
    ),
    inputs: Optional[Path] = typer.Option(
        None, "--inputs", "-i", exists=True,
        help="Path to a RunInputs TOML file. Uses built-in defaults if omitted.",
    ),
    charge: Optional[int] = typer.Option(
        None, "--charge", help="Override the molecular charge on both endpoints."
    ),
    multiplicity: Optional[int] = typer.Option(
        None, "--multiplicity", help="Override the spin multiplicity on both endpoints."
    ),
    minimize_ends: Optional[bool] = typer.Option(
        None, "--minimize-ends/--no-minimize-ends",
        help="Optimize the start/end endpoint geometries before running NEB. "
        "Defaults to on when either --start/--end is given as SMILES (an "
        "RDKit-embedded guess, not a real minimum on the target engine's "
        "surface) and off when both are already-provided xyz files "
        "(presumed already minimized). Pass explicitly to override either way.",
    ),
    pair_from: str = typer.Option(
        "both", "--pair-from",
        help="both: use both endpoints as given. start: replace the end with one built in the start's frame "
        "(each atom where it is in the start, the end's bonds pulled to length, minimized), so only what "
        "reacts moves. end: the same the other way round. After the atom-mapping check.",
    ),
    recursive: bool = typer.Option(
        False, "--recursive",
        help="Recursively autosplit the path (MSMEP) instead of running a single NEB.",
    ),
    parallel: bool = typer.Option(
        False, "--parallel",
        help="Recursively autosplit the path (MSMEP), evaluating split branches in "
        "parallel. Implies recursive splitting; cannot be combined with --recursive.",
    ),
    parallel_workers: Optional[int] = typer.Option(
        None, "--parallel-workers",
        help="Maximum number of concurrent workers for --parallel. Defaults to "
        "min(4, cpu count).",
    ),
    network_completion: bool = typer.Option(
        False, "--network-completion",
        help="After the recursive MSMEP run, auto-generate and run follow-up "
        "NEB/MSMEP requests connecting newly-discovered intermediates, then "
        "build the completed reaction network (archaically: --network-splits). "
        "Implies --recursive if neither --recursive nor --parallel is given.",
    ),
    network_completion_mode: str = typer.Option(
        "linear", "--network-completion-mode",
        help="Follow-up pair strategy: 'linear' connects each discovered "
        "intermediate to the original start/end only; 'all-to-all' also "
        "connects every other non-adjacent pair of discovered structures.",
    ),
    network_max_followups: int = typer.Option(
        25, "--network-max-followups",
        help="Cap on the number of follow-up pairs --network-completion will run "
        "(guards against combinatorial blowup, especially with --network-completion-mode all-to-all).",
    ),
    validate_minima_with_hessian: bool = typer.Option(
        True, "--validate-minima-with-hessian/--no-validate-minima-with-hessian", "-H/-noH",
        help="When a minima-based autosplit is proposed during MSMEP, compute "
        "Hessians for optimized split candidates and reject candidates with "
        "significant imaginary modes. On by default -- this is a correctness "
        "check, not a convenience.",
    ),
    hessian_minimum_frequency_cutoff: float = typer.Option(
        -20.0, "--hessian-minimum-frequency-cutoff",
        help="Minimum allowed frequency (cm^-1) for --validate-minima-with-hessian.",
    ),
    hessian_minima_rescue_displacement: float = typer.Option(
        0.3, "--hessian-minima-rescue-displacement",
        help="Displacement (bohr) applied along the lowest-frequency mode when "
        "rescuing a Hessian-rejected minimum, for --validate-minima-with-hessian.",
    ),
    same_pair_split_limit: int = typer.Option(
        5, "--same-pair-split-limit",
        help="If a branch repeats the exact same (start, end) endpoint pair this "
        "many times in a row with no new chemistry found, stop splitting that "
        "branch further. A split that DOES discover a new molecule/conformer is "
        "never cut off by this. Raise it for floppy systems that legitimately "
        "need more attempts before finding a real intermediate.",
    ),
    barrier_cutoff: Optional[float] = typer.Option(
        None, "--barrier-cutoff",
        help="Network-aware search: don't search a piece of a split (or TS-optimize a step) whose route from the "
        "start must climb more than this (kcal/mol) out of a well, all energies relative to one floor (the start). "
        "Overrides --cutoff-temperature. 0 = off.",
    ),
    cutoff_temperature: Optional[float] = typer.Option(
        None, "--cutoff-temperature",
        help="Network-aware search: derive the barrier cutoff from a temperature (K): the barrier crossed with a "
        "half-life of --cutoff-time, plus --cutoff-margin. Hotter or longer = more of the network explored.",
    ),
    cutoff_time: float = typer.Option(
        86400.0, "--cutoff-time", help="--cutoff-temperature: the reaction time scale (s). [default: one day]"),
    cutoff_margin: float = typer.Option(
        10.0, "--cutoff-margin",
        help="--cutoff-temperature: kcal/mol added for the method's error (electronic vs free energies, xTB vs a "
        "reference level).",
    ),
    max_depth: Optional[int] = typer.Option(
        None, "--max-depth", min=0,
        help="With --recursive/--parallel: split at most this many levels deep. A path at that depth that "
        "is still not elementary is optimized to convergence and kept as one step (leaf status "
        "'max_depth_reached'). Default: the profile's recursive_split_max_depth (none).",
    ),
    search_budget: float = typer.Option(
        0.0, "--search-budget",
        help="With --recursive/--parallel: wall-clock seconds (from the start of the command) after which "
        "no search is split further. Each one that finishes is kept as a 'time_budget' leaf with its own "
        "path, and --use-tsopt/--irc then run on what was found. Searches already running finish first. "
        "0 (default) = no budget.",
    ),
    use_tsopt: bool = typer.Option(
        False, "--use-tsopt",
        help="After the NEB/MSMEP run, automatically optimize a transition state "
        "from each result's TS-guess node (the highest-energy interior image). "
        "Failure is a warning, not a fatal error -- the NEB result still stands.",
    ),
    irc: bool = typer.Option(
        False, "--irc",
        help="Follow up each --use-tsopt transition state with an IRC. Requires --use-tsopt.",
    ),
    atom_mapping: bool = typer.Option(
        False, "--atom-mapping",
        help="Every run checks whether SLAPMapper's Weisfeiler-Lehman-like/"
        "sequential-LAP atom-to-atom mapping (Koda, ChemRxiv 2025) between "
        "--start and --end agrees with their shared input atom ordering, "
        "warning if not. Passing this flag additionally reindexes --end's "
        "atoms to match the suggested mapping instead of just warning. "
        "No-op when --start/--end are both SMILES (already mapped "
        "consistently before 3D embedding) or atom counts differ.",
    ),
    debug_dump: bool = typer.Option(
        False, "--debug-dump",
        help="When --atom-mapping triggers its candidate-mapping selection, "
        "also write every candidate's interpolated path (xyz + energies) and a "
        "scores.txt comparing all three selection metrics per candidate to "
        "<output>/realign_debug/, e.g. for inspecting them with `mepd visualize`.",
    ),
    atom_mapping_candidates: int = typer.Option(
        3, "--atom-mapping-candidates",
        help="Path searches kept from --pair-from builds in `mepd channels`; unused here (one path is "
        "searched).",
    ),
    explore_mechanisms: int = typer.Option(
        0, "--explore-mechanisms",
        help="Also consider up to this many mechanisms beyond SLAPMapper's minimal-edit ones: relays and "
        "exchanges through other molecules (catalyst, solvent), found by swapping same-element atoms or "
        "groups with at most +2 bond edits per swap, with no rule about which atoms may move. Each is "
        "scored like SLAPMapper's (snap + GI + xtb); ones in which a molecule takes part and is "
        "regenerated are labelled [catalytic: ...]. 0 = off.",
    ),
    relax_mechanisms: Optional[int] = typer.Option(
        None, "--relax-mechanisms",
        help="snap-gi-xtb: rank mappings by relaxed path energy. The N best by raw xtb peak (plus SLAPMapper's own "
        "minimal mapping, always) have their interpolated paths relaxed except for the bonds that break or form, "
        "and the lowest relaxed barrier wins; a mapping with more bond changes must beat SLAPMapper's by more than "
        "--relax-margin. Default: the profile's atom_mapping_inputs.relax_top (4); 0 = raw peaks only.",
    ),
    relax_margin: Optional[float] = typer.Option(
        None, "--relax-margin",
        help="kcal/mol by which a mapping with more bond changes than SLAPMapper's minimal one must beat its relaxed "
        "barrier (else SLAPMapper's is kept). Default: the profile's atom_mapping_inputs.relax_margin (5).",
    ),
    atom_mapping_metric: str = typer.Option(
        "snap-gi-xtb", "--atom-mapping-metric",
        help="--atom-mapping: " + _MAPPING_HELP + " (One pair here, so rmsd-geodesic compares its "
        "candidates by GI path.) One of: " + ", ".join(_OFFERED_METRICS) + ".",
    ),
    atom_mapping_veto_margin: float = typer.Option(
        0.0, "--atom-mapping-veto-margin",
        help="--atom-mapping: a non-identity candidate must beat 'don't "
        "reindex' by more than this (in --atom-mapping-metric's own units) to "
        "be adopted; otherwise the original --end ordering is kept even if "
        "some candidate scored marginally better. Default 0.0 is a pure "
        "best-of-N with no calibrated stability margin yet.",
    ),
    rebuild_splits_from: str = typer.Option(
        "none", "--rebuild-splits-from",
        help="Experimental: at every recursive split, rebuild each new leg's product in the frame of its "
        "start (start), or its start in the frame of its product (end) -- each atom where it is, the "
        "new bonds pulled to length, minimized -- kept only if bonds and stereochemistry survive. "
        "Legs then meet at different conformers of an intermediate. none: legs end where the search found them.",
    ),
    atom_mapping_recheck_splits: bool = typer.Option(
        False, "--atom-mapping-recheck-splits",
        help="Experimental: also re-run the same best-of-N atom-mapping "
        "selection (--atom-mapping-metric etc.) at every new (reactant, "
        "product) pair MSMEP's recursive splitting discovers, not just the "
        "original --start/--end pair. Independent of --atom-mapping. Atom "
        "order is otherwise preserved throughout the recursion, so this only "
        "changes anything for a split whose own reactant/product pair "
        "happens to have SLAPMapper-detectable symmetry.",
    ),
    output: Path = typer.Option(
        Path("mepd_output"), "--output", "-o",
        help="Directory to write the optimized trajectory/energies into.",
    ),
) -> None:
    """Run a NEB optimization between two endpoint structures."""
    import time

    _command_started = time.time()
    from mepd.nodes.node import StructureNode
    import mepd.chainhelpers as ch

    reaction = reaction if isinstance(reaction, str) else None   # called as a plain function
    _check_endpoint_options(start, end, reaction)
    if recursive and parallel:
        raise typer.BadParameter(
            "--parallel cannot be combined with --recursive. Use one mode."
        )
    if network_completion_mode not in ("linear", "all-to-all"):
        raise typer.BadParameter(
            "--network-completion-mode must be 'linear' or 'all-to-all'."
        )
    if not isinstance(pair_from, str):   # typer's OptionInfo when called directly
        pair_from = "both"
    if pair_from not in ("both", "start", "end"):
        raise typer.BadParameter("--pair-from must be both, start or end.")
    if irc and not use_tsopt:
        raise typer.BadParameter("--irc requires --use-tsopt.")
    if same_pair_split_limit <= 0:
        raise typer.BadParameter("--same-pair-split-limit must be a positive integer.")
    if atom_mapping_metric not in _ATOM_MAPPING_METRICS:
        raise typer.BadParameter(
            f"--atom-mapping-metric must be one of {', '.join(_OFFERED_METRICS)}."
        )
    if atom_mapping_candidates <= 0:
        raise typer.BadParameter("--atom-mapping-candidates must be a positive integer.")
    if network_completion and not recursive and not parallel:
        typer.echo("--network-completion requires recursive splitting; enabling --recursive.")
        recursive = True

    if not isinstance(rebuild_splits_from, str):   # typer's OptionInfo when called directly
        rebuild_splits_from = "none"
    if rebuild_splits_from not in ("none", "start", "end"):
        raise typer.BadParameter("--rebuild-splits-from must be none, start or end.")
    run_inputs = _open_run_inputs(inputs)
    run_inputs.path_min_inputs.validate_minima_with_hessian = validate_minima_with_hessian
    run_inputs.path_min_inputs.hessian_minimum_frequency_cutoff = hessian_minimum_frequency_cutoff
    run_inputs.path_min_inputs.hessian_minima_rescue_displacement = hessian_minima_rescue_displacement
    run_inputs.path_min_inputs.recursive_same_pair_split_limit = same_pair_split_limit
    num = lambda v, default=None: float(v) if isinstance(v, (int, float)) else default  # OptionInfo when called directly
    if num(barrier_cutoff) is not None:
        run_inputs.path_min_inputs.barrier_cutoff_kcal = num(barrier_cutoff)
    if num(cutoff_temperature) is not None:
        run_inputs.path_min_inputs.cutoff_temperature = num(cutoff_temperature)
        run_inputs.path_min_inputs.cutoff_time_s = num(cutoff_time, 86400.0)
        run_inputs.path_min_inputs.cutoff_margin_kcal = num(cutoff_margin, 10.0)
    if isinstance(max_depth, int):   # (typer's OptionInfo when called directly)
        run_inputs.path_min_inputs.recursive_split_max_depth = max_depth
    if isinstance(search_budget, (int, float)) and search_budget > 0:
        # Read by MSMEP: no further splits after it (search_control.search_over).
        run_inputs.path_min_inputs.recursive_split_deadline = _command_started + float(search_budget)
    run_inputs.atom_mapping_inputs.n_candidates = atom_mapping_candidates
    run_inputs.atom_mapping_inputs.metric = atom_mapping_metric
    run_inputs.atom_mapping_inputs.veto_margin = atom_mapping_veto_margin
    run_inputs.atom_mapping_inputs.recheck_on_split = atom_mapping_recheck_splits
    run_inputs.atom_mapping_inputs.explore_mechanisms = max(0, explore_mechanisms) if isinstance(explore_mechanisms, int) else 0
    if isinstance(relax_mechanisms, int):
        run_inputs.atom_mapping_inputs.relax_top = max(0, relax_mechanisms)
    if isinstance(relax_margin, (int, float)):
        run_inputs.atom_mapping_inputs.relax_margin = max(0.0, float(relax_margin))
    run_inputs.atom_mapping_inputs.rebuild_on_split = None if rebuild_splits_from == "none" else rebuild_splits_from
    _echo_run_inputs_summary(run_inputs)

    # A --reaction pair is embedded from SMILES too, but is already one
    # consistently indexed pair (the --atom-mapping check below still weighs
    # other mappings, as for xyz endpoints).
    start_is_smiles = reaction is not None or not Path(start).exists()
    end_is_smiles = reaction is not None or not Path(end).exists()
    both_smiles_pair = reaction is None and start_is_smiles and end_is_smiles

    if reaction is not None:
        start_structure, end_structure = _reaction_endpoints(reaction, charge, multiplicity)
    elif both_smiles_pair:
        typer.echo(
            "--start/--end are both SMILES strings; computing a SLAPMapper "
            "atom-to-atom mapping to build a consistently-indexed structure pair..."
        )
        from mepd.atom_mapping import map_smiles_pair

        try:
            start_structure, end_structure = map_smiles_pair(
                start, end,
                charge_start=charge, charge_end=charge,
                multiplicity_start=multiplicity or 1, multiplicity_end=multiplicity or 1,
            )
        except ValueError as exc:
            raise typer.BadParameter(
                f"--start ({start!r}) and --end ({end!r}) don't exist as files, and "
                f"couldn't be parsed as a SMILES pair either: {exc}"
            )
    else:
        start_structure = _load_structure_from_smiles_or_xyz(start, charge, multiplicity)
        end_structure = _load_structure_from_smiles_or_xyz(end, charge, multiplicity)

    start_node = StructureNode(structure=start_structure)
    end_node = StructureNode(structure=end_structure)

    effective_minimize_ends = minimize_ends
    if effective_minimize_ends is None:
        effective_minimize_ends = start_is_smiles or end_is_smiles
        if effective_minimize_ends:
            typer.echo(
                "An endpoint was given as SMILES (an RDKit-embedded guess, not a "
                "real minimum); minimizing endpoints by default. Pass "
                "--no-minimize-ends to skip."
            )
    if effective_minimize_ends:
        start_node, end_node = _minimize_endpoints(start_node, end_node, run_inputs)

    # The --atom-mapping sanity check compares geodesic-interpolation path
    # energies between the unpermuted and permuted --end -- run it AFTER
    # minimization (rather than on the raw SMILES embedding) so that
    # comparison reflects real minima, not embedding artifacts/strain that
    # can otherwise dominate the energy delta the veto decision is based on.
    # A built endpoint depends on the mapping: each candidate's partner is
    # built and minimized, and the mapping is chosen by the paths to them.
    built_pair = None
    if pair_from != "both" and atom_mapping and not both_smiles_pair:
        built_pair = _map_and_build_pair(start_node.structure, end_node.structure, pair_from, run_inputs)
        if built_pair is not None:
            start_node, end_node = (StructureNode(structure=s) for s in built_pair)

    if not both_smiles_pair and built_pair is None:
        realigned_end_structure = _check_endpoint_atom_mapping(
            start_node.structure, end_node.structure, atom_mapping, run_inputs,
            debug_dump=debug_dump, output=output,
        )
        if realigned_end_structure is not end_node.structure:
            end_node = StructureNode(structure=realigned_end_structure)

    if pair_from != "both" and built_pair is None:
        from mepd.discovery.network_expansion import build_partners

        source, target = (start_node, end_node) if pair_from == "start" else (end_node, start_node)
        built_name = "end" if pair_from == "start" else "start"
        typer.echo(f"--pair-from {pair_from}: building the {built_name} in the {pair_from}'s frame...")
        _, built = build_partners([source], target, run_inputs)
        if not built:
            raise typer.BadParameter(f"--pair-from {pair_from}: the built {built_name} changed its bonds on "
                                     "minimization (or could not be embedded).")
        if pair_from == "start":
            end_node = built[0]
        else:
            start_node = built[0]

    # A QM/MM system: the solvent must correspond between the ends and move
    # continuously along the path (mepd.qmmm_path).
    qmmm_images = None
    if getattr(run_inputs, "qmmm", None):
        from mepd.qmmm_path import prepare

        prepared = prepare(run_inputs, start_node, end_node, int(run_inputs.gi_inputs.nimages), echo=typer.echo)
        if prepared is not None:
            start_node, end_node, qmmm_images = prepared

    seed_chain = Chain.model_validate({
        "nodes": [start_node, end_node],
        "parameters": copy.deepcopy(run_inputs.chain_inputs),
    })

    from mepd.interpolation import initial_chain as _initial_chain, interpolation_method

    if qmmm_images is not None:
        typer.echo("Initial path: the QM region interpolated, the solvent marched along it.")
        initial_chain = Chain.model_validate({
            "nodes": [start_node.update_coords(x) for x in qmmm_images],
            "parameters": copy.deepcopy(run_inputs.chain_inputs)})
    else:
        typer.echo(f"Building initial path via {interpolation_method(run_inputs.chain_inputs)} interpolation...")
        initial_chain = _initial_chain(seed_chain, run_inputs.chain_inputs, run_inputs.gi_inputs)

    output.mkdir(parents=True, exist_ok=True)
    from mepd.network_aware import resolve_cutoff

    na_cutoff = resolve_cutoff(run_inputs.path_min_inputs)
    if na_cutoff is not None:
        os.environ.setdefault("MEPD_NETWORK_AWARE_LOG", str(output / "network_aware.jsonl"))
        typer.echo(f"Network-aware search: barrier cutoff {na_cutoff:.1f} kcal/mol "
                   f"(events in {os.environ['MEPD_NETWORK_AWARE_LOG']}).")

    if recursive or parallel:
        from mepd.msmep import MSMEP
        from mepd.TreeNode import TreeNode

        tree_path = output / "tree"
        if network_completion and (tree_path / "adj_matrix.txt").exists():
            typer.echo(f"Skipping initial MSMEP run: {tree_path} already complete.")
            history = TreeNode.read_from_disk(
                tree_path,
                neb_parameters=run_inputs.path_min_inputs,
                chain_parameters=run_inputs.chain_inputs,
                gi_parameters=run_inputs.gi_inputs,
                optimizer=run_inputs.optimizer,
                engine=run_inputs.engine,
            )
        else:
            msmep = MSMEP(inputs=run_inputs)
            if parallel:
                typer.echo("Running parallel recursive autosplitting (MSMEP)...")
                history = msmep.run_parallel_recursive_minimize(
                    initial_chain, max_workers=parallel_workers
                )
            else:
                typer.echo("Running recursive autosplitting (MSMEP)...")
                history = msmep.run_recursive_minimize(initial_chain)

            history.write_to_disk(tree_path)
            typer.echo(f"Wrote split-tree history to {tree_path}")

        if network_completion:
            _run_network_completion(
                output=output,
                initial_tree=tree_path,
                start_node=start_node,
                end_node=end_node,
                run_inputs=run_inputs,
                mode=network_completion_mode,
                max_followups=network_max_followups,
                parallel=parallel,
                parallel_workers=parallel_workers,
            )

        try:
            final_chain = history.output_chain
        except ValueError as exc:
            # No path at all: a failure, not a finished run (with why, from
            # the tree's failure notes, e.g. an SCF that never converged).
            why = sorted({fp.read_text().splitlines()[0].strip() for fp in tree_path.glob("*_failed.txt")
                          if fp.read_text().strip()})
            typer.echo(f"Could not assemble a final output chain: {exc}")
            if why:
                typer.echo("The path search failed: " + "; ".join(why))
            raise typer.Exit(1)
        out_path = output / "mep_output.xyz"
        final_chain.write_to_disk(out_path)
        typer.echo(f"Wrote assembled output path to {out_path}")

        if use_tsopt:
            for leaf in history.ordered_leaves:
                if not leaf.data or not leaf.data.chain_trajectory:
                    continue
                if getattr(leaf, "skip_ts", False):
                    typer.echo(f"ts_leaf_{leaf.index}: above the barrier cutoff ({getattr(leaf, 'na_route', {})}); "
                               "no TS search.")
                    continue
                verified = _verified_fsm_ts(leaf, tree_path)
                if verified is not None:
                    # FSM-TS already optimized this leaf's TS and checked it (one imaginary
                    # mode, pseudo-IRC joins the ends): take it as is, no second search.
                    guess, direction = verified, None
                else:
                    guess, direction = _ts_guess(leaf.data.chain_trajectory[-1], run_inputs)
                _optimize_ts_and_irc(
                    guess,
                    run_inputs,
                    output,
                    run_irc=irc,
                    label=f"ts_leaf_{leaf.index}",
                    direction=direction,
                    already_optimized=verified is not None,
                )
        return

    minimizer = _build_path_minimizer(initial_chain, run_inputs)

    try:
        minimizer.optimize_chain()
        typer.echo("NEB converged.")
    except Exception as exc:  # e.g. NoneConvergedException
        typer.echo(f"NEB did not fully converge: {exc}")

    final_chain = minimizer.chain_trajectory[-1] if minimizer.chain_trajectory else initial_chain
    run_inputs.engine.compute_energies(final_chain)
    run_inputs.engine.compute_gradients(final_chain)
    from mepd.engines.mean_force import apply_free_energy_profile

    profile = apply_free_energy_profile(final_chain, run_inputs.engine)
    if profile is not None:
        typer.echo("Free-energy profile (kcal/mol, mean forces integrated along the path): "
                   + " ".join(f"{a:.1f}" for a in profile))

    out_path = output / "mep_output.xyz"
    final_chain.write_to_disk(out_path)
    typer.echo(f"Wrote optimized path to {out_path}")

    if use_tsopt:
        guess, direction = _ts_guess(final_chain, run_inputs)
        _optimize_ts_and_irc(guess, run_inputs, output, run_irc=irc, label="ts", direction=direction)


@app.command("ts")
def ts(
    guess: Path = typer.Option(
        ..., "--guess", exists=True,
        help="Path to a TS-guess input, auto-detected by content: a single "
        "TS-guess xyz file (optimizes just that one guess), an MSMEP "
        "split-tree directory (has adj_matrix.txt, as written by `mepd run "
        "--recursive`/`--parallel` to <output>/tree), a `mepd channels` "
        "output directory (has conformers/ and/or pairs/), or a network.json "
        "-- for the latter three, every TS guess found is optimized.",
    ),
    inputs: Optional[Path] = typer.Option(
        None, "--inputs", "-i", exists=True,
        help="Path to a RunInputs TOML file. Uses built-in defaults if omitted.",
    ),
    charge: Optional[int] = typer.Option(
        None, "--charge", help="Override the molecular charge on the guess structure(s)."
    ),
    multiplicity: Optional[int] = typer.Option(
        None, "--multiplicity", help="Override the spin multiplicity on the guess structure(s)."
    ),
    irc: bool = typer.Option(
        False, "--irc", help="Follow up each optimized transition state with an IRC."
    ),
    output: Path = typer.Option(
        Path("mepd_ts_output"), "--output", "-o",
        help="Directory to write optimized TS structure(s) (and IRC path(s)) into. "
        "Resumable: a guess whose <label>.xyz already exists in --output is "
        "skipped, so re-running against the same --output picks up wherever "
        "a prior run left off.",
    ),
) -> None:
    """Optimize transition-state guess(es). `--guess` accepts a single
    TS-guess xyz file, or a whole result to scan for every not-yet-optimized
    TS guess it contains: an MSMEP split-tree directory, a `mepd channels`
    output directory, or a network.json."""
    run_inputs = _open_run_inputs(inputs)
    _echo_run_inputs_summary(run_inputs)

    try:
        tasks = _collect_ts_guess_tasks(guess, charge, multiplicity)
    except typer.BadParameter:
        raise
    except Exception as exc:
        typer.echo(f"Could not load '{guess}': {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1)

    if not tasks:
        typer.echo(f"No TS guesses found in '{guess}'.")
        raise typer.Exit(code=1)

    output.mkdir(parents=True, exist_ok=True)

    directions = {}
    if len(tasks) == 1 and guess.is_file() and guess.suffix == ".xyz":
        # A whole path (several frames, with its .energies): start from its
        # interpolated maximum, climbing along its tangent there.
        from qcdata import Structure

        from mepd.nodes.node import StructureNode

        energies_fp = guess.with_suffix(".energies")
        try:
            frames = Structure.open_multi(str(guess))
        except Exception:
            frames = []
        if len(frames) > 2 and energies_fp.exists():
            import numpy as _np

            from mepd.qmmm_path import peak_guess

            e = _np.loadtxt(energies_fp).ravel()
            if len(e) == len(frames):
                st, tangent = peak_guess(frames, e)
                if st is not None:
                    st = st.model_copy(update={"charge": tasks[0][1].structure.charge,
                                               "multiplicity": tasks[0][1].structure.multiplicity})
                    typer.echo(f"{guess.name} is a path of {len(frames)} frames: starting from its interpolated "
                               "energy maximum, along its tangent.")
                    tasks = [(tasks[0][0], StructureNode(structure=st))]
                    directions[tasks[0][0]] = tangent

    n_done = n_skipped = n_failed = 0
    for label, guess_node in tasks:
        ts_path = output / f"{label}.xyz"
        if ts_path.exists():
            typer.echo(f"Skipping {label}: already optimized ({ts_path}).")
            n_skipped += 1
            continue
        result = _optimize_ts_and_irc(guess_node, run_inputs, output, run_irc=irc, label=label,
                                      direction=directions.get(label))
        if result is None:
            n_failed += 1
        else:
            n_done += 1

    typer.echo(
        f"Optimized {n_done} TS guess(es), skipped {n_skipped} already-optimized, "
        f"{n_failed} failed."
    )
    if n_done == 0 and n_failed > 0:
        raise typer.Exit(code=1)


def _load_channels_result(result_path: Path, charge: int, multiplicity: int):
    """Load a `mepd channels` output directory (has a conformers/ pool
    directory and/or a pairs/ directory of per-pair MSMEP trees) into a
    `ChannelsResult` for `mepd visualize`."""
    from mepd.inputs import ChainInputs
    from mepd.pot import Pot
    from mepd.TreeNode import TreeNode
    from mepd.viz import ChannelsResult

    def _load_conformer_pool(fp: Path) -> list:
        if not fp.exists():
            return []
        return list(
            Chain.from_xyz(fp, ChainInputs(), charge=charge, spinmult=multiplicity).nodes
        )

    reactant_conformers = _load_conformer_pool(result_path / "conformers" / "start.xyz")
    product_conformers = _load_conformer_pool(result_path / "conformers" / "end.xyz")

    pairs = []
    load_errors = []
    pairs_dir = result_path / "pairs"
    if pairs_dir.is_dir():
        for pair_dir in sorted(pairs_dir.iterdir()):
            tree_dir = pair_dir / "tree"
            if not (tree_dir / "adj_matrix.txt").exists():
                continue
            try:
                tree = TreeNode.read_from_disk(
                    tree_dir, chain_parameters=ChainInputs(), charge=charge, multiplicity=multiplicity
                )
                chain = tree.output_chain
            except Exception as exc:
                # adj_matrix.txt existing doesn't guarantee the tree has any
                # usable node data -- e.g. every node in it failed to compute
                # (missing/misconfigured engine) and only an empty tree got
                # written. Report it instead of just silently omitting the
                # pair, so "no MEP outputs shown" doesn't look like this
                # feature is broken when the real cause is upstream.
                load_errors.append(f"{pair_dir.name}: {type(exc).__name__}: {exc}")
                continue
            pairs.append((pair_dir.name, chain))

    if load_errors:
        typer.echo(
            f"Warning: {len(load_errors)} pair tree(s) under 'pairs/' have an "
            "adj_matrix.txt but no usable chain data (most likely every node "
            "in them failed to compute -- e.g. the run's engine wasn't "
            "available) and are not shown:"
        )
        for msg in load_errors:
            typer.echo(f"  - {msg}")

    network = None
    network_path = result_path / "network.json"
    if network_path.exists():
        try:
            network = Pot.read_from_disk(network_path)
        except Exception:
            network = None

    return ChannelsResult(
        reactant_conformers=reactant_conformers,
        product_conformers=product_conformers,
        pairs=pairs,
        network=network,
    )


def _load_channel_classification(result_path: Path) -> dict[str, str]:
    """If `result_path` (a `mepd ts`-shaped directory) is the `ts/`
    subdirectory of a `mepd channels` output, map every TS-guess label
    (e.g. "ts_pair_0_3_leaf_3") to the channel/alternate-channel/
    off-target-exit-channel it was
    classified into (e.g. "Channel 0"), by reading the `members.txt`
    `_write_classified_group` already wrote under the sibling
    `channels/`/`alternate-channels/`/`offtarget-exit-channels/` folders.
    Returns an empty dict if `result_path` isn't part of a `mepd channels`
    output (a plain `mepd ts` output has no such siblings), so callers can
    fall back to their own generic labeling.

    `alternate-channels/` nests one level deeper than the other two -- a
    multistep route holds a `step_<n>/` per leg -- so its members are
    labeled with both the route and which step of it this TS is."""
    membership: dict[str, str] = {}
    root = result_path.parent

    def _absorb(group_dir: Path, label: str) -> None:
        members_fp = group_dir / "members.txt"
        if not members_fp.is_file():
            return
        for line in members_fp.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("connects:"):
                continue
            membership[line] = label

    for dirname, prefix in (
        ("channels", "Channel"),
        ("offtarget-exit-channels", "Off-target exit channel"),
    ):
        group_root = root / dirname
        if not group_root.is_dir():
            continue
        for group_dir in sorted(group_root.iterdir()):
            _absorb(group_dir, f"{prefix} {group_dir.name.rsplit('_', 1)[-1]}")

    alt_root = root / "alternate-channels"
    if alt_root.is_dir():
        for route_dir in sorted(alt_root.iterdir()):
            if not route_dir.is_dir():
                continue
            route_index = route_dir.name.rsplit("_", 1)[-1]
            for step_dir in sorted(route_dir.iterdir()):
                if not step_dir.is_dir():
                    continue
                step_index = step_dir.name.rsplit("_", 1)[-1]
                _absorb(step_dir, f"Alternate channel {route_index} step {step_index}")
    return membership


def _irc_needs_reversal(irc_chain, reactant, product) -> bool:
    """Whether to flip `irc_chain` so every IRC of a `mepd channels` run is
    drawn from the same molecular graph (energies are shown relative to
    `chain[0]`, so mixed orientations would mix forward and reverse
    barriers).

    Decided by the first rule that tells the two ends apart:
      1. the end that is the requested reactant (connectivity AND
         stereochemistry) goes first;
      2. else the end with the reactant's connectivity, stereochemistry
         ignored (e.g. trans-3,4-dimethylcyclobutene in a run started from
         the cis isomer) goes first;
      3. else the end that is the requested product -- again exact, then
         connectivity only -- goes last.
    If no rule tells them apart, the IRC is left as written."""
    from mepd.nodes.nodehelpers import _is_connectivity_identical

    if irc_chain is None or len(irc_chain) < 2:
        return False
    first, last = irc_chain[0], irc_chain[-1]

    def _matches(node, ref, disregard_stereochem):
        if ref is None or getattr(node, "graph", None) is None or getattr(ref, "graph", None) is None:
            return False
        try:
            return _is_connectivity_identical(
                node, ref, verbose=False, collect_comparison=False,
                disregard_stereochem=disregard_stereochem,
            )
        except Exception:
            return False

    for ref, want_first in ((reactant, True), (product, False)):
        for loose in (False, True):
            a, b = _matches(first, ref, loose), _matches(last, ref, loose)
            if a != b:
                return b if want_first else a
    return False


def _load_channel_reference_reactant(
    result_path: Path, charge: int, multiplicity: int, side: str = "start",
):
    """If `result_path` (a `mepd ts`-shaped directory) is the `ts/`
    subdirectory of a `mepd channels` output, return any one conformer of
    the original --start endpoint (from the sibling `conformers/start.xyz`
    pool) as a connectivity reference -- any conformer works, since
    connectivity matching ignores geometry entirely. Used to reorient each
    "Channel"-classified IRC so its reactant side is consistently
    `chain[0]` across every displayed channel, since displayed energies
    are relative to `chain[0]` (see `Chain.energies_kcalmol`) -- without
    this, two channels' IRCs could be shown with opposite orientations,
    making one display a forward barrier and the other a reverse barrier,
    not directly comparable. Returns `None` if there's no such sibling
    (e.g. a plain `mepd ts` output), so callers can skip reorientation."""
    from mepd.inputs import ChainInputs

    start_fp = result_path.parent / "conformers" / f"{side}.xyz"
    if not start_fp.is_file():
        return None
    try:
        pool = Chain.from_xyz(start_fp, ChainInputs(), charge=charge or 0, spinmult=multiplicity or 1)
    except Exception:
        return None
    return pool[0] if len(pool) > 0 else None


def _load_ts_output_result(result_path: Path, charge: int, multiplicity: int):
    """Load a `mepd ts` (or `mepd run --use-tsopt`) output directory: one or
    more <label>.xyz TS structures, each optionally paired with an IRC path
    (<label>_irc.xyz, or irc.xyz for the bare "ts" label) -- see
    `_optimize_ts_and_irc`, which writes these -- into a `TsOutputResult`
    for `mepd visualize`. If this is a `mepd channels` output's `ts/`
    directory, also attaches its real channel / alternate-channel /
    off-target-exit-channel classification (see
    `_load_channel_classification`) and reorients every classified IRC that
    actually relaxes into the reactant on its far side so that side is
    consistently `chain[0]` (see `_load_channel_reference_reactant`) -- the
    first leg of an alternate channel, and an off-target exit off the
    reactant, want the same orientation a direct channel gets."""
    from mepd.inputs import ChainInputs
    from mepd.viz import TsOutputResult

    structures = []
    irc_paths = []
    load_errors = []

    group_labels = _load_channel_classification(result_path)
    reference_reactant = _load_channel_reference_reactant(result_path, charge, multiplicity)
    reference_product = _load_channel_reference_reactant(
        result_path, charge, multiplicity, side="end"
    )

    ts_files = sorted(
        p for p in result_path.glob("ts*.xyz") if not p.stem.endswith("_irc")
    )
    for ts_fp in ts_files:
        label = ts_fp.stem
        try:
            chain = Chain.from_xyz(ts_fp, ChainInputs(), charge=charge, spinmult=multiplicity)
            if len(chain) == 0:
                raise ValueError("empty xyz file")
        except Exception as exc:
            load_errors.append(f"{ts_fp.name}: {type(exc).__name__}: {exc}")
            continue
        structures.append((label, chain[0]))

        irc_fp = result_path / ("irc.xyz" if label == "ts" else f"{label}_irc.xyz")
        if irc_fp.exists():
            try:
                irc_chain = Chain.from_xyz(irc_fp, ChainInputs(), charge=charge, spinmult=multiplicity)
                if _irc_needs_reversal(irc_chain, reference_reactant, reference_product):
                    irc_chain = irc_chain.copy()
                    irc_chain.nodes.reverse()
                irc_paths.append((label, irc_chain))
            except Exception as exc:
                load_errors.append(f"{irc_fp.name}: {type(exc).__name__}: {exc}")

    if load_errors:
        typer.echo(f"Warning: {len(load_errors)} file(s) could not be loaded and are not shown:")
        for msg in load_errors:
            typer.echo(f"  - {msg}")

    return TsOutputResult(structures=structures, irc_paths=irc_paths, group_labels=group_labels)


def _load_visualization_object(result_path: Path, charge: int, multiplicity: int):
    """Load whatever mepd result `result_path` points to, for `mepd
    visualize`: a chain xyz file, a network.json (a `Pot`), a split-tree
    directory (has adj_matrix.txt), a bare NEB history directory (has
    traj_*.xyz but no adj_matrix.txt -- e.g. a manually saved
    `<name>_history/` folder), a `mepd channels` output directory (has
    conformers/ and/or pairs/), or a `mepd ts`/`run --use-tsopt` output
    directory (has one or more ts*.xyz files)."""
    from mepd.inputs import ChainInputs
    from mepd.neb import NEB
    from mepd.pot import Pot
    from mepd.TreeNode import TreeNode

    if result_path.is_dir():
        from mepd.viz_vri import is_vri_output, load_vri_result

        if is_vri_output(result_path):
            return load_vri_result(result_path)
        if (result_path / "adj_matrix.txt").exists():
            return TreeNode.read_from_disk(
                result_path, chain_parameters=ChainInputs(), charge=charge, multiplicity=multiplicity
            )
        if list(result_path.glob("traj_*.xyz")):
            return NEB.read_from_disk(
                fp=result_path / "_unused.xyz",
                history_folder=result_path,
                chain_parameters=ChainInputs(),
                charge=charge,
                multiplicity=multiplicity,
            )
        if (result_path / "conformers").is_dir() or (result_path / "pairs").is_dir():
            return _load_channels_result(result_path, charge, multiplicity)
        if list(result_path.glob("ts*.xyz")):
            return _load_ts_output_result(result_path, charge, multiplicity)
        raise typer.BadParameter(
            f"'{result_path}' is a directory but has neither adj_matrix.txt (a split-tree), "
            "traj_*.xyz files (a NEB history), conformers/ or pairs/ (a `mepd channels` "
            "output), nor ts*.xyz files (a `mepd ts` output)."
        )

    if result_path.suffix == ".json":
        return Pot.read_from_disk(result_path)

    return Chain.from_xyz(result_path, ChainInputs(), charge=charge, spinmult=multiplicity)


@app.command("visualize")
def visualize(
    result_path: Path = typer.Argument(
        ..., exists=True,
        help="Path to a mepd result: a chain xyz file (mep_output.xyz, unique.xyz -- "
        "a matching <stem>.energies sidecar, if present, is used for the energy profile), "
        "a network.json, a split-tree/NEB-history directory, a `mepd channels` "
        "output directory, or a `mepd ts`/`run --use-tsopt` output directory.",
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o",
        help="Output HTML file path. Defaults to <result_path stem>_visualize.html "
        "next to the input.",
    ),
    charge: int = typer.Option(0, "--charge", help="Charge used when reading the xyz geometries."),
    multiplicity: int = typer.Option(
        1, "--multiplicity", help="Spin multiplicity used when reading the xyz geometries."
    ),
    no_open: bool = typer.Option(
        False, "--no-open", help="Do not automatically open the HTML file in a browser."
    ),
    show_atom_indices: bool = typer.Option(
        False, "--show-atom-indices", help="Label atom indices in the structure viewer."
    ),
) -> None:
    """Render an interactive visualization: a frame scrubber (with a
    highlighted energy-profile point) for a chain, plus -- for a split-tree
    or network.json -- a diagram of tree nodes/network edges to click
    through, and a trajectory-step slider for whichever one is selected.
    For a `mepd channels` output directory, shows reactant conformers,
    product conformers, and completed MEP outputs as clickable groups. For
    a `mepd ts`/`run --use-tsopt` output directory, shows every optimized
    TS structure and its IRC path (if computed) as clickable groups. For a
    `mepd discovery vri` output directory, shows the IRC with its energy and
    lowest-perpendicular-frequency profiles, the VRT, the ridge mode, and
    each branch's products, TS2 and checks."""
    try:
        obj = _load_visualization_object(result_path, charge, multiplicity)
    except Exception as exc:
        typer.echo(f"Could not load '{result_path}': {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1)

    from mepd import viz
    from mepd.viz_vri import VriResult, render_vri_html

    try:
        if isinstance(obj, VriResult):
            html = render_vri_html(obj, title=result_path.name, show_atom_indices=show_atom_indices)
        else:
            html = viz.render_visualization_html(
                obj, title=result_path.stem, show_atom_indices=show_atom_indices
            )
    except (ValueError, TypeError) as exc:
        typer.echo(f"Could not build visualization: {exc}")
        raise typer.Exit(code=1)

    out_fp = output if output is not None else result_path.parent / f"{result_path.stem}_visualize.html"
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    out_fp.write_text(html, encoding="utf-8")
    typer.echo(f"Wrote visualization to {out_fp}")

    if not no_open:
        import webbrowser
        webbrowser.open(out_fp.resolve().as_uri())


@app.command("network-build")
def network_build(
    paths: List[Path] = typer.Argument(
        ..., exists=True, file_okay=False,
        help="One or more input directories, auto-detected by content: MSMEP "
        "tree directories (contain adj_matrix.txt, as written by "
        "`mepd run --recursive`/`--parallel` to <output>/tree -- give several "
        "to combine into one network) OR a single directory of IRC "
        "xyz/.energies file pairs. The two kinds cannot be mixed in one run.",
    ),
    pattern: str = typer.Option(
        "*.xyz", "--pattern",
        help="Glob pattern for IRC xyz files. Only used when given an IRC directory.",
    ),
    recursive: bool = typer.Option(
        False, "--recursive",
        help="Search the IRC directory recursively. Only used when given an IRC directory.",
    ),
    charge: int = typer.Option(
        0, "--charge", help="Molecular charge of IRC structures. Only used when given an IRC directory.",
    ),
    multiplicity: int = typer.Option(
        1, "--multiplicity",
        help="Spin multiplicity of IRC structures. Only used when given an IRC directory.",
    ),
    output: Path = typer.Option(
        Path("network.json"), "--output", "-o",
        help="Path to write the resulting network (Pot) JSON to.",
    ),
) -> None:
    """Build/dedupe a reaction network from MSMEP tree directories and/or an
    IRC scan directory -- which kind each path is gets auto-detected."""
    tree_dirs = [p for p in paths if (p / "adj_matrix.txt").exists()]
    irc_dirs = [p for p in paths if p not in tree_dirs]

    if tree_dirs and irc_dirs:
        raise typer.BadParameter(
            "Cannot mix MSMEP tree directories (adj_matrix.txt) with an IRC scan "
            "directory in the same run. Build them separately."
        )
    if len(irc_dirs) > 1:
        raise typer.BadParameter("Only one IRC scan directory is supported per run.")

    if irc_dirs:
        from mepd.irc_network import build_irc_network

        try:
            scan = build_irc_network(
                irc_dirs[0], pattern=pattern, recursive=recursive,
                charge=charge, multiplicity=multiplicity,
            )
        except Exception as exc:
            typer.echo(f"IRC network construction failed: {type(exc).__name__}: {exc}")
            raise typer.Exit(code=1)

        pot = scan.pot
        pot.write_to_disk(output)
        typer.echo(
            f"Wrote network to {output} "
            f"({pot.number_of_nodes} nodes, {pot.graph.number_of_edges()} edges, "
            f"{len(scan.xyz_files)} files used, {len(scan.skipped_xyz_files)} skipped)"
        )
        return

    from mepd.NetworkBuilder import NetworkBuilder

    builder = NetworkBuilder(data_dir=tree_dirs[0].parent)
    try:
        pot = builder.create_rxn_network_from_paths(tree_dirs)
    except Exception as exc:
        typer.echo(f"Network construction failed: {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1)

    pot.write_to_disk(output)
    typer.echo(
        f"Wrote network to {output} "
        f"({pot.number_of_nodes} nodes, {pot.graph.number_of_edges()} edges)"
    )


@app.command("network-splits")
def network_splits(
    minima: List[Path] = typer.Argument(
        ..., exists=True, dir_okay=False,
        help="Two or more xyz files, each a single minimum geometry (not a "
        "multi-frame trajectory/chain). Every pair is connected by a "
        "recursive NEB/MSMEP run by default (--mode all-to-all); the "
        "results are combined into a completed reaction network.",
    ),
    inputs: Optional[Path] = typer.Option(
        None, "--inputs", "-i", exists=True,
        help="Path to a RunInputs TOML file. Uses built-in defaults if omitted.",
    ),
    charge: Optional[int] = typer.Option(
        None, "--charge", help="Override the molecular charge on every minimum."
    ),
    multiplicity: Optional[int] = typer.Option(
        None, "--multiplicity", help="Override the spin multiplicity on every minimum."
    ),
    mode: str = typer.Option(
        "all-to-all", "--mode",
        help="Pairing heuristic connecting the given minima. Currently only "
        "'all-to-all' (every pair) is supported; more heuristics (e.g. "
        "energy- or similarity-based pruning) may be added later.",
    ),
    max_pairs: int = typer.Option(
        100, "--max-pairs",
        help="Cap on the number of pairs to run (guards against the "
        "combinatorial blowup of all-to-all pairing for many minima).",
    ),
    parallel: bool = typer.Option(
        False, "--parallel",
        help="Run each pair's recursive autosplitting (MSMEP) with branches "
        "evaluated in parallel.",
    ),
    parallel_workers: Optional[int] = typer.Option(
        None, "--parallel-workers",
        help="Maximum number of concurrent workers for --parallel. Defaults to "
        "min(4, cpu count).",
    ),
    validate_minima_with_hessian: bool = typer.Option(
        True, "--validate-minima-with-hessian/--no-validate-minima-with-hessian", "-H/-noH",
        help="When a minima-based autosplit is proposed during MSMEP, compute "
        "Hessians for optimized split candidates and reject candidates with "
        "significant imaginary modes. On by default -- this is a correctness "
        "check, not a convenience.",
    ),
    hessian_minimum_frequency_cutoff: float = typer.Option(
        -20.0, "--hessian-minimum-frequency-cutoff",
        help="Minimum allowed frequency (cm^-1) for --validate-minima-with-hessian.",
    ),
    hessian_minima_rescue_displacement: float = typer.Option(
        0.3, "--hessian-minima-rescue-displacement",
        help="Displacement (bohr) applied along the lowest-frequency mode when "
        "rescuing a Hessian-rejected minimum, for --validate-minima-with-hessian.",
    ),
    same_pair_split_limit: int = typer.Option(
        5, "--same-pair-split-limit",
        help="If a branch repeats the exact same (start, end) endpoint pair this "
        "many times in a row with no new chemistry found, stop splitting that "
        "branch further. A split that DOES discover a new molecule/conformer is "
        "never cut off by this.",
    ),
    output: Path = typer.Option(
        Path("mepd_network_splits_output"), "--output", "-o",
        help="Directory to write pair trees and the completed network into.",
    ),
) -> None:
    """Run the network-splits workflow directly from a list of minima,
    instead of discovering intermediates from a single start/end MSMEP run:
    every pair of the given minima is connected by a recursive NEB/MSMEP run
    (all-to-all by default), and the results are combined into a completed
    reaction network."""
    if len(minima) < 2:
        raise typer.BadParameter("Provide at least two minima.")
    if mode != "all-to-all":
        raise typer.BadParameter("--mode currently only supports 'all-to-all'.")
    if max_pairs <= 0:
        raise typer.BadParameter("--max-pairs must be a positive integer.")
    if same_pair_split_limit <= 0:
        raise typer.BadParameter("--same-pair-split-limit must be a positive integer.")

    from mepd.nodes.node import StructureNode
    from mepd.NetworkBuilder import NetworkBuilder

    run_inputs = _open_run_inputs(inputs)
    run_inputs.path_min_inputs.validate_minima_with_hessian = validate_minima_with_hessian
    run_inputs.path_min_inputs.hessian_minimum_frequency_cutoff = hessian_minimum_frequency_cutoff
    run_inputs.path_min_inputs.hessian_minima_rescue_displacement = hessian_minima_rescue_displacement
    run_inputs.path_min_inputs.recursive_same_pair_split_limit = same_pair_split_limit
    _echo_run_inputs_summary(run_inputs)

    structures = [
        StructureNode(structure=_load_endpoint(fp, charge, multiplicity))
        for fp in minima
    ]

    candidates = [
        (i, j) for i in range(len(structures)) for j in range(i + 1, len(structures))
    ]

    identical_pairs = [
        (i, j) for i, j in candidates
        if _connectivity_matches(structures[i], structures[j])
    ]
    if identical_pairs:
        for i, j in identical_pairs:
            typer.echo(
                f"Skipping pair ({minima[i].name}, {minima[j].name}): "
                "endpoints are connectivity-identical, nothing to connect."
            )
        candidates = [pair for pair in candidates if pair not in identical_pairs]
        if not candidates:
            raise typer.BadParameter(
                "Every candidate pair has connectivity-identical endpoints -- "
                "provide at least two structurally distinct minima."
            )

    if len(candidates) > max_pairs:
        typer.echo(
            f"{len(candidates)} candidate pairs found (all-to-all over "
            f"{len(structures)} minima), capping at --max-pairs={max_pairs}."
        )
        candidates = candidates[:max_pairs]

    output.mkdir(parents=True, exist_ok=True)
    pairs_dir = output / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)

    _run_msmep_pairs(
        structures, candidates, pairs_dir, run_inputs,
        parallel=parallel, parallel_workers=parallel_workers,
    )

    tree_dirs = _completed_tree_dirs(pairs_dir)
    if not tree_dirs:
        typer.echo("No pairs completed successfully; nothing to build a network from.")
        raise typer.Exit(code=1)

    builder = NetworkBuilder(data_dir=output, network_inputs=NetworkInputs())
    try:
        pot = builder.create_rxn_network_from_paths(tree_dirs)
    except Exception as exc:
        typer.echo(f"Network construction failed: {type(exc).__name__}: {exc}")
        raise typer.Exit(code=1)

    network_path = output / "network.json"
    pot.write_to_disk(network_path)
    typer.echo(
        f"Wrote network to {network_path} "
        f"({pot.number_of_nodes} nodes, {pot.graph.number_of_edges()} edges)"
    )


# `channels` lives in mepd/cli_channels.py (by far the largest single
# command); registered here rather than decorated there so that module
# never needs to import from this one.
app.command("channels")(channels)
app.command("conformers")(conformers)
app.command("segsm")(segsm)
app.command("deep-channels")(deep_channels)
app.command("solvent")(solvent)
app.command("force")(force)
app.command("substituents")(substituents)
app.command("variant")(variant)
app.command("complex")(complex_)
app.command("orbitals")(orbitals_)


@app.command("optimize")
def optimize(
    structures: List[Path] = typer.Argument(
        ..., help="xyz file(s) to optimize. A multi-frame xyz contributes every frame."
    ),
    inputs: Optional[Path] = typer.Option(
        None, "--inputs", "-i", help="Path to a RunInputs TOML file (engine / level of theory)."
    ),
    charge: Optional[int] = typer.Option(None, "--charge", help="Override the molecular charge."),
    multiplicity: Optional[int] = typer.Option(None, "--multiplicity", help="Override the spin multiplicity."),
    validate_minima_with_hessian: bool = typer.Option(
        False,
        "--validate-minima-with-hessian/--no-validate-minima-with-hessian",
        "-H/-noH",
        help="After optimizing, compute a Hessian and require no frequency below "
        "--hessian-minimum-frequency-cutoff. A structure that fails is displaced along its "
        "lowest mode (both directions) and reoptimized once; if it still fails it is reported "
        "as not a minimum.",
    ),
    hessian_minimum_frequency_cutoff: float = typer.Option(
        -20.0, "--hessian-minimum-frequency-cutoff", help="Minimum allowed frequency (cm^-1)."
    ),
    hessian_minima_rescue_displacement: float = typer.Option(
        0.3, "--hessian-minima-rescue-displacement", help="Rescue displacement along the unstable mode (bohr)."
    ),
    output: Path = typer.Option(
        Path("mepd_optimize_output"), "--output", "-o", help="Directory to write results into."
    ),
) -> None:
    """Geometry-optimize structures at the level of theory in --inputs.

    Up to 3000 optimizer steps per structure, or [geometry_optimizer_kwds] maxit.
    Writes opt_<i>.xyz (+ .energies) for every structure that converged, in
    input order, and summary.json with one record per structure
    ({index, source, converged, energy, error, and with Hessian validation
    is_minimum, min_frequency, rescued, validation}). One structure failing
    does not stop the others; the exit code is 1 only if none converged.
    """
    from mepd.errors import GeometryOptimizationNotConvergedError
    from mepd.inputs import ChainInputs
    from mepd.nodes.node import StructureNode
    from mepd.qcdata_structure_helpers import read_multiple_structure_from_file

    run_inputs = RunInputs.open(inputs) if inputs else RunInputs()
    output.mkdir(parents=True, exist_ok=True)

    nodes, sources = [], []
    for fp in structures:
        frames = read_multiple_structure_from_file(fp, charge=charge or 0, spinmult=multiplicity or 1)
        for k, st in enumerate(frames):
            updates = {}
            if charge is not None:
                updates["charge"] = charge
            if multiplicity is not None:
                updates["multiplicity"] = multiplicity
            nodes.append(StructureNode(structure=st.model_copy(update=updates) if updates else st))
            sources.append(f"{fp.name}" + (f"[{k}]" if len(frames) > 1 else ""))

    # 3000 steps unless the profile's [geometry_optimizer_kwds] maxit says otherwise: a box of
    # molecules settles slowly (14 small molecules, the Design tab's: 539 qcopt steps, the energy
    # still falling at 500), and a molecule takes tens, so the budget costs only runs that would fail.
    keywords = _geometry_optimizer_keywords(run_inputs, default_maxiter=3000)
    engine = run_inputs.engine
    results: list = [None] * len(nodes)
    errors: list = [None] * len(nodes)

    from mepd import progress as _progress

    # Live view (web UI): one minimization stream per structure.
    live = _progress._stream_path("opt_0") is not None

    def _single(i: int) -> None:
        stream = f"opt_{i}"
        if live:
            _progress.begin_minimization(stream, label=sources[i], caption=f"Optimizing {sources[i]}",
                                         start_xyz=nodes[i].structure.to_xyz())
        traj = None
        try:
            try:
                traj = engine.compute_geometry_optimization(nodes[i], keywords=keywords)
            except TypeError:
                traj = engine.compute_geometry_optimization(nodes[i])
            if traj:
                results[i] = traj[-1]
            else:
                errors[i] = "optimizer returned an empty trajectory"
        except GeometryOptimizationNotConvergedError as exc:
            errors[i] = f"did not converge: {exc}"
        except Exception as exc:
            errors[i] = f"{type(exc).__name__}: {exc}"
        if live:
            if errors[i]:
                _progress.end_minimization(stream, status="failed", error=errors[i].split(":")[0])
            else:
                _progress.end_minimization(stream, trajectory=traj)

    typer.echo(f"Optimizing {len(nodes)} structure(s) with {type(engine).__name__}...")
    # A single atom (an ion such as Cl-) has no geometry to optimize and no
    # vibrations: its energy is all there is, and it is a minimum by definition.
    # (Optimizers and Hessians assert on one atom.)
    atoms = [i for i, nd in enumerate(nodes) if len(nd.structure.symbols) == 1]
    for i in atoms:
        try:
            import numpy as _np

            energy = _np.asarray(engine.compute_energies([nodes[i]])).ravel()[0]
            nodes[i]._cached_energy = float(energy)
            results[i] = nodes[i]
        except Exception as exc:
            errors[i] = f"{type(exc).__name__}: {exc}"
        typer.echo(f"  {sources[i]}: one atom, single point only ({'ok' if results[i] is not None else errors[i]})")
    todo = [i for i in range(len(nodes)) if i not in atoms]
    batch = getattr(engine, "compute_geometry_optimizations", None)
    batched = False
    # Local QCCompute "batches" one structure at a time anyway: going through
    # _single instead gives each its own live stream. (g-xTB's batch runs in
    # parallel and ChemCloud's remotely, so those keep batching.)
    if live and getattr(engine, "compute_program", None) == "qccompute":
        batch = None
    if callable(batch) and len(todo) > 1:
        try:
            todo_nodes = [nodes[i] for i in todo]
            try:
                trajs = batch(todo_nodes, keywords=keywords)
            except TypeError:
                trajs = batch(todo_nodes)
            if isinstance(trajs, (list, tuple)) and len(trajs) == len(todo):
                for i, traj in zip(todo, trajs):
                    if traj:
                        results[i] = traj[-1]
                    else:
                        errors[i] = "optimizer returned an empty trajectory"
                batched = True
        except Exception as exc:
            # One bad structure fails a whole batch: redo them one by one so
            # the failure is attributed and the rest still get optimized.
            typer.echo(f"Batch optimization failed ({type(exc).__name__}: {exc}); retrying one at a time.")
    if not batched:
        for i in todo:
            _single(i)
            typer.echo(f"  [{i + 1}/{len(nodes)}] {sources[i]}: {'ok' if results[i] is not None else errors[i]}")

    validations: list = [None] * len(nodes)
    if validate_minima_with_hessian:
        from mepd.elementarystep import validate_minimum_with_rescue

        for i, node in enumerate(results):
            if node is None:
                continue
            if i in atoms:
                validations[i] = {"is_minimum": True, "validation": "one atom: a minimum by definition"}
                continue
            typer.echo(f"  Hessian check {sources[i]} ({len(node.structure.symbols)} atoms; for a large or floppy "
                       "structure, e.g. with explicit solvent, this and any rescue can take minutes)...")
            results[i], validations[i] = validate_minimum_with_rescue(
                node, engine, frequency_cutoff=hessian_minimum_frequency_cutoff,
                rescue_displacement=hessian_minima_rescue_displacement, label=sources[i],
            )
            typer.echo(f"  Hessian check {sources[i]}: {validations[i]['validation']}")

    summary = []
    for i, node in enumerate(results):
        rec = {"index": i, "source": sources[i], "converged": node is not None, "energy": None, "error": errors[i]}
        if validations[i] is not None:
            rec.update(validations[i])
        if node is not None:
            chain = Chain.model_validate({"nodes": [node], "parameters": ChainInputs()})
            chain.write_to_disk(output / f"opt_{i}.xyz")
            energy = getattr(node, "_cached_energy", None)
            rec["energy"] = float(energy) if energy is not None else None
            if run_inputs.restraints:
                from mepd.restraints import parse_restraints, restraint_report

                rec["restraints"] = restraint_report(parse_restraints(run_inputs.restraints), node.coords)
                typer.echo(f"  restraints {sources[i]}: " + "; ".join(rec["restraints"]))
        summary.append(rec)
    (output / "summary.json").write_text(json.dumps({"structures": summary}, indent=1))
    n_ok = sum(r["converged"] for r in summary)
    typer.echo(f"Optimized {n_ok}/{len(summary)} structure(s); results in {output}")
    if n_ok == 0:
        raise typer.Exit(code=1)


_DEFAULT_INPUTS_PATH_METHODS = ("NEB", "FNEB", "FSM-TS", "MODEL-TS", "NEB-DLF", "GEOMETRIC-NEB", "GSM", "SE-GSM", "MLPGI")


@app.command("models")
def models() -> None:
    """List the machine-learned potentials usable as `engine_name = "mlip"`:
    whether each is open or needs Hugging Face access, whether its package is
    installed here, and what it covers."""
    import importlib.util

    from rich.console import Console
    from rich.markup import escape
    from rich.table import Table

    from mepd.engines.mlip import MODELS

    packages = {"aimnet2": "aimnet", "orb": "orb_models", "ani": "torchani", "mace": "mace", "fairchem": "fairchem"}
    table = Table(title="MLIP models (mlip_engine_kwds.model)", show_lines=False)
    for col in ("model", "access", "installed", "charge / spin", "elements", "install"):
        table.add_column(col, overflow="fold")
    for name, spec in MODELS.items():
        installed = importlib.util.find_spec(packages[spec.family]) is not None
        table.add_row(
            name,
            "[yellow]gated: request access at huggingface.co/" + spec.options.get("repo", "") + "[/yellow]"
            if spec.gated else "[green]open[/green]",
            "yes" if installed else "no",
            escape(spec.charge_and_spin),
            escape(spec.elements),
            escape(spec.install),
        )
    console = Console()
    console.print(table)
    console.print(escape(
        'Use one with engine_name = "mlip" and [mlip_engine_kwds] model = "<name>". '
        'A local file: add family = "aimnet2" | "orb" | "fairchem" | "mace" and checkpoint = "/path". '
        'Any other ASE calculator: calculator = "package.module:ClassOrFactory" (+ calculator_kwds). '
        f'FAIR-Chem, AIMNet2 and ANI come with the ml add-on: {pip_install("ml")} (a clone\'s plain `uv sync` has it); Orb and MACE go in an environment of their own (docs/mlip.md).'
    ))


@app.command("init")
def make_default_inputs(
    output: Path = typer.Option(
        Path("mepd_inputs.toml"), "--output", "-o",
        help="Path to write a starter RunInputs TOML file to.",
    ),
    method: str = typer.Option(
        DEFAULT_PATH_METHOD, "--method", "-m",
        help="Path-minimization method the starter file's [path_min_inputs] "
        f"section should default to: {', '.join(_DEFAULT_INPUTS_PATH_METHODS)} "
        "(case-insensitive; underscores/spaces normalize to '-', so 'geometric_neb' "
        "and 'neb-dlf'/'dlfind' also work). Each method's own defaults -- e.g. GSM's "
        "executable/nnodes/conv_tol vs NEB's tol/climbing-image settings -- are used, "
        "matching what `mepd run --path-min-method` would fall back on.",
    ),
) -> None:
    """Write a starter RunInputs TOML file reflecting the package defaults for
    --method's path minimizer, ready to hand-edit."""
    from mepd.inputs import _normalized_path_method

    normalized = _normalized_path_method(method)
    if normalized not in _DEFAULT_INPUTS_PATH_METHODS:
        raise typer.BadParameter(
            f"Unknown --method '{method}'. Known: {', '.join(_DEFAULT_INPUTS_PATH_METHODS)}."
        )
    run_inputs = RunInputs(path_min_method=normalized)
    run_inputs.save(output)
    typer.echo(f"Wrote default inputs ({normalized} path minimizer) to {output}")


@app.command("web")
def web(
    workspace: Path = typer.Argument(
        Path("mepd_workspace"),
        help="Workspace directory (structure library, reaction graph, profiles, job outputs). Created if missing.",
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Interface to bind. Use 0.0.0.0 to serve other machines."),
    port: int = typer.Option(8765, "--port", help="Port to serve on."),
    max_jobs: int = typer.Option(
        2, "--max-jobs", help="How many mepd jobs may run at once; the rest wait in the queue."
    ),
    no_open: bool = typer.Option(False, "--no-open", help="Do not open a browser tab."),
    auth: Optional[bool] = typer.Option(
        None, "--auth/--no-auth",
        help="Require a login token. On by default whenever --host is not localhost; turn it on "
        "explicitly when a proxy on this machine (e.g. `tailscale serve`) exposes the port.",
    ),
    new_token: bool = typer.Option(False, "--new-token", help="Rotate the access token (logs every device out)."),
    password: Optional[str] = typer.Option(
        None, "--password", envvar="MEPD_WEB_PASSWORD",
        help="Log in with this password instead of the generated token (turns --auth on). The full app, "
        "unrestricted: for your own remote access (deploy/remote/), not for sharing.",
    ),
    demo: bool = typer.Option(
        False, "--demo",
        help="Public demo mode: WORKSPACE is the demo root; every visitor gets private workspaces there, "
        "with read-only admin profiles (WORKSPACE/profiles), no filesystem access and size/time limits. "
        "Open to anyone who opens the page, unless --demo-password is set. Run it in the container from "
        "deploy/demo/.",
    ),
    demo_password: Optional[str] = typer.Option(
        None, "--demo-password", envvar="MEPD_DEMO_PASSWORD",
        help="Require this shared password to use the demo (default: none, the demo is open).",
    ),
) -> None:
    """Serve the mepd web interface over a workspace directory."""
    try:
        import uvicorn

        from mepd.web.app import create_app
    except ImportError as exc:
        from mepd.addons import pip_install

        typer.echo(f"mepd web needs FastAPI and uvicorn, which a plain install includes ({pip_install()}): {exc}")
        raise typer.Exit(code=1)

    local_only = host in ("127.0.0.1", "localhost", "::1")
    if demo:
        _serve_demo(workspace, host, port, max_jobs, demo_password)
        return
    if password:
        auth = True
    if auth is None:
        auth = not local_only
    if not auth and not local_only:
        typer.echo("Refusing to serve beyond localhost without --auth: anyone who can reach the port "
                   "could run jobs as you and read your files.")
        raise typer.Exit(code=1)
    token = None
    if auth:
        from mepd.web.auth import load_or_create_token, token_path

        token = password or load_or_create_token(rotate=new_token)
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"
    typer.echo(f"mepd web: workspace {workspace.resolve()} -> {url}")
    if password:
        typer.echo("Login required: the password you set (--password / MEPD_WEB_PASSWORD).")
        url = f"{url}/login"
    elif token:
        typer.echo(f"Login required. Token (also in {token_path()}): {token}")
        typer.echo(f"One-click login link: {url}/login?token={token}")
        ts_name = _tailscale_dns_name()
        if ts_name:
            typer.echo(f"Over Tailscale, after `tailscale serve --bg {port}`: https://{ts_name}/login?token={token}")
        url = f"{url}/login?token={token}"
    if not no_open:
        import threading
        import webbrowser

        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(workspace, max_concurrent=max_jobs, auth_token=token), host=host, port=port,
                log_level="warning", proxy_headers=True, forwarded_allow_ips="127.0.0.1")


def _serve_demo(root: Path, host: str, port: int, max_jobs: int, password: Optional[str]) -> None:
    import subprocess
    import sys

    import uvicorn

    from mepd.web.app import create_app
    from mepd.web.demo import DemoPolicy

    root = root.resolve()
    (root / "profiles").mkdir(parents=True, exist_ok=True)
    if not list((root / "profiles").glob("*.toml")):
        # Starter profiles the admin can edit on disk (visitors cannot).
        for name, method in (("default", DEFAULT_PATH_METHOD), ("gsm", "GSM")):
            subprocess.run([sys.executable, "-m", "mepd.cli", "init", "--method", method,
                            "--output", str(root / "profiles" / f"{name}.toml")], check=False, capture_output=True)
    try:
        policy = DemoPolicy.from_env()
    except ValueError as exc:
        typer.echo(f"mepd web --demo: {exc}")
        raise typer.Exit(code=2)
    typer.echo(f"mepd web DEMO: root {root} -> http://{host}:{port}")
    typer.echo(f"  password: {password}" if password else "  open: no password, anyone who opens the page can use it")
    typer.echo(f"  profiles (read-only for visitors): {', '.join(p.stem for p in sorted((root / 'profiles').glob('*.toml')))}")
    typer.echo(f"  limits: {policy.max_atoms} atoms/structure, {policy.max_active_jobs} active jobs/visitor, "
               f"{policy.global_concurrency} running overall, {policy.job_timeout_s / 60:.0f} min/job")
    uvicorn.run(create_app(root, max_concurrent=max_jobs, demo=policy, demo_password=password),
                host=host, port=port, log_level="warning", proxy_headers=True, forwarded_allow_ips="*")


def _tailscale_dns_name() -> Optional[str]:
    """This machine's MagicDNS name, if Tailscale is running (for the hint)."""
    import shutil
    import subprocess

    if not shutil.which("tailscale"):
        return None
    try:
        out = subprocess.run(["tailscale", "status", "--self", "--json"], capture_output=True, text=True, timeout=5)
        return json.loads(out.stdout)["Self"]["DNSName"].rstrip(".") or None
    except Exception:
        return None


from mepd.web.reactor_run import reactor_run as _reactor_run  # noqa: E402

# A nanoreactor with the Reactor's forces (Collide as well as the piston): what mepd web's Nanoreactor setup
# page launches when Collide is on (mepd/web/reactor_run.py).
app.command("reactor-run", hidden=True)(_reactor_run)

from mepd.minmax_rounds import minmax_more as _minmax_more  # noqa: E402

# More rounds after a MINMAX run (Sample more paths on a MINMAX job in mepd web).
app.command("minmax-more")(_minmax_more)

from mepd.cli_retro import retro_app  # noqa: E402

app.add_typer(retro_app, name="retro")

from mepd.cli_generate import generate_app  # noqa: E402

app.add_typer(generate_app, name="generate")

from mepd.cli_reshiki import reshiki_app  # noqa: E402

app.add_typer(reshiki_app, name="reshiki")

from mepd.cli_qmmm import qmmm_app  # noqa: E402

app.add_typer(qmmm_app, name="qmmm")

from mepd.cli_addmol import addmol_app  # noqa: E402

app.add_typer(addmol_app, name="addmol")

try:
    from mepd.discovery.cli import discovery_app  # noqa: E402
    import mepd.discovery.cli_expand  # noqa: E402,F401  (registers `discovery expand`)
    import mepd.discovery.cli_nanoreactor  # noqa: E402,F401  (registers `discovery nanoreactor`)
    import mepd.discovery.cli_mixture  # noqa: E402,F401  (registers `discovery mixture`)
except ImportError:
    discovery_app = None

if discovery_app is not None:
    app.add_typer(discovery_app, name="discovery")
else:

    @app.command(
        "discovery",
        context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    )
    def _discovery_unavailable(ctx: typer.Context) -> None:  # noqa: E402
        """Structure-discovery tools (unavailable: mepd.discovery failed to import)."""
        typer.echo(
            "mepd discovery is unavailable: the mepd.discovery submodule could not be "
            "imported. Its dependencies come with a plain install; reinstall mepd "
            "and try again."
        )
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
