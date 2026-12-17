"""`mepd channels`: the command line for a channel search. The search
itself (conformer pools, per-pair atom mapping, MSMEP path search, TS/IRC,
classification into `channels/`, `alternate-channels/` and
`offtarget-exit-channels/`) is `mepd.channel_search`; Python callers use
`mepd.channels(...)` / `mepd.read_channels(...)`.

`channels` (the command function) is imported and registered onto `app` by
`mepd/cli.py` rather than decorated here, so this module never imports
`mepd.cli`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from mepd.atom_mapping_metrics import HELP as _MAPPING_HELP, OFFERED as _OFFERED_METRICS
from mepd.channel_search import (  # noqa: F401  (also re-exported for older callers)
    BUILT_PAIRS_JSON,
    Channel,
    ChannelSearchError,
    ChannelsOptions,
    ChannelsResult,
    Step,
    _MAX_ALTERNATE_CHANNELS,
    _MAX_ALTERNATE_CHANNEL_STEPS,
    _TS_FINGERPRINT_TOL_BOHR,
    _built_pairs_by_mechanism,
    _choose_built_pairs,
    _cluster_by_ts_identity,
    _cluster_ts_energy,
    _describe_mechanism,
    _discover_channels,
    _expand_pairs_by_mechanism,
    _gi_near_lowest_rmsd,
    _load_built_pairs,
    _load_conformer_pool,
    _load_ts_and_irc_from_disk,
    _minimize_conformer_pool,
    _numbered,
    _read_step,
    _read_xyz_chain,
    _register_route_class,
    _same_ts,
    _save_built_pairs,
    _species_label,
    _ts_and_irc_once,
    _ts_opt_failed,
    _ts_opt_failed_path,
    _write_classified_group,
    _write_multistep_group,
    apply_options,
    read_channels,
    run_channels,
)
from mepd.cli_common import (
    _check_endpoint_options,
    _echo_run_inputs_summary,
    _load_structure_from_smiles_or_xyz,
    _open_run_inputs,
    _reaction_endpoints,
    print_log_on_stdout,
)
from mepd.errors import InputsError

# True when `mepd channels` runs from the command line (set by mepd.cli's app): it then shows the
# stage view and writes the summary and report. Called as a Python function it prints as it always has.
COMMAND_LINE = False


def channels(
    start_arg: Optional[str] = typer.Argument(
        None, metavar="START", show_default=False,
        help="The reactant: an xyz file or a SMILES string (or give --start, or --reaction)."),
    end_arg: Optional[str] = typer.Argument(
        None, metavar="END", show_default=False,
        help="The product: an xyz file or a SMILES string (or give --end, or --reaction)."),
    start: Optional[str] = typer.Option(
        None, "--start", help="Path to the reactant-endpoint xyz file, or a SMILES string (or use --reaction)."),
    end: Optional[str] = typer.Option(
        None, "--end", help="Path to the product-endpoint xyz file, or a SMILES string (or use --reaction)."),
    reaction: Optional[str] = typer.Option(
        None, "--reaction",
        help="Both endpoints as one reaction SMILES, 'reactants>>products' (agents, as in "
        "'reactants>agents>products', are ignored). Atom map numbers ([CH3:1]...) are used when every "
        "heavy atom has one; otherwise SLAPMapper maps the reaction. Instead of --start/--end.",
    ),
    method: str = typer.Option(
        "conformers", "--method",
        help="How the search is seeded. 'conformers' (default): sample both endpoints' conformers (see --backend) "
        "and search pairs of them per mechanism. 'gses' (greedy single-ended search; experimental): one path "
        "search per elementary step -- every conformer of either end builds its partner once per mechanism (atom "
        "mapping, plus --minmax-explore explored mechanisms), all those pairs are scored by the GFN2-xTB peak of "
        "their geodesic interpolation, and only the lowest is searched, with single-ended GSM split first "
        "(path_min_method SE-GSM, whatever the profile says); a split path's pieces are each re-sampled, rebuilt "
        "and rescored the same way before they are searched. Then TS optimization, IRC and classification as "
        "usual.",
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
    atom_mapping: bool = typer.Option(
        True, "--atom-mapping/--no-atom-mapping",
        help="Every run checks whether SLAPMapper's Weisfeiler-Lehman-like/"
        "sequential-LAP atom-to-atom mapping (Koda, ChemRxiv 2025) between "
        "--start and --end agrees with their shared input atom ordering, "
        "warning if not. Passing this flag additionally reindexes --end's "
        "atoms (and therefore every product conformer generated from it) to "
        "match the suggested mapping instead of just warning. No-op when "
        "--start/--end are both SMILES or atom counts differ.",
    ),
    debug_dump: bool = typer.Option(
        False, "--debug-dump",
        help="Write extra diagnostic structures to disk for inspection (e.g. via "
        "`mepd visualize`): (1) when --start/--end is SMILES and --minimize-ends "
        "runs its pre-conformer-sampling minimization, the minimized endpoints go "
        "to <output>/smiles_minimization_debug/; (2) when --atom-mapping triggers "
        "its candidate-mapping selection, every candidate's interpolated path "
        "(xyz + energies) and a scores.txt comparing all three selection metrics "
        "per candidate go to <output>/realign_debug/.",
    ),
    build_keep_apart: bool = typer.Option(
        False, "--build-keep-apart",
        help="--pair-from: a built partner that breaks bonds (e.g. a Diels-Alder's reactants built from its product) "
        "is first minimized with the broken pairs kept at least 3.2 A apart, then freely. Without it, such pieces "
        "embedded ~3 A apart can fall straight back together on minimization and the build is dropped. Off by default.",
    ),
    atom_mapping_candidates: int = typer.Option(
        3, "--atom-mapping-candidates",
        help="--pair-from with --atom-mapping: the most path searches. Every conformer builds its partner "
        "once per candidate mapping (at most (reactant + product conformers) x mappings built pairs); if "
        "there are more, all are ranked by the xtb peak along their interpolation, above the lowest start "
        "among them, and the lowest are searched. Unused otherwise.",
    ),
    explore_mechanisms: int = typer.Option(
        0, "--explore-mechanisms",
        help="Also consider up to this many mechanisms beyond SLAPMapper's minimal-edit ones: relays and "
        "exchanges through other molecules (catalyst, solvent), found by swapping same-element atoms or "
        "groups with at most +2 bond edits per swap, with no rule about which atoms may move. Each is "
        "scored like SLAPMapper's (snap + GI + xtb); ones in which a molecule takes part and is "
        "regenerated are labelled [catalytic: ...]. 0 = off.",
    ),
    explore_molecule: Optional[str] = typer.Option(
        None, "--explore-molecule",
        help="With --explore-mechanisms N: a SMILES of one molecule of the start (a catalyst added on both sides, "
        "say). The N explored mechanisms are then the best-ranked in which that molecule takes part (a bond "
        "that breaks or forms has one of its atoms); SLAPMapper's own mechanisms, which may leave it "
        "untouched, are always kept.",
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
        # endpoint RMSD: the studied, published way to choose pairs (Stacks pubs 1-2); the path-based
        # scorings stay opt-in until a report compares them
        "endpoint-rmsd", "--atom-mapping-metric",
        help="--atom-mapping: " + _MAPPING_HELP + " One of: " + ", ".join(_OFFERED_METRICS) + ".",
    ),
    atom_mapping_rmsd_window: Optional[float] = typer.Option(
        None, "--atom-mapping-rmsd-window",
        help="rmsd-geodesic: compute GI paths for the conformer pairs within this many standard deviations "
        "of each mechanism's lowest endpoint RMSD. Default: the profile's atom_mapping_inputs.rmsd_window "
        "(1). Larger keeps more of what GI paths over every pair would pick, at more cost."),
    atom_mapping_gi_variants: Optional[int] = typer.Option(
        None, "--atom-mapping-gi-variants",
        help="rmsd-geodesic: GI paths for this many lowest-endpoint-RMSD symmetry variants per pair and "
        "mechanism (0 = all). Default: atom_mapping_inputs.gi_variant_cap (20)."),
    atom_mapping_mapper: Optional[str] = typer.Option(
        None, "--atom-mapping-mapper",
        help="--atom-mapping: the mapper that proposes each pair's mechanisms: slap (SLAPMapper's fewest-change "
        "mappings) or mappa (MAPPA's mappings up to --mappa-event-slack bond changes above its fewest; needs the "
        "optional mappa package). Default: the profile's atom_mapping_inputs.mapper (slap)."),
    mappa_event_slack: Optional[int] = typer.Option(
        None, "--mappa-event-slack",
        help="--atom-mapping-mapper mappa: keep mappings with up to this many bond changes above the fewest "
        "(0 = the fewest only; counts of one pair go up in steps of 2). Default: the profile's "
        "atom_mapping_inputs.mappa_event_slack (2)."),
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
    backend: str = typer.Option(
        "rdkit", "--backend",
        help="Conformer-generation backend: 'rdkit' (ETKDG embedding + MMFF "
        "relaxation; cheap) or 'crest' (CREST iterative metadynamics; needs the "
        "`crest` binary, much more expensive, see --crest-*). Either way the "
        "candidates are deduplicated by snap-RMSD (--rmsd-cutoff), capped at "
        "--n-conformers, and re-minimized with the engine (--minimize-ends).",
    ),
    crest_method: str = typer.Option(
        "--gfn2", "--crest-method",
        help="--backend crest: CREST sampling-level flag, e.g. '--gfn2', "
        "'--gfnff', or '--gfn2//gfnff'.",
    ),
    crest_threads: int = typer.Option(
        1, "--crest-threads", help="--backend crest: CREST's -T thread count.",
    ),
    crest_ewin: float = typer.Option(
        6.0, "--crest-ewin",
        help="--backend crest: CREST's --ewin energy window (kcal/mol) for "
        "retained conformers.",
    ),
    crest_timeout: float = typer.Option(
        3600.0, "--crest-timeout",
        help="--backend crest: wall-clock limit (s) for one CREST call.",
    ),
    crest_nci: bool = typer.Option(
        True, "--crest-nci/--no-crest-nci",
        help="--backend crest: run CREST in NCI mode (an ellipsoidal wall that "
        "keeps a complex together) for endpoints made of more than one molecule.",
    ),
    complex_energy_tol: float = typer.Option(
        0.5, "--complex-energy-tol",
        help="For endpoints made of more than one molecule: after minimization, "
        "drop a conformer when every molecule's own conformation matches an "
        "already-kept one (snap-RMSD < --rmsd-cutoff, molecule by molecule) and "
        "the energies agree within this many kcal/mol. 0 disables.",
    ),
    n_conformers: int = typer.Option(
        50, "--n-conformers",
        help="Maximum number of distinct conformers to keep for EACH endpoint, "
        "after generation and RMSD-based deduplication run to completion "
        "uncapped. If dedup still leaves more than this, the pool is capped by "
        "farthest-point selection (maximize each new pick's distance to the "
        "nearest already-kept conformer) rather than truncation, so a capped "
        "pool still spans the conformational landscape broadly instead of "
        "clustering around the low-energy end. 0 = no cap: keep every distinct "
        "conformer the backend's own parameters let through (CREST's "
        "--crest-ewin; RDKit's --n-embed and --rdkit-ewin) -- some molecules "
        "are combinatorially flexible enough that this is thousands of pairs.",
    ),
    n_embed: int = typer.Option(
        0, "--n-embed",
        help="Number of raw conformer embeddings to attempt per endpoint before "
        "deduplication (rdkit backend only). Should comfortably exceed --n-conformers. "
        "0 = pick from rotatable-bond count (50 / 200 / 300 for <=7 / 8-12 / >12).",
    ),
    rdkit_torsion_prefs: str = typer.Option(
        "both", "--rdkit-torsion-prefs",
        help="--backend rdkit: embed with ETKDG's experimental torsion preferences "
        "('etkdg'), without them ('none'), or both pooled ('both', default). The "
        "preferences alone never sample e.g. s-cis dienes.",
    ),
    rdkit_ewin: Optional[float] = typer.Option(
        None, "--rdkit-ewin",
        help="--backend rdkit: keep only embeddings within this many kcal/mol "
        "(MMFF94) of the lowest -- the counterpart of --crest-ewin. Default: no window.",
    ),
    pair_from: str = typer.Option(
        "both", "--pair-from",
        help="both: sample both endpoints' conformers and pair every reactant conformer with every product "
        "conformer. start: sample only the reactant's conformers and build each one's product in its frame "
        "(each atom where it is, the product's bonds pulled to length, minimized), so the product geometries "
        "are sampled through the reactant's and only what reacts moves; each conformer is searched with its "
        "own product, under the endpoint-level atom mapping. end: the same from the product side. "
        "start+end: both -- every reactant conformer with a product built from it, and every product "
        "conformer with a reactant built from it.",
    ),
    built_pairs: Optional[Path] = typer.Option(
        None, "--built-pairs",
        help="--pair-from with --atom-mapping: the ranked built pairs an earlier run saved "
        "(<its output>/built_pairs), used instead of building them again. With a higher "
        "--atom-mapping-candidates the next ones down its list are searched; pairs searched already are "
        "skipped (their folders are done).",
    ),
    built_cap_per_mechanism: bool = typer.Option(
        False, "--built-cap-per-mechanism",
        help="--pair-from with --atom-mapping: search the lowest --atom-mapping-candidates built pairs of "
        "each mechanism, instead of the lowest of all of them together.",
    ),
    search_built: Optional[str] = typer.Option(
        None, "--search-built",
        help="With --built-pairs: search exactly these entries of its list (comma-separated labels, e.g. "
        "built_7,built_12) instead of the lowest --atom-mapping-candidates.",
    ),
    rmsd_cutoff: float = typer.Option(
        0.1, "--rmsd-cutoff",
        help="Minimum pairwise RMSD (bohr) for two conformers of the same endpoint "
        "to count as distinct.",
    ),
    random_seed: int = typer.Option(0, "--random-seed", help="Random seed for conformer embedding."),
    start_pool: Optional[Path] = typer.Option(
        None, "--start-pool",
        help="Use this multi-frame xyz (with its .energies) as the start endpoint's final conformer pool "
        "instead of sampling one: e.g. conformers/start_pool.xyz of an earlier run with the same "
        "sampler settings. With --minimize-ends the pool must already be minimized at this run's "
        "level of theory; it is used as is (no sampling, no minimization).",
    ),
    end_pool: Optional[Path] = typer.Option(
        None, "--end-pool", help="As --start-pool, for the end endpoint.",
    ),
    minimize_ends: bool = typer.Option(
        True, "--minimize-ends/--no-minimize-ends",
        help="Optimize endpoint geometries with the QM engine. On by default. "
        "This governs two separate minimizations: (1) BEFORE conformer sampling, "
        "if --start/--end was given as SMILES (an RDKit/openbabel-embedded guess, "
        "not a real minimum), that raw embedded structure is minimized at your "
        "input level of theory first, so conformer sampling starts from an actual "
        "minimum rather than an arbitrary embedding; and (2) every generated "
        "conformer is optimized before pairing, since RDKit/MMFF conformers are "
        "not QM minima either. A conformer that fails to converge in step (2) is "
        "dropped rather than failing the whole run; a SMILES endpoint that fails "
        "to converge in step (1) is a hard stop (see `mepd run --minimize-ends`).",
    ),
    max_pairs: int = typer.Option(
        0, "--max-pairs",
        help="Hard cap on the number of reactant x product conformer pairs considered "
        "(before --atom-mapping expands them per mechanism). 0 (default) = no cap: "
        "selection is left to --pairs-per-mechanism.",
    ),
    conformers_only: bool = typer.Option(
        False, "--conformers-only",
        help="Stop after building, minimizing, deduplicating and atom-mapping the "
        "conformer pools (writes conformers/ and stats.json) -- i.e. before any "
        "path search. For sizing a run: how many pairs would it take, and what "
        "did conformer generation cost?",
    ),
    parallel: bool = typer.Option(
        True, "--parallel/--no-parallel",
        help="Run each pair's recursive autosplitting (MSMEP) with branches "
        "evaluated in parallel, whenever a pair's path actually splits at an "
        "intermediate. On by default: for a single interactive query this is "
        "free extra parallelism on top of --workers, which alone leaves most "
        "cores idle once there are only a handful of pairs left to search.",
    ),
    parallel_workers: Optional[int] = typer.Option(
        None, "--parallel-workers",
        help="Concurrent workers for --parallel, per pair. Default: auto -- "
        "coordinated with --workers so workers x parallel_workers fills the "
        "machine (cpu_count // workers) rather than MSMEP's own context-free "
        "min(4, cpu count) default.",
    ),
    pairs_per_mechanism: int = typer.Option(
        5, "--pairs-per-mechanism",
        help="--atom-mapping: every conformer pair is mapped once per mechanism "
        "SLAPMapper allows (e.g. [3,3] and [1,3] shifts for a Claisen); for each "
        "mechanism, only the K pairs that rank best (--atom-mapping-metric, endpoint "
        "RMSD by default) get a path search. When one end is achiral and the other is "
        "not, mirror images are added to the achiral end's pool and K pairs of each half "
        "are searched (2K per mechanism). 0 = every pair x every mechanism (slow, "
        "mostly redundant). Sampled pairs only: --pair-from builds are capped by "
        "--atom-mapping-candidates. See docs/channels_candidates.md.",
    ),
    workers: int = typer.Option(
        0, "--workers", "-j",
        help="Run this many conformer pairs' MSMEP searches at once, and "
        "afterwards this many TS optimizations + IRCs at once, each in its own "
        "process. Stacks with --parallel (branches within one pair): together "
        "they're what determines whether a single query actually uses more "
        "than one core. 0 (default) = auto: size to the number of independent "
        "searches at each stage, capped at the machine's core count, so a "
        "single interactive query uses the whole machine without needing to "
        "be told to.",
    ),
    search_budget: float = typer.Option(
        0.0, "--search-budget",
        help="Wall-clock seconds (counted from the start of the command) after "
        "which no new path-search work starts: pairs not yet begun are skipped "
        "and a search that finishes is not split further (it is kept as a "
        "'time_budget' leaf with its own path, so every tree stays continuous). "
        "TS optimization, IRC and channel classification then run on whatever "
        "was found, so a slow reaction still yields its channels instead of "
        "being killed with nothing. Searches already queued at the deadline "
        "still run once. 0 (default) = no budget.",
    ),
    max_path_searches: int = typer.Option(
        0, "--max-path-searches",
        help="After this many path searches (each pair's first search and every piece a split adds, "
        "counted in pair order) no new pair starts and no search is split further, as with --search-budget; "
        "pieces already queued still run once, so the count can end a little above the cap. Unlike a "
        "wall-clock budget, the same inputs stop at the same search on any machine (with one pair at a "
        "time: --workers 1, --no-parallel). 0 (default) = no cap.",
    ),
    search_pairs: Optional[Path] = typer.Option(
        None, "--search-pairs",
        help="Search exactly these (reactant conformer, product conformer, mechanism) entries: a JSON list of "
        '{"start": i, "end": j, "mechanism": key}. start is the conformer\'s index in the reactant pool '
        "(pair_mechanisms.json's start_conformer), end its index in the product pool (end_conformer; not the "
        "second number of the pair label, nor end_structure), mechanism that table's mechanism key. Use it with "
        "the pools the table came from (--start-pool/--end-pool, e.g. an earlier --conformers-only run's "
        "conformers/start.xyz and end.xyz). Only the listed pairs are mapped, each for its listed mechanisms; one "
        "that does not give its mechanism, an index outside a pool, or a repeated entry stops the run. "
        "--pairs-per-mechanism and --max-pairs do not apply. With --keep-conformers, start and end number the "
        "KEPT conformers (as this run's pair_mechanisms.json does), not the source run's. The list is kept as "
        "<output>/search_pairs.json.",
    ),
    keep_conformers: Optional[Path] = typer.Option(
        None, "--keep-conformers",
        help='Keep only these conformers of the final pools: a JSON {"start": [i, ...], "end": [j, ...]} of '
        "indices as a run with the same pools numbers them (its conformers/start.xyz and end.xyz), applied after "
        "the mirror-image merge (so give the run that run's conformers/*_pool.xyz as --start-pool/--end-pool: "
        "the merge then comes out the same). Applied sorted: kept conformer k is the k-th smallest index listed. "
        "A side left out is kept whole. Pairs, pair_mechanisms.json and --search-pairs then use the kept "
        "conformers' numbering; barriers stay measured from the lowest reactant conformer, kept or not. A rerun "
        "into a folder with paired results and another keep list (or none) is refused. --pair-from both only. "
        "Kept as <output>/keep_conformers.json.",
    ),
    conformer_selection: str = typer.Option(
        "diverse", "--conformer-selection",
        help="When an end has more distinct conformers than --n-conformers: diverse (default) keeps the most "
        "different ones (farthest-point by snap-RMSD, the input first), lowest the most stable (the input, then "
        "the lowest in energy).",
    ),
    mirror_closed: bool = typer.Option(
        False, "--mirror-closed/--no-mirror-closed",
        help="When both ends are their own mirror image as molecules: before mirror-image twins are merged in one "
        "pool, the other pool gets the missing mirror image of each of its conformers (energy copied, nothing "
        "computed), so every pair of sampled conformers is a candidate up to a mirror image of the whole pair, "
        "whichever twin the merge keeps. The side merged is the one that leaves fewer pairs, counted with the "
        "closed pool. Same search budget; the candidate list grows. Off (default): the other pool is taken as it "
        "is. A folder with paired results from the other setting is refused (pair folders would name other pairs); "
        "--keep-conformers indices then number this setting's final pools.",
    ),
    pools_only: bool = typer.Option(
        False, "--pools-only",
        help="Stop as soon as both final conformer pools are written (conformers/start.xyz and end.xyz, with "
        "their saved pools), before pairing or atom mapping: what --conformers-only does, without its "
        "pair mapping.",
    ),
    direct_only: Optional[bool] = typer.Option(
        None, "--direct-only/--allow-multistep",
        help="--direct-only: focus compute on the queried pair. When a path search splits, only the pieces "
        "with at least one end at a queried species (the start or end, in any conformer or stereo variant) "
        "are run; a leg between two other species is not. E.g. A->B splitting into A->C, C->D, D->A', A'->B "
        "runs A->C, D->A' and A'->B, not C->D. Default: the profile's path_min_inputs.direct_only, else "
        "every piece is followed.",
    ),
    validate_minima_with_hessian: bool = typer.Option(
        True, "--validate-minima-with-hessian/--no-validate-minima-with-hessian", "-H/-noH",
        help="When a minima-based autosplit is proposed during each pair's MSMEP, "
        "compute Hessians for optimized split candidates and reject candidates "
        "with significant imaginary modes. On by default -- this is a "
        "correctness check, not a convenience.",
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
    qmmm_temperature: float = typer.Option(
        400.0, "--qmmm-temperature",
        help="QM/MM profiles (a qmmm table): conformers are the QM region's in its environment, sampled by MD of the "
        "QM atoms (environment held) at this temperature (K), then minimized.",
    ),
    qmmm_md_ps: float = typer.Option(
        1.0, "--qmmm-md-ps", help="QM/MM profiles: length of that MD (ps; one QM/MM gradient per 0.5 fs).",
    ),
    minmax_explore: int = typer.Option(
        5, "--minmax-explore",
        help="--method gses: mechanisms explored beyond SLAPMapper's for every pair of minima (as "
        "--explore-mechanisms; 0 = SLAPMapper's only).",
    ),
    minmax_rounds: int = typer.Option(
        0, "--minmax-rounds",
        help="--method gses: up to this many rounds after the search, each one more MINMAX search looking for a "
        "route whose highest TS is lower: between two species found that were never searched as a pair and could "
        "make a lower route (see --minmax-completion), else from the next-ranked built pair at a decision above "
        "the best route's highest step. A lower route is written as one more (alternate) channel. 0 = none. "
        "`mepd minmax-more` adds more.",
    ),
    minmax_completion: str = typer.Option(
        "linear", "--minmax-completion",
        help="--method gses with --minmax-rounds: which pairs of species found the rounds complete, as "
        "`mepd run --network-completion-mode`: linear = each with the reactant and with the product; all-to-all = "
        "any two. Only pairs through which a route could be lower than the best are searched.",
    ),
    minmax_patience: int = typer.Option(
        2, "--minmax-patience",
        help="--method gses with --minmax-rounds: stop early once no pair is left to complete and this many "
        "re-choices in a row found nothing lower.",
    ),
    minmax_root_as_given: bool = typer.Option(
        False, "--minmax-root-as-given",
        help="--method gses: search --start/--end exactly as given at the root (no conformers sampled or "
        "built pair chosen there; split pieces still choose). For re-searching one MINMAX decision with another "
        "of its ranked built pairs.",
    ),
    conformer_changes: bool = typer.Option(
        False, "--conformer-changes",
        help="Both ends one molecule (same bonds and stereochemistry): search between its conformers. Minima are "
        "told apart by conformer (snap-RMSD below --rmsd-cutoff; mirror images differ), each pair of different "
        "conformers is searched once, and a TS whose IRC ends are one conformer with equivalent atoms exchanged "
        "(a methyl rotation) is kept as a degenerate step. With --start and --end one conformer (e.g. one SMILES "
        "twice) both sides share one pool and every IRC-verified step between two conformers is written to "
        "channels/. Off (default): ends of one molecule are not searched. Ends of different molecules: no effect.",
    ),
    stream_results: bool = typer.Option(
        False, "--stream-results",
        help="Open a window that shows the search as it runs: the species found so far, the steps joining them and the best route. Writes <output>/stream.html, which opens later as a replay.",
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", show_default=False,
        help="Directory to write seed pools, per-seed trees, TS-opt+IRC "
        "results, classified channels/alternate-channels/offtarget-exit-"
        "channels, the report and the completed byproduct network into. "
        "Default: a folder named after the reaction (e.g. C5H8O_to_C5H8O) in the current directory; "
        "rerunning the same reaction continues in it, another reaction gets a folder of its own.",
    ),
) -> None:
    """Find the ways from START to END (each an xyz file or a SMILES string):
    sample both ends' conformers, search paths between pairs of them, optimize
    a TS and run its IRC at each path's peak, and sort what connects into
    channels. Writes a results folder with a report (report.html) and a
    summary (summary.json).

    Example: mepd channels 'C=CCOC=C' 'O=CCCC=C'

    In detail: generate alternate seed guesses (--method), run a recursive
    NEB/MSMEP for every seed, optimize a TS and IRC for every resulting leaf,
    then classify by walking the reaction graph those IRCs span.

    A leaf whose IRC reconnects the requested --start/--end pair in one step
    is a channel, and lands in <output>/channels/ (deduplicated into
    distinct TS classes, e.g. 4 conformer-pair runs converging to 2 real
    channels). A *sequence* of steps that gets from --start to --end through
    discovered intermediates is an alternate channel, and lands in
    <output>/alternate-channels/ as one folder per route with a step_<n>/
    per leg. A step that leaves some minimum but from which no onward
    sequence of discovered steps ever reaches --end is an off-target exit
    channel, and lands in <output>/offtarget-exit-channels/. Everything
    completed is also combined into one byproduct network at
    <output>/network.json."""
    args = {k: getattr(v, "default", v) if isinstance(v, typer.models.ParameterInfo) else v
            for k, v in dict(locals()).items()}   # called as a plain function: typer defaults
    start, end, reaction = _endpoint_inputs(args.get("start_arg"), args.get("end_arg"),
                                            args["start"], args["end"], args["reaction"])
    charge, multiplicity = args["charge"], args["multiplicity"]
    _check_endpoint_options(start, end, reaction)
    explicit_output = args["output"] is not None
    options = ChannelsOptions(**{k: args[k] for k in ChannelsOptions.__dataclass_fields__})
    try:
        options.validate()
    except InputsError as exc:
        raise typer.BadParameter(str(exc))

    from mepd.nodes.node import StructureNode

    run_inputs = _open_run_inputs(args["inputs"])
    apply_options(run_inputs, options)
    if not COMMAND_LINE:
        _echo_run_inputs_summary(run_inputs)

    if reaction is not None:
        start_structure, end_structure = _reaction_endpoints(reaction, charge, multiplicity)
        guesses = True
    else:
        guesses = not Path(start).exists() or not Path(end).exists()
        start_structure = _load_structure_from_smiles_or_xyz(start, charge, multiplicity)
        end_structure = _load_structure_from_smiles_or_xyz(end, charge, multiplicity)
    from mepd.cli_common import check_same_atoms

    try:
        check_same_atoms(start_structure.symbols, end_structure.symbols)
    except InputsError as exc:
        raise typer.BadParameter(str(exc))
    start_node = StructureNode(structure=start_structure)
    end_node = StructureNode(structure=end_structure)
    identity = _reaction_identity(start, end, reaction, start_structure, options, args["inputs"])
    output = Path(args["output"]) if explicit_output else _default_output(start, end, reaction, identity)
    _claim_output(output, identity)

    if not COMMAND_LINE:
        # Called as a Python function (tests, scripts): print the progress as it always has.
        print_log_on_stdout()
        try:
            run_channels(start_node, end_node, run_inputs, options, output, endpoints_are_guesses=guesses)
        except InputsError as exc:
            raise typer.BadParameter(str(exc))
        except ChannelSearchError as exc:
            typer.echo(str(exc))
            raise typer.Exit(code=1)
    else:
        _run_with_view(start_node, end_node, run_inputs, options, output, guesses,
                       labels=_endpoint_labels(start, end, reaction), level=_level_name(args["inputs"]),
                       n_smiles=sum(not Path(x).is_file() for x in _reaction_sides(start, end, reaction)),
                       stream=stream_results)
    if options.method in ("minmax", "gses") and options.minmax_rounds > 0 and not options.conformers_only:
        import sys

        from mepd import search_control
        from mepd.minmax_rounds import run_rounds

        if "channels" not in sys.argv:
            print("--minmax-rounds: not run (rounds repeat the command line, and this was not one).")
        elif not search_control.stop_requested():
            from mepd.cpus import available_cpus

            run_rounds(output, rounds=options.minmax_rounds, patience=options.minmax_patience, args=list(sys.argv),
                       charge=int(start_node.structure.charge), multiplicity=int(start_node.structure.multiplicity),
                       workers=int(options.workers) or available_cpus(), completion=options.minmax_completion)


# ---------------------------------------------------------------- START END, the output folder, the view

def _endpoint_inputs(start_arg, end_arg, start, end, reaction):
    """The ends as given: START END by position, or --start/--end, or --reaction (one of the three).
    A lone START holding '>>' is a reaction SMILES."""
    if start_arg is None and end_arg is None:
        return start, end, reaction
    if start is not None or end is not None or reaction is not None:
        raise typer.BadParameter("Give the reactant and product either as START END or with "
                                 "--start/--end (or --reaction), not both.")
    if end_arg is None:
        if ">>" in start_arg:
            return None, None, start_arg
        raise typer.BadParameter("Give both START and END, each an xyz file or a SMILES string, "
                                 "e.g. mepd channels 'C=CCOC=C' 'O=CCCC=C'.")
    return start_arg, end_arg, None


def _reaction_sides(start, end, reaction) -> tuple[str, str]:
    if reaction is None:
        return start, end
    parts = reaction.split(">")
    return parts[0], parts[-1]


def _endpoint_labels(start, end, reaction) -> tuple[str, str]:
    """How the header names the ends: the file name, or the SMILES as given."""
    return tuple(Path(x).name if Path(x).is_file() else x for x in _reaction_sides(start, end, reaction))


def _input_identity(text: str) -> dict:
    """An end as the run was given it: a file by its contents (its own structure), a SMILES by its
    canonical form (connectivity and stereochemistry)."""
    import hashlib

    fp = Path(text)
    if fp.is_file():
        return {"file": fp.name, "sha256": hashlib.sha256(fp.read_bytes()).hexdigest()}
    from rdkit import Chem

    mol = Chem.MolFromSmiles(text)
    return {"smiles": Chem.MolToSmiles(mol) if mol is not None else text}


# Settings that decide the conformer pools and their numbering. A rerun into a folder finds its finished
# pairs by their pair_i_j names, so a run with other values here would attach them to other pairs.
# (--keep-conformers has its own check; how many pairs are searched is free to change between runs.)
POOL_SETTINGS = ("method", "backend", "crest_method", "crest_ewin", "crest_nci", "complex_energy_tol",
                 "n_conformers", "n_embed", "rdkit_torsion_prefs", "rdkit_ewin", "pair_from", "rmsd_cutoff",
                 "random_seed", "minimize_ends", "atom_mapping", "conformer_changes")


def _reaction_identity(start, end, reaction, start_structure, options=None, inputs=None) -> dict:
    import hashlib

    a, b = _reaction_sides(start, end, reaction)
    settings = {k: getattr(options, k) for k in POOL_SETTINGS if options is not None and hasattr(options, k)}
    for side in ("start_pool", "end_pool"):
        fp = getattr(options, side, None) if options is not None else None
        if isinstance(fp, (str, Path)) and Path(fp).is_file():
            settings[side] = hashlib.sha256(Path(fp).read_bytes()).hexdigest()
    if inputs is not None and Path(inputs).is_file():
        settings["profile"] = hashlib.sha256(Path(inputs).read_bytes()).hexdigest()
    return {"start": _input_identity(a), "end": _input_identity(b),
            "charge": int(start_structure.charge), "multiplicity": int(start_structure.multiplicity),
            "settings": settings, "given": {"start": a, "end": b}}


def _same_reaction(a: dict, b: dict) -> bool:
    keys = ("start", "end", "charge", "multiplicity")
    return all(a.get(k) == b.get(k) for k in keys)


def _same_run(a: dict, b: dict) -> bool:
    """The same reaction with the same pool settings (a folder from before settings were recorded has none:
    taken as the same)."""
    return _same_reaction(a, b) and ("settings" not in a or a.get("settings") == b.get("settings"))


def _side_name(text: str) -> str:
    fp = Path(text)
    if fp.is_file():
        name = fp.stem
    else:
        name = ""
        try:
            from rdkit import Chem
            from rdkit.Chem.rdMolDescriptors import CalcMolFormula

            mol = Chem.MolFromSmiles(text)
            name = CalcMolFormula(mol) if mol is not None else ""
        except Exception:
            pass
    name = "".join(ch for ch in name.replace("+", "plus").replace("-", "minus") if ch.isalnum() or ch in "_.")
    return name[:40] or "molecule"


def _read_identity(folder: Path) -> Optional[dict]:
    try:
        return json.loads((folder / "reaction.json").read_text())
    except (OSError, ValueError):
        return None


def _default_output(start, end, reaction, identity: dict) -> Path:
    """<start>_to_<end> in the current directory (file names, or molecular formulas for SMILES): the
    same reaction continues in its folder; another reaction that would get the same name gets _2, _3, ..."""
    a, b = _reaction_sides(start, end, reaction)
    base = f"{_side_name(a)}_to_{_side_name(b)}"
    for k in range(1, 1000):
        folder = Path(base if k == 1 else f"{base}_{k}")
        if not folder.exists() or not any(folder.iterdir()):
            return folder
        held = _read_identity(folder)
        if held is not None and _same_run(held, identity):
            return folder
    raise InputsError(f"No free output folder named {base}_<n>; give one with --output.")


def _claim_output(output: Path, identity: dict) -> None:
    """Mark `output` as this reaction's (reaction.json). A folder holding another reaction's results is
    refused: its channel folders would be read as this reaction's. The same reaction continues in it."""
    held = _read_identity(output)
    if held is not None and not _same_reaction(held, identity):
        g = held.get("given") or {}
        raise InputsError(
            f"{output} holds the results of {g.get('start', '?')} → {g.get('end', '?')} (reaction.json); "
            f"this run is {identity['given']['start']} → {identity['given']['end']}. "
            "Use another --output, or delete that folder.")
    if held is not None and not _same_run(held, identity):
        old, new = held.get("settings") or {}, identity.get("settings") or {}
        diff = ", ".join(f"{k} {old.get(k)!r} → {new.get(k)!r}" for k in sorted(set(old) | set(new))
                         if old.get(k) != new.get(k))
        raise InputsError(
            f"{output} holds a run of this reaction with other conformer settings ({diff}); its pair folders "
            "would be read as this run's pairs. Use another --output, or delete that folder.")
    output.mkdir(parents=True, exist_ok=True)
    if held is None:
        (output / "reaction.json").write_text(json.dumps(identity, indent=2) + "\n")


def _level_name(inputs: Optional[Path]) -> str:
    """The level of theory, as the header and summary name it."""
    text = Path(inputs).read_text() if inputs else ""
    try:
        from mepd.web.workspace import level_label

        label = level_label(text)
    except Exception:
        label = "gxtb"
    return {"gxtb": "g-xTB"}.get(label, label)


def _run_with_view(start_node, end_node, run_inputs, options, output: Path, guesses: bool, *,
                   labels: tuple[str, str], level: str, n_smiles: int, stream: bool = False) -> None:
    """run_channels with the terminal view (mepd.cli_channels_view), then the summary
    (summary.json), the report (report.html) and what was found."""
    import importlib.util
    import os
    import time

    import mepd
    from mepd import provenance
    from mepd.cli_channels_view import ChannelsView, build_summary, write_summary
    from mepd.cpus import available_cpus
    from mepd.orbitals import ORBITALS_ENV

    os.environ.setdefault(ORBITALS_ENV, str(output / "orbitals"))   # as with --output: the report reads them
    provenance.RUN_OUTPUT = output
    t0 = time.monotonic()
    view = ChannelsView(output, start=labels[0], end=labels[1], level=level, cpus=available_cpus(),
                        endpoints_from_smiles=n_smiles if guesses else 0)
    error = early = None
    helper = None
    if stream:
        from mepd import stream_view

        helper = stream_view.start(output, "channels", title=f"{labels[0]} → {labels[1]}", level=level,
                                   ends=(start_node, end_node))
        typer.echo(f"Live view: {output.resolve() / 'stream.html'}")
    try:
        with view:
            _echo_run_inputs_summary(run_inputs)       # into mepd.log
            try:
                run_channels(start_node, end_node, run_inputs, options, output,
                                     endpoints_are_guesses=guesses)
            except ChannelSearchError as exc:
                error = str(exc)
            except Exception as exc:     # a bug, not a finding: the traceback goes into mepd.log, one line here
                import traceback

                traceback.print_exc()
                error = f"failed: {type(exc).__name__}: {exc}"
            result = None
            early = options.pools_only or options.conformers_only    # stopped before any path search
            if error is None and not early:
                try:
                    result = mepd.read_channels(output)
                except Exception as exc:
                    error = f"could not read the results ({type(exc).__name__}: {exc})"
            if early:
                view.skip("pairs")
            view.search_done(result, error)
            summary = None
            if result is not None:
                def make(report=None):
                    s = build_summary(output, start=labels[0], end=labels[1], level=level,
                                      wall_s=time.monotonic() - t0, report=report)
                    write_summary(output, s)
                    return s

                summary = make()
                if importlib.util.find_spec("mepd.channels_report") is not None:
                    def report(progress):
                        from mepd.channels_report import write_report

                        fp = write_report(output, progress=progress)
                        return fp.name
                    view.stage("report", report)
                summary = make(output / "report.html")
            view.close_stages()
            if summary is not None:
                view.print_summary(summary)
            elif early:
                view._out(f"\nStopped after the conformers (--pools-only / --conformers-only): {output}/conformers/")
            else:
                view._out(f"\n{error}\nThe full log is in {output}/mepd.log.")
    except InputsError as exc:
        raise typer.BadParameter(str(exc))
    except KeyboardInterrupt:
        typer.echo(f"\nStopped. Rerun the same command to continue where it stopped (results in {output}/).",
                   err=True)
        raise typer.Exit(code=130)
    finally:
        if helper is not None:
            from mepd import stream_view

            stream_view.stop(helper)
    if error is not None:
        raise typer.Exit(code=1)

