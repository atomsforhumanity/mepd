from __future__ import annotations
import shutil
from mepd.program_args import ProgramArgs
from types import SimpleNamespace
from dataclasses import dataclass, field
from dataclasses import is_dataclass, asdict

from mepd.optimizers.vpo import VelocityProjectedOptimizer
from mepd.optimizers.cg import ConjugateGradient
from mepd.optimizers.lbfgs import LBFGS
from mepd.optimizers.adam import AdamOptimizer
from mepd.optimizers.amg import AdaptiveMomentumGradient
from mepd.optimizers.fire import FIREOptimizer
from mepd.optimizers.sgd import SGDOptimizer
from mepd.optimizers.gd import DeterministicGradientDescentOptimizer
import tomli
import tomli_w
from pathlib import Path
import warnings



def _import_ase_calculator(path: str):
    """The ASE calculator class or factory named by a short name ("mace-off",
    "tblite", "emt", ...; see mepd/engines/ase_calculators.py) or by
    "package.module:ClassName"."""
    from mepd.engines.ase_calculators import load_calculator

    return load_calculator(path)


# The path method a profile gets when it names none: FSM-TS is the cheapest at
# about GSM's quality (path-method benchmark, 20 KAIST reactions).
DEFAULT_PATH_METHOD = "FSM-TS"


def _normalized_path_method(path_min_method: str) -> str:
    method = str(path_min_method or "").strip().upper().replace("_", "-")
    aliases = {
        "NEBDLF": "NEB-DLF",
        "DLFNEB": "NEB-DLF",
        "DLFIND": "NEB-DLF",
        "DL-FIND": "NEB-DLF",
        "GEOMETRIC": "GEOMETRIC-NEB",
        "GEOMETRICNEB": "GEOMETRIC-NEB",
        "FSM": "FNEB",  # freezing string method
        "FSMTS": "FSM-TS",  # FSM, TS opt + pseudo-IRC check, GSM/NEB fallback
        "FNEB-TS": "FSM-TS",
        "FNEBTS": "FSM-TS",
        "MODELTS": "MODEL-TS",  # a generative model's TS guess, then FSM-TS's TS + pseudo-IRC check
        "GENERATE": "MODEL-TS",
        "MLP-GI": "MLPGI",
        "SEGSM": "SE-GSM",
        "SSM": "SE-GSM",
        "GI": "MLPGI",
    }
    return aliases.get(method, method)


def fneb_defaults() -> dict:
    """The freezing string method's [path_min_inputs] defaults (FNEB, and FSM-TS's FSM stage)."""
    return {
        "max_min_iter": 100,
        "max_grow_iter": 20,
        "verbosity": 1,
        "skip_identical_graphs": True,
        "disregard_stereochem": False,
        "do_elem_step_checks": True,
        "grad_tol": 0.05,  # Hartree/Bohr,
        "barrier_thre": 5,  # kcal/mol,
        "tangent": 'geodesic',
        "tangent_alpha": 1.0,  # mixing coefficient for tangents,
        "use_xtb_grow": False,
        "distance_metric": "GEODESIC",
        "min_images": 10,
        "todd_way": True,
        "dist_err": 0.1,
        "phi": 0.5,
        "drstep": 0.1,
    }


def _resolve_ase_omol25_model_settings(
    path_min_inputs: object | None,
    program_kwds: object | None,
) -> tuple[str, str]:
    """Resolve FAIR-Chem model settings for ASE OMol25 from user-provided inputs."""
    model_path = None
    device = None

    for source in (program_kwds, path_min_inputs):
        payload = _serialize_input_value(source)
        if not isinstance(payload, dict):
            continue

        if model_path is None:
            model_path = payload.get("model_path")
        if device is None:
            device = payload.get("device")

        model_payload = payload.get("model")
        if isinstance(model_payload, dict):
            if model_path is None:
                model_path = (
                    model_payload.get("model_path")
                    or model_payload.get("path")
                )
            if device is None:
                device = model_payload.get("device")

    return (
        str(model_path or ""),
        str(device or "cuda"),
    )


def _serialize_input_value(value):
    if value is None:
        return None
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, SimpleNamespace):
        return dict(value.__dict__)
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "__dict__"):
        return dict(value.__dict__)
    return value


def _toml_safe(value):
    if isinstance(value, dict):
        safe = {}
        for key, item in value.items():
            if item is None:
                continue
            safe[key] = _toml_safe(item)
        return safe
    if isinstance(value, (list, tuple)):
        return [_toml_safe(item) for item in value if item is not None]
    if isinstance(value, Path):
        return str(value)
    return value


@dataclass
class PathMinInputs:
    keywords: dict = field(default_factory=dict)


@dataclass
class NEBInputs:
    """
    Object containing inputs relating to NEB convergence.
    `tol`: tolerace for optimizations (Hartrees)

    `climb`: whether to use climbing image NEB

    `en_thre`: energy difference threshold. (default: tol/450)

    `rms_grad_thre`: RMS of perpendicular gradient threhsold (default: tol)

    `max_rms_grad_thre`: maximum(RMS) of perpedicular gradients threshold (default: tol*2.5)

    `ts_grad_thre`= infinity norm of TS node threshold (default: tol*2.5)

    `ts_spring_thre`= infinity norm of spring forces of triplet around TS node (default: tol * 1.5),

    `skip_identical_graphs`: whether to skip minimizations where endpoints have identical graphs

    `disregard_stereochem`: whether connectivity comparisons ignore the
        stereochemical SMILES equality check after graph isomorphism succeeds

    `early_stop_force_thre`: threshold used for early elementary-step checks; both
        TS-guess |g_perp| and TS-triplet spring-force inf-norm must be below it \
        (default: 0.0 | i.e. no early stop check)

    `negative_steps_thre`: number of steps chain can oscillate until the step size is halved
        (default: 2). Synced onto `NEB.optimizer` at construction time if the optimizer
        has a same-named attribute (currently only `ConjugateGradient` does).

    `positive_steps_thre`: number of stable steps before increasing the step size
        (default: 3). Synced onto `NEB.optimizer` the same way as `negative_steps_thre`.

    `max_steps`: maximum number of NEB steps allowed (default: 1000)

    `v`: whether to be verbose (default: True)

    `preopt_with_xtb`: whether to preconverge a chain using XTB (default: False)

    `adaptive_resolution`: enable automatic insertion of images where the chain is under-resolved

    `adaptive_segment_ratio`: legacy setting retained for compatibility (no longer used to gate insertion)

    `adaptive_energy_ratio`: legacy setting retained for compatibility (no longer used to gate insertion)

    `adaptive_use_energy`: legacy setting retained for compatibility (no longer used to gate insertion)

    `adaptive_max_images`: hard cap on total images while adaptively refining the chain

    `adaptive_cooldown_steps`: minimum optimization steps between adaptive insertions

    `adaptive_plateau_window`: number of recent steps to assess whether convergence metrics have stalled,
        both for adaptive image insertion and plateau-based early exit

    `adaptive_plateau_rtol`: relative-improvement tolerance used by plateau detection
        (smaller means stricter plateau requirement)

    `plateau_exit_window`: deprecated; plateau-based early exit uses `adaptive_plateau_window`

    `plateau_exit_rtol`: deprecated; plateau-based early exit uses `adaptive_plateau_rtol`

    `validate_minima_with_hessian`: when a minima-based autosplit is proposed,
        compute Hessians for optimized split candidates and reject candidates with
        significant imaginary modes

    `hessian_minimum_frequency_cutoff`: minimum allowed frequency, in cm^-1 when
        frequencies are available, for Hessian-validated minima

    `hessian_minima_rescue_displacement`: first displacement, in bohr, applied along
        the lowest-frequency mode when attempting to rescue a Hessian-rejected
        minimum, both ways; no larger pushes are retried

    `ts_converged_stop`: stop as soon as the TS region has converged rather than
        waiting for the whole band (default: True). When the early elementary-step
        check (TS |g_perp| and TS springs below early_stop_force_thre) finds the
        chain elementary, NEB stops there; otherwise the chain counts as converged
        once the interior highest image's |g_perp| <= ts_grad_thre, springs around
        it <= ts_spring_thre and the barrier has stopped moving: <= barrier_thre since
        the last step and <= ts_converged_window_thre over the last
        ts_converged_window steps.
    `ts_converged_window`: steps over which the barrier must have stopped moving
        before the TS-region stop (default: 15; 0 = only the last step).
    `ts_converged_window_thre`: largest barrier change over that window, kcal/mol
        (default: 0.5).
    `recursive_same_pair_split_limit`: during recursive autosplitting, if a branch
        repeats the exact same (start, end) endpoint pair this many times in a row
        with no new chemistry found (a genuinely unproductive loop -- a split that
        DOES discover a new molecule/conformer is never cut off by this), stop
        splitting that branch further rather than recursing forever. For floppy
        systems that legitimately need more attempts before finding a real
        intermediate, raise this (default: 5).
    `recursive_cycle_revisits`: how many times a branch may come back to an
        endpoint pair it is already inside (a search matching one of its
        ancestors, either direction, within node_rms_thre / node_ene_thre)
        before that search is kept as an unresolved "cycle" leaf instead of
        being split again. Revisits are not pure waste -- a sub-search
        inherits the path segment between its minima, so the same endpoints
        can lead to a different TS -- so this is a safety net against
        unbounded cycles, not a speed-up. There is no depth limit. Default 5:
        the smallest value that, replayed on the 860 Reaction-QM split trees,
        cuts no reaction's lowest channel (4% of searches avoided; at 4,
        rxn_747's only channel sat below a cut).
    `direct_only`: during recursive autosplitting, run only the pieces of a
        split with at least one end at a queried species (the root search's
        endpoints, in any conformer or stereo variant); a piece between two
        other species is not run. A -> B splitting into A -> C, C -> D,
        D -> A', A' -> B runs A -> C, D -> A' and A' -> B, not C -> D.
        Default False.
    Network-aware pruning (mepd/network_aware.py), off unless one of the
    first two is set:
    `barrier_cutoff_kcal`: don't search a piece of a split, or TS-optimize a
        step, whose route from the start must climb more than this out of a
        well (kcal/mol, energies relative to one floor for the whole search).
    `cutoff_temperature` (K) with `cutoff_time_s` (default one day) and
        `cutoff_margin_kcal` (default 10, for the method's error): the
        cutoff is the barrier with that half-life at that temperature plus
        the margin, so a hotter or longer reaction explores more.
    `network_floor_hartree`: the floor; default the root search's start
        (set for follow-up searches that continue a network).
    """

    climb: bool = True
    en_thre: float = None
    rms_grad_thre: float = None
    max_rms_grad_thre: float = None
    skip_identical_graphs: bool = True
    disable_molecular_graphs: bool = False
    disregard_stereochem: bool = False

    ts_grad_thre: float = None
    ts_spring_thre: float = None
    barrier_thre: float = .1  # kcal/mol

    early_stop_force_thre: float = 0.01

    negative_steps_thre: int = 2
    positive_steps_thre: int = 3
    use_geodesic_tangent: bool = False
    do_elem_step_checks: bool = True
    adaptive_resolution: bool = False
    adaptive_segment_ratio: float = 2.0
    adaptive_energy_ratio: float = 2.0
    adaptive_use_energy: bool = True
    adaptive_max_images: int = 20
    adaptive_cooldown_steps: int = 10
    adaptive_plateau_window: int = 500
    adaptive_plateau_rtol: float = 0.01
    plateau_exit_window: int = 50
    plateau_exit_rtol: float = 0.05
    validate_minima_with_hessian: bool = False
    hessian_minimum_frequency_cutoff: float = -20.0
    hessian_minima_rescue_displacement: float = 0.3
    recursive_same_pair_split_limit: int = 5
    recursive_cycle_revisits: int = 5
    direct_only: bool = False
    barrier_cutoff_kcal: Optional[float] = None
    cutoff_temperature: Optional[float] = None
    cutoff_time_s: float = 86400.0
    cutoff_margin_kcal: float = 10.0
    network_floor_hartree: Optional[float] = None
    ts_converged_stop: bool = True
    ts_converged_window: int = 15
    ts_converged_window_thre: float = 0.5  # kcal/mol

    max_steps: float = 2000

    v: bool = False

    def __post_init__(self):

        if self.en_thre is None:
            self.en_thre = 1e-4

        if self.rms_grad_thre is None:
            self.rms_grad_thre = 0.005

        if self.ts_grad_thre is None:
            self.ts_grad_thre = 0.005

        if self.ts_spring_thre is None:
            self.ts_spring_thre = 0.005

        if self.max_rms_grad_thre is None:
            self.max_rms_grad_thre = 0.01

    def copy(self) -> NEBInputs:
        return NEBInputs(**self.__dict__)


@dataclass
class ChainInputs:
    """
    Object containing parameters relevant to chain.
    `k`: maximum spring constant.
    `delta_k`: parameter to use for calculating energy weighted spring constants
            see: https://pubs.acs.org/doi/full/10.1021/acs.jctc.1c00462

    `node_class`: type of node to use
    `do_parallel`: whether engines that support it (g-xTB) compute a chain's
        images concurrently; False forces one at a time (the engine's own
        `n_parallel` sets how many otherwise)
    `interpolation`: how initial paths (and recursive sub-paths) are built:
        "geodesic" (default), "linear", "lst" (linear synchronous transit) or
        "idpp" (image-dependent pair potential); see mepd/interpolation.py

    `node_freezing`: whether to freeze nodes in NEB convergence
    `fraction_freeze`: multiplier applied to convergence thresholds when deciding
                       whether an individual node can be frozen
    `node_conf_en_thre`: float = threshold for energy difference (kcal/mol) of geometries
                            for identifying identical conformers

    `tc_model_method`: 'method' parameter for electronic structure calculations
    `tc_model_basis`: 'method' parameter for electronic structure calculations
    `tc_kwds`: keyword arguments for electronic structure calculations
    """

    k: float = 0.1
    delta_k: float = 0.09

    do_parallel: bool = True
    interpolation: str = "geodesic"

    node_freezing: bool = True
    fraction_freeze: float = 0.1

    node_rms_thre: float = 5.0  # Bohr
    node_ene_thre: float = 5.0  # kcal/mol
    frozen_atom_indices: str = ""

    def __post_init__(self):
        if isinstance(self.frozen_atom_indices, str) and len(self.frozen_atom_indices) > 0:
            self.frozen_atom_indices = [
                int(x) for x in self.frozen_atom_indices.split()]
        # Checked (and normalized) here so a typo fails when the profile is
        # read, not after the endpoints have been minimized.
        method = str(self.interpolation if self.interpolation is not None else "geodesic").strip().lower() or "geodesic"
        if method not in ("geodesic", "linear", "lst", "idpp"):
            raise ValueError(
                f"chain_inputs.interpolation must be geodesic, linear, lst or idpp, got {self.interpolation!r}.")
        self.interpolation = method
        for name in ("k", "delta_k"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"ChainInputs.{name} must be a number, got {value!r}.")
            if value < 0:
                raise ValueError(f"ChainInputs.{name} must be >= 0, got {value}.")

    def copy(self) -> ChainInputs:
        return ChainInputs(**self.__dict__)


@dataclass
class GIInputs:
    """
    Inputs for geodesic interpolation. See \
        [geodesic interpolation](https://pubs.aip.org/aip/jcp/article/150/16/164103/198363/Geodesic-interpolation-for-reaction-pathways) \
            for details.

    `nimages`: number of images to use (default: 15)

    `friction`: value for friction parameter. influences the penalty for \
        pairwise distances becoming too large. (default: 0.01)

    `nudge`: value for nudge parameter. (default: 0.1)

    `random_seed`: NumPy seed for deterministic geodesic interpolation nudges. (default: 0)

    `extra_kwds`: dictionary containing other keywords geodesic interpolation might use.

    !Protip: run multiple geodesic interpolations with high nudge values and select the path
    with the shortest length.
    """

    nimages: int = 10
    friction: float = 0.001
    nudge: float = 0.1
    random_seed: int = 0
    extra_kwds: dict = field(default_factory=dict)
    align: bool = True

    def copy(self) -> GIInputs:
        return GIInputs(**self.__dict__)


@dataclass
class TSInputs:
    """How transition states are optimized (`mepd.find_ts`) by the commands
    that do so (`channels`, `ts`, `run --use-tsopt`).

    `fmax`: converged when the largest atomic force is below this (eV/Angstrom).
    `maxiter`: optimizer steps per round. `continue_unconverged`: rounds that
    go on from where an unconverged optimization stopped (0 = give up).
    `check_frequencies`: accept only a structure with exactly one imaginary
    mode below -`imaginary_cutoff_cm` cm^-1. `exact_hessian` (g-xTB): start
    Sella from g-xTB's Hessian, renewed every `hessian_every` steps (0 = only
    at the start).
    """

    fmax: float = 0.001
    maxiter: int = 1000
    continue_unconverged: int = 1
    check_frequencies: bool = True
    imaginary_cutoff_cm: float = 10.0
    exact_hessian: bool = True
    hessian_every: int = 0

    def find_ts_keywords(self, engine=None) -> dict:
        """The keywords for `mepd.find_ts` (Hessian ones only for the g-xTB engine)."""
        kw = {"fmax": self.fmax, "maxiter": self.maxiter, "continue_unconverged": self.continue_unconverged,
              "check_frequencies": self.check_frequencies, "imaginary_cutoff_cm": self.imaginary_cutoff_cm}
        if type(engine).__name__ == "GXTBCalculator":
            kw["exact_hessian"] = self.exact_hessian
            if self.hessian_every:
                kw["hessian_every"] = self.hessian_every
        return kw


# How many of SLAPMapper's equal-minimal-cost candidate mappings (and
# relabelings of their symmetric atoms) are kept and considered: ties, not
# ranked among themselves.
MAPPING_CANDIDATE_LIMIT = 200


@dataclass
class AtomMappingInputs:
    """
    Inputs for `--atom-mapping`'s multi-candidate atom-mapping selection
    (`mepd/atom_mapping_selection.py`).

    `n_candidates`: channels --pair-from builds: the most path searches
        (default 3). Every deduped conformer builds its partner once per
        candidate mapping, at most (N_reactant + N_product) x M built pairs;
        if more, all are ranked together by the xtb peak along their
        interpolation, above the lowest reactant end among them (one shared
        floor), and the lowest are searched. Elsewhere unused: how many
        SLAPMapper candidates and symmetry relabelings are considered is
        `MAPPING_CANDIDATE_LIMIT`.

    `metric`: how the candidates (including "don't reindex") are compared;
        `mepd.atom_mapping_metrics.HELP` describes the offered ones. Default
        "snap-gi-xtb": snap's few picks (the lowest-endpoint-RMSD relabelings
        by reactant symmetry), interpolated, the one whose xtb energy profile
        peaks lowest, falling back to the shortest interpolation without
        xtb, the lowest RMSD without interpolation, and endpoint RMSD over
        every candidate without snap.

    `veto_margin`: a non-identity candidate must beat "don't reindex" by
        more than this (in the selected metric's own units) to be adopted;
        otherwise the original ordering is kept even if some candidate
        scored marginally better. Default: 0.0 (pure best-of-N, identity
        wins exact ties) -- unlike `metric`, there is no well-calibrated
        nonzero default here yet for any of the three metrics. Not used by
        "snap-gi-xtb", whose ranking is by path, not by one score.

    `recheck_on_split`: experimental. Also re-run this same selection at
        every new (reactant, product) pair MSMEP's recursive splitting
        discovers, not just the original --start/--end pair (default:
        False). Independent of --atom-mapping.

    `explore_mechanisms`: also consider up to this many mechanisms beyond
        SLAPMapper's minimal-edit ones (`mepd.atom_mapping.explore_mechanisms`):
        relays and exchanges through other molecules, found without any rule
        about which atoms may move. Each is scored like SLAPMapper's
        (snap + GI + xtb) and, in channels, searched as its own mechanism;
        those in which a molecule takes part and is regenerated are labelled
        "[catalytic: ...]". Default 0 (off).
    `explore_molecule`: a SMILES. Of the explored mechanisms, only those in
        which this molecule of the start takes part (a bond that breaks or
        forms has one of its atoms); SLAPMapper's own are always kept.
    `mapper`: which atom mapper proposes the mechanisms of a conformer pair
        (`mepd.atom_mapping.suggest_mechanism_candidates`). "slap" (default):
        SLAPMapper's equal-minimal-cost mappings. "mappa" (opt-in, needs the
        optional `mappa` package, `mepd.mappa_mapper`): MAPPA's mappings
        with at most `mappa_event_slack` bond changes more than its fewest.
    `mappa_event_slack`: mapper "mappa" only: keep mappings with up to this
        many bond changes above the fewest (default 2; 0 = the fewest only).
        Every mapping of a pair has the same parity of bond changes, so
        2 is the next level up.
    `rebuild_on_split`: experimental. "start": at every recursive split,
        each new leg's product is rebuilt in the frame of the leg's start
        (`network_expansion.build_partners`); "end": the leg's start in the
        frame of its product. Kept only when bonds and stereochemistry
        survive minimization. None (default): legs keep the endpoints found.
    """

    n_candidates: int = 3
    metric: str = "snap-gi-xtb"
    veto_margin: float = 0.0
    recheck_on_split: bool = False
    explore_mechanisms: int = 0
    explore_molecule: str = None
    # snap-gi-xtb: relax the paths of the best this many mechanisms (by raw xtb
    # peak) with their changing bonds held, and keep the lowest relaxed barrier
    # (raw interpolation peaks are mostly atoms colliding mid-path). 0 = off.
    relax_top: int = 4
    # ...a mapping with more bond changes than SLAPMapper's minimal one must
    # beat its relaxed barrier by more than this (kcal/mol), or SLAPMapper's is kept.
    relax_margin: float = 5.0
    # channels --pair-from: a built partner that breaks bonds is first minimized with the broken pairs kept at
    # least built_pair_mapping.KEEP_APART_ANGSTROM apart, then freely (--build-keep-apart). Off by default: the
    # default builds stay as they were (Jan, 2026-12-03: options, not new defaults).
    build_keep_apart: bool = False
    rebuild_on_split: str = None
    # metric "rmsd-geodesic": only candidates within this many standard
    # deviations of the lowest endpoint RMSD are scored by geodesic distance.
    rmsd_window: float = 1.0
    gi_variant_cap: int = 20   # rmsd-geodesic: GI paths for this many lowest-RMSD variants (0 = all)
    mapper: str = "slap"
    mappa_event_slack: int = 2

    def copy(self) -> AtomMappingInputs:
        return AtomMappingInputs(**self.__dict__)


@dataclass
class NetworkInputs:
    """
    Inputs for NetworkBuilder (network-completion): builds/dedupes a reaction
    network graph from a set of already-completed MSMEP results. Deliberately
    minimal -- only the fields NetworkBuilder's core dedup/graph-build path
    actually reads. The original upstream NetworkInputs also carried CREST/
    slurm/conformer-sampling settings for an HPC candidate-generation pipeline
    that isn't part of this port.

    `verbose`: whether to print progress while building the network

    `tolerate_kinks`: whether to include leaf chains with an apparent
        intermediate minimum in the network construction (if False, such
        chains are excluded rather than treated as single edges)

    `maximum_barrier_height`: only add edges with a barrier lower than this
        (kcal/mol)
    """

    verbose: bool = True
    tolerate_kinks: bool = True
    maximum_barrier_height: float = 1000.0


@dataclass
class RunInputs:
    """
    `engine_name`: the level of theory --
        "gxtb" (local g-xTB), "qccompute" / "chemcloud" (`program` +
        `program_kwds`), "mlip" (a machine-learned potential chosen by name in
        `mlip_engine_kwds.model`, e.g. "aimnet2-rxn", "orb-v3-conservative-omol",
        "uma-s-1p2p1"; a local file via `family` + `checkpoint`; `mepd models`
        lists them -- see mepd/engines/mlip.py), "fairchem" (FAIR-Chem models
        with their own `fairchem_engine_kwds`), or "ase" (any ASE calculator:
        `ase_engine_kwds.calculator = "package.module:ClassName"` with its
        keyword arguments in `ase_engine_kwds.calculator_kwds`), "xtb"
        (GFN2-/GFN1-xTB run directly, `xtb_engine_kwds.method`; takes point
        charges, so it can be the QM level in TIP3P water), "psi4", "orca"
        (ORCA's own optimizers and analytic Hessians, `orca_engine_kwds`), or
        "terachem" (a local TeraChem, `terachem_engine_kwds` method/basis/
        keywords; takes point charges too -- see mepd/engines/terachem.py).
    `solvation`: optional implicit solvent for whichever engine, e.g.
        {solvent = "water", model = "alpb", method = "auto"} -- GFN2-xTB's own
        model when the engine is GFN2-xTB, otherwise its solvation free energy
        added to the engine's energies and gradients (see mepd/solvation.py).
    `qmmm`: optional QM/MM partition (see mepd/qmmm.py): the engine above
        becomes the QM level of the atoms in `qm_atoms`, embedded in a low
        level (`mm` = "gfnff" (default), "gfn2", "gfn1", "amber" through
        OpenMM, or "terachem" for TeraChem's own QM/MM: run locally with
        engine_name = "terachem", else through ChemCloud), e.g.
        {file = "region.json"} or {reference = "system.xyz",
        qm_atoms = "0-11", qm_charge = 0, active_radius = 6.0}. Environment
        atoms outside `active_radius` (Å) of the QM region are frozen.
    `qmmm_environment`: what the QM/MM environment does along a path:
        "relaxed" (default; the moving shell relaxes with each structure),
        "cage" (all of it frozen: the path is found in its field) or
        "mean_force" (the free-energy surface of the QM region: each gradient
        the mean force over dynamics of the environment, settings in
        `mean_force` = {temperature, equilibrate_ps, sample_ps, frames};
        see mepd/engines/mean_force.py).
    `restraints`: harmonic distance restraints added to the engine, as
        [[restraints]] tables {atoms = [i, j] (0-based), distance (Å),
        force_constant (kcal/mol/Å², default 500)}; e.g. hold a C-H at 1.10 Å
        while the rest minimizes (see mepd/restraints.py). On QM/MM they may
        involve only atoms the QM region's optimizer moves.
    """

    engine_name: str = "gxtb"
    program: str = "xtb"
    chemcloud_queue: str = None
    write_qcio: bool = False
    print_stdout: bool = False
    nanoreactor_inputs: dict = None

    path_min_method: str = DEFAULT_PATH_METHOD
    path_min_inputs: dict = None

    chain_inputs: dict = None
    gi_inputs: dict = None
    ts_inputs: dict = None
    atom_mapping_inputs: dict = None

    program_kwds: ProgramArgs = None
    ase_engine_kwds: dict = None
    gxtb_engine_kwds: dict = None
    xtb_engine_kwds: dict = None
    fairchem_engine_kwds: dict = None
    mlip_engine_kwds: dict = None
    psi4_engine_kwds: dict = None
    orca_engine_kwds: dict = None
    terachem_engine_kwds: dict = None
    geometry_optimizer_kwds: dict = None
    optimizer_kwds: dict = None
    solvation: dict = None
    qmmm: dict = None
    qmmm_environment: str = None
    mean_force: dict = None
    restraints: list = None

    def __post_init__(self):
        disable_molecular_graphs = False
        default_kwds = {}
        path_method = _normalized_path_method(self.path_min_method)

        if path_method == "NEB":
            default_kwds = NEBInputs().__dict__

        elif path_method == "FNEB":
            default_kwds = fneb_defaults()
        elif path_method == "FSM-TS":
            from mepd.pathminimizers.fsm_ts import fsm_ts_defaults

            default_kwds = fsm_ts_defaults()
        elif path_method == "MODEL-TS":
            from mepd.pathminimizers.model_ts import model_ts_defaults

            default_kwds = model_ts_defaults()
        elif path_method == "NEB-DLF":
            default_kwds = {
                "nstep": 200,
                "min_image": None,
                "min_nebk": 0.01,
                "max_nebk": None,
                "new_minimizer": "no",
                "skip_identical_graphs": True,
                "disregard_stereochem": False,
                "do_elem_step_checks": True,
                "early_stop_stage": False,
                "early_stop_loose_overrides": {},
                "collect_files": True,
                "dlfind_keywords": {},
                "v": False,
            }
        elif path_method == "GEOMETRIC-NEB":
            default_kwds = {
                "max_steps": 200,
                "rms_grad_thre": 0.02,
                "max_rms_grad_thre": 0.05,
                "skip_identical_graphs": True,
                "disregard_stereochem": False,
                "do_elem_step_checks": True,
                "batch_engine_calls": True,
                "align": True,
                "optep": False,
                "plain": 0,
                "nebk": 1.0,
                "guessk": 0.05,
                "guessw": 0.1,
                "climb": 0.5,
                "trust": 0.1,
                "tmax": 0.3,
                "tmin": 1.2e-3,
                "v": False,
            }
        elif path_method == "MLPGI":
            # 10.1021/acs.jctc.5c01221, Table 1 (see mepd/mlp_geodesic.py).
            default_kwds = {
                "mlp_model": None,      # None: the profile's engine; else a `mepd models` name
                "mlp_checkpoint": None,
                "mlp_device": None,
                "fire_stage1_iter": 200,
                "fire_stage2_iter": 500,
                "fire_grad_tol": 0.01,                  # eV/Angstrom
                "variance_penalty_weight": 0.0433641,   # eV (1 kcal/mol)
                "fire_conv_window": 20,
                "fire_conv_geolen_tol": 0.25,           # kcal/mol
                "fire_conv_erelpeak_tol": 0.25,         # kcal/mol
                "refinement_step_interval": 10,
                "refinement_dynamic_threshold_fraction": 0.1,
                "tangent_project": True,
                "climb": True,
                "alpha_climb": 0.5,
                "skip_identical_graphs": True,
                "disregard_stereochem": False,
                "do_elem_step_checks": True,
                "v": False,
            }
        elif path_method in ("GSM", "SE-GSM"):
            default_kwds = {
                "executable": None,  # falls back to $GSM_EXECUTABLE, then "gsm"
                # "molecularGSM": the compiled binary (executable); "rust": the Rust port (pip package mepd-gsm),
                # in this process, the nodes of a string iteration evaluated in one engine call
                "gsm_backend": "molecularGSM",
                "nnodes": 9,
                # Room to actually converge: at 80, strings routinely stopped
                # unconverged (gradrms 2e-3..9e-3 vs conv_tol 5e-4), and an
                # unconverged snapshot amplifies tiny input differences.
                "max_opt_iters": 500,
                "step_opt_iters": 30,
                "conv_tol": 0.0005,
                "add_node_tol": 0.1,
                "ts_final_type": 1,  # 0 = no bond breaking, 1 = bond breaking
                "scaling": 1.0,
                "ssm_dqmax": 0.8,
                "int_thresh": 2.0,
                "min_spacing": 5.0,
                "bond_fragments": 1,
                "initial_opt": 0,
                "final_opt": 150,
                "product_limit": 100.0,
                "timeout": None,
                "keep_workdirs": False,
                "seed_with_geodesic_interpolation": True,
                # On by default: GSM is stopped once a local minimum in the
                # live string has held steady for
                # `early_stop_persistence_window` consecutive updates (only
                # checked once growth has finished, and only when
                # do_elem_step_checks is also True -- see GSM._run_gsm). A
                # multistep path has no single TS to converge to, so without
                # this it runs to max_opt_iters for nothing; the stop is
                # verified by check_if_elem_step, and GSM resumes to full
                # convergence when that finds the path elementary after all.
                "early_stop_on_minima": True,
                # Counted in GSM optimization iterations (read from the
                # patched binary's per-iteration strings, never wall-clock
                # polls), and never before early_stop_min_opt_iters.
                "early_stop_persistence_window": 10,
                "early_stop_min_opt_iters": 20,
                # OpenMP threads over nodes for mepd's patched molecularGSM
                # (bit-identical results for any count); None = inherit
                # OMP_NUM_THREADS.
                "node_threads": None,
                "early_stop_minima_rtol": 0.02,
                "early_stop_minima_min_depth_kcal": 1.0,
                "do_elem_step_checks": True,
                "skip_identical_graphs": True,
                "disregard_stereochem": False,
                "validate_minima_with_hessian": False,
                "hessian_minimum_frequency_cutoff": -20.0,
                "hessian_minima_rescue_displacement": 0.3,
                "verbosity": 1,
            }
            if path_method == "SE-GSM":
                # Single-ended GSM inside MSMEP (mepd.pathminimizers.segsm.SEGSMPath): split first, remap.
                default_kwds.update({"nnodes": 30, "remap": False, "explore_mechanisms": 5, "split_drop_kcal": 0.5,
                                     "max_returns": 2, "timeout_s": 3600.0, "early_stop_on_minima": False,
                                     "descent": "irc"})

        if self.path_min_inputs is None:
            self.path_min_inputs = SimpleNamespace(**default_kwds)

        else:
            for key, val in self.path_min_inputs.items():
                default_kwds[key] = val

            self.path_min_inputs = SimpleNamespace(**default_kwds)
        disable_flag_raw = getattr(self.path_min_inputs, "disable_molecular_graphs", None)
        disable_molecular_graphs = bool(disable_flag_raw) if disable_flag_raw is not None else False
        if disable_flag_raw is not None:
            setattr(
                self.path_min_inputs,
                "disable_molecular_graphs",
                disable_molecular_graphs,
            )
        if disable_molecular_graphs and bool(
            getattr(self.path_min_inputs, "skip_identical_graphs", False)
        ):
            warnings.warn(
                "You set path_min_inputs.disable_molecular_graphs=true together with "
                "path_min_inputs.skip_identical_graphs=true. "
                "With molecular graphs disabled, skip_identical_graphs is ignored.",
                UserWarning,
                stacklevel=2,
            )
        from mepd.nodes.node import StructureNode
        StructureNode.set_global_disable_molecular_graphs(disable_molecular_graphs)

        if self.gi_inputs is None:
            self.gi_inputs = GIInputs()
        else:
            self.gi_inputs = GIInputs(**self.gi_inputs)

        if self.ts_inputs is None:
            self.ts_inputs = TSInputs()
        elif not isinstance(self.ts_inputs, TSInputs):
            self.ts_inputs = TSInputs(**self.ts_inputs)

        if self.atom_mapping_inputs is None:
            self.atom_mapping_inputs = AtomMappingInputs()
        else:
            self.atom_mapping_inputs = AtomMappingInputs(**self.atom_mapping_inputs)

        if self.program_kwds == "":
            # TOML has no native null; to_dict()/save() writes an absent
            # program_kwds as "" so it round-trips through TOML, but that
            # leaves it as the string "" (not None) after RunInputs.open().
            self.program_kwds = None

        if self.program_kwds is None:
            if self.engine_name in {"gxtb", "ase", "fairchem", "mlip", "psi4", "orca", "xtb", "terachem"}:
                # Neither engine uses the qccompute/chemcloud ProgramArgs/qcdata
                # input construct -- gxtb shells out directly, and ASEEngine
                # takes an already-constructed ase.Calculator.
                program_args = None
            elif self.program == "xtb":
                if shutil.which("crest") is not None:
                    self.program = 'crest'
                    program_args = ProgramArgs(
                        model={"method": "gfn2",
                               "basis": "gfn2"},
                        keywords={"threads": 1})
                else:
                    program_args = ProgramArgs(
                        model={"method": "GFN2xTB", "basis": "GFN2xTB"},
                        keywords={})

            elif "terachem" in self.program:
                program_args = ProgramArgs(
                    model={"method": "ub3lyp", "basis": "3-21g"},
                    keywords={})
            else:
                raise ValueError("Need to specify program arguments")

            if self.engine_name in {'chemcloud', 'qccompute'}:
                self.program_kwds = program_args
        elif self.program_kwds is not None and self.engine_name in {'chemcloud', 'qccompute'}:
            program_args = ProgramArgs(**self.program_kwds)
            self.program_kwds = program_args

        if self.nanoreactor_inputs is None:
            self.nanoreactor_inputs = {}
        else:
            self.nanoreactor_inputs = dict(self.nanoreactor_inputs)

        if self.ase_engine_kwds is None:
            self.ase_engine_kwds = {}
        else:
            self.ase_engine_kwds = dict(self.ase_engine_kwds)

        if self.gxtb_engine_kwds is None:
            self.gxtb_engine_kwds = {}
        else:
            self.gxtb_engine_kwds = dict(self.gxtb_engine_kwds)

        self.fairchem_engine_kwds = dict(self.fairchem_engine_kwds or {})
        self.mlip_engine_kwds = dict(self.mlip_engine_kwds or {})
        self.psi4_engine_kwds = dict(self.psi4_engine_kwds or {})
        self.orca_engine_kwds = dict(self.orca_engine_kwds or {})
        self.xtb_engine_kwds = dict(self.xtb_engine_kwds or {})
        self.terachem_engine_kwds = dict(self.terachem_engine_kwds or {})
        if self.engine_name == "terachem" or "terachem" in str(self.program):
            from mepd.engines.terachem import ensure_license_env

            ensure_license_env()

        if self.geometry_optimizer_kwds is None:
            self.geometry_optimizer_kwds = {}
        else:
            self.geometry_optimizer_kwds = dict(self.geometry_optimizer_kwds)

        if self.chain_inputs is None:
            self.chain_inputs = ChainInputs()

        else:
            if "friction_optimal_gi" in self.chain_inputs:
                raise ValueError(
                    "chain_inputs.friction_optimal_gi has been removed. "
                    "Set gi_inputs.friction directly instead."
                )
            chain_kwds = dict(self.chain_inputs)
            # Replaced by `interpolation`. Every older profile carries `= true`
            # (the default, i.e. geodesic): ignore that. A false one, in a
            # profile that doesn't set `interpolation` itself, would now
            # silently mean geodesic: say what to write instead.
            legacy = chain_kwds.pop("use_geodesic_interpolation", True)
            if "interpolation" not in chain_kwds and str(legacy).strip().lower() in ("false", "0", "no", "off"):
                raise ValueError(
                    "chain_inputs.use_geodesic_interpolation has been removed. "
                    'Set chain_inputs.interpolation = "linear" (or "geodesic", "idpp", "lst") instead.'
                )
            self.chain_inputs = ChainInputs(**chain_kwds)

        if self.optimizer_kwds is None:
            self.optimizer_kwds = {"name": "cg"}
        elif "name" not in self.optimizer_kwds:
            self.optimizer_kwds["name"] = "cg"

        if self.engine_name in {'chemcloud', 'qccompute'}:
            from mepd.engines.qccompute import QCComputeEngine
            eng = QCComputeEngine(program_args=self.program_kwds,
                             program=self.program,
                             compute_program=self.engine_name,
                             chemcloud_queue=self.chemcloud_queue,
                             write_qcio=self.write_qcio,
                             print_stdout=self.print_stdout,
                             geometry_optimizer_kwds=self.geometry_optimizer_kwds,
                             frozen_atom_indices=self.chain_inputs.frozen_atom_indices,
                             )
        elif self.engine_name == 'mlip':
            from mepd.addons import require_engine_addon
            from mepd.engines.mlip import build_mlip_engine

            require_engine_addon("mlip", self.mlip_engine_kwds)
            eng = build_mlip_engine(self.mlip_engine_kwds)
        elif self.engine_name == 'fairchem':
            from mepd.addons import require_engine_addon
            from mepd.engines.fairchem import FAIRChemEngine

            require_engine_addon("fairchem", self.fairchem_engine_kwds)
            eng = FAIRChemEngine(**self.fairchem_engine_kwds)
        elif self.engine_name == 'ase':
            try:
                from mepd.engines.ase import ASEEngine
            except ImportError as exc:
                from mepd.addons import pip_install

                raise ImportError(
                    f"engine_name='ase' needs ASE, which a plain install includes: {pip_install()}"
                ) from exc
            ase_kwds = dict(self.ase_engine_kwds or {})
            for key in ("geometry_optimizer", "transition_state_optimizer"):
                if key in ase_kwds:
                    ase_kwds[key] = str(ase_kwds[key])
            calculator_path = ase_kwds.pop("calculator", None)
            calculator_kwds = dict(ase_kwds.pop("calculator_kwds", None) or {})
            if calculator_path:
                eng = ASEEngine(calculator=_import_ase_calculator(calculator_path)(**calculator_kwds), **ase_kwds)
            elif self.program == 'omol25':
                from mepd.engines.fairchem import FAIRChemEngine

                model_path, model_device = _resolve_ase_omol25_model_settings(
                    self.path_min_inputs, self.program_kwds,
                )
                eng = FAIRChemEngine(
                    checkpoint=model_path or None, device=model_device, task="omol", **ase_kwds,
                )
            else:
                raise ValueError(
                    "engine_name='ase' needs ase_engine_kwds.calculator "
                    "(\"package.module:ClassName\") or program='omol25'."
                )
        elif self.engine_name == 'xtb':
            from mepd.engines.gfnff import XTBEngine

            eng = XTBEngine(**dict(self.xtb_engine_kwds or {}))
        elif self.engine_name == 'psi4':
            from mepd.engines.psi4 import Psi4Engine

            eng = Psi4Engine(**dict(self.psi4_engine_kwds or {}))
        elif self.engine_name == 'orca':
            from mepd.engines.orca import OrcaEngine

            eng = OrcaEngine(**dict(self.orca_engine_kwds or {}))
        elif self.engine_name == 'terachem':
            from mepd.engines.terachem import TeraChemEngine

            eng = TeraChemEngine(**dict(self.terachem_engine_kwds or {}))
        elif self.engine_name == 'gxtb':
            try:
                from mepd.engines.gxtb import GXTBCalculator
            except ImportError as exc:
                from mepd.addons import pip_install

                raise ImportError(
                    f"engine_name='gxtb' needs ASE and tblite, which a plain install includes: {pip_install()}"
                ) from exc
            eng = GXTBCalculator(**dict(self.gxtb_engine_kwds or {}))
        else:
            raise ValueError(f"Unsupported engine: {self.engine_name}")

        setattr(eng, "disable_molecular_graphs", disable_molecular_graphs)
        if hasattr(eng, "n_parallel") and not getattr(self.chain_inputs, "do_parallel", True):
            eng.n_parallel = 1
        if self.solvation:
            from mepd.solvation import solvate_engine

            self.solvation = dict(self.solvation)
            eng = solvate_engine(eng, self.solvation)
            setattr(eng, "disable_molecular_graphs", disable_molecular_graphs)
        eng = self._embed_and_freeze(eng)
        setattr(eng, "disable_molecular_graphs", disable_molecular_graphs)
        self.engine = eng
        optimizer_kwds = dict(self.optimizer_kwds)
        optimizer_name = optimizer_kwds.pop("name").lower()
        optimizer_map = {
            "cg": ConjugateGradient,
            "conjugate_gradient": ConjugateGradient,
            "vpo": VelocityProjectedOptimizer,
            "velocity_projected": VelocityProjectedOptimizer,
            "lbfgs": LBFGS,
            "adam": AdamOptimizer,
            "sgd": SGDOptimizer,
            "stochastic_gradient_descent": SGDOptimizer,
            "gd": DeterministicGradientDescentOptimizer,
            "gradient_descent": DeterministicGradientDescentOptimizer,
            "deterministic_gradient_descent": DeterministicGradientDescentOptimizer,
            "amg": AdaptiveMomentumGradient,
            "adaptive_momentum": AdaptiveMomentumGradient,
            "fire": FIREOptimizer,
        }
        if optimizer_name not in optimizer_map:
            available = ", ".join(sorted(set(optimizer_map.keys())))
            raise ValueError(f"Unsupported optimizer '{optimizer_name}'. Supported values: {available}")
        self.optimizer = optimizer_map[optimizer_name](**optimizer_kwds)

    def _embed_and_freeze(self, eng):
        """QM/MM embedding ([qmmm]) and frozen atoms (chain_inputs.
        frozen_atom_indices, plus a QM/MM region's frozen environment)."""
        from mepd.nodes.node import StructureNode

        from mepd.interpolation import set_global_frozen_atoms

        frozen = [int(i) for i in (self.chain_inputs.frozen_atom_indices or [])]
        StructureNode.set_global_graph_atoms(None)
        set_global_frozen_atoms(frozen)
        if self.qmmm:
            from mepd.engines.frozen import FrozenAtomsEngine
            from mepd.qmmm import region_from_inputs

            self.qmmm = dict(self.qmmm)
            region = region_from_inputs(self.qmmm)
            from mepd.errors import InputsError
            from mepd.qmmm import embedding_problem

            problem = embedding_problem(region.embedding, self.engine_name)
            if problem and region.mm != "terachem":
                raise InputsError(problem)
            if self.solvation:
                raise ValueError("[qmmm] and [solvation] cannot be combined: put explicit solvent in the MM region.")
            if region.mm == "terachem":
                from mepd.engines.terachem_qmmm import TeraChemQMMMEngine

                local = self.engine_name == "terachem"
                eng = TeraChemQMMMEngine.from_region(
                    region, program_args=self.terachem_engine_kwds if local else self.program_kwds,
                    compute_program="local" if local else self.engine_name
                    if self.engine_name in ("qccompute", "chemcloud") else "chemcloud",
                    chemcloud_queue=self.chemcloud_queue)
            else:
                from mepd.engines.qmmm import QMMMEngine

                eng = QMMMEngine(base=eng, region=region, base_dir=self.qmmm.get("base_dir"),
                                 restraints=self._qmmm_restraints(region),
                                 gfnff_backend=self.qmmm.get("gfnff_backend"))
            if self.restraints and region.mm == "terachem":
                raise InputsError("restraints are not available with TeraChem's own QM/MM (mm = \"terachem\")")
            environment = str(self.qmmm_environment or "relaxed").lower().replace("-", "_")
            if environment not in ("relaxed", "cage", "mean_force"):
                raise InputsError(f"qmmm_environment must be relaxed, cage or mean_force, not {self.qmmm_environment!r}")
            if environment == "relaxed":
                frozen = sorted(set(frozen) | set(region.frozen_atoms))
            else:
                # Only the QM region moves in the path (with mean_force also the
                # MM atoms its cut bonds reach: the solute of the free energy).
                moving = set(region.qm_atoms)
                if environment == "mean_force":
                    from mepd.engines.mean_force import MeanForceEngine

                    settings = dict(self.mean_force or {})
                    eng = MeanForceEngine(base=eng, **settings)
                    moving = set(eng.solute)
                frozen = sorted(set(frozen) | (set(range(region.natoms)) - moving))
            self.chain_inputs.frozen_atom_indices = frozen
            if self.chain_inputs.node_ene_thre == ChainInputs.node_ene_thre:
                # A minimum's QM/MM energy depends on how its environment
                # relaxed (solvent rearranges): two minima of the same QM
                # species differ by several kcal/mol, so the energy test would
                # split every path on a solvent rearrangement. Species are
                # told apart by the QM region's graph and geometry instead
                # (unless node_ene_thre was set to something else).
                self.chain_inputs.node_ene_thre = 1e9
            StructureNode.set_global_graph_atoms(region.qm_atoms, region.natoms)
            set_global_frozen_atoms(frozen, region.natoms)
            return FrozenAtomsEngine(base=eng, frozen=frozen, hessian_atoms=list(region.qm_atoms))
        if self.restraints:
            from mepd.restraints import RestrainedEngine

            eng = RestrainedEngine(base=eng, restraints=self.restraints)
        if frozen and self.engine_name not in ("qccompute", "chemcloud"):   # TeraChem freezes natively
            from mepd.engines.frozen import FrozenAtomsEngine

            return FrozenAtomsEngine(base=eng, frozen=frozen)
        return eng

    def _qmmm_restraints(self, region) -> list:
        """The restraints, checked against the region: only atoms the QM
        region's optimizer moves (QM atoms and link partners), since the
        environment relaxes on its own surface without them."""
        from mepd.errors import InputsError
        from mepd.restraints import parse_restraints

        restraints = parse_restraints(self.restraints)
        movable = set(region.qm_atoms) | {m for _, m in region.links}
        for r in restraints:
            outside = [a for a in (r.i, r.j) if a not in movable]
            if outside:
                raise InputsError(f"restraint on atoms {r.i}, {r.j}: atom(s) {', '.join(map(str, outside))} are not "
                                  "QM atoms (or link partners); on QM/MM, restraints act on the QM region only")
        return restraints

    @classmethod
    def open(cls, fp):

        fp = Path(fp)
        with open(fp, 'rb') as f:
            data = tomli.load(f)
        if isinstance(data.get("qmmm"), dict):
            # Files named in [qmmm] are relative to the profile.
            q = data["qmmm"] = dict(data["qmmm"])
            for key in ("file", "reference", "prmtop", "pdb", "tcin"):
                val = q.get(key)
                if isinstance(val, str) and "\n" not in val and not Path(val).is_absolute() \
                        and (fp.parent / val).exists():
                    q[key] = str((fp.parent / val).resolve())
            q.setdefault("base_dir", str(fp.parent.resolve()))

        obj = cls(**data)
        if hasattr(obj.program_kwds, 'files') and obj.program_kwds.files is not None:
            file_keys = obj.program_kwds.files.keys()
            if "ca0" in file_keys and "cb0" in file_keys:
                obj.program_kwds.files['ca0'] = Path(
                    obj.program_kwds.files['ca0']).read_bytes()
                obj.program_kwds.files['cb0'] = Path(
                    obj.program_kwds.files['cb0']).read_bytes()

        return obj

    def to_dict(self) -> dict:
        """Serialize the config actually in effect (engine_name, program,
        path_min_inputs/chain_inputs/gi_inputs/etc.) to a plain, TOML-safe
        dict -- excludes the constructed `engine`/`optimizer` objects
        themselves. Used by both `save()` (write to a TOML file) and the
        CLI's run-settings summary (print what's actually being used).
        """
        def _toml_safe(value):
            if value is None:
                return None
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                cleaned = {}
                for sub_key, sub_val in value.items():
                    normalized = _toml_safe(sub_val)
                    if normalized is not None:
                        cleaned[sub_key] = normalized
                return cleaned
            if isinstance(value, (list, tuple)):
                return [_toml_safe(item) for item in value]
            return value

        json_dict = self.__dict__.copy()
        del json_dict['engine']
        del json_dict['optimizer']
        for key, val in json_dict.items():
            if 'input' in key:
                json_dict[key] = _serialize_input_value(val)
            elif 'program_kwds' in key:
                if val is None:
                    json_dict[key] = ""
                elif isinstance(val, dict):
                    # e.g. the gxtb engine, which never wraps program_kwds
                    # in a ProgramArgs object -- see RunInputs.__post_init__.
                    json_dict[key] = val
                else:
                    d = val.json()
                    d = d.replace("null", "None")
                    json_dict[key] = eval(d)

        return _toml_safe(json_dict)

    def save(self, fp):
        json_dict = self.to_dict()
        with open(fp, "w+") as f:
            f.write(tomli_w.dumps(json_dict))
