"""One step of the IRC-driven path search (`[path_min_inputs] step_verdict = "irc"`): for a pair of
structures, grow a string, optimize the transition state from its highest image, follow the IRC from it, minimize
both IRC ends, and say what the two ends are.

    result = run_step(start, end, engine, settings_from(run_inputs), band_split=False)

The result depends on the inputs only (the two structures, the engine, the settings, `band_split`): no route
state, no files, no threads of its own, no decision by wall time. It is plain data (`StepResult.to_dict()` goes
through JSON and back), so a store can keep it by content. The driver (mepd/splitter.py) owns everything about
the route: which pieces to search, shortcuts, limits, budgets and the tree folder.

Stages, each through mepd's public functions:
  path   geodesic interpolation of the pair (`mepd.interpolation.initial_chain`) and the freezing string method
         (`FreezingNEB`, the string stage of FSM-TS, its own step check off). No check of FSM-TS's own, no
         pseudo-IRC. With `path_method="GSM"` (the driver's fallback, see mepd/splitter.py) the string is GSM's
         instead, from the same interpolation, with GSM's settings in `settings["gsm"]`, its own step check and
         early stop off; everything after the path stage is the same.
  band   only with `band_split`: interior minima of the string (split_rules.interior_minima) are minimized
         (`mepd.minimize`, frequency check on). Those that are neither end's molecule are returned, verdict
         "band_minima", and no transition state is searched.
  ts     `mepd.find_ts` from the string's highest image at `mepd ts`'s standard (TSInputs.find_ts_keywords: one
         imaginary mode below its cutoff, checked by the engine's Hessian).
  irc    `mepd.irc(ts, engine, minimize_ends=False)` (the engine's IRC_FMAX and IRC_MAX_STEPS).
  ends   `mepd.minimize` of each IRC end (frequency check on). The stored IRC path is [minimum, IRC, minimum],
         the chain `mepd.irc(ts, engine)` returns, so a follow-up that would run that call can take it instead.

Each minimized end is labelled against this pair alone, by `mepd.compare.same_molecule` (bond graph and
stereochemistry, conformers alike): "A" (the start's molecule), "B" (the end's) or "new". Verdict:
  elementary    one end A, the other B
  split         A + new, B + new, or two new ends that are different molecules
  unconnected   both ends A, both B, or two new ends of one molecule (for a pair whose start and end are one
                molecule both ends read "A": an identity reaction is not told apart here)
  band_minima   see above
  failed        a stage raised, with `stage` (path, ts, irc, ends) and `reason`. An end whose minimization or
                frequency check fails is "ends", whatever its label, as `mepd.irc` fails today; what was
                computed up to there (the transition state, the IRC, both ends as far as they got, their
                labels) stays on the result.
"""
from __future__ import annotations

import dataclasses
import functools
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np

from mepd.split_rules import band_split_points, interior_minima

VERDICTS = ("elementary", "split", "band_minima", "unconnected", "failed")
STAGES = ("path", "band", "ts", "irc", "ends")
_PATH_KEYS = ("max_min_iter", "max_grow_iter", "verbosity", "grad_tol", "barrier_thre", "tangent", "tangent_alpha",
              "use_xtb_grow", "distance_metric", "min_images", "todd_way", "dist_err", "phi", "drstep",
              "grow_interpolation")


@dataclass(frozen=True)
class StepResult:
    """What one step found. Structures are {"symbols", "geometry" (bohr), "charge", "multiplicity"} in the atom
    order given; energies are Hartree; frequencies cm^-1.

    path         {"structures", "energies"}: the final string
    ts           {"structure", "energy", "converged", "n_imaginary" (below find_ts's cutoff), "imaginary_cm",
                 "lowest_cm"}; with a failed "ts" stage, what the optimization ended on when it converged to
                 something that is not a transition state
    irc          {"path": {"structures", "energies"} (the IRC alone, one end to the other), "converged",
                 "ts_index", "ends": [{"structure", "energy", "minimized", "frequency_check" (True, False or
                 None when not reached), "lowest_cm", "label", "problem"} x 2], "ends_same_molecule"}
    band_minima  [{"image", "structure", "energy"}] in path order
    counts       per stage {"gradients", "hessians", "hessians_cached"}: the axtb engine's own tally of its calls in
                 this process (calls in forked children are not seen; the step minimizes one structure per
                 call, so it has none), read before and after each stage; a Hessian by finite differences shows
                 as its gradients; optimizer iterations are not recorded. `wall_s` per stage is a record only
    """
    verdict: str
    stage: Optional[str] = None
    reason: Optional[str] = None
    path: Optional[dict] = None
    ts: Optional[dict] = None
    irc: Optional[dict] = None
    band_minima: Optional[list] = None
    counts: Optional[dict] = None
    wall_s: dict = field(default_factory=dict)
    band_split: bool = False
    settings: dict = field(default_factory=dict)
    numerics_epoch: str = ""
    ts_starts: Optional[dict] = None           # the TS search's starts: {"n", "chosen_image", "candidates": [...]}
    path_method: str = "FSM"                  # the string: "FSM", "geodesic" (the interpolation alone), or "GSM" (fallback)
    fallback_reason: Optional[str] = None     # set by the driver on a fallback step: why the FSM step was not used
    fallback_case: Optional[str] = None       # its case code (splitter.fallback_case)
    other_attempt: Optional[dict] = None      # set by the driver after a fallback: the attempt not kept, to_dict()

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "StepResult":
        return cls(**{f.name: data[f.name] for f in dataclasses.fields(cls) if f.name in data})

    @property
    def labels(self) -> Optional[tuple]:
        return tuple(e.get("label") for e in self.irc["ends"]) if self.irc and self.irc.get("ends") else None


# ---------------------------------------------------------------- plain data
def plain_structure(node) -> dict:
    s = node.structure
    return {"symbols": [str(x) for x in s.symbols], "geometry": np.asarray(s.geometry, dtype=float).tolist(),
            "charge": int(s.charge), "multiplicity": int(s.multiplicity)}


def structure_node(data: dict):
    """A StructureNode of a plain structure (no energy on it)."""
    from qcdata import Structure

    from mepd.nodes.node import StructureNode

    return StructureNode(structure=Structure(symbols=list(data["symbols"]), geometry=np.asarray(data["geometry"], dtype=float),
                                             charge=int(data["charge"]), multiplicity=int(data["multiplicity"])))


def fallback_method(pmi) -> Optional[str]:
    """"GSM" when the profile's FSM-TS fallback is GSM (FSM-TS's `fallback` key, default "GSM"), None for
    "none"; anything else is refused by splitter.check_profile."""
    from mepd.pathminimizers.fsm_ts import fsm_ts_defaults

    method = str(getattr(pmi, "fallback", fsm_ts_defaults()["fallback"]) or "none").upper()
    return None if method in ("NONE", "FALSE", "OFF", "") else method


def neb_settings(pmi) -> dict:
    """The fallback NEB's settings: mepd's NEB (NEBInputs) defaults, then the profile's `neb_inputs`."""
    from mepd.inputs import NEBInputs

    return {**NEBInputs().__dict__, **dict(getattr(pmi, "neb_inputs", None) or {})}


# team42's portable NEB (mepd/pathminimizers/neb_core.py), their final band (team42/combine d9a5a19): FIRE 2.0
# with a per-image step cap, rigid-motion-free tangent, DyNEB freezing, climbing image switched on during the run.
NEB_CORE_SETTINGS = {"optimizer": "fire", "rigid_tangent": True, "freeze": "dyneb", "climb": "during"}


def neb_core_band(chain, engine, chain_inputs) -> tuple:
    """The NEB step's string from neb_core (`neb_inputs = { core = true }`): `chain` (the interpolation) relaxed
    with NEB_CORE_SETTINGS and the chain's spring constants, every image's energy and gradient through the
    engine. Returns (the band as a Chain of the evaluated nodes, a record for the step's `path`). The record also
    traces the band's energy (a record only; nothing is decided by it): its highest image at the start, at any
    step and at the end (Eh), and the largest rise of one image in one step (kcal/mol)."""
    from mepd.chain import Chain
    from mepd.compare import KCAL_MOL_PER_HARTREE
    from mepd.errors import ElectronicStructureError
    from mepd.helper_functions import get_mass
    from mepd.pathminimizers import neb_core

    template = chain.nodes[0]
    nodes: dict = {}
    trace: dict = {"initial": None, "seen": None, "last": {}, "rise": 0.0}

    def evaluate(X_list, ids):
        batch = [template.update_coords(np.asarray(x, dtype=float)) for x in X_list]
        G = np.asarray(engine.compute_gradients(batch), dtype=float)
        E = np.asarray(engine.compute_energies(batch), dtype=float)   # cached by the gradient call
        nodes.update(zip(ids, batch))
        return E, G

    def progress(p):
        E = [float(e) for e in p["energies"]]
        trace["initial"] = max(E) if trace["initial"] is None else trace["initial"]
        trace["seen"] = max(E) if trace["seen"] is None else max(trace["seen"], max(E))
        for i, e in zip(p["ids"], E):
            if i in trace["last"]:
                trace["rise"] = max(trace["rise"], e - trace["last"][i])
            trace["last"][i] = e

    X0 = np.array([np.asarray(n.coords, dtype=float) for n in chain.nodes])
    settings = neb_core.NEBSettings(**NEB_CORE_SETTINGS, k=float(chain_inputs.k), delta_k=float(chain_inputs.delta_k))
    res = neb_core.run(X0, list(range(len(X0))), evaluate, settings, masses=np.array([get_mass(s) for s in template.symbols]),
                       progress=progress, retry_on=(ElectronicStructureError,))
    band = [nodes[i] for i in res.ids]
    assert all(np.allclose(n.coords, x) for n, x in zip(band, res.X)), "neb_core: band and evaluated images differ"
    converged = res.reason in ("converged", "ts_region")
    info = {"neb_converged": converged, "neb_steps": int(res.steps["band"] + res.steps["climb"]),
            "neb_core": {"reason": res.reason, "steps": dict(res.steps), "evaluations": dict(res.evaluations),
                         "climb_image": None if res.climb_id is None else res.ids.index(res.climb_id),
                         "n_images": len(X0), "band_max_initial_eh": trace["initial"], "band_max_seen_eh": trace["seen"],
                         "band_max_final_eh": float(np.max(res.E)),
                         "max_image_rise_kcal": float(trace["rise"] * KCAL_MOL_PER_HARTREE)}}
    if not converged:
        info["neb_stop"] = str(res.reason)
    return Chain.model_validate({"nodes": band, "parameters": chain_inputs}), info


def gsm_settings(pmi) -> dict:
    """The fallback GSM's settings: GSM's own defaults, then the profile's `gsm_inputs` (as FSM-TS's fallback)."""
    from mepd.inputs import RunInputs

    own = dict(vars(RunInputs(path_min_method="GSM").path_min_inputs))
    return {**own, **dict(getattr(pmi, "gsm_inputs", None) or {})}


def settings_from(run_inputs) -> dict:
    """The step's settings, as plain data, from a profile (RunInputs)."""
    pmi = run_inputs.path_min_inputs
    method = fallback_method(pmi)
    fallback = {"gsm": gsm_settings(pmi)} if method == "GSM" else {"neb": neb_settings(pmi)} if method == "NEB" else {}
    return {**fallback,
        "path": {k: getattr(pmi, k) for k in _PATH_KEYS if hasattr(pmi, k)},
        "chain": dataclasses.asdict(run_inputs.chain_inputs),
        "gi": dataclasses.asdict(run_inputs.gi_inputs),
        "optimizer": dict(run_inputs.optimizer_kwds or {}),
        "ts": dataclasses.asdict(run_inputs.ts_inputs),
        "band_min_drop_kcal": float(getattr(pmi, "band_min_drop_kcal", 0.5)),
    }


@functools.lru_cache(maxsize=1)
def _epoch() -> str:
    from mepd.numerics import numerics_epoch

    return numerics_epoch("irc_step")


def _err(exc: BaseException) -> str:
    cause = exc.__cause__ or exc
    return f"{type(cause).__name__}: {cause}"[:500]


def _tally() -> Optional[dict]:
    """The engine's own count of its calls in this process, when it keeps one (None otherwise)."""
    try:
        from mepd.engines import axtb_backend
    except Exception:
        return None
    counts = getattr(axtb_backend, "call_counts", None)
    return counts() if callable(counts) else None


class _Stages:
    """Counts and wall seconds per stage (a record; nothing is decided by them)."""

    def __init__(self):
        self.counts: Optional[dict] = {} if _tally() is not None else None
        self.wall: dict = {}

    def run(self, stage: str, fn):
        before, t0 = _tally(), time.time()
        try:
            return fn()
        finally:
            self.wall[stage] = round(self.wall.get(stage, 0.0) + time.time() - t0, 3)
            after = _tally()
            if self.counts is not None and before is not None and after is not None:
                got = self.counts.setdefault(stage, {})
                for k in after:
                    got[k] = got.get(k, 0) + after[k] - before.get(k, 0)


def _frequency_summary(freqs, cutoff_cm: float) -> dict:
    if freqs is None:
        return {"n_imaginary": None, "imaginary_cm": None, "lowest_cm": None}
    return {"n_imaginary": int(freqs.n_imaginary(cutoff_cm)), "imaginary_cm": [float(x) for x in freqs.imaginary(cutoff_cm)],
            "lowest_cm": freqs.lowest(3)}


# ---------------------------------------------------------------- the step
def run_step(start, end, engine, settings: dict, *, band_split: bool = False, path_method: str = "FSM",
             species=None, end_smiles: tuple = (None, None)) -> StepResult:
    """One step for the pair (`start`, `end`: StructureNodes in the same atom order). See the module docstring.
    `path_method`: "FSM" (the freezing string), "geodesic" (the interpolation itself, no optimization: the string
    the other methods start from; `[path_min_inputs] step_string = "geodesic"`) or "GSM" (with `settings["gsm"]`).
    `species`: a mepd.species_paper.PaperTest (`species_test = "paper"`) labels the ends with the paper's species
    test instead of same_molecule; `end_smiles`: the dataset's SMILES of the start's and the end's side when the
    piece end is the search's --start / --end species (the convention reads it), else None."""
    from mepd.chain import Chain
    from mepd.compare import same_molecule
    from mepd.compute import IMAGINARY_CUTOFF_CM, energies, find_ts, irc, minimize
    from mepd.errors import WrongStationaryPointError
    from mepd.inputs import ChainInputs, GIInputs, TSInputs
    from mepd.interpolation import initial_chain
    from mepd.irc_ends import classify_irc_end
    from mepd.msmep import MSMEP
    from mepd.pathminimizers.fneb import FreezingNEB

    if path_method not in ("FSM", "GSM", "NEB", "geodesic"):
        raise ValueError(f"path_method must be FSM, geodesic, GSM or NEB, not {path_method!r}")
    stages = _Stages()
    out: dict[str, Any] = {"band_split": bool(band_split), "settings": settings, "path_method": path_method}
    path_info: dict = {}

    def done(verdict, stage=None, reason=None) -> StepResult:
        return StepResult(verdict=verdict, stage=stage, reason=reason, counts=stages.counts, wall_s=stages.wall,
                          numerics_epoch=_epoch(), **out)

    def energy(node) -> float:
        return float(energies(node, engine)[0])

    if species is None:
        same = lambda node, ref: bool(same_molecule(node, ref))  # noqa: E731
        bonded = _same_atoms_bonded
        identity = is_identity_pair(start, end)
    else:   # the paper's test: `ref` plays the listed endpoint, with its side's SMILES at the search's ends
        smiles_of = {id(start): end_smiles[0], id(end): end_smiles[1]}

        def same(node, ref) -> bool:
            if node is start or node is end:   # a key compared the other way round (band minima)
                node, ref = ref, node
            return species.same(ref, node, smiles=smiles_of.get(id(ref)))
        bonded = species.same_atoms_bonded
        identity = species.identity(start, end)

    def as_end(node, ref) -> bool:
        """`node` is the piece end `ref`: the same molecule; for an identity piece (team47 A1) also the same
        atoms bonded, which tells its start from its end."""
        return same(node, ref) and (not identity or bonded(node, ref))

    def label(node) -> str:
        return "A" if as_end(node, start) else "B" if as_end(node, end) else "new"

    def undetermined(node) -> bool:
        """The bond graph is the start's or the end's but the stereochemistry could not be compared (so
        same_molecule reads it as another molecule). A count only."""
        from mepd.compare import compare_structures

        return any(bool(getattr(compare_structures(node, ref), "undetermined", False)) for ref in (start, end))

    # ---- path
    def grow():
        chain_inputs, gi_inputs = ChainInputs(**settings["chain"]), GIInputs(**settings["gi"])
        seed = Chain.model_validate({"nodes": [start.copy(), end.copy()], "parameters": chain_inputs})
        if path_method == "GSM":
            from mepd.pathminimizers.gsm import GSM

            gsm = GSM(initial_chain=initial_chain(seed, chain_inputs, gi_inputs), engine=engine, gi_inputs=gi_inputs,
                      parameters=SimpleNamespace(**{**settings["gsm"], "do_elem_step_checks": False,
                                                    "early_stop_on_minima": False}))
            try:
                gsm.optimize_chain()
            finally:
                path_info["gsm_converged"] = gsm.gsm_converged     # its own -TS- end, not its iteration limit
                path_info["gsm_attempts"] = [dict(a) for a in gsm.gsm_attempts]   # each run's ending (stop label)
            minimizer = gsm
        elif path_method == "NEB" and settings["neb"].get("core"):   # team42's neb_core (neb_inputs core = true)
            # `core_nimages`: the band's own image count (default the profile's gi nimages, which FSM also uses)
            band, info = neb_core_band(initial_chain(seed, chain_inputs, gi_inputs, nimages=settings["neb"].get("core_nimages")),
                                       engine, chain_inputs)
            path_info.update(info)
            minimizer = SimpleNamespace(optimized=band, chain_trajectory=[])
        elif path_method == "NEB":   # mepd's NEB (climbing image, the run's optimizer), its own step check off
            from mepd.errors import NoneConvergedException
            from mepd.neb import NEB

            optimizer = MSMEP._build_neb_optimizer(SimpleNamespace(inputs=SimpleNamespace(optimizer_kwds=settings["optimizer"])))
            neb = NEB(initial_chain=initial_chain(seed, chain_inputs, gi_inputs), engine=engine, optimizer=optimizer,
                      parameters=SimpleNamespace(**{**settings["neb"], "do_elem_step_checks": False}))
            try:
                neb.optimize_chain()
                path_info["neb_converged"] = bool(getattr(neb, "search_converged", False))
            except NoneConvergedException as exc:   # out of steps or on a plateau: its last band is the string
                path_info["neb_converged"] = False
                path_info["neb_stop"] = str(getattr(exc, "msg", "") or "").strip()[:200]
                neb.chain_trajectory = list(getattr(exc, "trajectory", None) or neb.chain_trajectory)
                neb.optimized = None
            path_info["neb_steps"] = len(neb.chain_trajectory)
            minimizer = neb
        elif path_method == "geodesic":   # the interpolated path as the string: the TS search starts from its peak
            minimizer = SimpleNamespace(optimized=initial_chain(seed, chain_inputs, gi_inputs), chain_trajectory=[])
        else:
            optimizer = MSMEP._build_neb_optimizer(SimpleNamespace(inputs=SimpleNamespace(optimizer_kwds=settings["optimizer"])))
            minimizer = FreezingNEB(initial_chain=initial_chain(seed, chain_inputs, gi_inputs), engine=engine,
                                    optimizer=optimizer, gi_inputs=gi_inputs,
                                    parameters=SimpleNamespace(**{**settings["path"], "do_elem_step_checks": False}))
            minimizer.optimize_chain()
        string = getattr(minimizer, "optimized", None) or (minimizer.chain_trajectory[-1] if minimizer.chain_trajectory else None)
        if string is None:
            raise RuntimeError("the string method returned no path")
        return string, [float(x) for x in energies(list(string.nodes), engine)]

    try:
        string, e_string = stages.run("path", grow)
    except Exception as exc:
        if path_info:
            out["path"] = dict(path_info)
        return done("failed", "path", _err(exc))
    out["path"] = {"structures": [plain_structure(n) for n in string.nodes], "energies": e_string, **path_info}
    if len(string) <= 2:
        return done("failed", "path", "the string has no image between the ends (no barrier found)")

    # ---- band minima (only when the driver may split there)
    if band_split:
        def band():
            found = []
            for i in interior_minima(e_string, float(settings.get("band_min_drop_kcal", 0.5))):
                try:
                    m = minimize(string[i], engine)
                    found.append((i, m, label(m), energy(m)))
                except Exception:
                    found.append((i, None, None, None))
            keys = [None if m is None else _Key(m, same) for _, m, _, _ in found]
            news = band_split_points(keys, _Key(start, same), _Key(end, same))
            return [{"image": int(found[k][0]), "structure": plain_structure(found[k][1]), "energy": found[k][3]}
                    for k in news]

        minima = stages.run("band", band)
        if minima:
            out["band_minima"] = minima
            return done("band_minima")

    # ---- transition state: from the string's `ts_starts` highest interior images, the lowest-energy valid TS
    ts_settings = TSInputs(**settings["ts"])
    ts_keywords = ts_settings.find_ts_keywords(engine)
    cutoff = float(ts_keywords.get("imaginary_cutoff_cm", IMAGINARY_CUTOFF_CM))
    e_path = np.asarray(string.energies, dtype=float)
    # highest first; equal energies keep the lower index first (sorted is stable), so with one start this is
    # string.get_ts_node()'s image (the first maximum)
    starts = sorted(range(1, len(e_path) - 1), key=lambda i: -e_path[i])[:max(1, int(getattr(ts_settings, "ts_starts", 1) or 1))]
    candidates, valid, first_failure = [], [], None
    for i in starts:
        rec = {"image": int(i), "outcome": None, "energy": None, "n_imaginary": None, "imaginary_cm": None,
               "reason": None}
        try:
            ts_i = stages.run("ts", lambda i=i: find_ts(string[i], engine, **ts_keywords))
            e_i = stages.run("ts", lambda: energy(ts_i))
            rec.update(outcome="valid", energy=e_i, **{k: v for k, v in _frequency_summary(
                getattr(ts_i, "frequencies", None), cutoff).items() if k in ("n_imaginary", "imaginary_cm")})
            valid.append((e_i, int(i), ts_i))
        except WrongStationaryPointError as exc:
            freq = _frequency_summary(getattr(exc, "frequencies", None), cutoff)
            rec.update(outcome="not a TS", reason=_err(exc), n_imaginary=freq["n_imaginary"], imaginary_cm=freq["imaginary_cm"])
            first_failure = first_failure or exc
        except Exception as exc:
            rec.update(outcome="failed", reason=_err(exc))
            first_failure = first_failure or exc
        candidates.append(rec)
    out["ts_starts"] = {"n": len(starts), "chosen_image": None, "candidates": candidates}
    if not valid:
        exc = first_failure
        if isinstance(exc, WrongStationaryPointError) and getattr(exc, "structure", None) is not None:   # as before
            out["ts"] = {"structure": plain_structure(exc.structure), "energy": None, "converged": True,
                         **_frequency_summary(getattr(exc, "frequencies", None), cutoff)}
        reason = _err(exc) if len(starts) == 1 else f"no valid TS from {len(starts)} starts; first: {_err(exc)}"[:500]
        return done("failed", "ts", reason)
    e_ts, chosen, ts = choose_ts(valid)
    out["ts_starts"]["chosen_image"] = chosen
    out["ts"] = {"structure": plain_structure(ts), "energy": e_ts, "converged": True,
                 **_frequency_summary(getattr(ts, "frequencies", None), cutoff)}

    # ---- IRC
    try:
        irc_res = stages.run("irc", lambda: irc(ts, engine, minimize_ends=False))
        irc_nodes = list(irc_res.path.nodes)
        # each branch's end code (qcopt's, or "sella (qcopt: ...)") and the force at its raw end, for the record
        raw_ends = [{"branch_end": getattr(c, "branch_end", None), "raw_fmax_ev_a": getattr(c, "raw_fmax_ev_a", None)}
                    for c in (irc_res.end_checks or (None, None))]
        e_irc = stages.run("irc", lambda: [float(x) for x in energies(irc_nodes, engine)])
    except Exception as exc:
        return done("failed", "irc", _err(exc))
    out["irc"] = {"path": {"structures": [plain_structure(n) for n in irc_nodes], "energies": e_irc},
                  "converged": True, "ts_index": int(np.argmax(e_irc)), "ends": [], "ends_same_molecule": None}

    # ---- ends
    def end_of(raw, branch: dict) -> tuple[dict, Any]:
        rec = {"structure": plain_structure(raw), "energy": None, "minimized": False, "frequency_check": None,
               "lowest_cm": None, "label": None, "problem": None}
        node = freqs = None
        # The end's verdict is mepd.irc's own (mepd.irc_ends.classify_irc_end): a small leftover imaginary mode
        # (soft_mode, -10 to -35 cm^-1) keeps the end, marked; a larger one or no minimum fails it.
        try:
            node = minimize(raw, engine)
            freqs = getattr(node, "frequencies", None)
            check = classify_irc_end(None if freqs is None else freqs.wavenumbers_cm, cutoff=IMAGINARY_CUTOFF_CM,
                                     escapes_tried=getattr(node, "saddle_escapes", None), **branch)
            rec.update(minimized=True, frequency_check=True)
        except WrongStationaryPointError as exc:
            node, freqs = getattr(exc, "structure", None), getattr(exc, "frequencies", None)
            check = classify_irc_end(None if freqs is None else freqs.wavenumbers_cm, cutoff=IMAGINARY_CUTOFF_CM,
                                     escapes_tried=getattr(exc, "saddle_escapes", None), **branch)
            if node is not None and check.status == "soft_mode":
                rec.update(minimized=True, frequency_check=True)
            else:
                rec.update(minimized=node is not None, frequency_check=False, problem=_err(exc))
        except Exception as exc:
            check = classify_irc_end(None, minimized=False, cutoff=IMAGINARY_CUTOFF_CM, **branch)
            rec["problem"] = _err(exc)
        rec["end_check"] = check.to_dict()          # its status: minimum | soft_mode | not_minimum | ...
        if node is not None:
            rec["structure"] = plain_structure(node)
            if freqs is not None:
                rec["lowest_cm"] = freqs.lowest(3)
            try:
                rec["energy"], rec["label"] = energy(node), label(node)
                if species is not None:   # the paper's verdict against each piece end (a record)
                    rec["species_paper"] = {k: species.side(ref, node, smiles=smiles_of.get(id(ref)))
                                            for k, ref in (("A", start), ("B", end))}
                if rec["label"] == "new":
                    rec["stereo_undetermined"] = undetermined(node)
            except Exception as exc:
                rec["problem"] = rec["problem"] or _err(exc)
        return rec, node

    ends = [stages.run("ends", lambda raw=raw, b=b: end_of(raw, b))
            for raw, b in zip((irc_nodes[0], irc_nodes[-1]), (raw_ends + [{}, {}])[:2])]
    out["irc"]["ends"] = [rec for rec, _ in ends]
    if all(node is not None for _, node in ends):
        try:
            out["irc"]["ends_same_molecule"] = (bool(same_molecule(ends[0][1], ends[1][1])) if species is None else
                                                species.same(ends[0][1], ends[1][1])) and (
                not identity or bonded(ends[0][1], ends[1][1]))     # identity piece: also the same bonds
        except Exception:
            pass
    bad = [f"the IRC's {side} end: {rec['problem'] or 'no label'}" for side, (rec, _) in zip(("first", "last"), ends)
           if not (rec["minimized"] and rec["frequency_check"] and rec["label"])]
    if bad:
        return done("failed", "ends", "; ".join(bad)[:500])
    labels = sorted(rec["label"] for rec, _ in ends)
    if labels == ["A", "B"]:
        return done("elementary")
    if labels in (["A", "new"], ["B", "new"]) or (labels == ["new", "new"] and not out["irc"]["ends_same_molecule"]):
        return done("split")
    return done("unconnected", reason="the transition state's IRC ends are " + " and ".join(
        {"A": "the start's molecule", "B": "the end's molecule", "new": "one new molecule"}[x] for x in labels))


def _same_atoms_bonded(a, b) -> bool:
    from mepd.compare import same_atoms_bonded

    try:
        return bool(same_atoms_bonded(a, b))
    except ValueError:             # no bond graph, or another atom order: not told apart
        return True


def is_identity_pair(a, b) -> bool:
    """An identity reaction (team47 A1): one molecule at both ends with other atoms bonded (Cl- + CH3Cl ->
    ClCH3 + Cl-, a degenerate rearrangement). Such a piece is searched, and its ends are told apart by which
    atoms are bonded; every other piece compares molecules only."""
    from mepd.compare import same_molecule

    return bool(same_molecule(a, b)) and not _same_atoms_bonded(a, b)


#: Two valid TSs of one step whose energies differ by at most this (Hartree) are a tie; the lower image index wins.
TS_TIE_HARTREE = 1e-6


def choose_ts(valid: list) -> tuple:
    """Of the valid TSs `(energy, image index, ts)` from a step's starts: the lowest energy; within TS_TIE_HARTREE of
    it, the lowest image index (deterministic whatever order the starts ran in)."""
    e_min = min(e for e, _, _ in valid)
    return min((v for v in valid if v[0] - e_min <= TS_TIE_HARTREE), key=lambda v: v[1])


class _Key:
    """A species key for split_rules: equal when `same` says the two structures are one molecule."""

    __slots__ = ("node", "same")

    def __init__(self, node, same):
        self.node, self.same = node, same

    def __eq__(self, other):
        return isinstance(other, _Key) and (self.node is other.node or bool(self.same(self.node, other.node)))

    __hash__ = None


def verdict_if_ends_accepted(result: StepResult) -> Optional[str]:
    """For a step that failed at "ends": the verdict it would have had if every end that was minimized and
    labelled had been accepted without its frequency check (None when an end has no label). A count for
    measurements; no decision uses it."""
    if result.verdict != "failed" or result.stage != "ends" or not result.irc:
        return None
    labels = sorted(str(e.get("label")) for e in result.irc["ends"])
    if "None" in labels:
        return None
    if labels == ["A", "B"]:
        return "elementary"
    if labels in (["A", "new"], ["B", "new"]) or (labels == ["new", "new"] and result.irc.get("ends_same_molecule") is False):
        return "split"
    return "unconnected"
