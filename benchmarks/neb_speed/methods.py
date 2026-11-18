"""The method configurations the instrument runs. Each is a band (or string) from the two ends plus,
optionally, its own TS refiner (default: mepd.find_ts at `mepd ts` defaults, see run_one.py).

Baselines (2026-11-17): mepd's path methods with the defaults `mepd run` gives them (RunInputs with only
path_min_method set; the optimizer default "cg"), and two external references on the same engine:
ASE NEB + FIRE with a climbing image, and a loose ASE NEB handed to Sella. An arm adds its entry here
(or a module that registers one); its `settings(seed)` is recorded in full with every result.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


@dataclass
class Band:
    chain: Any                      # the final path (a mepd Chain) or None
    guess: Any                      # TS guess handed to the refiner (a StructureNode with its energy) or None
    info: dict = field(default_factory=dict)
    resume: Any = None              # what a method's fallback needs to continue this band (not recorded)


@dataclass
class Method:
    name: str
    run_band: Callable
    settings: Callable[[int], dict]
    refine: Optional[Callable] = None
    # fallback(band, engine, outdir) -> Band | None: a second band after a hand-off that failed (refiner raised,
    # TS not first order, or verified ends that leave the band's saddle); run_one refines and verifies it again
    fallback: Optional[Callable] = None
    # Multi-step reactions: run_route(R, P, engine, seed, outdir) -> (list[multistep.Leaf], info). None: the
    # method's single band is the whole route (no splitting, e.g. ASE NEB), reported as is.
    run_route: Optional[Callable] = None

    def route(self, R, P, eng, seed, outdir):
        if self.run_route is not None:
            return self.run_route(R, P, eng, seed, outdir)
        from multistep import Leaf

        band = self.run_band(R, P, eng, seed, outdir)
        chain = band.chain
        leaf = Leaf(start=R, end=P, guess=band.guess, chain=chain, status="unsplit (method does not split)", info=band.info)
        return [leaf], {"path_searches": 1, "splitting": False, **{k: band.info.get(k) for k in ("converged",)}}


def _plain(obj):
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return {"__class__": type(obj).__name__, **{k: _plain(v) for k, v in vars(obj).items() if not k.startswith("_")}}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj if isinstance(obj, (str, int, float, bool, type(None))) else repr(obj)


def _run_inputs(path_method: str, seed: int, path_min_inputs: dict | None = None, optimizer_kwds: dict | None = None):
    from common import LEVEL
    from mepd.inputs import RunInputs

    return RunInputs(path_min_method=path_method, path_min_inputs=copy.deepcopy(path_min_inputs),
                     optimizer_kwds=copy.deepcopy(optimizer_kwds), gi_inputs={"random_seed": int(seed)},
                     gxtb_engine_kwds={k: LEVEL[k] for k in ("backend", "axtb_conventions", "n_threads", "n_parallel")})


def _initial_chain(R, P, ri):
    from mepd.chain import Chain

    return Chain.model_validate({"nodes": [R.copy(), P.copy()], "parameters": ri.chain_inputs})


def mepd_method(name: str, path_method: str, path_min_inputs: dict | None = None,
                optimizer_kwds: dict | None = None) -> Method:
    def settings(seed):
        ri = _run_inputs(path_method, seed, path_min_inputs, optimizer_kwds)
        return {"kind": "mepd", "path_min_method": path_method, "path_min_inputs": _plain(vars(ri.path_min_inputs)),
                "optimizer": _plain(ri.optimizer), "chain_inputs": _plain(ri.chain_inputs),
                "gi_inputs": _plain(ri.gi_inputs), "ts_inputs": _plain(ri.ts_inputs)}

    def run_band(R, P, eng, seed, outdir):
        from mepd.msmep import MSMEP

        ri = _run_inputs(path_method, seed, path_min_inputs, optimizer_kwds)
        ri.engine = eng
        msmep = MSMEP(inputs=ri)
        n, elem = msmep.run_minimize_chain(_initial_chain(R, P, ri))
        chain = getattr(n, "optimized", None) or (n.chain_trajectory[-1] if n.chain_trajectory else None)
        own = getattr(n, "ts_node", None)
        guess = own if own is not None else (chain.get_ts_node() if chain is not None and len(chain) > 2 else None)
        if guess is not None and guess._cached_energy is None:
            eng.compute_energies([guess])
        info = {"converged": bool(getattr(n, "converged", False)), "path_method_used": getattr(n, "path_method_used", path_method),
                "fallback_reason": getattr(n, "fallback_reason", None), "guess_from": "own_ts" if own is not None else "highest_image",
                "is_elem_step": getattr(elem, "is_elem_step", None), "splitting_criterion": getattr(elem, "splitting_criterion", None),
                "pseudo_irc": _plain(getattr(n, "pseudo_irc", None)), "n_images": len(chain) if chain is not None else None,
                "self_reported_grad_calls": int(getattr(n, "grad_calls_made", 0) or 0) + int(getattr(n, "geom_grad_calls_made", 0) or 0),
                "steps": {"chain_trajectory": len(getattr(n, "chain_trajectory", []) or [])}}
        return Band(chain=chain, guess=guess, info=info)

    return Method(name=name, run_band=run_band, settings=settings)


# ---------------------------------------------------------------- ASE references on the same engine
ASE_NEB = {"k": 0.1, "method": "improvedtangent"}        # eV/A^2; ASE's default k, its recommended tangent


def _ase_images(R, P, eng, seed):
    """mepd's own seeded geodesic path (the same as the mepd NEB runs start from), as ASE Atoms."""
    from mepd.engines.gxtb import _GXTBASEResultsCalculator
    from mepd.msmep import MSMEP
    from mepd.qcdata_structure_helpers import structure_to_ase_atoms

    ri = _run_inputs("NEB", seed)
    ri.engine = eng
    path = MSMEP(inputs=ri)._create_interpolation(_initial_chain(R, P, ri))
    images = []
    for node in path.nodes:
        atoms = structure_to_ase_atoms(node.structure)
        atoms.calc = _GXTBASEResultsCalculator(eng, charge=int(R.structure.charge), multiplicity=int(R.structure.multiplicity))
        images.append(atoms)
    return images, ri


def _node_from_atoms(atoms, like, eng):
    """A node of an ASE image, carrying the energy and gradient ASE's calculator already has for it
    (no new calculation; computed only when the calculator has none)."""
    from ase.units import Bohr, Hartree
    from mepd.fakeoutputs import FakeQCIOOutput, FakeQCIOResults
    from mepd.nodes.node import StructureNode
    from mepd.nodes.nodehelpers import update_node_cache
    from mepd.qcdata_structure_helpers import ase_atoms_to_structure

    node = StructureNode(structure=ase_atoms_to_structure(atoms, charge=int(like.structure.charge),
                                                          multiplicity=int(like.structure.multiplicity)))
    calc = atoms.calc
    res = getattr(calc, "results", {}) or {}
    if "energy" in res and "forces" in res and calc.atoms is not None and np.allclose(calc.atoms.positions, atoms.positions):
        out = FakeQCIOOutput.model_validate({"results": FakeQCIOResults.model_validate(
            {"energy": float(res["energy"]) / Hartree, "gradient": -np.asarray(res["forces"]) * Bohr / Hartree})})
        update_node_cache([node], [out])
    else:
        eng.compute_energies([node])
    return node


def ase_neb_method(name: str, climb: bool, fmax: float, steps: int, refine_with_sella: bool) -> Method:
    sella_kw = {"order": 1, "internal": True, "fmax": 0.001, "steps": 1000}

    def settings(seed):
        s = {"kind": "ase", "neb": {**ASE_NEB, "climb": climb}, "optimizer": "FIRE (ASE defaults)", "fmax_eV_A": fmax,
             "steps": steps, "initial_path": "mepd geodesic, GIInputs defaults", "gi_random_seed": seed,
             "nimages": _run_inputs("NEB", seed).gi_inputs.nimages}
        if refine_with_sella:
            s["refine"] = {"program": "sella", **sella_kw, "hessian": "Sella's own (gradient-based)"}
        return s

    def run_band(R, P, eng, seed, outdir):
        from ase.mep import NEB
        from ase.optimize import FIRE
        from mepd.chain import Chain

        images, ri = _ase_images(R, P, eng, seed)
        neb = NEB(images, climb=climb, **ASE_NEB)
        opt = FIRE(neb, logfile=str(outdir / "ase_neb.log"))
        converged = bool(opt.run(fmax=fmax, steps=steps))
        nodes = [_node_from_atoms(a, R, eng) for a in images]     # energies already cached on the engine path
        chain = Chain.model_validate({"nodes": nodes, "parameters": ri.chain_inputs})
        k = int(np.argmax([n.energy for n in nodes[1:-1]])) + 1
        return Band(chain=chain, guess=nodes[k], info={"converged": converged, "guess_from": "highest_image",
                                                       "steps": {"optimizer_steps": int(opt.nsteps)}})

    def refine(guess, eng):
        from mepd.qcdata_structure_helpers import structure_to_ase_atoms
        from mepd.engines.gxtb import _GXTBASEResultsCalculator
        from sella import Sella

        atoms = structure_to_ase_atoms(guess.structure)
        atoms.calc = _GXTBASEResultsCalculator(eng, charge=int(guess.structure.charge),
                                               multiplicity=int(guess.structure.multiplicity))
        opt = Sella(atoms, order=sella_kw["order"], internal=sella_kw["internal"], logfile=None, trajectory=None)
        if not opt.run(fmax=sella_kw["fmax"], steps=sella_kw["steps"]):
            from mepd.errors import ConvergenceError

            raise ConvergenceError(f"Sella did not converge in {sella_kw['steps']} steps")
        return _node_from_atoms(atoms, guess, eng)

    return Method(name=name, run_band=run_band, settings=settings, refine=refine if refine_with_sella else None)


def recursive_method(name: str, path_method: str, path_min_inputs: dict | None = None,
                     optimizer_kwds: dict | None = None, minimizer: Optional[Callable] = None) -> Method:
    """mepd's recursive splitting (`mepd run --recursive`) with `path_method`'s defaults, or with an arm's
    `minimizer(initial_chain, inputs, engine)` as the path method on every piece (multistep.py)."""
    base = mepd_method(name, path_method, path_min_inputs, optimizer_kwds)

    def settings(seed):
        return {**base.settings(seed), "recursive": True, "minimizer": getattr(minimizer, "__name__", None)}

    def run_route(R, P, eng, seed, outdir):
        from multistep import run_tree

        ri = _run_inputs(path_method, seed, path_min_inputs, optimizer_kwds)
        ri.engine = eng
        tree, leaves, info = run_tree(R, P, eng, ri, minimizer)
        try:
            tree.write_to_disk(outdir / "tree")
        except Exception as exc:   # the tree on disk is for inspection only
            info["tree_write_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return leaves, {**info, "splitting": True}

    return Method(name=name, run_band=base.run_band, settings=settings, run_route=run_route)


# ---------------------------------------------------------------- team42/core: the portable NEB (mepd.pathminimizers.neb_core)
def core_neb_method(name: str, **settings) -> Method:
    """neb_core on mepd's own seeded geodesic path (the one neb_cg starts from), evaluated straight
    through the evaluate boundary (one batch per step: the images that moved)."""
    def _settings_obj():
        from mepd.pathminimizers.neb_core import NEBSettings

        return NEBSettings(**settings)

    def settings_of(seed):
        from dataclasses import asdict

        ri = _run_inputs("NEB", seed)
        return {"kind": "neb_core", "neb_core": asdict(_settings_obj()), "initial_path": "mepd geodesic, GIInputs defaults",
                "gi_inputs": _plain(ri.gi_inputs), "chain_inputs": _plain(ri.chain_inputs), "refine": "mepd.find_ts defaults"}

    def run_band(R, P, eng, seed, outdir):
        from mepd.chain import Chain
        from mepd.errors import ElectronicStructureError
        from mepd.fakeoutputs import FakeQCIOOutput, FakeQCIOResults
        from mepd.helper_functions import get_mass
        from mepd.msmep import MSMEP
        from mepd.nodes.nodehelpers import update_node_cache
        from mepd.pathminimizers import neb_core

        ri = _run_inputs("NEB", seed)
        ri.engine = eng
        path = MSMEP(inputs=ri)._create_interpolation(_initial_chain(R, P, ri))
        X0 = np.array([nd.coords for nd in path.nodes])
        masses = np.array([get_mass(sym) for sym in path.nodes[0].symbols])
        events = []
        res = neb_core.run(X0, list(range(len(X0))), eng.evaluate, _settings_obj(), masses=masses,
                           retry_on=(ElectronicStructureError,),
                           progress=lambda ev: events.append((ev["phase"], ev["n_evaluated"], ev.get("barrier"))))
        nodes = []
        for x, e, g in zip(res.X, res.E, res.G):
            nd = path.nodes[0].update_coords(np.asarray(x))
            update_node_cache([nd], [FakeQCIOOutput.model_validate({"results": FakeQCIOResults.model_validate(
                {"energy": float(e), "gradient": g})})])
            nodes.append(nd)
        chain = Chain.model_validate({"nodes": nodes, "parameters": ri.chain_inputs})
        guess = nodes[res.ts_index]
        info = {"converged": res.reason in ("converged", "ts_region"), "reason": res.reason, "climb_reason": res.climb_reason,
                "guess_from": "climbing_image" if res.climb_id is not None else "highest_image", "n_images": len(nodes),
                "steps": {"band": res.steps["band"], "climb": res.steps["climb"]}, "evaluations": res.evaluations,
                "metrics": {k: v for k, v in res.metrics.items() if k != "interior_minima"},
                "evaluated_per_step": [n for _, n, _ in events]}
        return Band(chain=chain, guess=guess, info=info)

    return Method(name=name, run_band=run_band, settings=settings_of)


CORE = {
    "core_cg": dict(optimizer="cg"),                                    # control: neb.py's NEB-CG on arrays
    "core_lbfgs": dict(optimizer="lbfgs"),                              # global L-BFGS, 0.2 bohr per-image cap
    "core_fire": dict(optimizer="fire"),                                # FIRE 2.0, 0.2 bohr per-image cap
    # rigid-motion-free tangent (consistent g_perp / spring metrics)
    "core_cg_rt": dict(optimizer="cg", rigid_tangent=True),
    "core_lbfgs_rt": dict(optimizer="lbfgs", rigid_tangent=True),
    "core_fire_rt": dict(optimizer="fire", rigid_tangent=True),
    # + DyNEB freezing (fmax 0.005, alpha_s 1)
    "core_lbfgs_rt_dyneb": dict(optimizer="lbfgs", rigid_tangent=True, freeze="dyneb"),
    "core_fire_rt_dyneb": dict(optimizer="fire", rigid_tangent=True, freeze="dyneb"),
    # + climbing image switched on during the run (every image's |g_perp|_inf < 0.02)
    "core_lbfgs_rt_ci": dict(optimizer="lbfgs", rigid_tangent=True, climb="during"),
    "core_fire_rt_ci": dict(optimizer="fire", rigid_tangent=True, climb="during"),
    "core_fire_rt_dyneb_ci": dict(optimizer="fire", rigid_tangent=True, freeze="dyneb", climb="during"),
}

def core_minimizer(**settings) -> Callable:
    """team42/core's portable NEB as the path method on every piece of MSMEP's recursive splitting: the band
    from the piece MSMEP interpolated, through the evaluate boundary, then mepd's elementary-step check on the
    result (as neb.py checks at convergence) to say whether to split and where."""
    def make(initial_chain, inputs, engine):
        return _CoreMinimizer(initial_chain=initial_chain, inputs=inputs, engine=engine, settings=settings)

    make.__name__ = "neb_core(" + ",".join(f"{k}={v}" for k, v in sorted(settings.items())) + ")"
    return make


@dataclass
class _CoreMinimizer:
    initial_chain: Any
    inputs: Any
    engine: Any
    settings: dict
    chain_trajectory: list = field(default_factory=list)
    optimized: Any = None
    grad_calls_made: int = 0
    geom_grad_calls_made: int = 0

    def optimize_chain(self):
        from mepd.chain import Chain
        from mepd.elementarystep import check_if_elem_step, elem_step_check_kwargs
        from mepd.errors import ElectronicStructureError
        from mepd.fakeoutputs import FakeQCIOOutput, FakeQCIOResults
        from mepd.helper_functions import get_mass
        from mepd.nodes.nodehelpers import update_node_cache
        from mepd.pathminimizers import neb_core

        c0 = self.initial_chain
        self.chain_trajectory.append(c0)
        X0 = np.array([nd.coords for nd in c0.nodes])
        masses = np.array([get_mass(sym) for sym in c0.nodes[0].symbols])
        res = neb_core.run(X0, list(range(len(X0))), self.engine.evaluate, neb_core.NEBSettings(**self.settings),
                           masses=masses, retry_on=(ElectronicStructureError,))
        nodes = []
        for x, e, g in zip(res.X, res.E, res.G):
            nd = c0.nodes[0].update_coords(np.asarray(x))
            update_node_cache([nd], [FakeQCIOOutput.model_validate({"results": FakeQCIOResults.model_validate(
                {"energy": float(e), "gradient": g})})])
            nodes.append(nd)
        chain = Chain.model_validate({"nodes": nodes, "parameters": c0.parameters})
        self.chain_trajectory.append(chain)
        self.optimized = chain
        self.converged = res.reason in ("converged", "ts_region")
        self.core_reason = res.reason
        params = self.inputs.path_min_inputs
        if not getattr(params, "do_elem_step_checks", True):
            from mepd.elementarystep import IS_ELEM_STEP

            return IS_ELEM_STEP
        return check_if_elem_step(chain, engine=self.engine, verbose=False, **elem_step_check_kwargs(params))


METHODS: dict[str, Method] = {m.name: m for m in [
    mepd_method("neb_cg", "NEB"),                    # neb.py, its default optimizer (CG)
    mepd_method("fneb", "FNEB"),
    mepd_method("fsm_ts", "FSM-TS"),                 # mepd run's default
    mepd_method("gsm", "GSM"),
    mepd_method("geometric_neb", "GEOMETRIC-NEB"),
    ase_neb_method("ase_neb_fire_ci", climb=True, fmax=0.05, steps=1000, refine_with_sella=False),
    ase_neb_method("ase_neb_sella", climb=False, fmax=0.5, steps=300, refine_with_sella=True),
    # mepd run --recursive with each path method that splits
    recursive_method("neb_cg_rec", "NEB"),
    recursive_method("fneb_rec", "FNEB"),
    recursive_method("fsm_ts_rec", "FSM-TS"),
    recursive_method("gsm_rec", "GSM"),
    recursive_method("geometric_neb_rec", "GEOMETRIC-NEB"),
    *[core_neb_method(k, **v) for k, v in CORE.items()],
    # team42/core inside mepd's recursive splitting (multi-step part)
    recursive_method("core_fire_rt_dyneb_ci_rec", "NEB", minimizer=core_minimizer(**CORE["core_fire_rt_dyneb_ci"])),
]}


# ---------------------------------------------------------------- set check (diagnostic, never a reference)
DIAGNOSTIC = {"dataset_ts"}


def _dataset_ts_band(R, P, eng, seed, outdir):
    """The source's own TS frame (DFT; Transition1x's, Birkholz-Schlegel's, Zimmerman's) as the guess:
    does the reaction, as prepared, have a g-xTB TS joining its ends? A check of the set only: score.py
    never takes these TSs into the reference (no hand-built or given TSs in the instrument's numbers)."""
    from mepd.nodes.node import StructureNode
    from qcdata import Structure

    from common import reaction
    from prepare import HERE as SRC_HERE, _frames

    rid = outdir.parent.name                    # run_set's layout: OUT/<method>/<reaction>/s<seed>
    meta = reaction(rid)
    if "file" not in meta:
        return Band(chain=None, guess=None, info={"error": "no source TS (SMILES reaction)"})
    fr = _frames(SRC_HERE / "sources" / meta["file"])
    guess = StructureNode(structure=Structure.from_xyz(fr[1], charge=meta["charge"], multiplicity=meta["multiplicity"]))
    eng.compute_energies([guess])
    return Band(chain=None, guess=guess, info={"guess_from": "source_ts_frame"})


METHODS["dataset_ts"] = Method(name="dataset_ts", run_band=_dataset_ts_band,
                               settings=lambda seed: {"kind": "diagnostic", "guess": "source TS frame", "refine": "mepd.find_ts defaults"})


# ---------------------------------------------------------------- arms that register their own configurations
import handoff as _handoff  # noqa: E402  (team42/handoff: gated early stop + hand-off to a TS refiner)

_handoff.register(METHODS)

import splitter as _splitter  # noqa: E402  (team42/split: IRC-driven splitting on core_handoff, multi-step part)

_splitter.register(METHODS)
