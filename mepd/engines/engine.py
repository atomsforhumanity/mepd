from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import logging
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Union, List
from mepd.chain import Chain
import numpy as np


from mepd.nodes.node import Node
from mepd.fakeoutputs import FakeQCIOOutput
from mepd.helper_functions import get_mass
from qcdata import ProgramOutput
import qcref.constants as _qcref_constants

# Hartree/(bohr^2 * amu) -> (cm^-1)^2, derived from CODATA constants (matches
# the standard ~5140.487 cm^-1 per sqrt(Hartree/(bohr^2*amu)) conversion used
# throughout quantum chemistry). Needed to turn mass-weighted Hessian
# eigenvalues into physically meaningful wavenumbers -- see
# build_hessian_result_from_matrix.
def _codata(name: str) -> float:
    """A CODATA 2022 constant from qcref, e.g. HARTREE_ENERGY."""
    return float(_qcref_constants.phys[name])


_HESSIAN_EIGENVALUE_TO_CM2 = (
    _codata("HARTREE_ENERGY") / _codata("BOHR_RADIUS") ** 2 / _codata("ATOMIC_MASS_CONSTANT")
) / (2 * np.pi * _codata("SPEED_OF_LIGHT_IN_VACUUM") * 100) ** 2


@dataclass
class FiniteDifferenceHessianResults:
    hessian: np.ndarray
    normal_modes_cartesian: list[np.ndarray]
    freqs_wavenumber: list[float]


@dataclass
class FiniteDifferenceHessianOutput:
    input_data: Any
    results: FiniteDifferenceHessianResults
    success: bool = True

    @property
    def return_result(self) -> np.ndarray:
        return self.results.hessian

    def save(self, filename: str | Path) -> None:
        payload = {
            "success": bool(self.success),
            "input_data": {
                "structure": (
                    self.input_data.structure.model_dump()
                    if getattr(self.input_data, "structure", None) is not None
                    and hasattr(self.input_data.structure, "model_dump")
                    else None
                ),
            },
            "results": {
                "hessian": np.asarray(self.results.hessian, dtype=float).tolist(),
                "normal_modes_cartesian": [
                    np.asarray(mode, dtype=float).tolist()
                    for mode in self.results.normal_modes_cartesian
                ],
                "freqs_wavenumber": [float(freq) for freq in self.results.freqs_wavenumber],
            },
        }
        Path(filename).write_text(json.dumps(payload, indent=2))


def build_hessian_result_from_matrix(node: Node, hessian: np.ndarray) -> FiniteDifferenceHessianOutput:
    hessian_arr = np.asarray(hessian, dtype=float)
    if hessian_arr.ndim != 2 or hessian_arr.shape[0] != hessian_arr.shape[1]:
        raise ValueError("Hessian must be a square 2D array.")

    # Numerical finite differences are not exactly symmetric; enforce symmetry.
    hessian_arr = 0.5 * (hessian_arr + hessian_arr.T)

    refshape = np.asarray(node.coords).shape
    natoms = refshape[0]

    # A molecule: translations and rotations are projected out of the mass-weighted Hessian, and the 6 (5 for a
    # linear molecule, 3 for an atom) projected directions are dropped by their overlap with rigid-body motion,
    # never by the size of their eigenvalue (mepd.discovery.vri.projected_frequencies, which g-xTB on axtb
    # already used). Before, the 6 smallest |eigenvalues| were dropped: away from a stationary point, or at a
    # TS with a soft imaginary mode, those could include a real vibration, and "one imaginary mode" could be
    # wrong. Modes are Cartesian displacements, normalized.
    masses = None
    if len(refshape) == 2 and refshape[1] == 3:
        try:
            masses = np.array([get_mass(s) for s in node.symbols], dtype=float)
        except Exception:
            masses = None
    if masses is not None:
        from mepd.discovery.vri import projected_frequencies

        projected = projected_frequencies(hessian_arr, np.asarray(node.coords, dtype=float).reshape(natoms, 3),
                                          masses)
        freqs = [float(f) for f in projected.freqs]
        modes = [np.asarray(m, dtype=float).reshape(refshape) for m in projected.modes_cart]
    else:
        # No atomic masses (a non-molecular toy-potential node): the raw Hessian's eigenvalues, as before;
        # frequencies aren't physically meaningful there, but non-molecular engines keep working.
        eigvals, eigvecs = np.linalg.eigh(hessian_arr)
        order = np.argsort(eigvals)
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        modes = [eigvecs[:, i].reshape(refshape) for i in range(eigvecs.shape[1])]
        freqs_cm = [float(np.sign(v) * np.sqrt(abs(v) * _HESSIAN_EIGENVALUE_TO_CM2)) for v in eigvals]
        n_trans_rot = min(5 if natoms == 2 else 6, len(freqs_cm))
        keep = sorted(sorted(range(len(freqs_cm)), key=lambda i: abs(eigvals[i]))[n_trans_rot:])
        freqs = [freqs_cm[i] for i in keep]
        modes = [modes[i] for i in keep]

    return FiniteDifferenceHessianOutput(
        input_data=SimpleNamespace(structure=getattr(node, "structure", None)),
        results=FiniteDifferenceHessianResults(
            hessian=hessian_arr,
            normal_modes_cartesian=modes,
            freqs_wavenumber=freqs,
        ),
        success=True,
    )


# --- results cached on nodes carry the level that computed them -------------------------------------------
# A node caches its energy and gradient. Before this, any engine returned whatever a node had cached, whichever
# engine had computed it: a structure minimized in the gas phase came back from a solvated engine with its
# gas-phase energy. Each engine now has a level (its type and scientific settings, not threads or paths), its
# results are tagged with it, and an engine at another level recomputes. A cache set outside engines (read
# from a file, say) has no tag and is trusted as before.

_LEVEL_SKIP = frozenset({"n_parallel", "n_threads", "threads", "memory", "maxcore", "python", "executable",
                         "timeout", "keep_workdirs", "disable_molecular_graphs"})


def _level_value(value, depth: int) -> str:
    import numbers

    if depth > 6:
        return type(value).__name__
    if isinstance(value, Engine):
        return _level_of(value, depth + 1)
    if value is None or isinstance(value, (str, bool)):
        return repr(value)
    if isinstance(value, numbers.Integral):
        return str(int(value))
    if isinstance(value, numbers.Real):
        return repr(float(value))
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_level_value(v, depth + 1) for v in value) + "]"
    if isinstance(value, dict):
        items = sorted(((repr(k), _level_value(v, depth + 1)) for k, v in value.items()))
        return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    if isinstance(value, np.ndarray):
        import hashlib

        return f"array{value.shape}:{hashlib.sha1(np.ascontiguousarray(value).tobytes()).hexdigest()[:16]}"
    return type(value).__name__


def _level_of(engine, depth: int = 0) -> str:
    import dataclasses

    fields = dataclasses.fields(engine) if dataclasses.is_dataclass(engine) else ()
    if fields:
        # declared settings only, read without running properties
        items = {f.name: engine.__dict__.get(f.name) for f in fields}
    else:  # (every Engine is a dataclass by inheritance; one without fields keeps its settings as attributes)
        items = dict(vars(engine))
    parts = sorted((k, _level_value(v, depth)) for k, v in items.items()
                   if k not in _LEVEL_SKIP and not k.startswith("_"))
    return f"{type(engine).__name__}{parts}"


def cache_level(engine) -> str | None:
    """What sets an engine's numbers: its type and scientific settings, through any engines it wraps (not
    threads, pool widths, paths or private state). Computed once per engine object, at its first use, so
    counters an engine updates as it runs don't change it; an engine made with other settings
    (`dataclasses.replace`) is a new object with its own level. None if it can't be worked out (then caches
    behave as before)."""
    try:
        level = engine.__dict__.get("_mepd_cache_level")
        if level is None:
            level = _level_of(engine)
            engine.__dict__["_mepd_cache_level"] = level
        return level
    except Exception:  # an engine without a __dict__, or settings that can't be read
        return None


def _nodes_in(obj) -> list:
    """The nodes in a call's argument or result: a node, a Chain, or a (nested) list of them."""
    if obj is None or isinstance(obj, (str, bytes, np.ndarray)):
        return []
    if hasattr(obj, "_cached_energy") and hasattr(obj, "coords"):
        return [obj]
    nodes = getattr(obj, "nodes", None)
    if isinstance(nodes, list):
        return [n for n in nodes if hasattr(n, "_cached_energy")]
    if isinstance(obj, (list, tuple)):
        return [n for item in obj for n in _nodes_in(item)]
    return []


def _taggable(node) -> bool:
    return "_cached_level" in getattr(type(node), "__dataclass_fields__", {})


def _clear_cache(node) -> None:
    for name in ("_cached_result", "_cached_energy", "_cached_gradient"):
        if hasattr(node, name):
            setattr(node, name, None)
    if _taggable(node):
        node._cached_level = None


def _empty(node) -> bool:
    return getattr(node, "_cached_energy", None) is None and getattr(node, "_cached_gradient", None) is None


def _level_guard(method):
    """Wrap an engine method that takes nodes: drop caches another level computed before it runs, and tag
    the caches it fills (on the nodes passed in and on the nodes it returns)."""
    import functools

    @functools.wraps(method)
    def guarded(self, *args, **kwargs):
        level = cache_level(self)
        if level is None:
            return method(self, *args, **kwargs)
        target = args[0] if args else next((kwargs[k] for k in ("chain", "node", "nodes") if k in kwargs), None)
        nodes = _nodes_in(target)
        fresh = []
        for n in nodes:
            tag = getattr(n, "_cached_level", None)
            if tag is not None and tag != level:
                _clear_cache(n)
            if _empty(n):
                fresh.append(n)
        out = method(self, *args, **kwargs)
        for n in fresh + [n for n in _nodes_in(out) if getattr(n, "_cached_level", None) is None]:
            if _taggable(n) and not _empty(n) and n._cached_level is None:
                n._cached_level = level
        return out

    guarded._mepd_level_guard = True
    return guarded


_GUARDED = ("compute_energies", "compute_gradients", "compute_geometry_optimization",
            "compute_geometry_optimizations", "compute_transition_state", "compute_irc_chain")


# An IRC branch ends where the largest atomic force falls below this (eV/Angstrom), whichever optimizer follows it
# (Sella in ASEEngine, qcopt for the g-xTB engine's default). At 0.1 an IRC can stop on a shoulder well above the
# minimum, and minimizing from there can slide into another isomer that a bond-graph comparison does not see;
# qcopt's own default, 5e-4 Hartree/bohr (0.026 eV/Angstrom), is looser than Sella's path was.
IRC_FMAX = 0.01
# The most steps per IRC branch on both paths: Sella's own default, which mepd's IRCs always took; qcopt's is 300 (a
# branch ran out at 0.014 eV/Angstrom in the channels paper's pilot). The step itself is not shared: each optimizer
# keeps its own (Sella 0.1 Angstrom amu^1/2, qcopt 0.3 bohr amu^1/2). qcopt takes a first step from a TS that
# is not exactly stationary as overshooting when the leftover gradient points along it, and a shorter first step
# makes that likelier: at 0.1 Angstrom amu^1/2 its IRC of tests/test_subsystem.py's 25-atom box stopped with "no
# descent from the transition state", at its own 0.3 it runs.
IRC_MAX_STEPS = 3000


@dataclass
class Engine(ABC):
    finite_difference_hessian_step_size: ClassVar[float] = 1e-3

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for name in _GUARDED:
            method = cls.__dict__.get(name)
            if callable(method) and not getattr(method, "_mepd_level_guard", False) \
                    and not getattr(method, "__isabstractmethod__", False):
                setattr(cls, name, _level_guard(method))

    @abstractmethod
    def compute_gradients(
        self, chain: Union[Chain, List]
    ) -> Union[FakeQCIOOutput, ProgramOutput]:
        """
        returns the gradients for each node in the chain as
        specified by the object inputs
        """
        ...

    @abstractmethod
    def compute_energies(
        self, chain: Union[Chain, List]
    ) -> Union[FakeQCIOOutput, ProgramOutput]:
        """
        returns the energies for each node in the chain as
        specified by the object inputs
        """
        ...

    def _warn_finite_difference_hessian_fallback(
        self,
        *,
        node: Node,
        step_size: float,
        expected_energy_evaluations: int,
    ) -> None:
        message = (
            "Using default finite-difference Hessian fallback "
            f"for `{self.__class__.__name__}` (step={step_size:g} Bohr; "
            f"~{expected_energy_evaluations} energy evaluations)."
        )
        logging.warning(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    def compute_hessian(
        self,
        node: Node,
        step_size: float | None = None,
    ) -> np.ndarray:
        h = float(step_size if step_size is not None else self.finite_difference_hessian_step_size)
        if h <= 0:
            raise ValueError("finite-difference Hessian step size must be positive.")

        coords = np.asarray(node.coords, dtype=float)
        refshape = coords.shape
        x0 = coords.reshape(-1)
        ndof = x0.size
        if ndof == 0:
            raise ValueError("Cannot compute Hessian for a node with zero coordinates.")

        expected_energy_evaluations = 1 + 2 * ndof * ndof
        self._warn_finite_difference_hessian_fallback(
            node=node,
            step_size=h,
            expected_energy_evaluations=expected_energy_evaluations,
        )

        def _energy_at(displacement: np.ndarray) -> float:
            displaced = node.update_coords((x0 + displacement).reshape(refshape))
            return float(self.compute_energies([displaced])[0])

        h2 = h * h
        e0 = _energy_at(np.zeros(ndof, dtype=float))
        hessian = np.zeros((ndof, ndof), dtype=float)

        e_plus = np.zeros(ndof, dtype=float)
        e_minus = np.zeros(ndof, dtype=float)
        for i in range(ndof):
            disp = np.zeros(ndof, dtype=float)
            disp[i] = h
            e_plus[i] = _energy_at(disp)
            disp[i] = -h
            e_minus[i] = _energy_at(disp)
            hessian[i, i] = (e_plus[i] - 2.0 * e0 + e_minus[i]) / h2

        for i in range(ndof):
            for j in range(i + 1, ndof):
                disp = np.zeros(ndof, dtype=float)
                disp[i], disp[j] = h, h
                e_pp = _energy_at(disp)
                disp[i], disp[j] = h, -h
                e_pm = _energy_at(disp)
                disp[i], disp[j] = -h, h
                e_mp = _energy_at(disp)
                disp[i], disp[j] = -h, -h
                e_mm = _energy_at(disp)
                value = (e_pp - e_pm - e_mp + e_mm) / (4.0 * h2)
                hessian[i, j] = value
                hessian[j, i] = value

        return hessian

    def _compute_hessian_result(
        self,
        node: Node,
        **kwargs,
    ) -> FiniteDifferenceHessianOutput:
        step_size = kwargs.pop("step_size", None)
        hessian = self.compute_hessian(node=node, step_size=step_size)
        return build_hessian_result_from_matrix(node=node, hessian=hessian)

    def steepest_descent(
        self,
        node: Node,
        ss=1.0,
        max_steps=500,
        ene_thre: float = 1e-6,
        grad_thre: float = 1e-4,
        mass_weighted: bool = False,
    ) -> list[Node]:
        history = []
        last_node = node.copy()
        # make sure the node isn't frozen so it returns a gradient
        last_node.converged = False

        # The loop below reads last_node.gradient/.energy starting on its very
        # first iteration, before ever calling compute_gradients/compute_energies
        # itself (those calls are only made for the NEW node each step) -- so a
        # caller passing in a node with no cached gradient/energy yet (e.g. a
        # freshly-built split-candidate structure, as opposed to a chain node
        # that already went through NEB/GSM) would otherwise crash immediately
        # with GradientsNotComputedError. Compute them here if missing instead
        # of assuming the caller already did.
        if last_node._cached_gradient is None:
            last_node._cached_gradient = self.compute_gradients([last_node])[0]
        if last_node._cached_energy is None:
            last_node._cached_energy = self.compute_energies([last_node])[0]

        curr_step = 0
        converged = False
        natom = node.coords.shape[0]
        while curr_step < max_steps and not converged:
            grad = np.array(last_node.gradient)
            if mass_weighted:
                masses = [get_mass(s) for s in node.structure.symbols]
                grad = np.array([atom*np.sqrt(mass)
                                for atom, mass in zip(grad, masses)])

            grad_mag = np.linalg.norm(grad) / np.sqrt(natom)
            if grad_mag > ss:
                logging.getLogger(__name__).debug(
                    "Step %s: gradient magnitude %.4e greater than step size %.4e; scaling step.",
                    curr_step,
                    grad_mag,
                    ss,
                )
                # normalize the gradient

                grad = grad / np.linalg.norm(grad)
                grad = grad / np.sqrt(natom)
                grad = grad*ss

            new_coords = last_node.coords - ((1.0 * ss) * grad)
            node_new = last_node.update_coords(new_coords)
            grads = self.compute_gradients([node_new])
            ene = self.compute_energies([node_new])
            node_new._cached_gradient = grads[0]
            node_new._cached_energy = ene[0]

            history.append(node_new)

            delta_en = node_new.energy - last_node.energy
            grad_inf_norm = np.amax(np.abs(node_new.gradient))
            converged = delta_en <= ene_thre and grad_inf_norm <= grad_thre

            last_node = node_new.copy()
            curr_step += 1

        return history
