"""Path methods inside mepd's recursive splitting (MSMEP, as `mepd run --recursive`), for the multi-step part.

A recursive method runs MSMEP.run_recursive_minimize from the reaction's two ends: every band, every
elementary-step check and every split is counted in the band phase. Its leaves (in path order) are the
route's steps; run_one.run_route then refines and verifies each leaf's TS like a single-step run.

An arm plugs in by giving `minimizer(initial_chain, inputs, engine) -> PathMinimizer`: the object MSMEP
runs on each piece. It needs `optimize_chain() -> ElemStepResults` (is_elem_step, splitting_criterion,
minimization_results: mepd.elementarystep.check_if_elem_step does this from a finished band),
`chain_trajectory` (list of Chains) and `optimized` (the final Chain), and optionally `ts_node`. Everything
else (interpolating each piece, splitting at minima, recursion, cycle limits) is MSMEP's, unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


@dataclass
class Leaf:
    start: Any                     # StructureNode
    end: Any
    guess: Any = None              # TS guess (own TS or highest image), None for a failed piece
    chain: Any = None
    status: str = "elementary"     # MSMEP leaf_status, or "failed:<error>"
    info: dict = field(default_factory=dict)


def _local_minima(energies) -> list[int]:
    e = np.asarray(energies, dtype=float)
    return [i for i in range(1, len(e) - 1) if e[i] < e[i - 1] and e[i] < e[i + 1]]


def collect_leaves(tree) -> list[Leaf]:
    """The route's pieces in path order: leaves with a path (elementary, or kept unsplit for a limit),
    failed pieces (kept so the route shows its gap); pieces whose ends were identical are skipped."""
    out = []

    def walk(node):
        if node.children:
            for c in node.children:
                walk(c)
            return
        status = getattr(node, "leaf_status", None) or "elementary"
        if node.data is None:
            if status in ("identical_endpoints", "attempted_elsewhere"):
                return
            chain = getattr(node, "failed_chain", None)
            out.append(Leaf(start=chain[0] if chain is not None else None, end=chain[-1] if chain is not None else None,
                            status=f"failed:{status}:{getattr(node, 'leaf_error_type', '')}",
                            info={"error": str(getattr(node, "leaf_error", ""))[:300]}))
            return
        n = node.data
        chain = getattr(n, "optimized", None) or (n.chain_trajectory[-1] if n.chain_trajectory else None)
        own = getattr(n, "ts_node", None)
        guess = own if own is not None else (chain.get_ts_node() if chain is not None and len(chain) > 2 else None)
        out.append(Leaf(start=chain[0], end=chain[-1], guess=guess, chain=chain, status=status,
                        info={"guess_from": "own_ts" if own is not None else "highest_image",
                              "path_method_used": getattr(n, "path_method_used", None),
                              "fallback_reason": getattr(n, "fallback_reason", None),
                              "converged": bool(getattr(n, "converged", False)), "n_images": len(chain)}))
    walk(tree)
    return out


def tree_info(tree) -> dict:
    nodes = tree.depth_first_ordered_nodes
    searched = [n for n in nodes if n.data is not None]
    root = tree.data
    guess_minima = None
    if root is not None and root.chain_trajectory:
        c0 = root.chain_trajectory[0]
        try:
            guess_minima = len(_local_minima(c0.energies))
        except Exception:
            guess_minima = None
    return {"path_searches": len(searched), "tree_nodes": len(nodes), "depth": type(tree).max_depth(tree),
            "leaf_statuses": [getattr(n, "leaf_status", None) or ("elementary" if n.data is not None else None)
                              for n in nodes if not n.children],
            "initial_guess_interior_minima": guess_minima}


def run_tree(R, P, eng, ri, minimizer: Optional[Callable] = None):
    """MSMEP's recursive search from R to P with `ri` (RunInputs, engine set); `minimizer` replaces the path
    method MSMEP would build (an arm), else the profile's path_min_method."""
    from mepd.chain import Chain
    from mepd.msmep import MSMEP

    class _MSMEP(MSMEP):
        def _construct_path_minimizer(self, initial_chain):
            if minimizer is None:
                return super()._construct_path_minimizer(initial_chain)
            return minimizer(initial_chain, self.inputs, self.inputs.engine)

    m = _MSMEP(inputs=ri)
    chain = Chain.model_validate({"nodes": [R.copy(), P.copy()], "parameters": ri.chain_inputs})
    tree = m.run_recursive_minimize(chain)
    return tree, collect_leaves(tree), tree_info(tree)
