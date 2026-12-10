"""Conformer changes: `mepd channels --conformer-changes` (opt-in, off by default).

Jan, 2026-12-07: "even when I draw things that should be different conformers, reaction channels does not let me
study them ... there should be some flag override so that people who do want to study conformer rearrangements
can."

Without the flag a channel search between two ends of one molecule (same bonds, same stereochemistry) finds
nothing: MSMEP skips endpoints with one bond graph, and classification groups minima by bond graph, so every TS
between two conformers joins a species to itself and is dropped. With it, when both ends are the same molecule:

* minima are told apart by conformer: the same molecule AND snap-RMSD (symmetry/permutation-aware, rotation only,
  bohr) below the run's --rmsd-cutoff, the criterion the conformer pools use. Mirror images (gauche+ and gauche-)
  are different conformers;
* conformer pairs are searched once each: no pair of one conformer, and of (a, b), (b, a) and their mirror images
  (a mirror pair gives the mirror path) only the first;
* a TS whose two IRC ends are the same conformer with atoms exchanged (a methyl or ethane rotation) is kept and
  marked degenerate; one whose IRC returns the same conformer atom for atom is a failed IRC, as before.

With the flag off nothing here runs, and a run is as before.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

HARTREE_TO_KCAL = 627.5094740631


def same_molecule(a, b) -> bool:
    """Same bonds and stereochemistry (any conformer): what a channel search calls one species."""
    from mepd.nodes.nodehelpers import _connectivity_matches

    try:
        return bool(_connectivity_matches(a, b))
    except Exception:
        return False


def same_conformer(a, b, rmsd_cutoff: float) -> bool:
    """Snap-RMSD (bohr; symmetry/permutation-aware, Kabsch rotation only) below `rmsd_cutoff`: one conformer, as
    the pools count them. False when the two are not one molecule."""
    from mepd._qcinf_compat import snap_rmsd

    try:
        return float(snap_rmsd(a.structure, b.structure)) < float(rmsd_cutoff)
    except (ValueError, AttributeError):
        return False


def indexwise_rmsd(a, b) -> float:
    """RMSD (bohr) after the best rotation, atoms compared by their index (no relabelling)."""
    from mepd.rigid_alignment import kabsch_align

    x = np.asarray(a.structure.geometry, float)
    y = np.asarray(b.structure.geometry, float)
    if x.shape != y.shape:
        return float("inf")
    x_fit = kabsch_align(x, y)
    return float(np.sqrt(np.mean(np.sum((x_fit - y) ** 2, axis=1))))


def permuted(a, b, rmsd_cutoff: float) -> bool:
    """`a` and `b` are one conformer only once equivalent atoms are exchanged: a degenerate rearrangement (a methyl
    turned by 120 degrees), not an IRC that came back to where it started."""
    return same_conformer(a, b, rmsd_cutoff) and indexwise_rmsd(a, b) >= rmsd_cutoff


def register(known: list, node, rmsd_cutoff: float) -> int:
    """`channel_search._register_route_class` by conformer: `node`'s index in `known` (representatives so far),
    appended when it matches none."""
    for i, rep in enumerate(known):
        if same_molecule(node, rep) and same_conformer(node, rep, rmsd_cutoff):
            if _energy(rep) is None and _energy(node) is not None:
                known[i] = node      # a member with an energy stands for it (the input may never have been minimized)
            return i
    known.append(node)
    return len(known) - 1


def pairs_to_search(structures: list, candidates: list, rmsd_cutoff: float) -> tuple[list, dict]:
    """The candidate pairs (indices into `structures`) worth a search: none of one conformer, and each unordered
    pair of conformers once, counting a pair's mirror image as the pair (its path is the mirror image). Keeps the
    candidates' order. Returns (pairs, {"n_same_conformer", "n_repeats"})."""
    from mepd.conformers import mirror_image
    from mepd.nodes.node import StructureNode

    known: list = []
    cls: dict = {}
    mirror_cls: dict = {}

    def of(i: int) -> int:
        if i not in cls:
            cls[i] = register(known, structures[i], rmsd_cutoff)
        return cls[i]

    def mirror_of(i: int) -> int:
        if i not in mirror_cls:
            m = StructureNode(structure=mirror_image(structures[i].structure))
            mirror_cls[i] = register(known, m, rmsd_cutoff)
        return mirror_cls[i]

    kept, seen = [], set()
    n_same = n_repeat = 0
    for i, j in candidates:
        a, b = of(i), of(j)
        if a == b:
            n_same += 1
            continue
        ma, mb = mirror_of(i), mirror_of(j)
        key = min((a, b), (b, a), (ma, mb), (mb, ma))
        if key in seen:
            n_repeat += 1
            continue
        seen.add(key)
        kept.append((i, j))
    return kept, {"n_same_conformer": n_same, "n_repeats": n_repeat}


def _energy(node) -> Optional[float]:
    try:
        e = node.energy
        return float(e) if e is not None else None
    except Exception:
        return None


def labels(species: list, smiles: str) -> list[str]:
    """A name per conformer class: the molecule, its number by energy (1 = the lowest found) and its energy over
    the lowest (kcal/mol), e.g. 'CCCC conformer 2 (+0.5 kcal/mol)'; mirror images at one energy get two numbers."""
    es = [_energy(n) for n in species]
    known = [e for e in es if e is not None]
    floor = min(known) if known else None
    order = sorted(range(len(species)), key=lambda k: (es[k] is None, es[k] if es[k] is not None else 0.0, k))
    rank = {k: n + 1 for n, k in enumerate(order)}
    out = []
    for k, e in enumerate(es):
        if e is None or floor is None:
            out.append(f"{smiles} conformer {rank[k]}")
        else:
            rel = (e - floor) * HARTREE_TO_KCAL
            out.append(f"{smiles} conformer {rank[k]} ({'0.0' if abs(rel) < 0.05 else f'{rel:+.1f}'} kcal/mol)")
    return out
