"""Candidate atom mappings from MAPPA, the opt-in alternative to SLAPMapper
(`AtomMappingInputs.mapper = "mappa"`).

MAPPA -- Zou, Nieto Faza, Hussain, Bernales, Aspuru-Guzik, "MAPPA: Mapping of
Atoms by Progressive Pattern Assembly with Molecular Symmetry" (arXiv
2611.25052; https://github.com/yunhzou/MAPPA-AAM, MIT) -- grows matching
fragments between the two ends, branches over alternative placements, and
returns the mappings from its minimum event count up to a slack above it.

Its bond-order input is the 0/1 adjacency of mepd's own bond graphs
(`structure_to_molecule`, the graphs SLAPMapper and `mechanism_key` read), so
one MAPPA event is one bond broken or formed, exactly as mepd counts bond
changes; bond-order changes are not events, as they are not bond changes in
mepd. A consequence: bonds broken + formed = |E_start| + |E_end| - 2 |kept|,
so every mapping of one pair has the same parity, and the counts above the
fewest go up in steps of 2.

MAPPA's own counts only window the search: each returned mapping is counted
again with mepd's exact count (`_EditCount.cost`), and the mappings with at
most U + `event_slack` bond changes are kept, U the fewest among them.

Requires the optional `mappa` package (MAPPA's README installs it from its
repository; it needs pynauty and z3-solver and builds C++17 extensions).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from qcdata.models.structure import Structure

try:
    import mappa  # noqa: F401

    HAS_MAPPA = True
except ImportError:  # pragma: no cover - exercised only without the optional dep
    HAS_MAPPA = False

BOHR_TO_ANGSTROM = 0.529177210903

# MAPPA's published standard settings (its README: discovery tolerance 2, one seed, branch cap 100, both
# directions with the single-edge sweep).
MAPPA_SEARCH = {"iso_tolerance": 2.0, "seed_count": 1, "branch_limit": 100}
# Decoding looks this many events beyond the kept window: MAPPA's event model can count a mapping above its
# exact count (on the 111,169 valid Reaction-QM pairs: by 2 for 1,992 and by 4 for 37 of 7.2 M saved
# witnesses, never below), and the extra room lets such mappings still be counted exactly and kept.
DECODE_MARGIN = 4


def _require_mappa() -> None:
    if not HAS_MAPPA:
        raise ImportError(
            "atom_mapping_inputs.mapper = 'mappa' needs the optional 'mappa' package "
            "(https://github.com/yunhzou/MAPPA-AAM: `pip install -e .` in a checkout, then its "
            "native engine, src/mappa/mappa_core/native/build_engine.py)."
        )


def adjacency(structure: Structure) -> np.ndarray:
    """mepd's bond graph (`structure_to_molecule`) as a 0/1 matrix: MAPPA's bond-order input."""
    from mepd.qcdata_structure_helpers import structure_to_molecule

    n = len(structure.symbols)
    a = np.zeros((n, n))
    for u, v in structure_to_molecule(structure).edges():
        a[int(u), int(v)] = a[int(v), int(u)] = 1.0
    return a


def mappa_witnesses(struct_start: Structure, struct_end: Structure, *, decode_slack: int) -> dict:
    """Run MAPPA (both directions) and return every saved branch witness inside each direction's decoded
    window, as start -> end atom mappings: {"mappings": [(mapping dict, model count, direction)],
    "minimum_events": {direction: int}, "minimum_proven": {direction: bool}}."""
    _require_mappa()
    from mappa import (AAMProblem, AAMSearchConfig, MolecularEndpoint, decode_events, deduplicate,
                       search_aam_directions)

    ends = [MolecularEndpoint([str(x) for x in s.symbols], np.asarray(s.geometry, dtype=float) * BOHR_TO_ANGSTROM,
                              adjacency(s)) for s in (struct_start, struct_end)]
    matched = search_aam_directions(AAMProblem(*ends), AAMSearchConfig(**MAPPA_SEARCH), direction="both", workers=1)
    decoded = decode_events(deduplicate(matched), event_slack=int(decode_slack))
    out = {"mappings": [], "minimum_events": {}, "minimum_proven": {}}
    for direction, reverse in (("forward", False), ("reverse", True)):
        events = getattr(decoded, direction)
        if events is None:
            continue
        out["minimum_events"][direction] = int(events.minimum_events)
        out["minimum_proven"][direction] = bool(getattr(events, "minimum_proven", False))
        window = events.window
        for context in sorted(window.contexts, key=lambda key: (window.branch_minima[key][0], key)):
            count = int(window.branch_minima[context][0])
            if not window.lower_bound <= count <= window.maximum:
                continue
            family, partition, cut = context
            witness = dict(events.saved_minimum(family, partition=partition, cut=cut).witness)
            if any(v is None for v in witness.values()):
                continue   # a partial mapping (an atom left unmatched)
            mapping = {int(p): int(r) for r, p in witness.items()} if reverse else \
                {int(r): int(p) for r, p in witness.items()}
            out["mappings"].append((mapping, count, direction))
    return out


def mappa_mapping_candidates(
    struct_start: Structure, struct_end: Structure, *, event_slack: int = 2,
    decode_slack: Optional[int] = None,
) -> list[tuple["AtomMapping", int]]:
    """MAPPA's mappings with at most U + `event_slack` bond changes (mepd's exact count; U the fewest among
    MAPPA's), as `(AtomMapping, bond changes)`, fewest changes first, then by atom order (deterministic).
    Mappings that differ only by the order of the end's atoms are one; partial mappings are left out.
    [] if the two ends' compositions differ."""
    from mepd.atom_mapping import AtomMapping, _EditCount

    n = len(struct_start.symbols)
    if sorted(map(str, struct_start.symbols)) != sorted(map(str, struct_end.symbols)):
        return []
    decode = int(event_slack) + DECODE_MARGIN if decode_slack is None else int(decode_slack)
    found = mappa_witnesses(struct_start, struct_end, decode_slack=decode)
    ec = _EditCount(struct_start, struct_end)
    orders = {}
    for mapping, _count, _direction in found["mappings"]:
        if len(mapping) != n or set(mapping) != set(range(n)) or set(mapping.values()) != set(range(n)):
            continue
        order = tuple(mapping[i] for i in range(n))
        if order not in orders:
            orders[order] = ec.cost(order)
    if not orders:
        return []
    fewest = min(orders.values())
    kept = sorted((c, o) for o, c in orders.items() if c <= fewest + int(event_slack))
    return [(AtomMapping(mapping=dict(enumerate(o)), cost=float(c), n_alternatives=len(kept)), c) for c, o in kept]
