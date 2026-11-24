from __future__ import annotations

import warnings

import numpy as np
import pytest
from qcdata.models.structure import Structure

pytest.importorskip("slapmapper")

from mepd.atom_mapping import (  # noqa: E402
    AtomMapping,
    check_atom_mapping,
    expand_mapping_by_symmetry,
    map_smiles_pair,
    realign_end_to_start,
    reorder_structure,
    suggest_atom_mapping,
    suggest_atom_mapping_candidates,
)
from mepd.atom_mapping import _symmetry_orbits  # noqa: E402


def _water(order=(0, 1, 2)) -> Structure:
    symbols = ["O", "H", "H"]
    geometry = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.43355001758932, 0.0, 0.95295864902809],
            [-1.43355001758932, 0.0, 0.95295864902809],
        ]
    )
    order = list(order)
    return Structure(
        symbols=[symbols[i] for i in order],
        geometry=geometry[order],
        charge=0,
        multiplicity=1,
    )


def _propene():
    """CH2=CH-CH3: C0 (=CH2, symmetric Hs 3,4), C1 (=CH-, H5), C2 (-CH3, Hs 6,7,8)."""
    symbols = ["C", "C", "C", "H", "H", "H", "H", "H", "H"]
    geometry = np.array(
        [
            [0.000, 1.303, 0.000],
            [0.000, 0.000, 0.000],
            [1.501, -0.400, 0.000],
            [-0.920, 1.860, 0.000],
            [0.920, 1.860, 0.000],
            [-0.950, -0.550, 0.000],
            [1.550, -1.030, 0.870],
            [1.550, -1.030, -0.870],
            [2.300, 0.320, 0.000],
        ]
    )
    return Structure(symbols=symbols, geometry=geometry, charge=0, multiplicity=1)


def test_suggest_atom_mapping_is_identity_for_matching_structures():
    start = _water()
    end = _water()
    atom_map = suggest_atom_mapping(start, end)
    assert atom_map.is_identity
    assert atom_map.mapping == {0: 0, 1: 1, 2: 2}


def test_suggest_atom_mapping_ignores_symmetric_atom_relabeling():
    """Swapping water's two (topologically indistinguishable) Hs isn't a
    detectable mismatch from connectivity alone -- SLAPMapper has no basis
    to prefer one equivalent mapping over another."""
    start = _water()
    end = _water(order=(0, 2, 1))
    atom_map = suggest_atom_mapping(start, end)
    assert atom_map.is_identity


def test_suggest_atom_mapping_detects_genuine_mismatch():
    start = _propene()
    # swap the whole terminal-CH2 block (C0 + its Hs) with the methyl block
    # (C2 + its Hs) -- these carbons have different local environments, so
    # this is a real, detectable mismatch.
    order = [2, 1, 0, 6, 7, 8, 5, 3, 4]
    symbols = np.asarray(start.symbols)[order]
    geometry = np.asarray(start.geometry)[order]
    end = Structure(symbols=symbols, geometry=geometry, charge=0, multiplicity=1)

    atom_map = suggest_atom_mapping(start, end)
    assert not atom_map.is_identity

    realigned = realign_end_to_start(atom_map, end)
    assert list(realigned.symbols) == list(start.symbols)
    assert np.allclose(np.asarray(realigned.geometry), np.asarray(start.geometry))


def test_check_atom_mapping_warns_only_on_genuine_mismatch():
    start = _propene()
    order = [2, 1, 0, 6, 7, 8, 5, 3, 4]
    end = Structure(
        symbols=np.asarray(start.symbols)[order],
        geometry=np.asarray(start.geometry)[order],
        charge=0,
        multiplicity=1,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_atom_mapping(start, _propene())
    assert len(caught) == 0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_atom_mapping(start, end)
    assert len(caught) == 1
    assert issubclass(caught[0].category, UserWarning)
    assert "disagrees" in str(caught[0].message)


def test_suggest_atom_mapping_returns_none_for_unbalanced_structures():
    start = _water()
    end = Structure(symbols=["O", "H"], geometry=start.geometry[:2], charge=0, multiplicity=2)
    assert suggest_atom_mapping(start, end) is None


def test_suggest_atom_mapping_candidates_returns_a_list():
    start = _water()
    end = _water()
    candidates = suggest_atom_mapping_candidates(start, end)
    assert isinstance(candidates, list)
    assert len(candidates) >= 1
    # The identity mapping must always be among the candidates (water's two
    # Hs are symmetric, so a cost-preserving swapped-H expansion is also
    # expected -- see test_suggest_atom_mapping_candidates_includes_symmetry_orbit_expansion).
    assert any(c.is_identity for c in candidates)
    for c in candidates:
        assert sorted(c.mapping.values()) == sorted(c.mapping.keys())


def test_suggest_atom_mapping_candidates_caps_at_max_candidates():
    start = _propene()
    order = [2, 1, 0, 6, 7, 8, 5, 3, 4]
    end = Structure(
        symbols=np.asarray(start.symbols)[order],
        geometry=np.asarray(start.geometry)[order],
        charge=0,
        multiplicity=1,
    )
    candidates = suggest_atom_mapping_candidates(start, end, max_candidates=1)
    assert len(candidates) <= 1


def test_suggest_atom_mapping_candidates_empty_for_unbalanced_structures():
    start = _water()
    end = Structure(symbols=["O", "H"], geometry=start.geometry[:2], charge=0, multiplicity=2)
    assert suggest_atom_mapping_candidates(start, end) == []


def test_suggest_atom_mapping_candidates_passes_break_sym_targets(monkeypatch):
    """Passing `break_sym_targets` activates SLAPMapper's own dedup
    (`_remove_isomorphic_results`) and lets it explore genuinely distinct
    tied-cost orderings its un-branched default pass would miss -- see
    `mepd/atom_mapping.py::suggest_atom_mapping_candidates`."""
    from slapmapper.core import SlapMapper

    captured = {}
    real_get_maps = SlapMapper.get_maps

    def spying_get_maps(self, lgp, **kwargs):
        captured["break_sym_targets"] = kwargs.get("break_sym_targets")
        return real_get_maps(self, lgp, **kwargs)

    monkeypatch.setattr(SlapMapper, "get_maps", spying_get_maps)

    start = _water()
    end = _water()
    suggest_atom_mapping_candidates(start, end)

    assert captured["break_sym_targets"] == list(range(len(start.symbols)))


def test_suggest_atom_mapping_candidates_survive_slapmapper_symmetry_branching_failing(monkeypatch):
    """SLAPMapper's symmetry branching can prune every result and then take
    min() of none (a 50-atom pair did): the candidates then come from its
    un-branched pass, not from no mapping at all."""
    from slapmapper.core import SlapMapper

    real_get_maps = SlapMapper.get_maps

    def failing_with_targets(self, lgp, **kwargs):
        if kwargs.get("break_sym_targets"):
            raise ValueError("min() iterable argument is empty")
        return real_get_maps(self, lgp, **kwargs)

    monkeypatch.setattr(SlapMapper, "get_maps", failing_with_targets)
    start = _propene()
    order = [2, 1, 0, 6, 7, 8, 5, 3, 4]
    end = Structure(symbols=np.asarray(start.symbols)[order], geometry=np.asarray(start.geometry)[order],
                    charge=0, multiplicity=1)
    candidates = suggest_atom_mapping_candidates(start, end, max_candidates=5)
    assert candidates and not candidates[0].is_identity
    for c in candidates:
        assert [end.symbols[c.mapping[i]] for i in range(len(start.symbols))] == list(start.symbols)


def test_suggest_atom_mapping_candidates_includes_symmetry_orbit_expansion():
    """Water's two Hs are topologically interchangeable -- SLAPMapper's own
    `_remove_isomorphic_results` collapses the swapped-H relabeling as
    graph-redundant with the identity mapping, but `suggest_atom_mapping_candidates`
    fills unused --atom-mapping-candidates budget with `expand_mapping_by_symmetry`
    expansions of it anyway, since a symmetry-equivalent mapping isn't
    necessarily geometrically equivalent for a specific input conformer.
    So water should yield the identity mapping AND the swapped-H mapping,
    both at the same (zero) cost."""
    start = _water()
    end = _water()
    candidates = suggest_atom_mapping_candidates(start, end, max_candidates=20)

    assert len(candidates) == 2
    assert any(c.is_identity for c in candidates)
    assert any(c.mapping == {0: 0, 1: 2, 2: 1} for c in candidates)
    assert all(c.cost == candidates[0].cost for c in candidates)


def test_reorder_structure_permutes_symbols_and_geometry():
    start = _water()
    reordered = reorder_structure(start, [2, 0, 1])
    assert list(reordered.symbols) == ["H", "O", "H"]
    assert np.allclose(np.asarray(reordered.geometry)[1], np.asarray(start.geometry)[0])


def test_map_smiles_pair_builds_atom_count_consistent_structures():
    start, end = map_smiles_pair("CC=O", "OC=C")
    assert len(start.symbols) == len(end.symbols)
    assert sorted(start.symbols) == sorted(end.symbols)


def test_symmetry_orbits_finds_waters_two_equivalent_hs():
    orbits = _symmetry_orbits(_water())
    assert orbits == [[1, 2]]


def _propene_bohr() -> Structure:
    """`_propene()`'s geometry is written in Angstrom-scale numbers but
    stored directly as `Structure.geometry` (which is otherwise always
    Bohr internally, e.g. `_water()`'s fixture) -- harmless for the
    graph-only comparisons `suggest_atom_mapping` relies on (self-consistent
    "wrong" scale on both sides), but `_symmetry_orbits` round-trips through
    `Structure.to_xyz()` (a real Bohr->Angstrom conversion), which shrinks
    already-Angstrom-scale numbers down to unphysically short "Angstrom"
    bond lengths RDKit can't perceive bonds from. Rescale properly for
    these tests specifically rather than touch the shared fixture."""
    from qcref.constants import ANGSTROM_TO_BOHR

    base = _propene()
    return Structure(
        symbols=base.symbols,
        geometry=np.asarray(base.geometry) * ANGSTROM_TO_BOHR,
        charge=base.charge,
        multiplicity=base.multiplicity,
    )


def test_symmetry_orbits_finds_propenes_ch2_and_ch3_groups():
    """C0 (=CH2, Hs 3,4) and C2 (-CH3, Hs 6,7,8) are each their own orbit,
    matching this file's own fixture docstring."""
    orbits = {frozenset(o) for o in _symmetry_orbits(_propene_bohr())}
    assert frozenset({3, 4}) in orbits
    assert frozenset({6, 7, 8}) in orbits


def test_symmetry_orbits_empty_for_fully_asymmetric_structure():
    start = _propene_bohr()
    order = [2, 1, 0, 6, 7, 8, 5, 3, 4]
    asymmetric = Structure(
        symbols=np.asarray(start.symbols)[order],
        geometry=np.asarray(start.geometry)[order],
        charge=0,
        multiplicity=1,
    )
    # Still propene under the hood -- same orbits as the original, just
    # reindexed. Confirms _symmetry_orbits tracks whatever indices this
    # specific structure's atoms sit at, not a fixed/hardcoded set.
    orbits = {frozenset(o) for o in _symmetry_orbits(asymmetric)}
    assert len(orbits) == 2


def test_expand_mapping_by_symmetry_swaps_waters_hs():
    start = _water()
    end = _water()
    identity = AtomMapping(mapping={0: 0, 1: 1, 2: 2}, cost=0, n_alternatives=1)

    expansions = expand_mapping_by_symmetry(identity, start, end)

    assert len(expansions) == 1
    assert expansions[0].mapping == {0: 0, 1: 2, 2: 1}
    assert expansions[0].cost == identity.cost


def test_expand_mapping_by_symmetry_produces_valid_cost_preserving_mappings():
    start = _propene_bohr()
    order = [2, 1, 0, 6, 7, 8, 5, 3, 4]
    end = Structure(
        symbols=np.asarray(start.symbols)[order],
        geometry=np.asarray(start.geometry)[order],
        charge=0,
        multiplicity=1,
    )
    atom_map = suggest_atom_mapping(start, end)
    # propene's own orbits (CH2's 2 Hs, CH3's 3 Hs) give real expansions here.
    expansions = expand_mapping_by_symmetry(atom_map, start, end)
    assert len(expansions) > 0
    for expansion in expansions:
        assert sorted(expansion.mapping.values()) == sorted(expansion.mapping.keys())
        assert expansion.cost == atom_map.cost
        assert expansion.mapping != atom_map.mapping


def test_expand_mapping_by_symmetry_respects_max_expansions():
    start = _propene_bohr()
    order = [2, 1, 0, 6, 7, 8, 5, 3, 4]
    end = Structure(
        symbols=np.asarray(start.symbols)[order],
        geometry=np.asarray(start.geometry)[order],
        charge=0,
        multiplicity=1,
    )
    atom_map = suggest_atom_mapping(start, end)
    expansions = expand_mapping_by_symmetry(atom_map, start, end, max_expansions=1)
    assert len(expansions) == 1


# --- per-mechanism candidates -------------------------------------------------


def _claisen():
    """Allyl vinyl ether -> pent-4-enal: SLAPMapper (binary, bond orders
    ignored) ties the [3,3] shift with a [1,3] shift."""
    return map_smiles_pair("C=CCOC=C", "C=CCCC=O")


def test_expand_mapping_fully_takes_the_cross_product_of_orbits():
    from mepd.atom_mapping import expand_mapping_fully

    propene = _propene_bohr()
    identity = AtomMapping(mapping={i: i for i in range(9)}, cost=0, n_alternatives=1)
    variants = expand_mapping_fully(identity, propene, propene)
    # CH2's 2 H (2!) x CH3's 3 H (3!), jointly -- unlike expand_mapping_by_symmetry,
    # which permutes one orbit at a time
    assert len(variants) == 12
    assert variants[0].mapping == identity.mapping
    assert len({tuple(v.as_order()) for v in variants}) == 12
    assert len(expand_mapping_fully(identity, propene, propene, max_variants=5)) == 5


def test_expand_mapping_fully_keeps_every_start_bond():
    """Ethane's six hydrogens are one symmetry orbit: 720 free permutations,
    but only 72 keep each hydrogen on a carbon of its own. Only those 72 are
    the same mechanism, and the lowest-RMSD one comes first after the input."""
    from mepd.atom_mapping import expand_mapping_fully
    from mepd.qcdata_structure_helpers import structure_to_molecule

    xyz = np.array([[0, 0, 0.77], [0, 0, -0.77], [1.02, 0, 1.16], [-0.51, 0.88, 1.16], [-0.51, -0.88, 1.16],
                    [-1.02, 0, -1.16], [0.51, 0.88, -1.16], [0.51, -0.88, -1.16]]) * 1.8897259886
    ethane = Structure(symbols=["C", "C"] + ["H"] * 6, geometry=xyz, charge=0, multiplicity=1)
    identity = AtomMapping(mapping={i: i for i in range(8)}, cost=0, n_alternatives=1)
    variants = expand_mapping_fully(identity, ethane, ethane, max_variants=10_000)
    assert len(variants) == 72
    bonds = {frozenset(e) for e in structure_to_molecule(ethane).edges()}
    for v in variants:
        assert {frozenset((v.mapping[a], v.mapping[b])) for a, b in bonds} == bonds
    assert len(expand_mapping_fully(identity, ethane, ethane, max_variants=5)) == 5


def test_suggest_mechanism_candidates_keeps_both_claisen_mechanisms_fully_expanded():
    from mepd.atom_mapping import mechanism_key, suggest_mechanism_candidates

    start, end = _claisen()
    groups = suggest_mechanism_candidates(start, end)
    assert len(groups) == 2  # [3,3] and [1,3]
    for key, maps in groups.items():
        # every mechanism gets its own symmetry variants, not only the first
        assert len(maps) > 1
        for m in maps[:3]:
            assert mechanism_key(start, realign_end_to_start(m, end)) == key


def test_select_per_mechanism_keeps_a_non_slapmapper_ordering_as_its_own_mechanism():
    """An input ordering that isn't one of SLAPMapper's minimal-cost mappings
    is still what the user handed in, so it is kept as a separate mechanism
    rather than silently dropped: its heavy atoms as handed in, its
    hydrogens placed among its symmetry variants like any mechanism's."""
    from mepd.atom_mapping import mechanism_key
    from mepd.atom_mapping_selection import select_per_mechanism
    from mepd.inputs import RunInputs

    start, end = _claisen()
    choices = select_per_mechanism(start, end, "geodesic-distance", RunInputs())
    assert len(choices) == 3
    heavy = [i for i, symbol in enumerate(start.symbols) if symbol != "H"]
    (given,) = [c for c in choices if c.key == mechanism_key(start, end)]
    assert given.n_variants > 1 and mechanism_key(start, given.winner.end_structure) == given.key
    assert given.winner.atom_map is None or all(given.winner.atom_map.mapping[i] == i for i in heavy)


def test_select_per_mechanism_returns_one_best_variant_per_mechanism():
    from mepd.atom_mapping import mechanism_key
    from mepd.atom_mapping_selection import select_per_mechanism
    from mepd.inputs import RunInputs

    start, end = _claisen()
    # as in `channels`, the product has already been put in one of
    # SLAPMapper's orderings, so "identity" is a variant of a real mechanism
    end = realign_end_to_start(suggest_atom_mapping(start, end), end)
    choices = select_per_mechanism(start, end, "geodesic-distance", RunInputs())
    assert len(choices) == 2
    assert [c.score for c in choices] == sorted(c.score for c in choices)
    for c in choices:
        assert mechanism_key(start, c.winner.end_structure) == c.key
        assert c.n_variants > 1


# A KAIST pair (12 atoms: Cl, S and a C=O move) for which SLAPMapper returns
# two distinct minimal-cost correspondences. Angstrom.
_KAIST_START = """
Cl -2.384534 0.639125 1.072206
C -0.631910 0.925017 1.234981
C -0.151196 0.595778 2.607643
Cl -0.305177 -1.062457 3.101279
C 0.405963 1.455997 3.444777
Cl 0.639359 3.139444 3.105578
C 0.240972 0.161256 0.232729
O 1.407871 0.417397 0.145635
S -0.588545 -1.074590 -0.711840
H -0.458772 1.984282 1.051943
H 0.770309 1.154328 4.417790
H 0.525049 -1.458812 -1.351796
"""
_KAIST_END = """
Cl -1.055472 -2.273324 0.491636
C -0.121403 -1.260031 -0.549694
C -0.355023 0.023878 -0.774880
Cl -1.653886 0.886369 -0.029713
C 0.503172 0.810936 -1.705274
Cl 1.504309 2.023320 -0.830947
C -0.325003 -0.009849 3.059158
O -1.417284 -0.225484 3.346249
S 1.136904 0.280101 2.680148
H 0.705873 -1.769776 -1.027570
H -0.108576 1.362468 -2.419244
H 1.186489 0.151192 -2.239868
"""


def _from_rows(text):
    from qcref.constants import ANGSTROM_TO_BOHR

    rows = [ln.split() for ln in text.strip().splitlines()]
    return Structure(symbols=[r[0] for r in rows],
                     geometry=np.array([[float(v) for v in r[1:4]] for r in rows]) * ANGSTROM_TO_BOHR,
                     charge=0, multiplicity=1)


def test_every_slapmapper_result_is_its_own_mechanism(monkeypatch):
    """Distinct SLAPMapper results are never merged into one mechanism, even
    when their coarse name (bonds broken and formed, by element and symmetry
    class) is the same -- here forced to collide. Each keeps its own key, the
    same however often it is computed (the keys group conformer pairs)."""
    import mepd.atom_mapping as am

    start, end = _from_rows(_KAIST_START), _from_rows(_KAIST_END)
    honest = am.suggest_mechanism_candidates(start, end)
    assert len(honest) == 2
    monkeypatch.setattr(am, "mechanism_key", lambda a, b: "break X | form Y")
    forced = am.suggest_mechanism_candidates(start, end)
    assert len(forced) == 2 and all(k.startswith("break X | form Y [centre ") for k in forced)
    assert sorted(len(v) for v in forced.values()) == sorted(len(v) for v in honest.values())
    assert list(am.suggest_mechanism_candidates(start, end)) == list(forced)


# --- explored mechanisms (relays and exchanges beyond SLAPMapper's minimal-edit ones) ---

_MAPPING_DATA = __import__("pathlib").Path(__file__).parent / "data" / "mapping"


def _scrambled(name, seed=0):
    start = Structure.open(_MAPPING_DATA / f"{name}_start.xyz")
    end = Structure.open(_MAPPING_DATA / f"{name}_end.xyz")
    perm = list(np.random.default_rng(seed).permutation(len(end.symbols)))
    return start, reorder_structure(end, perm)


def test_explore_finds_the_water_relay_and_calls_water_catalytic():
    from mepd.atom_mapping import catalytic_participants, explore_mechanisms

    start, end = _scrambled("keto_enol_1water")
    base = suggest_atom_mapping(start, end)
    explored = explore_mechanisms(start, end, [base], max_new=10)
    assert explored
    tags = [catalytic_participants(start, realign_end_to_start(m, end)) for m in explored]
    assert ["H2O"] in tags  # the proton passes through the water, which is regenerated


def test_explore_puts_proton_shuttles_before_h_moved_through_carbon():
    from mepd.atom_mapping import _EditCount, catalytic_participants, explore_mechanisms

    start, end = _scrambled("keto_enol_1water")
    explored = explore_mechanisms(start, end, [suggest_atom_mapping(start, end)], max_new=10)
    ec = _EditCount(start, end)
    keys = [(int(m.cost), ec.carbon_h_changes(m.as_order())) for m in explored]
    assert keys == sorted(keys)
    # at 4 bond changes the relay through the water's O-H comes before an H shuffled on carbon
    tied = [m for m in explored if int(m.cost) == 4]
    assert catalytic_participants(start, realign_end_to_start(tied[0], end)) == ["H2O"]
    assert any(ec.carbon_h_changes(m.as_order()) > ec.carbon_h_changes(tied[0].as_order()) for m in tied)


def test_explore_searches_once_for_all_conformer_pairs_of_a_reaction(monkeypatch):
    """Another conformer pair (same bonds, other coordinates) gets the first pair's routes without a new search."""
    import mepd.atom_mapping as am

    start, end = _scrambled("keto_enol_1water")
    base = suggest_atom_mapping(start, end)
    am._EXPLORED.clear()
    first = am.explore_mechanisms(start, end, [base], max_new=10)
    assert len(am._EXPLORED) == 1
    moved = Structure(symbols=start.symbols, geometry=np.asarray(start.geometry) * 1.001, charge=start.charge,
                      multiplicity=start.multiplicity)
    monkeypatch.setattr(am, "_explore_routes", lambda *a, **k: pytest.fail("searched again"))
    again = am.explore_mechanisms(moved, end, [base], max_new=10)
    assert [(m.as_order(), m.cost, m.n_alternatives, m.explored) for m in again] == \
        [(m.as_order(), m.cost, m.n_alternatives, m.explored) for m in first]
    monkeypatch.undo()
    am._EXPLORED.clear()   # and the memo holds what a fresh search gives
    fresh = am.explore_mechanisms(start, end, [base], max_new=10)
    assert [m.as_order() for m in fresh] == [m.as_order() for m in first]
    assert len(am.explore_mechanisms(start, end, [base], max_new=3)) == 3   # other settings: their own search


def test_explore_does_not_list_slapmappers_mechanism_again_through_the_other_methyl():
    """Acetone's enolisation through its other methyl is SLAPMapper's own mechanism with symmetry-equivalent
    atoms: it was listed (and searched) again as 'explored: <the same bonds>'. Pruned only with a molecule asked
    for (--explore-molecule; as on develop otherwise)."""
    from mepd.atom_mapping import (_EditCount, atoms_of_molecule, explore_mechanisms, mechanism_key,
                                   suggest_mechanism_candidates)

    start, end = _scrambled("keto_enol_1water")
    base = suggest_atom_mapping(start, end)
    own = mechanism_key(start, realign_end_to_start(base, end))
    # few symmetry variants kept, as when the symmetry group is larger than the cap (acetone beside proline)
    keys = list(suggest_mechanism_candidates(start, end, explore=10, max_variants_per_mechanism=2,
                                             explore_molecule="CC(C)=O"))
    assert keys[0] == own and f"explored: {own}" not in keys
    ec = _EditCount(start, end)
    explored = explore_mechanisms(start, end, [base], max_new=10, through=atoms_of_molecule(start, "CC(C)=O"))
    assert len(explored) == 10 and not any(ec.relabels(base.as_order(), m.as_order()) for m in explored)


def test_explore_molecule_keeps_slapmappers_mechanism_and_the_explored_ones_through_that_molecule():
    from mepd.atom_mapping import _EditCount, atoms_of_molecule, explore_mechanisms, suggest_mechanism_candidates

    start, end = _scrambled("keto_enol_1water")
    water, acetone = atoms_of_molecule(start, "O"), atoms_of_molecule(start, "CC(C)=O")
    assert len(water) == 3 and len(acetone) == 10 and not water & acetone
    assert atoms_of_molecule(start, "CCO") == frozenset()
    base = suggest_atom_mapping(start, end)
    ec = _EditCount(start, end)
    everything = explore_mechanisms(start, end, [base], max_new=1000, through=frozenset(range(len(start.symbols))))
    through = explore_mechanisms(start, end, [base], max_new=4, through=water)
    # the best-ranked of the mechanisms with a changed bond on the water, in the ranking's order
    assert [m.as_order() for m in through] == \
        [m.as_order() for m in everything if ec.changed_atoms(m.as_order()) & water][:4]
    assert len(through) == 4 and len(everything) > len([m for m in everything if ec.changed_atoms(m.as_order()) & water])
    plain = list(suggest_mechanism_candidates(start, end))
    keys = list(suggest_mechanism_candidates(start, end, explore=4, explore_molecule="O"))
    assert keys[:len(plain)] == plain and len(keys) > len(plain)        # SLAPMapper's own, water untouched, kept
    assert all("H2O" in k for k in keys[len(plain):])
    with pytest.raises(ValueError, match="no molecule of the start"):
        suggest_mechanism_candidates(start, end, explore=4, explore_molecule="CCO")


def test_explore_lists_a_mechanism_once_not_again_through_symmetry_equivalent_atoms():
    """The water relay from acetone's other methyl is the water relay: one mechanism, listed once, and the
    place the copy took goes to the next mechanism in the ranking."""
    import mepd.atom_mapping as am

    start, end = _scrambled("keto_enol_1water")
    base = suggest_atom_mapping(start, end)
    ec = am._EditCount(start, end)
    am._EXPLORED.clear()
    every_atom = frozenset(range(len(start.symbols)))      # (a molecule asked for: here any atom of the start)
    explored = [tuple(m.as_order()) for m in am.explore_mechanisms(start, end, [base], max_new=10, through=every_atom)]
    assert len(explored) == 10
    assert not any(ec.same_mechanism(a, b) for k, b in enumerate(explored) for a in [base.as_order(), *explored[:k]])
    assert all(ec.same_mechanism(a, a) for a in explored)
    # every route found, ranked: the kept ones are its first 10 that repeat no earlier kept one
    everything = [tuple(m.as_order()) for m in am.explore_mechanisms(start, end, [base], max_new=10_000,
                                                                     through=every_atom)]
    assert explored == everything[:10]
    costs = [(int(ec.cost(o)), ec.carbon_h_changes(o)) for o in everything]
    assert costs == sorted(costs)                                   # still in the ranking's order


def test_without_a_molecule_asked_for_explore_lists_routes_as_on_develop():
    """Without a molecule asked for, symmetry-equivalent routes are not pruned (as on develop, so that
    `mepd discovery expand`, which explores 2 mechanisms, is unchanged): the best-ranked new routes by edit count."""
    import mepd.atom_mapping as am

    start, end = _scrambled("keto_enol_1water")
    base = suggest_atom_mapping(start, end)
    ec = am._EditCount(start, end)
    am._EXPLORED.clear()
    plain = [tuple(m.as_order()) for m in am.explore_mechanisms(start, end, [base], max_new=10)]
    pruned = [tuple(m.as_order()) for m in am.explore_mechanisms(start, end, [base], max_new=10,
                                                                 through=frozenset(range(len(start.symbols))))]
    assert len(plain) == 10 and plain != pruned
    assert any(ec.relabels(base.as_order(), o) or any(ec.same_mechanism(a, o) for a in plain[:k])
               for k, o in enumerate(plain))


def test_same_mechanism_sees_equivalent_atoms_of_the_end_too():
    """HO-CH=CH-OH -> HO-CH2-CH=O: the H of either OH to the far carbon is one mechanism, also when the two H
    of the new CH2 are numbered the other way round (a symmetry of the end, not of the start)."""
    from mepd.atom_mapping import _EditCount

    sym = ["C", "C", "O", "O", "H", "H", "H", "H"]
    xyz = [[0, 0, 0], [2.5, 0, 0], [-1.3, 2.2, 0], [3.8, 2.2, 0], [5.5, 1.9, 0], [-1.0, -1.8, 0], [3.5, -1.8, 0], [-3.0, 1.9, 0]]
    end = [[0, 0, 0], [2.6, 0.9, 0], [-1.3, 2.4, 0], [3.9, 2.9, 0], [-1.0, -1.2, 1.7], [-1.0, -1.2, -1.7], [3.5, -0.9, 0], [-3.0, 2.1, 0]]
    start = Structure(symbols=sym, geometry=np.array(xyz, dtype=float), charge=0, multiplicity=1)
    ec = _EditCount(start, Structure(symbols=sym, geometry=np.array(end, dtype=float), charge=0, multiplicity=1))
    base, mirror, twisted = (0, 1, 2, 3, 4, 5, 6, 7), (1, 0, 3, 2, 7, 6, 5, 4), (1, 0, 3, 2, 7, 6, 4, 5)
    if ec.cost(base) != 2:
        pytest.skip("bond perception did not give the two graphs this test is about")
    assert ec.relabels(base, mirror) and not ec.relabels(base, twisted)
    assert ec.same_mechanism(base, mirror) and ec.same_mechanism(base, twisted)
    assert not ec.same_mechanism(base, (0, 1, 2, 3, 7, 5, 6, 4))    # 4 bond changes: another mechanism


def test_explore_finds_the_methyl_relay_through_ch3i():
    from mepd.atom_mapping import catalytic_participants, explore_mechanisms

    start, end = _scrambled("methyl_relay")
    explored = explore_mechanisms(start, end, [suggest_atom_mapping(start, end)], max_new=10)
    assert any(catalytic_participants(start, realign_end_to_start(m, end)) == ["CH3I"] for m in explored)


def test_suggest_mechanism_candidates_adds_explored_routes_only_when_asked():
    from mepd.atom_mapping import suggest_mechanism_candidates

    start, end = _scrambled("keto_enol_1water")
    plain = suggest_mechanism_candidates(start, end)
    explored = suggest_mechanism_candidates(start, end, explore=10)
    assert not any(k.startswith("explored:") for k in plain)
    new = [k for k in explored if k.startswith("explored:")]
    assert new and set(plain) <= set(explored)
    assert any("[catalytic: H2O]" in k for k in new)
    # every explored mechanism is a different correspondence from SLAPMapper's
    orders = [tuple(v.as_order()) for vs in explored.values() for v in vs]
    assert len(orders) == len(set(orders))


def test_catalytic_participants_ignores_spectators_and_changed_reactants():
    from mepd.atom_mapping import catalytic_participants

    start, end = _scrambled("keto_enol_1water")
    direct = suggest_atom_mapping(start, end)
    # SLAPMapper's direct transfer leaves the water out of it: nothing catalytic
    assert catalytic_participants(start, realign_end_to_start(direct, end)) == []


def test_snap_places_each_mechanism_once_per_pair_and_other_variants_ends_are_not_built(monkeypatch):
    """Per conformer pair and mechanism, snap ran twice on the same aligned end (for the symmetry variants
    and again for its picks), and every variant's reordered end was built though snap reads the first."""
    import qcinf.algorithms.snap as snap_module

    import mepd.atom_mapping as am
    from mepd.atom_mapping_selection import select_per_mechanism, snap_choice
    from mepd.inputs import RunInputs

    start, end = _scrambled("keto_enol_1water")
    run_inputs = RunInputs()
    run_inputs.atom_mapping_inputs.explore_mechanisms = 3
    run_inputs.atom_mapping_inputs.explore_molecule = "O"
    calls, built = [], []
    real_snap, real_realign, real_once = snap_module.snap_rmsd_align_assign, am.realign_end_to_start, am._once
    monkeypatch.setattr(snap_module, "snap_rmsd_align_assign", lambda *a, **k: calls.append(1) or real_snap(*a, **k))
    monkeypatch.setattr(am, "realign_end_to_start", lambda m, e: built.append(1) or real_realign(m, e))
    am._PER_GEOMETRY.clear()
    choices = select_per_mechanism(start, end, "snap", run_inputs)
    groups = am.suggest_mechanism_candidates(start, end, explore=3, explore_molecule="O")
    assert len(choices) == len(groups) >= 3
    n_calls = len(calls)
    monkeypatch.setattr(am, "_once", lambda what, structures, compute: compute())
    select_per_mechanism(start, end, "snap", run_inputs)
    assert len(calls) - n_calls == n_calls + len(am.SNAP_SETTINGS) * len(choices)   # the picks' second run
    monkeypatch.setattr(am, "_once", real_once)
    assert sum(len(v) for v in groups.values()) > 3 * len(built)
    # the same choice as with every variant's end built and nothing remembered
    from mepd.atom_mapping_selection import MappingCandidate

    for choice in choices:
        am._PER_GEOMETRY.clear()
        cands = [MappingCandidate(label=f"{choice.key} #{n}", end_structure=real_realign(m, end), atom_map=m)
                 for n, m in enumerate(groups[choice.key])]
        score, best, _ = snap_choice(cands, start, run_inputs, use_path=False)
        assert score == choice.score and best.atom_map.as_order() == choice.winner.atom_map.as_order()
        assert np.array_equal(best.end_structure.geometry, choice.winner.end_structure.geometry)
        assert choice.n_variants == len(cands)
