"""How `mepd channels` decides that two transition states are the same one (`mepd.compare.same_transition_state`,
`channel_search._cluster_by_ts_identity`). From the team47 audit (defects 1, 8, 9), whose tests failed on develop
7525d0e. No quantum chemistry: structures are RDKit/MMFF geometries with energies set by hand.
"""
import itertools

import numpy as np
import pytest
from qcdata.models.structure import Structure

from mepd.chain import Chain
from mepd.channel_search import _cluster_by_ts_identity, _write_multistep_group
from mepd.compare import (
    BOHR_PER_ANGSTROM, SAME_TS_ANGSTROM, SAME_TS_KCAL_MOL, same_transition_state, transition_state_fingerprint,
)
from mepd.inputs import ChainInputs
from mepd.nodes.node import StructureNode

ANGSTROM_TO_BOHR = 1.8897261246
KCAL = 627.5094740631


def _butane(dihedral_deg: float, energy_kcal: float) -> StructureNode:
    """n-Butane with its C-C-C-C dihedral held at `dihedral_deg` (MMFF), carrying `energy_kcal`."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem import rdMolTransforms as T

    mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    T.SetDihedralDeg(mol.GetConformer(), 0, 1, 2, 3, dihedral_deg)
    ff = AllChem.MMFFGetMoleculeForceField(mol, AllChem.MMFFGetMoleculeProperties(mol))
    ff.MMFFAddTorsionConstraint(0, 1, 2, 3, False, dihedral_deg, dihedral_deg, 1e4)
    ff.Minimize(maxIts=2000)
    node = StructureNode(structure=Structure(
        symbols=[a.GetSymbol() for a in mol.GetAtoms()], geometry=mol.GetConformer().GetPositions() * ANGSTROM_TO_BOHR,
        charge=0, multiplicity=1))
    node._cached_energy = energy_kcal / KCAL
    return node


def test_the_rule_has_its_own_thresholds_and_does_not_read_the_chain_inputs():
    """0.1 kcal/mol and 0.2 A, whatever `chain_inputs.node_rms_thre` / `node_ene_thre` are (those are for minima
    and path splitting; the paper's profile sets them to 1.0, the defaults are 5.0)."""
    import inspect

    assert (SAME_TS_KCAL_MOL, SAME_TS_ANGSTROM) == (0.1, 0.2)
    defaults = inspect.signature(same_transition_state).parameters
    assert (defaults["kcal_mol"].default, defaults["angstrom"].default) == (0.1, 0.2)
    assert list(inspect.signature(_cluster_by_ts_identity).parameters) == ["candidates"]   # no run inputs


def test_two_conformers_a_torsion_apart_are_two_transition_states():
    anti, gauche = _butane(180.0, 0.0), _butane(65.0, 1.6)
    clusters = _cluster_by_ts_identity([(anti, None, "ts_a"), (gauche, None, "ts_b")])
    assert len(clusters) == 2


def _partitions(nodes: dict) -> set:
    """The classes `nodes` ({label: node}) are sorted into, for every order they can come in."""
    partitions = set()
    for order in itertools.permutations(nodes):
        clusters = _cluster_by_ts_identity([(nodes[name], None, name) for name in order])
        partitions.add(frozenset(frozenset(label for _, _, label in c) for c in clusters))
    return partitions


def test_classes_do_not_depend_on_the_order_of_the_searches():
    # the audit's case: one geometry at 0, 3 and 6 kcal/mol (one class or two on develop, by order)
    apart = _partitions({name: _butane(180.0, e) for name, e in (("low", 0.0), ("mid", 3.0), ("high", 6.0))})
    assert apart == {frozenset({frozenset({"low"}), frozenset({"mid"}), frozenset({"high"})})}
    # a chain: each within 0.1 kcal/mol of the next, the ends 0.16 apart: one class in every order
    chained = _partitions({name: _butane(180.0, e) for name, e in (("a", 0.0), ("b", 0.08), ("c", 0.16), ("d", 5.0))})
    assert chained == {frozenset({frozenset({"a", "b", "c"}), frozenset({"d"})})}


def test_classes_come_lowest_first_and_members_keep_their_order():
    nodes = [("high", _butane(180.0, 6.0)), ("low_b", _butane(65.0, 1.05)), ("low_a", _butane(65.0, 1.0)),
             ("mid", _butane(180.0, 3.0))]
    clusters = _cluster_by_ts_identity([(node, None, name) for name, node in nodes])
    assert [[label for _, _, label in c] for c in clusters] == [["low_b", "low_a"], ["mid"], ["high"]]


def _chain(nodes) -> Chain:
    return Chain.model_validate({"nodes": list(nodes), "parameters": ChainInputs()})


def test_a_step_folder_holds_the_lowest_transition_state_of_that_step(tmp_path):
    def ts(energy_kcal):
        return _butane(180.0, energy_kcal)

    irc = _chain([_butane(180.0, 0.0), _butane(120.0, 3.0), _butane(65.0, 1.0)])
    # class A was found first at 9 kcal/mol and later, from another pair, at 4.5 (within the 5 kcal/mol
    # cutoff of its first member); class B once, at 5
    class_a = [(ts(9.0), irc, "ts_a_first"), (ts(4.5), irc, "ts_a_low")]
    class_b = [(ts(5.0), irc, "ts_b")]
    _write_multistep_group(tmp_path, "alternate_channel", 0, [0, 1], [[class_a, class_b]], ["start", "end"])
    step = tmp_path / "alternate_channel_0" / "step_0"
    written = float((step / "ts.energies").read_text().split()[0]) * KCAL
    assert written == pytest.approx(4.5, abs=1e-6)


# --- the rule itself -----------------------------------------------------------------------------------------


def _with(node: StructureNode, geometry=None, energy_kcal=None, symbols=None) -> StructureNode:
    update = {k: v for k, v in (("geometry", geometry), ("symbols", symbols)) if v is not None}
    new = StructureNode(structure=node.structure.model_copy(update=update))
    new._cached_energy = node.energy if energy_kcal is None else energy_kcal / KCAL
    return new


def test_a_relabelled_copy_and_a_mirror_image_are_the_same_transition_state():
    from mepd.conformers import mirror_image

    ts = _butane(65.0, 0.0)   # gauche: chiral, so its mirror image is another geometry
    geometry = np.asarray(ts.structure.geometry)
    h = [i for i, s in enumerate(ts.structure.symbols) if s == "H"]
    order = list(range(len(geometry)))
    order[h[0]], order[h[5]] = order[h[5]], order[h[0]]
    assert same_transition_state(ts, _with(ts, geometry=geometry[order]))
    mirrored = _with(ts, geometry=np.asarray(mirror_image(ts.structure).geometry))
    assert same_transition_state(ts, mirrored)
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert same_transition_state(ts, _with(ts, geometry=geometry @ rotation.T + 3.0))


def test_the_energy_threshold_is_a_tenth_of_a_kcal_per_mol():
    ts = _butane(180.0, 0.0)
    assert same_transition_state(ts, _with(ts, energy_kcal=0.09))
    assert not same_transition_state(ts, _with(ts, energy_kcal=0.11))
    assert same_transition_state(ts, _with(ts, energy_kcal=0.5), kcal_mol=1.0)


def test_the_distance_threshold_is_two_tenths_of_an_angstrom():
    """Two atoms on a line: the one distance there is, changed by 0.19 and by 0.21 A (geometries are in bohr)."""
    def pair(distance_angstrom):
        node = StructureNode(structure=Structure(symbols=["He", "He"], charge=0, multiplicity=1,
                                                 geometry=[[0, 0, 0], [0, 0, distance_angstrom * BOHR_PER_ANGSTROM]]))
        node._cached_energy = 0.0
        return node

    assert BOHR_PER_ANGSTROM == pytest.approx(ANGSTROM_TO_BOHR, rel=1e-9)
    assert same_transition_state(pair(3.0), pair(3.19))
    assert not same_transition_state(pair(3.0), pair(3.21))
    assert same_transition_state(pair(3.0), pair(3.21), angstrom=0.25)


def test_distances_are_sorted_within_element_pairs():
    """Swapping a carbon's place with a hydrogen's keeps the list of all distances as it is, but not the C-C,
    C-H and H-H lists: another structure, although a sort of all distances together cannot tell."""
    ts = _butane(180.0, 0.0)
    symbols = list(ts.structure.symbols)
    c, h = symbols.index("C"), symbols.index("H")
    swapped = list(symbols)
    swapped[c], swapped[h] = swapped[h], swapped[c]
    other = _with(ts, symbols=swapped)
    geometry = np.asarray(ts.structure.geometry)
    together = np.sort(np.linalg.norm(geometry[:, None] - geometry[None], axis=-1)[np.triu_indices(len(geometry), 1)])
    assert np.allclose(np.sort(transition_state_fingerprint(ts).distances), together)
    assert np.allclose(np.sort(transition_state_fingerprint(other).distances), together)
    assert not same_transition_state(ts, other)


def test_other_elements_are_never_the_same_transition_state():
    ts = _butane(180.0, 0.0)
    symbols = list(ts.structure.symbols)
    symbols[symbols.index("H")] = "F"
    assert not same_transition_state(ts, _with(ts, symbols=symbols))


def test_without_an_energy_distances_decide_and_the_merge_says_so(caplog):
    import logging

    ts = _butane(180.0, 0.0)
    bare = StructureNode(structure=ts.structure)
    assert transition_state_fingerprint(bare).energy is None
    assert same_transition_state(ts, bare) and not same_transition_state(_butane(65.0, 0.0), bare)
    with caplog.at_level(logging.WARNING, logger="mepd.channel_search"):
        clusters = _cluster_by_ts_identity([(ts, None, "with"), (bare, None, "without"), (_with(ts, energy_kcal=3.0), None, "up")])
    assert sorted(sorted(label for _, _, label in c) for c in clusters) == [["up", "with", "without"]]
    assert "2 comparison(s) of transition states ran without an energy" in caplog.text
    assert [label for _, _, label in clusters[0]] == ["with", "without", "up"]   # in the order given
