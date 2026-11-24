"""Identity reactions in `mepd channels`: a pair whose start and end are one species with other atoms bonded
(Cl- + CH3Cl -> ClCH3 + Cl-) is a reaction (team47 audit, defect 2). `mepd.compare.same_atoms_bonded` is the one
notion, used by the mapping check, by MSMEP's two identical-endpoints checks and by the classification; pairs
that are not identity reactions, and two conformers of one species, are treated as before.
No quantum chemistry: path searches, transition states and IRCs are replaced by hand-made structures."""
import logging

import numpy as np
import pytest
from qcdata.models.structure import Structure

from mepd import channel_search
from mepd.chain import Chain
from mepd.channel_search import _discover_channels, read_channels
from mepd.cli_common import TsIrcResult, _check_endpoint_atom_mapping, _load_structure_from_smiles_or_xyz
from mepd.compare import same_atoms_bonded, same_molecule
from mepd.inputs import ChainInputs, RunInputs
from mepd.msmep import MSMEP
from mepd.nodes.node import StructureNode

ANGSTROM_TO_BOHR = 1.8897261246
KCAL = 627.5094740631


def _node(symbols, xyz_angstrom, charge=0, energy_kcal=0.0) -> StructureNode:
    node = StructureNode(structure=Structure(symbols=list(symbols), geometry=np.asarray(xyz_angstrom) * ANGSTROM_TO_BOHR,
                                             charge=charge, multiplicity=1))
    node._cached_energy = energy_kcal / KCAL
    return node


def _species(smiles: str, energy_kcal: float = 0.0) -> StructureNode:
    node = StructureNode(structure=_load_structure_from_smiles_or_xyz(smiles, None, None))
    node._cached_energy = energy_kcal / KCAL
    return node


def _chain(nodes) -> Chain:
    return Chain.model_validate({"nodes": list(nodes), "parameters": ChainInputs()})


def _sn2(d_bonded_first: float, d_bonded_second: float, energy_kcal: float = 0.0) -> StructureNode:
    """Cl- + CH3Cl on a line: Cl(4)-C distance, C-Cl(5) distance (Angstrom). 1.8/3.2 is Cl(4) bonded."""
    tilt = 0.33 * np.sign(d_bonded_second - d_bonded_first)
    hydrogens = [[1.03 * np.cos(a), 1.03 * np.sin(a), tilt] for a in (0.0, 2.094, 4.189)]
    return _node(["C", "H", "H", "H", "Cl", "Cl"], [[0, 0, 0], *hydrogens, [0, 0, -d_bonded_first],
                                                    [0, 0, d_bonded_second]], charge=-1, energy_kcal=energy_kcal)


def _renumbered(node: StructureNode, i: int, j: int) -> StructureNode:
    """`node` with atoms i and j (one element) exchanged in the atom order: the same molecule, numbered otherwise."""
    order = list(range(len(node.structure.symbols)))
    order[i], order[j] = order[j], order[i]
    assert node.structure.symbols[i] == node.structure.symbols[j]
    new = StructureNode(structure=node.structure.model_copy(update={"geometry": np.asarray(node.structure.geometry)[order]}))
    new._cached_energy = node.energy
    return new


def _acetaldehyde_renumbered() -> tuple[StructureNode, StructureNode]:
    """Acetaldehyde twice: as embedded, and with its two carbons exchanged in the atom order."""
    a = _species("CC=O")
    carbons = [k for k, s in enumerate(a.structure.symbols) if s == "C"]
    return a, _renumbered(a, *carbons)


def _discover(tmp_path, monkeypatch, start, end, steps: dict):
    """_discover_channels on `steps` ({label: (ts node, irc chain) or None}), with nothing computed."""
    tasks = [(label, start) for label in steps]
    monkeypatch.setattr(channel_search, "_collect_ts_guess_tasks", lambda *a, **k: tasks)

    def once(node, label, ts_dir, run_inputs, charge, multiplicity):
        found = steps[label]
        return None if found is None else TsIrcResult(ts_node=found[0], irc_chain=found[1])

    monkeypatch.setattr(channel_search, "_ts_and_irc_once", once)
    monkeypatch.setattr(channel_search, "_load_ts_and_irc_from_disk", lambda *a, **k: None)
    tmp_path.mkdir(parents=True, exist_ok=True)
    return _discover_channels(tmp_path, start, end, RunInputs(), int(start.structure.charge), 1, workers=1)


# --- the notion ----------------------------------------------------------------------------------------------


def test_same_atoms_bonded_tells_an_identity_reaction_from_two_conformers():
    start, end = _sn2(1.80, 3.20), _sn2(3.20, 1.80)
    assert same_molecule(start, end) and not same_atoms_bonded(start, end)
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Chem import rdMolTransforms as T

    mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    geometries = []
    for dihedral in (180.0, 65.0):
        T.SetDihedralDeg(mol.GetConformer(), 0, 1, 2, 3, dihedral)
        geometries.append(mol.GetConformer().GetPositions() * ANGSTROM_TO_BOHR)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    anti, gauche = (StructureNode(structure=Structure(symbols=symbols, geometry=g, charge=0, multiplicity=1))
                    for g in geometries)
    assert same_molecule(anti, gauche) and same_atoms_bonded(anti, gauche)


def test_same_atoms_bonded_refuses_what_it_cannot_compare():
    start = _sn2(1.80, 3.20)
    other_order = _node(["Cl", "C", "H", "H", "H", "Cl"], np.zeros((6, 3)) + np.arange(6)[:, None], charge=-1)
    with pytest.raises(ValueError, match="same elements in the same order"):
        same_atoms_bonded(start, other_order)
    no_graph = StructureNode(structure=start.structure, has_molecular_graph=False)
    with pytest.raises(ValueError, match="no bond graph"):
        same_atoms_bonded(start, no_graph)


# --- the classification (the audit's two tests, then what must not change) -----------------------------------


def test_identity_sn2_transition_state_is_reported(tmp_path, monkeypatch):
    start, end = _sn2(1.80, 3.20), _sn2(3.20, 1.80)
    ts = _sn2(2.30, 2.30, energy_kcal=10.0)
    _discover(tmp_path, monkeypatch, start, end, {"ts_pair_0_1_leaf_0": (ts, _chain([start, ts, end]))})
    found = read_channels(tmp_path, charge=-1, multiplicity=1)
    assert len(found.direct) + len(found.offtarget) == 1
    assert len(found.direct) == 1   # a channel of the pair, not an off-target exit


def test_a_verified_transition_state_is_not_counted_as_failed(tmp_path, monkeypatch, caplog):
    start, end = _sn2(1.80, 3.20), _sn2(3.20, 1.80)
    ts = _sn2(2.30, 2.30, energy_kcal=10.0)
    with caplog.at_level(logging.INFO, logger="mepd.channel_search"):
        _discover(tmp_path, monkeypatch, start, end, {"ts_pair_0_1_leaf_0": (ts, _chain([start, ts, end]))})
    assert "0 failed" in caplog.text
    assert "an identity reaction" in caplog.text and "WARNING" not in caplog.text


def test_in_an_identity_pair_a_conformer_change_is_still_no_step_and_another_species_is_off_target(tmp_path, monkeypatch, caplog):
    start, end = _sn2(1.80, 3.20), _sn2(3.20, 1.80)
    ts = _sn2(2.30, 2.30, energy_kcal=10.0)
    elsewhere = _sn2(3.20, 3.20, energy_kcal=30.0)   # both chlorides off: another species
    with caplog.at_level(logging.INFO, logger="mepd.channel_search"):
        _discover(tmp_path, monkeypatch, start, end, {
            "ts_pair_0_1_leaf_0": (ts, _chain([start, ts, _sn2(1.85, 3.30)])),    # the same atoms bonded at both ends
            "ts_pair_0_2_leaf_0": (ts, _chain([start, ts, elsewhere]))})
    found = read_channels(tmp_path, charge=-1, multiplicity=1)
    assert (len(found.direct), len(found.offtarget)) == (0, 1)


def test_an_ordinary_pair_is_classified_as_before(tmp_path, monkeypatch, caplog):
    """Two species: a step between them is a channel; an IRC between two conformers of the start is dropped and
    counted; so is a degenerate step of the start (the same species, other atoms bonded), as on develop."""
    start, end = _species("CC=O"), _species("C=CO", 5.0)
    ts = _species("CC=O", 60.0)
    start_again, start_renumbered = _acetaldehyde_renumbered()
    assert same_molecule(start_again, start_renumbered) and not same_atoms_bonded(start_again, start_renumbered)
    with caplog.at_level(logging.INFO, logger="mepd.channel_search"):
        _discover(tmp_path, monkeypatch, start, end, {
            "ts_pair_0_1_leaf_0": (ts, _chain([start, ts, end])),
            "ts_pair_0_2_leaf_0": (ts, _chain([start, ts, _species("CC=O", 0.4)])),
            "ts_pair_0_3_leaf_0": (ts, _chain([start_again, ts, start_renumbered]))})
    found = read_channels(tmp_path, charge=0, multiplicity=1)
    assert (len(found.direct), len(found.multistep), len(found.offtarget)) == (1, 0, 0)
    assert "1 channel(s) found for the requested pair (1 contributing run(s))" in caplog.text
    assert "0 off-target exit channel(s)" in caplog.text and "identity reaction" not in caplog.text


def test_one_species_with_the_same_atoms_bonded_is_no_identity_reaction_and_the_warning_says_what_to_give(
        tmp_path, monkeypatch, caplog):
    """Start and end are two conformers of one species in one numbering: no channel is defined, as before, also
    for a degenerate step found on the way; the warning now says how an identity reaction is searched."""
    start, end = _species("CC=O"), _species("CC=O", 0.3)
    ts = _species("CC=O", 60.0)
    a, renumbered = _acetaldehyde_renumbered()
    with caplog.at_level(logging.INFO, logger="mepd.channel_search"):
        _discover(tmp_path, monkeypatch, start, end, {"ts_pair_0_1_leaf_0": (ts, _chain([a, ts, renumbered]))})
    found = read_channels(tmp_path, charge=0, multiplicity=1)
    assert (len(found.direct), len(found.multistep), len(found.offtarget)) == (0, 0, 0)
    assert "identical connectivity" in caplog.text
    assert "a --reaction with atom-map numbers, or both ends in one atom order with --no-atom-mapping" in caplog.text


# --- MSMEP's two identical-endpoints checks -------------------------------------------------------------------


class _SearchStarted(Exception):
    pass


def _first_step(start, end, skip_identical_graphs: bool):
    """The leaf status MSMEP gives the pair without searching, or "searched" when it starts the path search."""
    inputs = RunInputs()
    inputs.engine = type("Engine", (), {"compute_gradients": lambda self, chain: None})()
    inputs.path_min_inputs.skip_identical_graphs = skip_identical_graphs
    msmep = MSMEP(inputs=inputs)

    def started(input_chain):
        raise _SearchStarted

    msmep.run_minimize_chain = started
    try:
        leaf, _ = msmep._run_recursive_step(_chain([start, end]), 0)
    except _SearchStarted:
        return "searched"
    return leaf.leaf_status


@pytest.mark.parametrize("skip_identical_graphs", [True, False])   # False: only the second check, which has no switch
def test_msmep_searches_an_identity_reaction(skip_identical_graphs):
    # the same geometry at both ends but for which Cl is bonded: also "identical" by distance and energy
    assert _first_step(_sn2(1.80, 3.20), _sn2(3.20, 1.80), skip_identical_graphs) == "searched"


@pytest.mark.parametrize("skip_identical_graphs", [True, False])
def test_msmep_still_skips_two_conformers_of_one_species(skip_identical_graphs):
    start = _species("CC=O")
    assert _first_step(start, _species("CC=O", 0.2), skip_identical_graphs) == "identical_endpoints"
    assert _first_step(_sn2(1.80, 3.20), _sn2(1.82, 3.25), skip_identical_graphs) == "identical_endpoints"


@pytest.mark.parametrize("skip_identical_graphs", [True, False])
def test_msmep_still_searches_two_species(skip_identical_graphs):
    assert _first_step(_species("CC=O"), _species("C=CO", 5.0), skip_identical_graphs) == "searched"


def test_msmep_without_bond_graphs_compares_geometry_and_energy_only_as_before():
    """With graphs switched off the second check cannot see which atoms are bonded: as on develop, two ends that
    superimpose within the cutoffs are identical endpoints."""
    start, end = (StructureNode(structure=n.structure, has_molecular_graph=False, _cached_energy=0.0)
                  for n in (_sn2(1.80, 3.20), _sn2(1.82, 3.22)))
    assert _first_step(start, end, False) == "identical_endpoints"


# --- the mapping check ----------------------------------------------------------------------------------------


def _mapping_inputs() -> RunInputs:
    inputs = RunInputs()
    inputs.atom_mapping_inputs.metric = "endpoint-rmsd"   # no engine needed
    return inputs


def test_a_numbering_from_atom_maps_that_is_an_identity_reaction_is_kept():
    start, end = _sn2(1.80, 3.20), _sn2(3.20, 1.80)
    kept = _check_endpoint_atom_mapping(start.structure, end.structure, True, _mapping_inputs(),
                                        numbering_from_atom_maps=True)
    assert kept is end.structure


def test_files_of_one_molecule_in_two_atom_orders_with_mapping_on_still_end_as_identical_endpoints():
    """Two xyz files of one molecule from two tools (its two carbons in the other order) look like an identity
    reaction, same species and other atoms bonded, but with atom mapping on the numbering is to be fixed, as on
    develop: the end is renumbered into the start's order, and MSMEP then finds identical endpoints."""
    start, end = _acetaldehyde_renumbered()
    assert same_molecule(start, end) and not same_atoms_bonded(start, end)
    realigned = _check_endpoint_atom_mapping(start.structure, end.structure, True, _mapping_inputs())
    assert realigned is not end.structure
    realigned_node = StructureNode(structure=realigned)
    realigned_node._cached_energy = end.energy
    assert same_atoms_bonded(start, realigned_node)
    assert _first_step(start, realigned_node, True) == "identical_endpoints"
    assert _first_step(start, realigned_node, False) == "identical_endpoints"


def test_the_identity_sn2_given_as_files_with_mapping_on_is_renumbered_as_before():
    """Not an explicit numbering: today's result stands (the reactant mapped onto itself)."""
    start, end = _sn2(1.80, 3.20), _sn2(3.20, 1.80)
    realigned = _check_endpoint_atom_mapping(start.structure, end.structure, True, _mapping_inputs())
    assert same_atoms_bonded(start, StructureNode(structure=realigned))


def test_for_a_pair_of_two_species_the_atom_maps_flag_changes_nothing():
    start, end = _species("CC=O"), _species("C=CO")
    plain = _check_endpoint_atom_mapping(start.structure, end.structure, True, _mapping_inputs())
    flagged = _check_endpoint_atom_mapping(start.structure, end.structure, True, _mapping_inputs(),
                                           numbering_from_atom_maps=True)
    assert list(plain.symbols) == list(flagged.symbols)
    assert np.allclose(np.asarray(plain.geometry), np.asarray(flagged.geometry))


def test_reaction_endpoints_say_whether_the_numbering_is_from_atom_maps():
    from mepd.cli_common import _reaction_endpoints

    start, end, given = _reaction_endpoints("[Cl-:1].[CH3:2][Cl:3]>>[Cl:1][CH3:2].[Cl-:3]", -1, 1)
    assert given and list(start.symbols) == list(end.symbols)
    a, b = StructureNode(structure=start), StructureNode(structure=end)
    assert same_molecule(a, b) and not same_atoms_bonded(a, b)
    assert _reaction_endpoints("CC=O>>C=CO", None, None)[2] is False


# --- which hydrogen goes where, for a numbering that was handed in ------------------------------------------------


def _end_with_hydrogens_as_embedded() -> StructureNode:
    """The product of the identity SN2 with two methyl hydrogens exchanged in the atom order: what an atom-mapped
    reaction SMILES gives, since it numbers the heavy atoms only and both sides are embedded with the same
    handedness. That numbering is the one of retention (front-side attack)."""
    return _renumbered(_sn2(3.20, 1.80), 1, 2)


@pytest.mark.parametrize("metric", ["endpoint-rmsd", "snap"])   # snap cannot be used on this pair: it falls back
def test_the_hydrogens_of_a_given_identity_numbering_are_placed_by_the_geometry(metric):
    """The given numbering's mechanism is offered with the six orders of the methyl hydrogens, as SLAPMapper's
    mechanisms are, and the order consistent with inversion (every hydrogen stays on its side of the Cl-C-Cl
    axis) fits the pair best. The heavy atoms stay as given, and the mapper's "reactant onto itself" is not
    offered for an identity reaction."""
    from mepd.atom_mapping import mechanism_key
    from mepd.atom_mapping_selection import NO_BOND_CHANGES, select_per_mechanism

    start, end = _sn2(1.80, 3.20), _end_with_hydrogens_as_embedded()
    choices = select_per_mechanism(start.structure, end.structure, metric, RunInputs())
    assert [c.key for c in choices] == [mechanism_key(start.structure, end.structure)] != [NO_BOND_CHANGES]
    (choice,) = choices
    assert choice.n_variants == 6
    assert choice.winner.atom_map.as_order() == [0, 2, 1, 3, 4, 5]   # the two hydrogens back; C and both Cl as given
    chosen, inversion = np.asarray(choice.winner.end_structure.geometry), np.asarray(_sn2(3.20, 1.80).structure.geometry)
    assert np.allclose(chosen, inversion)
    assert np.allclose(chosen[1:4, :2], np.asarray(start.structure.geometry)[1:4, :2])   # each H keeps its side


def test_a_given_identity_numbering_that_already_fits_is_kept_as_it_is():
    from mepd.atom_mapping_selection import select_per_mechanism

    start, end = _sn2(1.80, 3.20), _sn2(3.20, 1.80)
    (choice,) = select_per_mechanism(start.structure, end.structure, "endpoint-rmsd", RunInputs())
    assert choice.winner.atom_map is None and choice.n_variants == 6


def test_two_conformers_of_one_species_keep_the_mappers_no_bond_change_mechanism():
    """Not an identity reaction: nothing is dropped and nothing added (the given numbering is the mapper's own)."""
    from mepd.atom_mapping_selection import NO_BOND_CHANGES, select_per_mechanism

    start, end = _sn2(1.80, 3.20), _sn2(1.85, 3.30)
    assert [c.key for c in select_per_mechanism(start.structure, end.structure, "endpoint-rmsd", RunInputs())] \
        == [NO_BOND_CHANGES]
