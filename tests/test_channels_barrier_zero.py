"""`mepd channels`: barriers are measured from the lowest reactant-side structure the run found, the lowest of
the sampled start conformers and of the IRC ends that are the start species (team47 audit, defect 11).
No quantum chemistry: structures carry energies set by hand."""
import json

import pytest

from mepd import channel_search
from mepd.chain import Chain
from mepd.channel_search import _barrier_zero, _discover_channels, _SearchTable
from mepd.cli_common import TsIrcResult, _load_structure_from_smiles_or_xyz
from mepd.inputs import ChainInputs, RunInputs
from mepd.nodes.node import StructureNode

KCAL = 627.5094740631


def _species(smiles: str, energy_kcal: float = 0.0) -> StructureNode:
    node = StructureNode(structure=_load_structure_from_smiles_or_xyz(smiles, None, None))
    node._cached_energy = energy_kcal / KCAL
    return node


def _chain(nodes) -> Chain:
    return Chain.model_validate({"nodes": list(nodes), "parameters": ChainInputs()})


def test_the_zero_is_the_lowest_start_conformer_when_no_irc_end_is_lower():
    conformers = [_species("CC=O", 1.0), _species("CC=O", 0.0)]
    zero = _barrier_zero(conformers, [(0.5 / KCAL, "ts_pair_0_2_leaf_0", "first")])
    assert zero == {"energy_hartree": 0.0, "source": "start_conformer", "start_conformer": 1,
                    "lowest_start_conformer_hartree": 0.0}


def test_the_zero_is_an_irc_end_of_the_start_species_when_that_is_lower():
    conformers = [_species("CC=O", 1.0), _species("CC=O", 0.0)]
    ends = [(-0.5 / KCAL, "ts_pair_0_2_leaf_0", "first"), (-2.0 / KCAL, "ts_pair_1_3_leaf_1", "last")]
    zero = _barrier_zero(conformers, ends)
    assert zero == {"energy_hartree": pytest.approx(-2.0 / KCAL), "source": "irc_end", "label": "ts_pair_1_3_leaf_1",
                    "irc_end": "last", "irc": "ts/ts_pair_1_3_leaf_1_irc.xyz", "lowest_start_conformer_hartree": 0.0}
    json.dumps(zero)   # goes into stats.json as it is


def test_no_energies_no_zero():
    node = StructureNode(structure=_load_structure_from_smiles_or_xyz("CC=O", None, None))
    node._cached_energy = None
    assert _barrier_zero([node], [])["energy_hartree"] is None


def test_the_classification_hands_over_the_irc_ends_that_are_the_start_species(tmp_path, monkeypatch):
    """Whichever way the IRC ran, and also when both its ends are the start (a conformer change): every end the
    classification puts in the start's class counts, no end of another species does."""
    start, end = _species("CC=O"), _species("C=CO", 5.0)
    ts = _species("CC=O", 60.0)
    steps = {
        "ts_pair_0_1_leaf_0": (ts, _chain([_species("CC=O", -1.0), ts, _species("C=CO", -9.0)])),
        "ts_pair_0_2_leaf_0": (ts, _chain([_species("C=CO", -8.0), ts, _species("CC=O", -3.0)])),
        "ts_pair_0_3_leaf_0": (ts, _chain([_species("CC=O", -0.5), ts, _species("CC=O", -0.2)])),
        "ts_pair_0_4_leaf_0": None,
    }
    monkeypatch.setattr(channel_search, "_collect_ts_guess_tasks", lambda *a, **k: [(label, start) for label in steps])
    monkeypatch.setattr(channel_search, "_ts_and_irc_once", lambda node, label, *a: None if steps[label] is None
                        else TsIrcResult(ts_node=steps[label][0], irc_chain=steps[label][1]))
    monkeypatch.setattr(channel_search, "_load_ts_and_irc_from_disk", lambda *a, **k: None)
    found: list = []
    _discover_channels(tmp_path, start, end, RunInputs(), 0, 1, workers=1, start_irc_ends=found)
    assert [(round(e * KCAL, 6), label, which) for e, label, which in found] == [
        (-1.0, "ts_pair_0_1_leaf_0", "first"), (-3.0, "ts_pair_0_2_leaf_0", "last"),
        (-0.5, "ts_pair_0_3_leaf_0", "first"), (-0.2, "ts_pair_0_3_leaf_0", "last")]
    assert _barrier_zero([start], found)["label"] == "ts_pair_0_2_leaf_0"


def test_searches_json_barriers_written_earlier_are_corrected_at_the_end(tmp_path, monkeypatch):
    start, end, ts = _species("CC=O", 0.0), _species("C=CO", 5.0), _species("CC=O", 60.0)
    lower_start = _species("CC=O", -2.0)   # the IRC's start-side end: 2 kcal/mol below the sampled conformer
    monkeypatch.setattr(channel_search, "_pair_ts_guess_tasks",
                        lambda pair_dir, q, m: [(f"ts_{pair_dir.name}_leaf_0", None)])
    table = _SearchTable(tmp_path, [start, end], 1, [(0, 1)], start, end, 0, 1)
    tree = tmp_path / "pairs" / "pair_0_1" / "tree"
    tree.mkdir(parents=True)
    (tree / "adj_matrix.txt").write_text("0\n")
    (tmp_path / "ts").mkdir()
    _chain([ts]).write_to_disk(tmp_path / "ts" / "ts_pair_0_1_leaf_0.xyz")
    _chain([lower_start, ts, end]).write_to_disk(tmp_path / "ts" / "ts_pair_0_1_leaf_0_irc.xyz")
    table.done("pair", (0, 1))
    table.done("task", ("ts_pair_0_1_leaf_0", None))
    doc = json.loads((tmp_path / "searches.json").read_text())
    entry = doc["searches"][0]["transition_states"][0]
    # while the run goes: above the lowest start conformer, as before
    assert entry["status"] == "verified" and entry["barrier_kcal"] == 60.0
    assert doc["barrier_reference"] == "lowest start conformer, electronic energy"
    assert doc["lowest_start_conformer_hartree"] == doc["barrier_zero_hartree"] == 0.0

    table.set_barrier_zero(_barrier_zero([start], [(lower_start.energy, "ts_pair_0_1_leaf_0", "first")]))
    table.write(finished=True)
    doc = json.loads((tmp_path / "searches.json").read_text())
    assert doc["searches"][0]["transition_states"][0]["barrier_kcal"] == 62.0
    assert doc["barrier_zero_hartree"] == pytest.approx(-2.0 / KCAL) and doc["lowest_start_conformer_hartree"] == 0.0
    assert "IRC ends that are the start species" in doc["barrier_reference"]
