"""What `mepd channels` reports about the leaves that gave no step: stats.json's yield per stage and the
log line (team47 audit, defect 12). No quantum chemistry: transition-state optimizations and IRCs are
replaced by hand-made structures."""
import json
import logging

from mepd import channel_search
from mepd.chain import Chain
from mepd.channel_search import _discover_channels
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


def _discover(tmp_path, monkeypatch, start, end, steps: dict, stage_yield=None):
    """_discover_channels on `steps` ({label: (ts node, irc chain or None) or None}), with nothing computed."""
    tasks = [(label, start) for label in steps]
    monkeypatch.setattr(channel_search, "_collect_ts_guess_tasks", lambda *a, **k: tasks)

    def once(node, label, ts_dir, run_inputs, charge, multiplicity):
        found = steps[label]
        return None if found is None else TsIrcResult(ts_node=found[0], irc_chain=found[1])

    monkeypatch.setattr(channel_search, "_ts_and_irc_once", once)
    monkeypatch.setattr(channel_search, "_load_ts_and_irc_from_disk", lambda *a, **k: None)
    tmp_path.mkdir(parents=True, exist_ok=True)
    return _discover_channels(tmp_path, start, end, RunInputs(), 0, 1, workers=1, stage_yield=stage_yield)


def _five_leaves(tmp_path):
    """Two leaves joining start and end (two transition states 6 kcal/mol apart), one whose optimization
    failed, two whose IRC failed (one reason, different numbers), one whose IRC ends are one species."""
    start, end = _species("CC=O"), _species("C=CO", 5.0)
    ts_low, ts_high, ts_other = _species("CC=O", 60.0), _species("CC=O", 66.0), _species("CC=O", 30.0)
    (tmp_path / "ts").mkdir(parents=True)
    for label, mode in (("ts_pair_0_4_leaf_0", "-25.1"), ("ts_pair_0_5_leaf_0", "-31.7")):
        (tmp_path / "ts" / f"{label}_irc_failed.txt").write_text(
            f"WrongStationaryPointError: Minimization ended on a saddle point (lowest {mode} cm^-1)\n")
    return start, end, {
        "ts_pair_0_1_leaf_0": (ts_low, _chain([start, ts_low, end])),
        "ts_pair_0_2_leaf_0": (ts_high, _chain([end, ts_high, start])),
        "ts_pair_0_3_leaf_0": None,
        "ts_pair_0_4_leaf_0": (ts_other, None),
        "ts_pair_0_5_leaf_0": (ts_other, None),
        "ts_pair_0_6_leaf_0": (ts_other, _chain([start, ts_other, _species("CC=O", 0.3)])),
    }


def test_the_yield_of_every_stage_is_counted(tmp_path, monkeypatch):
    start, end, steps = _five_leaves(tmp_path)
    found: dict = {}
    _discover(tmp_path, monkeypatch, start, end, steps, stage_yield=found)
    assert found == {
        "n_leaves": 6, "n_ts_optimized": 5, "n_ts_failed": 1, "n_irc_done": 3, "n_irc_failed": 2,
        "irc_failed_reasons": {"WrongStationaryPointError: Minimization ended on a saddle point (lowest # cm^#)": 2},
        "n_irc_one_species": 1, "n_steps": 2, "n_steps_joining_start_and_end": 2,
        "n_distinct_ts": 2, "n_distinct_ts_joining_start_and_end": 2,
    }
    json.dumps(found)   # goes into stats.json as it is


def test_the_log_line_tells_the_three_kinds_apart(tmp_path, monkeypatch, caplog):
    start, end, steps = _five_leaves(tmp_path)
    with caplog.at_level(logging.INFO, logger="mepd.channel_search"):
        _discover(tmp_path, monkeypatch, start, end, steps)
    assert "3 failed (1 transition-state optimization(s), 2 IRC(s)), 1 IRC(s) ending in one species" in caplog.text
    assert "2 IRC(s) failed: WrongStationaryPointError: Minimization ended on a saddle point" in caplog.text


def test_an_irc_without_a_failure_note_has_a_reason_too(tmp_path, monkeypatch):
    start, end = _species("CC=O"), _species("C=CO", 5.0)
    found: dict = {}
    _discover(tmp_path, monkeypatch, start, end, {"ts_pair_0_1_leaf_0": (_species("CC=O", 60.0), None)}, found)
    assert found["irc_failed_reasons"] == {"no IRC and no failure note": 1}


def test_no_leaves_is_a_yield_of_zero(tmp_path, monkeypatch):
    found: dict = {}
    _discover(tmp_path, monkeypatch, _species("CC=O"), _species("C=CO"), {}, found)
    assert found == {"n_leaves": 0}
