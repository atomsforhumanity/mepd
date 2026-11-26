"""An IRC end that keeps a small leftover imaginary mode after minimization (team47 audit, defect 3): the
finished IRC is kept and the end is marked, wherever a run is read; an end that is plainly not a minimum
still fails. No quantum chemistry: hand-made structures, frequencies set by hand.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from mepd import compute
from mepd.chain import Chain
from mepd.cli_common import _load_structure_from_smiles_or_xyz
from mepd.inputs import ChainInputs
from mepd.irc_ends import IRC_END_SOFT_LIMIT_CM, EndCheck, classify_irc_end
from mepd.nodes.node import StructureNode

KCAL = 627.5094740631


def _species(smiles: str, energy_kcal: float = 0.0) -> StructureNode:
    node = StructureNode(structure=_load_structure_from_smiles_or_xyz(smiles, None, None))
    node._cached_energy = energy_kcal / KCAL
    return node


def _chain(nodes) -> Chain:
    return Chain.model_validate({"nodes": list(nodes), "parameters": ChainInputs()})


# --- the rule ------------------------------------------------------------------------------------------


def test_the_rule_on_frequencies():
    assert classify_irc_end([12.0, 40.0]).status == "minimum"
    assert classify_irc_end([-9.0, 40.0]).status == "minimum"          # above the cutoff: numerical noise
    assert classify_irc_end([-25.0, 80.0, 150.0]).status == "soft_mode"
    assert classify_irc_end([-250.0, 80.0]).status == "not_minimum"


def test_an_end_without_frequencies_is_not_checked_and_a_failed_minimization_is_unminimized():
    assert classify_irc_end(None).status == "not_checked"               # ends not minimized, or no frequency check
    assert classify_irc_end([]).status == "not_checked"
    assert classify_irc_end(None, minimized=False).status == "unminimized"
    assert classify_irc_end([40.0, 80.0], minimized=False).status == "unminimized"
    accepted = {status: classify_irc_end(freqs, minimized=minimized).accepted for status, freqs, minimized in (
        ("minimum", [40.0], True), ("soft_mode", [-20.0], True), ("not_checked", None, True),
        ("not_minimum", [-200.0], True), ("unminimized", None, False))}
    assert accepted == {"minimum": True, "soft_mode": True, "not_checked": True, "not_minimum": False,
                        "unminimized": False}


def test_the_rule_at_its_two_boundaries():
    assert classify_irc_end([-10.0, 30.0]).status == "minimum"          # "below -10" is imaginary, -10 is not
    assert classify_irc_end([-10.01, 30.0]).status == "soft_mode"
    assert classify_irc_end([-IRC_END_SOFT_LIMIT_CM, 30.0]).status == "soft_mode"
    assert classify_irc_end([-IRC_END_SOFT_LIMIT_CM - 0.01, 30.0]).status == "not_minimum"
    # the limits are the function's keywords, so a caller with another standard says so explicitly
    assert classify_irc_end([-25.0], soft_limit=20.0).status == "not_minimum"
    assert classify_irc_end([-15.0], cutoff=20.0).status == "minimum"


def test_the_rule_keeps_every_recorded_leftover_mode():
    """The 314 recorded cases lay between -10 and -34 cm^-1; three had two such modes."""
    assert classify_irc_end([-34.0, 37.0, 49.0]).status == "soft_mode"
    two = classify_irc_end([-33.0, -13.0, -2.0])
    assert (two.status, two.n_imaginary, two.lowest_frequency_cm1) == ("soft_mode", 2, -33.0)


def test_an_end_check_is_plain_frozen_data():
    check = classify_irc_end(np.array([80.0, -25.0]), escapes_tried=3)
    assert check.to_dict() == {"status": "soft_mode", "lowest_frequency_cm1": -25.0, "n_imaginary": 1,
                               "cutoff_cm1": 10.0, "soft_limit_cm1": IRC_END_SOFT_LIMIT_CM, "escapes_tried": 3,
                               "branch_end": None, "raw_fmax_ev_a": None}
    assert EndCheck.from_dict(json.loads(json.dumps(check.to_dict()))) == check
    assert check.accepted and not classify_irc_end([-300.0]).accepted
    with pytest.raises(Exception):
        check.status = "minimum"


def test_the_rule_imports_no_engine():
    import subprocess
    import sys

    code = ("import sys, mepd.irc_ends; "
            "print(any(m.startswith('mepd.engines') or m == 'mepd.compute' for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip() == "False"


# --- mepd.irc ------------------------------------------------------------------------------------------


START, TS, END = _species("CC=O"), _species("CC=O", 60.0), _species("C=CO", 5.0)


class _Engine:
    """An engine whose IRC is [START, TS, END] and whose minimizer returns what it is given."""

    def compute_transition_state(self, node, keywords=None):
        return node

    def compute_irc_chain(self, ts_node, keywords=None):
        return _chain([START, ts_node, END])

    def compute_geometry_optimization(self, node, keywords=None):
        return [node]

    def compute_energies(self, nodes):
        return [n.energy for n in nodes]

    def compute_hessian(self, node):
        raise AssertionError("frequencies are patched in these tests")


def _frequencies(monkeypatch, of_first, of_last):
    """Every frequency check answers by which IRC end the structure is (the first is acetaldehyde's)."""
    def answer(node, engine):
        first = np.allclose(np.asarray(node.coords), np.asarray(START.coords))
        freqs = compute.Frequencies(wavenumbers_cm=np.array(of_first if first else of_last), modes=None)
        node.frequencies = freqs
        return freqs

    monkeypatch.setattr(compute, "frequencies", answer)


def test_irc_returns_with_a_soft_end_marked(monkeypatch):
    _frequencies(monkeypatch, of_first=[30.0, 80.0, 150.0], of_last=[-25.0, 80.0, 150.0])
    result = compute.irc(TS, _Engine())
    first, last = result.end_checks
    assert (first.status, last.status) == ("minimum", "soft_mode")
    assert (last.lowest_frequency_cm1, last.n_imaginary, last.escapes_tried) == (-25.0, 1, 0)   # no modes: no displacement
    assert len(result.path) == 5 and len(result.ends) == 2          # `ends` is still the two structures
    assert np.allclose(np.asarray(result.ends[1].coords), np.asarray(END.coords))


def test_irc_with_two_clean_ends_says_so(monkeypatch):
    _frequencies(monkeypatch, of_first=[30.0, 80.0], of_last=[12.0, 80.0])
    assert [c.status for c in compute.irc(TS, _Engine()).end_checks] == ["minimum", "minimum"]


def test_irc_still_fails_on_an_end_that_is_plainly_not_a_minimum(monkeypatch):
    _frequencies(monkeypatch, of_first=[-25.0, 80.0], of_last=[-300.0, 80.0])
    with pytest.raises(compute.ConvergenceError, match="its last end could not be minimized") as raised:
        compute.irc(TS, _Engine())
    first, last = raised.value.end_checks                            # both ends, though only one failed
    assert (first.status, last.status) == ("soft_mode", "not_minimum")
    assert last.lowest_frequency_cm1 == -300.0


def test_irc_still_fails_when_an_end_minimization_does_not_converge(monkeypatch):
    _frequencies(monkeypatch, of_first=[30.0], of_last=[30.0])

    class Stuck(_Engine):
        def compute_geometry_optimization(self, node, keywords=None):
            raise compute.ConvergenceError("out of steps")

    with pytest.raises(compute.ConvergenceError) as raised:
        compute.irc(TS, Stuck())
    assert [c.status for c in raised.value.end_checks] == ["unminimized", "unminimized"]


def test_irc_without_minimized_ends_returns_them_not_checked():
    result = compute.irc(TS, _Engine(), minimize_ends=False)
    assert [c.status for c in result.end_checks] == ["not_checked", "not_checked"]
    assert len(result.path) == 3


def test_minimize_itself_is_as_strict_as_before(monkeypatch):
    """Only mepd.irc accepts a soft end: a minimization elsewhere still fails on it, and says how many
    displacements it tried."""
    from mepd.errors import WrongStationaryPointError

    _frequencies(monkeypatch, of_first=[-25.0, 80.0], of_last=[-25.0, 80.0])
    with pytest.raises(WrongStationaryPointError, match="saddle point") as raised:
        compute.minimize(END, _Engine())
    assert raised.value.saddle_escapes == 0 and raised.value.frequencies.lowest(1) == [-25.0]


# --- where a reader sees the mark ----------------------------------------------------------------------


def _follow_up(tmp_path, label="ts_pair_0_1_leaf_0"):
    from mepd.cli_common import _optimize_ts_and_irc

    return _optimize_ts_and_irc(TS, SimpleNamespace(engine=_Engine(), ts_inputs=None), tmp_path, run_irc=True,
                                label=label, already_optimized=True)


def test_an_irc_is_kept_when_an_end_minimum_keeps_a_soft_imaginary_mode(tmp_path, monkeypatch):
    """The audit's test: every end minimum keeps one soft imaginary mode (-25 cm^-1) the displacements do
    not remove."""
    monkeypatch.setattr(compute, "frequencies", lambda node, engine: compute.Frequencies(
        wavenumbers_cm=np.array([-25.0, 80.0, 150.0]), modes=None))
    result = _follow_up(tmp_path)
    assert result is not None and result.irc_chain is not None
    assert [c.status for c in result.irc_end_checks] == ["soft_mode", "soft_mode"]


def test_the_end_checks_are_written_beside_the_irc_for_clean_ends_too(tmp_path, monkeypatch):
    _frequencies(monkeypatch, of_first=[30.0, 80.0], of_last=[-25.0, 80.0])
    _follow_up(tmp_path, "ts_pair_0_1_leaf_0")
    record = json.loads((tmp_path / "ts_pair_0_1_leaf_0_irc_ends.json").read_text())
    assert record["version"] == 1
    assert (record["first"]["status"], record["last"]["status"]) == ("minimum", "soft_mode")
    assert record["last"]["lowest_frequency_cm1"] == -25.0 and record["last"]["soft_limit_cm1"] == IRC_END_SOFT_LIMIT_CM
    _frequencies(monkeypatch, of_first=[30.0, 80.0], of_last=[30.0, 80.0])
    _follow_up(tmp_path, "ts_pair_0_2_leaf_0")
    clean = json.loads((tmp_path / "ts_pair_0_2_leaf_0_irc_ends.json").read_text())
    assert (clean["first"]["status"], clean["last"]["status"]) == ("minimum", "minimum")
    _follow_up(tmp_path, "ts")                                       # `mepd ts` names its files without a label
    assert (tmp_path / "irc_ends.json").exists() and (tmp_path / "irc.xyz").exists()


def test_a_failed_end_is_recorded_in_the_failure_note(tmp_path, monkeypatch):
    _frequencies(monkeypatch, of_first=[30.0, 80.0], of_last=[-300.0, 80.0])
    result = _follow_up(tmp_path)
    assert result.irc_chain is None and result.irc_end_checks is None
    assert not (tmp_path / "ts_pair_0_1_leaf_0_irc.xyz").exists()
    assert not (tmp_path / "ts_pair_0_1_leaf_0_irc_ends.json").exists()
    lines = (tmp_path / "ts_pair_0_1_leaf_0_irc_failed.txt").read_text().splitlines()
    assert lines[0].startswith("WrongStationaryPointError: Minimization ended on a saddle point")   # as before
    ends = json.loads(next(line for line in lines[1:] if line.startswith("irc ends: ")).removeprefix("irc ends: "))
    assert (ends["first"]["status"], ends["last"]["status"]) == ("minimum", "not_minimum")


def _classified_run(tmp_path, monkeypatch, of_last):
    """A channels folder with one transition state CC=O <-> C=CO, its IRC followed and classified."""
    from mepd import channel_search
    from mepd.inputs import RunInputs

    _frequencies(monkeypatch, of_first=[30.0, 80.0], of_last=of_last)
    label = "ts_pair_0_1_leaf_0"
    monkeypatch.setattr(channel_search, "_collect_ts_guess_tasks", lambda *a, **k: [(label, TS)])
    monkeypatch.setattr(channel_search, "_optimize_ts_and_irc", lambda node, run_inputs, output, **kw: _follow_up(
        output, kw["label"]))
    tmp_path.mkdir(parents=True, exist_ok=True)
    channel_search._discover_channels(tmp_path, START, END, RunInputs(), 0, 1, workers=1)
    return label


@pytest.mark.parametrize("of_last, soft", [([-25.0, 80.0], True), ([30.0, 80.0], False)])
def test_the_classified_step_and_the_run_statistics_carry_the_mark(tmp_path, monkeypatch, of_last, soft):
    from mepd.channel_search import _count_irc_soft_ends, read_channels

    _classified_run(tmp_path, monkeypatch, of_last)
    found = read_channels(tmp_path, charge=0, multiplicity=1)
    assert len(found.direct) == 1
    step = found.direct[0].steps[0]
    assert step.irc_end_soft is soft
    assert step.irc.end_checks[1].status == ("soft_mode" if soft else "minimum")
    assert (tmp_path / "channels" / "channel_0" / "irc_ends.json").exists()
    assert _count_irc_soft_ends(tmp_path / "ts") == (1 if soft else 0)          # stats.json's n_irc_soft_ends


def test_a_folder_from_before_the_record_reads_as_unknown(tmp_path, monkeypatch):
    from mepd.channel_search import _count_irc_soft_ends, _load_ts_and_irc_from_disk, read_channels

    label = _classified_run(tmp_path, monkeypatch, [-25.0, 80.0])
    (tmp_path / "channels" / "channel_0" / "irc_ends.json").unlink()
    (tmp_path / "ts" / f"{label}_irc_ends.json").unlink()
    assert read_channels(tmp_path, charge=0, multiplicity=1).direct[0].steps[0].irc_end_soft is None
    assert _load_ts_and_irc_from_disk(tmp_path / "ts", label, 0, 1).irc_end_checks is None
    assert _count_irc_soft_ends(tmp_path / "ts") == 0


def test_searches_json_names_each_ends_check(tmp_path, monkeypatch):
    from mepd.channel_search import _SearchTable

    label = _classified_run(tmp_path, monkeypatch, [-25.0, 80.0])
    table = _SearchTable(tmp_path, [START, END], 1, [(0, 1)], START, END, 0, 1)
    entry = table._step(label, None, finished=True)
    assert entry["status"] == "verified"
    assert entry["irc_end_checks"] == {"first": {"status": "minimum", "lowest_frequency_cm1": 30.0},
                                       "last": {"status": "soft_mode", "lowest_frequency_cm1": -25.0}}


def test_the_irc_epoch_moved():
    from mepd.numerics import EPOCHS

    assert EPOCHS["irc"] >= 2      # the soft-end rule moved it to 2; later changes move it on
