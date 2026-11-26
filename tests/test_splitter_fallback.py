"""The IRC-driven path search's GSM fallback (mepd/splitter.py: split_route's `fallback_step`), on the model
surface of test_splitter_model: when a piece's first (FSM) step gives no accepted step and no split, the same
step with a GSM string decides the piece by the same rules; each node records which string it used and why."""
import dataclasses

import numpy as np
import pytest

from mepd.irc_step import StepResult
from mepd.split_rules import SplitParams
from mepd.splitter import fallback_case, split_route, tree_node
from test_splitter_model import KCAL, Model, S, X, same


def gsm(model):
    """A model's step, marked as the GSM string's (as run_step(path_method="GSM") marks it)."""
    return lambda a, b, band_split: dataclasses.replace(model.step(a, b, band_split), path_method="GSM")


def route(m, g=None, x0=0.0, x1=1.0, p=SplitParams(), **kw):
    root, info = split_route(S(x0), S(x1), step=m.step, same=same, e_floor=min(m.E(x0), m.E(x1)), params=p,
                             fallback_step=None if g is None else gsm(g), **kw)
    steps = [(round(X(lf.step[0])), round(X(lf.step[1]))) for lf in root.leaves if lf.step]
    return steps, root, info


def test_a_failed_fsm_step_is_searched_again_with_gsm_and_its_step_is_kept():
    fsm, g = Model(bad_ts=1), Model()
    steps, root, info = route(fsm, g)
    assert steps == [(0, 1)] and root.info["decision"] == "leaf" and info["step_calls"] == 2
    assert root.result.path_method == "GSM" and root.result.fallback_case == "failed_ts"
    assert root.result.fallback_reason.startswith("[failed_ts] FSM step failed at stage ts")
    assert root.result.other_attempt["verdict"] == "failed" and root.result.other_attempt["path_method"] == "FSM"
    assert {"event": "fallback", "piece": 0, "method": "GSM", "reason": root.result.fallback_reason} in info["events"]


def test_an_fsm_ts_whose_irc_returns_to_the_start_goes_to_gsm():
    fsm, g = Model(stuck=[(0, 1)]), Model()
    steps, root, _ = route(fsm, g)
    assert steps == [(0, 1)] and root.result.path_method == "GSM" and root.result.fallback_case == "same_A"
    assert root.result.other_attempt["verdict"] == "unconnected"


def test_no_fallback_when_the_fsm_step_is_accepted_or_splits():
    for x1 in (1.0, 2.0):
        g = Model()
        steps, root, _ = route(Model(), g, x1=x1)
        assert g.calls == [] and steps and all(n.result is None or n.result.path_method == "FSM" for n in root.nodes)
        assert all(n.result is None or n.result.fallback_reason is None for n in root.nodes)


def test_gsm_unconnected_too_leaves_the_piece_unconnected_with_both_attempts():
    steps, root, info = route(Model(stuck=[(0, 1)]), Model(stuck=[(0, 1)]))
    assert steps == [] and root.status == "unconnected" and info["step_calls"] == 2
    assert root.result.path_method == "GSM" and root.result.other_attempt["path_method"] == "FSM"


def test_when_gsm_fails_where_fsm_had_a_ts_the_piece_keeps_the_fsm_step():
    steps, root, _ = route(Model(stuck=[(0, 1)]), Model(bad_ts=1))
    assert root.status == "unconnected" and root.result.path_method == "FSM" and root.result.ts is not None
    assert root.result.fallback_case == "same_A" and root.result.other_attempt["verdict"] == "failed"
    assert root.result.other_attempt["path_method"] == "GSM"


def test_the_budget_is_asked_before_the_fallback_too():
    fsm, g = Model(bad_ts=1), Model()
    steps, root, info = route(fsm, g, over=lambda: "path_search_budget" if fsm.calls else None)
    assert g.calls == [] and root.status == "failed" and root.result.path_method == "FSM"
    assert root.info["fallback_not_run"] == "path_search_budget" and root.result.fallback_case == "failed_ts"


def test_the_gsm_step_splits_at_string_minima_by_the_same_rules():
    fsm, g = Model(bad_ts=1), Model(n_images=11)        # GSM's 11-image string holds the minimum at x = 1
    steps, root, _ = route(fsm, g, x1=2.0)
    assert g.calls[0] == (0, 2, True) and root.info["split"] == "minima"
    assert root.result.path_method == "GSM" and root.result.verdict == "band_minima"
    assert root.result.fallback_case == "failed_ts" and sorted(steps) == [(0, 1), (1, 2)]


def test_a_step_between_two_new_molecules_is_flagged_off_path():
    h = lambda x: 1.0 + 0.3 * (x - 1.4) ** 2
    steps, root, _ = route(Model(h=h, n_images=5), None, 0.0, 3.0)
    assert root.info["decision"] == "split2" and root.info["off_path_step"] is True
    middle = next(c for c in root.children if c.kept)
    assert middle.info["off_path_step"] is True and (round(X(middle.step[0])), round(X(middle.step[1]))) == (1, 2)
    assert not any(c.info.get("off_path_step") for c in root.children if not c.kept)


@pytest.mark.parametrize("labels, case", [
    (("A", "A"), "same_A"), (("B", "B"), "same_B"), (("new", "new"), "same_new"), (("behind", "A"), "back"),
    (("B", "ahead"), "back"), (("ahead", "behind"), "route_minima"), (("ahead", "ahead"), "route_minima"),
])
def test_fallback_case_codes(labels, case):
    assert fallback_case(StepResult(verdict="unconnected"), labels, "retry") == case


def test_fallback_case_is_none_for_an_accepted_step_or_a_split():
    for decision in ("leaf", "split", "split2", "shortcut"):
        assert fallback_case(StepResult(verdict="split"), ("A", "new"), decision) is None
    assert fallback_case(StepResult(verdict="failed", stage="irc"), None, None) == "failed_irc"


def test_an_accepted_steps_path_is_its_irc_in_path_order_and_the_string_its_history():
    from mepd.inputs import ChainInputs

    _, root, _ = route(Model(), None, 0.0, 2.0)
    tree = tree_node(root, ChainInputs())
    leaves = {lf.index: lf for lf in root.leaves}
    for node in [tree, *tree.children]:
        piece = leaves.get(node.index)
        if piece is None or piece.step is None:
            continue
        path = node.data.optimized
        res = piece.result
        assert len(path) == len(res.irc["path"]["structures"]) + 2           # minimized end, IRC, minimized end
        x0 = float(np.asarray(path[0].structure.geometry)[0, 0])
        x1 = float(np.asarray(path[-1].structure.geometry)[0, 0])
        assert np.isclose(x0, X(piece.step[0])) and np.isclose(x1, X(piece.step[1]))   # oriented x -> y
        assert np.isclose(float(path.energies.max()), res.ts["energy"])
        if not piece.kept:                                                   # the string stays as history
            assert len(node.data.chain_trajectory) == 2
            assert len(node.data.chain_trajectory[0]) == len(res.path["structures"])


def test_an_identity_piece_is_searched_and_other_one_molecule_pieces_are_skipped():
    """team47 A1: ends that are one molecule with other atoms bonded (here: 0 and 1 are 'one molecule', told
    apart by `identity`) are searched; without `identity` they are identical endpoints, as before."""
    one = lambda a, b: True                                    # every structure is one molecule
    m = Model()
    root, info = split_route(S(0.0), S(1.0), step=m.step, same=one, e_floor=0.0,
                             identity=lambda a, b: round(X(a)) != round(X(b)))
    assert root.status != "identical_endpoints" and info["step_calls"] == 1 and root.info["decision"] == "leaf"
    root, info = split_route(S(0.0), S(1.0), step=Model().step, same=one, e_floor=0.0)
    assert root.status == "identical_endpoints" and info["step_calls"] == 0


def test_a_failed_irc_note_carries_the_numerics_so_the_follow_up_does_not_run_it_again(tmp_path):
    from mepd.cli_common import _irc_failure_is_current
    from mepd.inputs import ChainInputs
    from mepd.splitter import StepData, _chain

    res = StepResult(verdict="failed", stage="irc", reason="ElectronicStructureError: no downhill")
    chain = _chain([S(0.0), S(1.0)], [0.0, 0.0], ChainInputs())
    StepData([chain], res, irc_failed="stage irc: no downhill").write_to_disk(tmp_path / "node_3.xyz")
    assert _irc_failure_is_current(tmp_path / "node_3_irc_failed.txt")


def test_the_fallback_event_names_the_method_that_ran():
    fsm, g = Model(bad_ts=1), Model()
    root, info = split_route(S(0.0), S(1.0), step=fsm.step, same=same, e_floor=0.0, fallback_name="NEB",
                             fallback_step=lambda a, b, bs: dataclasses.replace(g.step(a, b, bs), path_method="NEB"))
    assert root.result.path_method == "NEB" and any(e.get("method") == "NEB" for e in info["events"])
