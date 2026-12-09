"""`mepd segsm` (mepd.segsm_discover) and its web operation: driving coordinates, split points, the argv, the result
reader. The strings themselves need molecularGSM and are not run here."""
from __future__ import annotations

import json

import pytest

from mepd.pathminimizers.segsm import MAX_DRIVE, isomers_text
from mepd.segsm_discover import KCAL, drive_toward, first_interior_minimum


def test_drive_toward_breaks_what_the_target_lacks_and_adds_what_it_has():
    now = {(0, 1), (1, 2), (2, 3)}
    target = {(0, 1), (2, 3), (0, 3)}
    assert drive_toward(now, target) == {"break": [(1, 2)], "add": [(0, 3)]}
    assert drive_toward(now, now) == {"break": [], "add": []}


def test_isomers_file_is_one_based_and_refuses_too_many_lines():
    text = isomers_text({"break": [(0, 6)], "add": [(3, 1)]})
    assert text.splitlines() == ["NEW", "BREAK 1 7", "ADD 2 4"]
    with pytest.raises(ValueError):
        isomers_text({"break": [], "add": []})
    with pytest.raises(ValueError):
        isomers_text({"break": [(0, k) for k in range(1, MAX_DRIVE + 2)], "add": []})


def test_first_interior_minimum_needs_a_drop_on_both_sides():
    h = lambda xs: [x / KCAL for x in xs]   # noqa: E731
    assert first_interior_minimum(h([0, 10, 4, 12, 3]), 0.5) == 2
    assert first_interior_minimum(h([0, 10, 9.8, 12, 3]), 0.5) is None      # a 0.2 dip is no minimum
    assert first_interior_minimum(h([0, 5, 10, 20]), 0.5) is None           # uphill all the way
    assert first_interior_minimum(h([0, 8, 2, 9, 1, 7, 0]), 0.5) == 2       # the first one


def test_web_operation_is_registered_with_a_demo_decision():
    from mepd.web.demo import DemoPolicy
    from mepd.web.operations import OPERATIONS

    op = OPERATIONS["segsm"]
    assert op.target == "pair" and op.min_structures == 2
    schema = op.describe()["schema"]
    assert {"n_conformers", "directions", "remap", "explore_mechanisms", "workers"} <= set(schema["properties"])
    policy = DemoPolicy()
    assert "segsm" in policy.allowed_ops and policy.caps["segsm"]["workers"] == 2


def test_argv_carries_the_settings(tmp_path):
    from mepd.web.operations import SegsmParams, generic_flags

    flags = generic_flags(SegsmParams(n_conformers=3, directions="forward", remap=False, workers=4))
    assert flags[flags.index("--n-conformers") + 1] == "3"
    assert flags[flags.index("--directions") + 1] == "forward"
    assert "--no-remap" in flags and "--remap" not in flags
    assert flags[flags.index("--workers") + 1] == "4"


def _plain(z):
    return {"symbols": ["H", "H"], "geometry": [[0.0, 0.0, 0.0], [0.0, 0.0, z]], "charge": 0, "multiplicity": 1}


def test_result_reader_shows_every_string(tmp_path):
    from mepd.web.results import collect_segsm

    (tmp_path / "runs").mkdir()
    run = {"tag": "f0m0", "steps": [{"index": 0, "outcome": "split to a new molecule", "ssm": {"stop": "XTS"},
                                     "split": {"y_image": 2},
                                     "string": {"energies": [-1.0, -0.95, -0.99],
                                                "structures": [_plain(1.4), _plain(2.0), _plain(3.0)]}}],
           "pairs": [{"step": 0}], "stop": "continuation limit"}
    (tmp_path / "runs" / "f0m0.json").write_text(json.dumps(run))
    (tmp_path / "summary.json").write_text(json.dumps({"n_runs": 1, "n_strings": 1, "n_pairs": 1, "remap": True,
                                                       "e_ref_hartree": -1.0, "stops": {"continuation limit": 1}}))
    res = collect_segsm(tmp_path, 0, 1)
    assert res["headline"].startswith("1 step(s) found by 1 run(s)")
    (group,) = res["groups"]
    assert group["kind"] == "path" and len(group["entries"]) == 1
    entry = group["entries"][0]
    assert len(entry["frames"]) == 3 and entry["ts_index"] == 1
    assert "split at a new intermediate" in entry["note"]


def test_path_method_is_offered_with_remap_off_by_default():
    from mepd.inputs import RunInputs
    from mepd.msmep import PATH_METHODS
    from mepd.web.profile_form import PATH_METHODS as FORM_METHODS

    assert "SE-GSM" in PATH_METHODS and "SE-GSM" in {k for k, _, _ in FORM_METHODS}
    for name in ("SE-GSM", "segsm", "SSM"):
        ri = RunInputs(path_min_method=name)
        assert ri.path_min_inputs.remap is False          # the bond changes as given, unless asked
        assert ri.path_min_inputs.nnodes == 30 and ri.path_min_inputs.max_returns == 2


def test_operation_mapping_choice_hides_the_mechanism_settings():
    from mepd.web.operations import SegsmParams, generic_flags

    flags = generic_flags(SegsmParams(mapping="given"))
    assert flags[flags.index("--mapping") + 1] == "given"
    assert "--explore-mechanisms" not in flags and "--max-mechanisms" not in flags
    assert "--no-remap" in generic_flags(SegsmParams())


def test_arc_lengths_ignore_rigid_motion_and_sum_real_moves():
    import math

    from mepd.pathminimizers.segsm import arc_lengths

    a = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.5, 0.0]
    c, s = math.cos(0.7), math.sin(0.7)
    turned = [v for i in range(3) for v in (c * a[3 * i] - s * a[3 * i + 1] + 2.0, s * a[3 * i] + c * a[3 * i + 1] - 1.0, a[3 * i + 2])]
    assert arc_lengths([a, turned]) == [0.0, 0.0]          # a rigid turn and shift is no path
    stretched = list(a)
    stretched[3] = 1.6                                       # one atom moved 0.6 A along x
    arc = arc_lengths([a, stretched, stretched])
    assert arc[0] == 0.0 and arc[1] == arc[2]
    assert 0.4 < arc[1] <= 0.6 + 1e-9                        # superposed, so a little less than the raw move


def test_growth_snapshots_carry_the_path_length(tmp_path):
    from mepd.pathminimizers.segsm import _growth

    log = tmp_path / "requests.log"
    rows = [{"n": 1, "node": 1, "E": -1.0, "xyz": [[0, 0, 0], [1.0, 0, 0]]},
            {"n": 2, "node": 2, "E": -0.9, "xyz": [[0, 0, 0], [1.5, 0, 0]]},
            {"n": 3, "node": 3, "E": -0.95, "xyz": [[0, 0, 0], [2.5, 0, 0]]}]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    snaps = _growth(log)
    assert [s["tip"] for s in snaps] == [0, 1, 2]
    assert snaps[-1]["energies"] == [-1.0, -0.9, -0.95]
    assert snaps[-1]["arc"] == pytest.approx([0.0, 0.5 / 2 ** 0.5, 1.5 / 2 ** 0.5], abs=1e-3)   # two atoms: half each
    assert len(snaps[0]["arc"]) == 1


def test_live_walk_records_path_length_and_how_far_a_split_point_relaxed():
    from types import SimpleNamespace

    import numpy as np

    from mepd.segsm_discover import LiveWalk

    b = 0.529177210903
    w = LiveWalk("t", tag="t", direction="forward", mechanism=0, symbols=["H", "H"], e_ref=-1.0,
                 start_label="reactant", target_label="product")
    node = lambda xyz: SimpleNamespace(structure=SimpleNamespace(geometry=np.asarray(xyz) / b), _cached_energy=-1.0)  # noqa: E731
    w.begin(0, {"break": [[0, 1]], "add": []}, node([[0, 0, 0], [0.74, 0, 0]]), "start")
    assert w.data["strings"][0]["arc"] == [0.0]
    w.grow([(0.0, [[0, 0, 0], [0.74, 0, 0]]), (5.0, [[0, 0, 0], [1.24, 0, 0]])])
    assert w.data["strings"][0]["arc"][-1] == pytest.approx(0.5 / 2 ** 0.5, abs=1e-3)
    nodes = [node([[0, 0, 0], [d, 0, 0]]) for d in (0.74, 1.24, 2.0)]
    w.string_done([-1.0, -0.99, -0.98], nodes, "XTS", [{"energies": [-1.0], "tip": 0, "arc": [0.0]}])
    assert len(w.data["strings"][0]["arc"]) == 3 and w.data["strings"][0]["growth"][0]["arc"] == [0.0]
    w.split("new", 2, -0.985, "split")
    w.begin(1, {"break": [], "add": [[0, 1]]}, node([[0, 0, 0], [3.0, 0, 0]]), "split point")
    assert w.data["strings"][0]["split"]["relax"] == pytest.approx(1.0 / 2 ** 0.5, abs=1e-3)
