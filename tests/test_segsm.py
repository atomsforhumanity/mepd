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
