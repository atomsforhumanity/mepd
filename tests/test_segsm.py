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


# ------------------------------------------------------------------ long strings: windows of molecularGSM runs

def _hh(z, e):
    from qcdata import Structure

    from mepd.nodes.node import StructureNode

    n = StructureNode(structure=Structure(symbols=["H", "H"], geometry=[[0.0, 0.0, 0.0], [0.0, 0.0, float(z)]]))
    n._cached_energy = float(e)
    return n


def test_thin_keeps_ends_peak_minima_and_spreads_the_rest_by_length():
    from mepd.pathminimizers.segsm import _thin

    nodes = [_hh(1.4 + 0.01 * i, -1.0 + 0.0005 * (i if i < 300 else 600 - i)) for i in range(500)]
    nodes[100]._cached_energy = nodes[99].energy - 0.001      # a local minimum
    arcs = [0.01 * i for i in range(500)]
    kept, kept_arcs = _thin(nodes, arcs, 60)
    idx = [nodes.index(n) for n in kept]
    assert len(kept) <= 60 and idx[0] == 0 and idx[-1] == 499
    assert {298, 299, 300, 301, 302} <= set(idx) and 100 in idx
    assert kept_arcs == [arcs[i] for i in idx] and kept_arcs == sorted(kept_arcs)
    assert _thin(nodes[:10], arcs[:10], 60) == (nodes[:10], arcs[:10])


def test_thin_stays_in_budget_on_a_noisy_plateau_and_keeps_the_newest_window():
    import random

    from mepd.pathminimizers.segsm import _thin

    rng = random.Random(0)
    n = 100000                                    # 0.1-0.3 kcal/mol noise: a local minimum every few nodes
    nodes = [_hh(1.4, -1.0 + 0.0003 * rng.random()) for _ in range(n)]
    nodes[40000]._cached_energy = -0.98           # a 12 kcal/mol hill, with a real well before it
    nodes[20000]._cached_energy = -1.01
    arcs = [0.001 * i for i in range(n)]
    kept, kept_arcs = _thin(nodes, arcs, 240, tail=50)
    idx = {id(x): i for i, x in enumerate(nodes)}
    keep = [idx[id(x)] for x in kept]
    assert len(kept) <= 240 and keep[0] == 0 and keep[-1] == n - 1
    assert 40000 in keep and 20000 in keep and set(range(n - 50, n)) <= set(keep)


def test_extend_measures_path_length_over_every_node():
    from mepd.pathminimizers.segsm import _extend

    kept, arcs = [_hh(1.4, -1.0)], [0.0]
    _extend(kept, arcs, [_hh(1.4 + 0.1 * k, -1.0) for k in range(1, 4)])
    # the bond stretches 0.1 bohr a step; superposed, each atom moves half of it: |d| = 0.1 * 0.529 / sqrt(2)
    step = 0.1 * 0.529177210903 / 2 ** 0.5
    assert arcs == pytest.approx([0.0, step, 2 * step, 3 * step], abs=1e-6)


class _FakeRuns:
    """Stands in for SEGSM._run: a string rising 1 mHa per node; full windows until the barrier, then done."""

    def __init__(self, top_at: int, over_the_hill_full: bool = False):
        self.top_at, self.calls, self.over = top_at, [], over_the_hill_full

    def __call__(self, seg, start, p, window=False):
        from mepd.chain import Chain

        n0 = int(round((float(start.structure.geometry[1][2]) - 1.4) / 0.01))
        self.calls.append((n0, p.nnodes, round(p.product_limit, 3)))
        span = list(range(n0, n0 + p.nnodes - 1))
        done = n0 + p.nnodes - 1 > self.top_at + 2
        if done and self.over and p.nnodes < 8:           # crossed the top with no room: the caller runs it again
            nodes = [_hh(1.4 + 0.01 * i, -1.0 + 0.001 * i) for i in span[: self.top_at - n0 + 1]]
            return {"status": "full", "chain": Chain.model_validate({"nodes": nodes}),
                    "rec": {"grad_calls": 10, "n_nodes": len(nodes), "over_the_hill": True}}
        energies = [(-1.0 + 0.001 * i) if i <= self.top_at else (-1.0 + 0.001 * (2 * self.top_at - i)) for i in span]
        nodes = [_hh(1.4 + 0.01 * i, e) for i, e in zip(span, energies)]
        return {"status": "done" if done else "full", "chain": Chain.model_validate({"nodes": nodes}),
                "rec": {"grad_calls": 10, "n_nodes": len(nodes), "stop": "XTS" if done else "unknown",
                        "converged": done, "exit": 0 if done else 1}}


def _segsm(nnodes, window, fake):
    from types import SimpleNamespace

    from mepd.chain import Chain
    from mepd.pathminimizers.segsm import SEGSM

    a = _hh(1.4, -1.0)
    s = SEGSM(initial_chain=Chain.model_validate({"nodes": [a, a]}), engine=None,
              parameters=SimpleNamespace(nnodes=nnodes, window_nodes=window, product_limit=100.0),
              drive={"break": [[0, 1]], "add": []})
    s._run = lambda start, p, window=False: fake(s, start, p, window)
    return s


def test_a_long_string_grows_in_windows_from_each_tip_and_keeps_its_peak():
    fake = _FakeRuns(top_at=23)
    s = _segsm(10000004, 6, fake)
    s.optimize_chain()
    starts = [c[0] for c in fake.calls]
    # a 6-node window grows 4 nodes past its start; each window starts at the last one's tip
    assert starts == [0, 4, 8, 12, 16, 20, 24] and all(c[1] == 6 for c in fake.calls)
    assert fake.calls[1][2] == pytest.approx(100.0 - 4 * 0.001 * 627.509474, abs=1e-3)   # energy allowance left
    e = [float(n.energy) for n in s.optimized.nodes]
    assert max(e) == pytest.approx(-1.0 + 0.023) and s.record["stop"] == "XTS" and s.record["windowed"]
    assert s.record["n_nodes"] == len(e) and len(s.record["windows"]) == 7 and s.record["grad_calls"] == 70


def test_a_window_past_its_top_without_room_is_run_again_with_more_nodes():
    fake = _FakeRuns(top_at=8, over_the_hill_full=True)
    s = _segsm(200, 6, fake)
    s.optimize_chain()
    assert fake.calls[2][:2] == (8, 6) and fake.calls[3][:2] == (8, 11)   # same start, 5 more nodes
    assert len(fake.calls) == 4 and s.record["stop"] == "XTS"
    assert max(float(n.energy) for n in s.optimized.nodes) == pytest.approx(-1.0 + 0.008)


def test_short_strings_take_one_run_as_before():
    fake = _FakeRuns(top_at=3)
    s = _segsm(30, None, fake)          # up to 150 nodes: one molecularGSM run, as before, no windows
    s.optimize_chain()
    assert len(fake.calls) == 1 and fake.calls[0][1] == 30 and not s.record.get("windowed")
    fake = _FakeRuns(top_at=3)
    s = _segsm(150, 6, fake)
    s.optimize_chain()
    assert len(fake.calls) == 1 and fake.calls[0][1] == 150 and not s.record.get("windowed")


def test_double_ended_fallback_never_gets_the_long_string_budget():
    from types import SimpleNamespace

    from mepd.chain import Chain
    from mepd.pathminimizers import gsm as gsm_mod
    from mepd.pathminimizers.segsm import WINDOW_NODES, SEGSMPath

    seen = []

    class FakeGSM:
        def __init__(self, initial_chain, engine, parameters, gi_inputs=None):
            seen.append((parameters.nnodes, len(initial_chain.nodes), float(max(n.energy for n in initial_chain.nodes))))
            self.optimized = initial_chain
            self.chain_trajectory = [initial_chain]

        def optimize_chain(self):
            return None

    piece = [_hh(1.4 + 0.01 * i, -1.0 + 0.001 * min(i, 133 - i)) for i in range(200)]   # top at node 66
    real = gsm_mod.GSM
    gsm_mod.GSM = FakeGSM
    try:
        for nnodes in (10000004, 100):
            path = SEGSMPath(initial_chain=Chain.model_validate({"nodes": piece}), engine=None,
                             parameters=SimpleNamespace(nnodes=nnodes))
            path._double_ended()
    finally:
        gsm_mod.GSM = real
    # a long string's nnodes: one window's worth, and the 200-node piece sampled down (its top kept)
    assert seen[0] == (WINDOW_NODES, WINDOW_NODES, pytest.approx(-1.0 + 0.066))
    assert seen[1][:2] == (100, 200)      # one run's worth: SE-GSM's own nnodes and the seed as handed, as before


def test_a_top_crossed_between_windows_ends_the_string():
    """A window that starts at the top and falls from there: molecularGSM keeps driving (it saw no hill), mepd stops."""
    from mepd.chain import Chain

    calls = []

    def runs(seg, start, p, window=False):
        n0 = int(round((float(start.structure.geometry[1][2]) - 1.4) / 0.01))
        calls.append(n0)
        span = range(n0, n0 + p.nnodes - 1)
        # up 1 mHa per node to node 8, then 20 mHa down at once, then flat: never "over the hill" for molecularGSM
        nodes = [_hh(1.4 + 0.01 * i, -1.0 + 0.001 * i if i <= 8 else -1.02) for i in span]
        return {"status": "full", "chain": Chain.model_validate({"nodes": nodes}),
                "rec": {"grad_calls": 10, "n_nodes": len(nodes), "over_the_hill": False}}

    s = _segsm(10000004, 6, None)
    s._run = lambda start, p, window=False: runs(s, start, p, window)
    s.optimize_chain()
    assert calls == [0, 4, 8] and s.record["stop"] == "past the top" and s.record["converged"] is False
    e = [float(n.energy) for n in s.optimized.nodes]
    assert max(e) == pytest.approx(-0.992) and e[-1] == pytest.approx(-1.02)


def test_gsm_live_history_stays_bounded_and_keeps_the_newest():
    from mepd.pathminimizers.gsm import LIVE_HISTORY_MAX, _keep_live

    h = []
    for i in range(10000):
        _keep_live(h, i)
        assert len(h) <= LIVE_HISTORY_MAX and h[-1] == i
    assert h == sorted(h) and h[0] < 200      # still spans the run from its start
