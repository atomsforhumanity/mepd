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


def test_live_walk_records_path_length():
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
    assert w.data["strings"][0]["split"]["image"] == 2 and w.data["strings"][0]["outcome"] == "split"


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
              parameters=SimpleNamespace(nnodes=nnodes, window_nodes=window, product_limit=100.0,
                                         descent="gsm"),     # molecularGSM's own runs, window by window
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


def _windowed_irc(runs):
    from mepd.pathminimizers.segsm import _NoDescent

    s = _segsm(10000004, 6, None)
    s.parameters.descent = "irc"
    s._run = lambda start, p, window=False, **kw: runs(s, start, p, window)

    def no_descent(nodes, dx=None, at_top=True):
        raise _NoDescent("the TS does not lead back to the string's start")
    s._descend = no_descent
    return s


def test_a_failed_descent_past_the_first_window_is_not_run_again_from_a_node_on_the_climb():
    """The Dakin, 2026-12-15: molecularGSM run again from the last window's first node (38 kcal/mol up the climb)
    held it as its reactant, and the string slid down from it. Past the first window there is no rerun."""
    from mepd.chain import Chain

    calls = []

    def runs(seg, start, p, window=False):
        n0 = int(round((float(start.structure.geometry[1][2]) - 1.4) / 0.01))
        calls.append(n0)
        span = range(n0, n0 + p.nnodes - 1)
        nodes = [_hh(1.4 + 0.01 * i, -1.0 + 0.001 * min(i, 20 - i)) for i in span]
        if n0 < 8:
            return {"status": "full", "chain": Chain.model_validate({"nodes": nodes}),
                    "rec": {"grad_calls": 10, "n_nodes": len(nodes), "over_the_hill": False}}
        return {"status": "top", "chain": Chain.model_validate({"nodes": nodes[:4]}),   # its top, past window 1
                "rec": {"grad_calls": 10, "n_nodes": 4, "stop": "over the top"}}

    s = _windowed_irc(runs)
    s.optimize_chain()
    assert calls == [0, 4, 8]                       # grown, and not run again from node 8
    d = s.record["descent"]
    assert "does not lead back" in d["problem"] and "first window" in d["tries"][-1]["rerun"]
    assert float(s.optimized.nodes[0].structure.geometry[1][2]) == pytest.approx(1.4)


def test_a_failed_descent_in_the_first_window_is_still_run_again_from_the_start():
    from mepd.chain import Chain

    calls = []

    def runs(seg, start, p, window=False):
        n0 = int(round((float(start.structure.geometry[1][2]) - 1.4) / 0.01))
        calls.append(n0)
        nodes = [_hh(1.4 + 0.01 * i, -1.0 + 0.001 * min(i, 6 - i)) for i in range(n0, n0 + 5)]
        return {"status": "top", "chain": Chain.model_validate({"nodes": nodes}),
                "rec": {"grad_calls": 10, "n_nodes": len(nodes), "stop": "over the top"}}

    s = _windowed_irc(runs)
    s.optimize_chain()
    assert calls == [0, 0]                          # the rerun starts where the string does


def test_gsm_live_history_stays_bounded_and_keeps_the_newest():
    from mepd.pathminimizers.gsm import LIVE_HISTORY_MAX, _keep_live

    h = []
    for i in range(10000):
        _keep_live(h, i)
        assert len(h) <= LIVE_HISTORY_MAX and h[-1] == i
    assert h == sorted(h) and h[0] < 200      # still spans the run from its start


# ---------------------------------------------------------------- past the top: TS + IRC (descent = "irc")

def test_top_watch_stops_only_once_growth_has_ended_over_the_top():
    from mepd.pathminimizers.segsm import _TopWatch

    w = _TopWatch()
    assert not w.feed(" growing iter: 5 \n over the hill(1)! \n")
    assert not w.feed(" gopt_iter: SSM string done growing \n copying last node, opting \n SSM run, gro")
    assert w.feed("wth phase over \n")                             # a line split across two reads
    # growth that ended without a hill in its last iteration (out of nodes) is not stopped
    w = _TopWatch()
    assert not w.feed(" growing iter: 3 \n over the hill(1)! \n growing iter: 4 \n"
                      " gopt_iter: SSM string done growing \n SSM run, growth phase over \n")
    # a positive constraint gradient is past the TS too; "flatland!" undoes a hill
    w = _TopWatch()
    assert w.feed(" growing iter: 9 \n constraint gradient positive! \n SSM string done growing \n"
                  " SSM run, growth phase over \n")
    w = _TopWatch()
    assert not w.feed(" growing iter: 9 \n over the hill(2)! \n SSM string done growing \n flatland! \n"
                      " SSM run, growth phase over \n")


def _run_with_gsm_output(tmp_path, monkeypatch, gsm_out, exit_code, stop_at_top):
    """SEGSM._run on a molecularGSM stand-in that prints `gsm_out`, writes a three-node stringfile.xyz0000 (energies
    0, 150, 120 kcal/mol) and exits with `exit_code`: the record, or the SSMFailed raised."""
    from types import SimpleNamespace

    from mepd.chain import Chain
    from mepd.pathminimizers import segsm as mod

    a = _hh(1.4, -1.0)
    block = lambda e, z: f" 2\n {e}\nH 0.0 0.0 0.0\nH 0.0 0.0 {z}\n"  # noqa: E731

    def run_binary(self, workdir, env, start, e_start, timeout_s, stop_at_top=False):
        (workdir / "gsm.out").write_text(gsm_out)
        (workdir / "stringfile.xyz0000").write_text(block(0.0, 0.74) + block(150.0, 1.5) + block(120.0, 2.5))
        (workdir / "grad_calls.count").write_text("x\n" * 5)
        return exit_code

    monkeypatch.setattr(mod, "_inpfileq_text", lambda p: "SM_TYPE                 GSM\n")
    monkeypatch.setattr(mod.SEGSM, "_write_inputs", lambda self, w, *a: (w / "scratch").mkdir(exist_ok=True))
    monkeypatch.setattr(mod.SEGSM, "_start_engine_server", lambda self, w: None)
    monkeypatch.setattr(mod.SEGSM, "_stop_engine_server", lambda self, server, w: None)
    monkeypatch.setattr(mod.SEGSM, "_run_binary", run_binary)
    s = mod.SEGSM(initial_chain=Chain.model_validate({"nodes": [a, a]}),
                  engine=SimpleNamespace(compute_energies=lambda nodes: [-1.0]),
                  parameters=SimpleNamespace(), drive={"break": [[0, 1]], "add": []})
    p = SimpleNamespace(workdir_root=str(tmp_path))
    try:
        return s._run(a, p, stop_at_top=stop_at_top)
    except mod.SSMFailed as exc:
        return exc


def test_a_run_molecularGSM_ends_past_the_top_over_product_limit_is_the_grown_string(tmp_path, monkeypatch):
    """molecularGSM exits 1 by itself right after "growth phase over" when the last grown node is above
    PRODUCT_LIMIT, before mepd can stop it at the top: with stop_at_top that is the grown string, not a failure."""
    from mepd.pathminimizers.segsm import SSMFailed

    out = (" growing iter: 9 \n over the hill(1)! \n gopt_iter: SSM string done growing \n"
           " SSM run, growth phase over \n\n gopt_iter: Last node high energy 120.0 / 100.0 tgrads: 5  -exit early- \n"
           " creating final string file  \n")
    got = _run_with_gsm_output(tmp_path, monkeypatch, out, 1, stop_at_top=True)
    assert not isinstance(got, SSMFailed) and got["status"] == "top" and len(got["chain"]) == 3
    assert got["rec"]["exit"] == "ended past the top: last node above product_limit"
    # without stop_at_top (molecularGSM's own descent) it still fails, now with its reason named
    got = _run_with_gsm_output(tmp_path, monkeypatch, out, 1, stop_at_top=False)
    assert isinstance(got, SSMFailed) and str(got) == "the grown string's last node is above product_limit"
    # a growth that never went over the hill is not taken for a top
    got = _run_with_gsm_output(tmp_path, monkeypatch, out.replace(" over the hill(1)! \n", ""), 1, stop_at_top=True)
    assert isinstance(got, SSMFailed)


def test_engine_server_answers_nan_once_asked_to_stop(tmp_path, monkeypatch):
    """molecularGSM exits by itself on the NaN geometry that follows: no signal to the process is needed."""
    from mepd.pathminimizers.gsm import _ENGINE_SERVER_SOURCE

    ns = {"__name__": "engine_server"}
    exec(compile(_ENGINE_SERVER_SOURCE, "engine_server.py", "exec"), ns)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch" / "structure0000.03").write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    (tmp_path / "stop_now").write_text("top")
    ns["handle"]("0000.03", None, None, 0.0)
    words = (tmp_path / "scratch" / "GRAD0000.03").read_text().split()
    assert words == ["nan"] * 7                       # the energy, then x y z for each atom
    assert not (tmp_path / "grad_calls.count").exists() and not (tmp_path / "requests.log").exists()


def _ethane(phi=0.0, cc=1.54, e=-1.0):
    """Ethane (Angstrom in, bohr stored): the second methyl turned by `phi` degrees (0 staggered, 60 eclipsed),
    C-C `cc` long."""
    import math

    from qcdata import Structure

    from mepd.nodes.node import StructureNode

    ring = lambda x, a0: [(x, 1.028 * math.cos(math.radians(a0 + a)), 1.028 * math.sin(math.radians(a0 + a)))  # noqa: E731
                          for a in (0, 120, 240)]
    xyz = [(0.0, 0.0, 0.0), (cc, 0.0, 0.0), *ring(-0.363, 0.0), *ring(cc + 0.363, 180.0 + phi)]
    n = StructureNode(structure=Structure(symbols=["C", "C"] + ["H"] * 6,
                                          geometry=[[c * 1.8897261246 for c in p] for p in xyz]))
    n._cached_energy = float(e)
    return n


def _breaking(k, n=41):
    """Frame k of n along ethane's C-C bond breaking (1.54 to 4 Angstrom), its energy over a hill at t = 0.475."""
    import math

    t = k / (n - 1)
    return _ethane(cc=1.54 + 2.46 * t, e=-1.0 + 0.04 * math.sin(math.pi * t) - 0.01 * t)


def _fake_irc(monkeypatch, nodes, ways=None):
    """mepd.compute.irc gives `nodes` as its raw path; mepd.minimize goes from an end down `ways[id(end)]` (frames
    after the end), or finds the end already at its minimum."""
    from types import SimpleNamespace

    import mepd.compute as compute

    monkeypatch.setattr(compute, "irc", lambda ts, engine, **kw: SimpleNamespace(irc_path=SimpleNamespace(nodes=nodes)))

    def minimize(node, engine, path=None, **kw):
        way = [node, *(ways or {}).get(id(node), [])]
        if path is not None:
            path.extend(way)
        return way[-1]

    monkeypatch.setattr(compute, "minimize", minimize)


def test_descent_follows_the_irc_branch_that_leads_back_to_the_start(monkeypatch):
    from types import SimpleNamespace

    import mepd.compute as compute
    from mepd.pathminimizers.segsm import SEGSM
    from mepd.chain import Chain

    frames = [_breaking(k) for k in range(41)]
    monkeypatch.setattr(compute, "find_ts", lambda guess, engine, **kw: frames[19])
    # the IRC handed over product first: the branches are told apart by where they end, not by their names
    _fake_irc(monkeypatch, frames[::-1])
    a = frames[0]
    s = SEGSM(initial_chain=Chain.model_validate({"nodes": [a, a]}), engine=None,
              parameters=SimpleNamespace(nnodes=30), drive={"break": [[0, 1]], "add": []})
    climb = frames[:23]                                     # grown up to just past the top
    new, info = s._descend(climb)
    assert new[0] is a and float(new[-1].energy) == pytest.approx(float(frames[-1].energy))
    assert info["back"] == "the start" and info["down"] == "another molecule" and "jumps" not in info
    assert len(new) == 41 and info["ts_node"] == 19


def test_descent_keeps_the_minimizers_way_down_where_the_irc_stopped_short(monkeypatch):
    # Claisen 1,3-shift (2026-12-09): Sella's IRC stopped one side at the TS itself (71.2 kcal/mol) and the minimized
    # end lay at -20.2; the string dropped 91 kcal/mol in one 3.7 Angstrom step. The minimizer's frames fill it.
    from types import SimpleNamespace

    import mepd.compute as compute
    from mepd.chain import Chain
    from mepd.pathminimizers.segsm import SEGSM

    frames = [_breaking(k) for k in range(41)]
    monkeypatch.setattr(compute, "find_ts", lambda guess, engine, **kw: frames[19])
    stalled = _breaking(19)                                # the IRC's last node: the TS again, a copy
    _fake_irc(monkeypatch, [*frames[:20], stalled], ways={id(stalled): frames[20:]})
    a = frames[0]
    s = SEGSM(initial_chain=Chain.model_validate({"nodes": [a, a]}), engine=None,
              parameters=SimpleNamespace(nnodes=30), drive={"break": [[0, 1]], "add": []})
    new, info = s._descend(frames[:23])
    e = [float(n.energy) * 627.5 for n in new]
    assert new[-1] is frames[-1] and info["down"] == "another molecule" and "jumps" not in info
    assert max(abs(y - x) for x, y in zip(e, e[1:])) < 3.0           # no drop in one step
    assert info["minimizer_frames"] == [1, 22] and len(new) == 42      # the stalled end (the TS again) kept


def test_descent_from_another_conformer_keeps_no_climb_node_above_the_ts(monkeypatch):
    # The Claisen (2026-12-09): the string grew to 57.2 kcal/mol, the TS optimization slid down to the chair at 32.8
    # and its IRC led back to another conformer of the start. The string must not keep the climb above the TS.
    import math
    from types import SimpleNamespace

    import mepd.compute as compute
    from mepd.pathminimizers.segsm import SEGSM
    from mepd.chain import Chain

    a = _ethane(phi=0.0, e=-1.0)
    path = [_ethane(phi=60.0, cc=1.54 + 2.46 * k / 40, e=-0.999 + 0.04 * math.sin(math.pi * k / 40) - 0.01 * k / 40)
            for k in range(41)]                         # the IRC: from the eclipsed conformer over the TS, C-C broken
    its = max(range(41), key=lambda k: float(path[k].energy))
    monkeypatch.setattr(compute, "find_ts", lambda guess, engine, **kw: path[its])
    _fake_irc(monkeypatch, path)
    climb = [a, *[_ethane(phi=0.0, cc=1.54 + 0.05 * k, e=-1.0 + 0.012 * k) for k in range(1, 12)]]   # up to -0.868
    eng = SimpleNamespace(compute_energies=lambda nodes: [-0.995] * len(nodes))
    s = SEGSM(initial_chain=Chain.model_validate({"nodes": [a, a]}), engine=eng,
              parameters=SimpleNamespace(nnodes=30), drive={"break": [[0, 1]], "add": []})
    new, info = s._descend(climb)
    e = [float(n.energy) for n in new]
    assert new[0] is a and new[info["ts_node"]] is path[its] and max(e) == pytest.approx(float(path[its].energy))
    assert not any(n in new for n in climb[1:])
    # the conformer change on the way up is not searched: one jump from the start to the IRC's end, said so and
    # marked for the views (drawn as a gap)
    assert new[1] is path[0] and info["back"] == "another conformer of the start" and info["jumps"] == [0]
    assert info["conformer_jump_A"] > 1.0


def test_an_irc_that_stops_next_to_the_ts_is_taken_again_at_sellas_step(monkeypatch):
    # A Claisen 1,3-shift TS: Sella's IRC at dx 0.005 stopped both sides within 0.01 Angstrom of the TS; at 0.1 it
    # went 6.3 Angstrom down to both minima.
    from types import SimpleNamespace

    import mepd.compute as compute
    from mepd.chain import Chain
    from mepd.pathminimizers.segsm import SEGSM

    frames = [_breaking(k) for k in range(41)]
    monkeypatch.setattr(compute, "find_ts", lambda guess, engine, **kw: frames[19])
    _fake_irc(monkeypatch, frames)
    steps = []
    good = compute.irc
    monkeypatch.setattr(compute, "irc", lambda ts, engine, **kw: steps.append(kw["dx"]) or (
        good(ts, engine) if kw["dx"] >= 0.1 else SimpleNamespace(irc_path=SimpleNamespace(nodes=frames[18:21]))))
    eng = SimpleNamespace(compute_irc_chain=lambda *a, **k: None, compute_energies=lambda nodes: [])
    a = frames[0]
    s = SEGSM(initial_chain=Chain.model_validate({"nodes": [a, a]}), engine=eng,
              parameters=SimpleNamespace(nnodes=30), drive={"break": [[0, 1]], "add": []})
    new, info = s._descend(frames[:23], dx=0.005)
    assert steps == [0.005, 0.1] and info["dx"] == 0.1 and info["dx_first"] == 0.005 and len(new) == 41


def test_a_jump_stays_on_the_stretch_that_spans_it_after_thinning():
    from mepd.pathminimizers.segsm import _jumps_after_thinning

    full = [object() for _ in range(10)]
    assert _jumps_after_thinning(full, [full[i] for i in (0, 3, 6, 9)], [0, 4]) == [0, 1]
    assert _jumps_after_thinning(full, [full[i] for i in (0, 1, 5, 9)], [0, 1]) == [0, 1]


def test_a_conformer_ts_far_below_the_top_is_not_the_strings_barrier(monkeypatch):
    # The Claisen from one conformer (2026-12-09): grown top 55.7 kcal/mol, the TS optimization slid to a conformer
    # saddle at 2.3, and its splits cascaded. From another conformer the top was a real conformer bump (5.5 and 1.2).
    import math
    from types import SimpleNamespace

    import mepd.compute as compute
    from mepd.pathminimizers.segsm import SEGSM, _NoDescent
    from mepd.chain import Chain

    a = _ethane(0.0, e=-1.0)
    path = [_ethane(60.0 * k / 20, e=-1.0 + 0.002 * math.sin(math.pi * k / 20) + 0.0005 * k / 20) for k in range(21)]
    monkeypatch.setattr(compute, "find_ts", lambda guess, engine, **kw: path[10])
    _fake_irc(monkeypatch, path)
    s = SEGSM(initial_chain=Chain.model_validate({"nodes": [a, a]}), engine=None,
              parameters=SimpleNamespace(nnodes=30), drive={"break": [[0, 1]], "add": []})
    high = [a, *[_ethane(0.0, cc=1.54 + 0.05 * k, e=-1.0 + 0.008 * k) for k in range(1, 12)]]    # top 55 kcal/mol
    with pytest.raises(_NoDescent, match="not the string's barrier"):
        s._descend(high)
    bump = [a, *[_ethane(4.0 * k, e=-1.0 + 0.0008 * min(k, 10 - k)) for k in range(1, 9)]]     # top 2.5 kcal/mol
    new, info = s._descend(bump)
    assert info["down"] == "another conformer of the start" and info["ts_kcal"] < 1.5


def test_a_high_top_with_no_bond_changed_is_not_searched(monkeypatch):
    # The Ugi at g-xTB (2026-12-16): a top 71 kcal/mol up with every bond as at the start, its TS a conformer saddle
    from types import SimpleNamespace

    import mepd.compute as compute
    from mepd.chain import Chain
    from mepd.pathminimizers.segsm import SEGSM, _NoDescent

    def no_search(*a, **k):
        raise AssertionError("no TS search from a strained top")

    monkeypatch.setattr(compute, "find_ts", no_search)
    a = _ethane(0.0, e=-1.0)
    s = SEGSM(initial_chain=Chain.model_validate({"nodes": [a, a]}), engine=None,
              parameters=SimpleNamespace(nnodes=30), drive={"break": [[0, 1]], "add": []})
    strained = [a, *[_ethane(4.0 * k, e=-1.0 + 0.012 * min(k, 10 - k)) for k in range(1, 9)]]   # top 38 kcal/mol
    with pytest.raises(_NoDescent, match="no bond has changed"):
        s._descend(strained)


def test_descent_that_does_not_lead_back_falls_back_to_molecularGSM(monkeypatch):
    from types import SimpleNamespace

    import mepd.compute as compute
    from mepd.chain import Chain
    from mepd.pathminimizers.segsm import SEGSM

    frames = [_breaking(k) for k in range(41)]
    far = frames[30:]                                       # both IRC ends broken: not the start's molecule
    monkeypatch.setattr(compute, "find_ts", lambda guess, engine, **kw: far[3])
    _fake_irc(monkeypatch, far)
    a = frames[0]
    s = SEGSM(initial_chain=Chain.model_validate({"nodes": [a, a]}), engine=None,
              parameters=SimpleNamespace(nnodes=30, descent="irc"), drive={"break": [[0, 1]], "add": []})
    reruns = []

    def rerun():
        reruns.append(1)
        return {"status": "done", "chain": Chain.model_validate({"nodes": frames}),
                "rec": {"stop": "XTS", "converged": True, "grad_calls": 500}}

    out = s._descended({"status": "top", "chain": Chain.model_validate({"nodes": frames[:23]}),
                        "rec": {"stop": "over the top", "grad_calls": 40}}, rerun)
    assert reruns == [1] and out["status"] == "done" and out["rec"]["stop"] == "XTS"
    assert out["rec"]["grad_calls"] == 540 and len(out["rec"]["descent"]["tries"]) == 2
    assert "does not lead back" in out["rec"]["descent"]["problem"]


def test_op_splits_at_a_new_conformer_and_ends_when_one_repeats(monkeypatch):
    import mepd.pathminimizers.segsm as seg
    from mepd.chain import Chain
    from mepd.inputs import ChainInputs
    from mepd.segsm_discover import discover_route

    staggered, broken = _ethane(0.0), _ethane(0.0, cc=4.0, e=-0.98)
    ends = iter([_ethane(60.0, e=-0.999), _ethane(0.0, e=-1.0)])   # eclipsed, then staggered again

    class FakeSEGSM:
        def __init__(self, initial_chain, engine, parameters, drive, gi_inputs=None):
            self.start = initial_chain.nodes[0]

        def optimize_chain(self):
            top = _ethane(30.0, e=-0.9)
            self.optimized = Chain.model_validate({"nodes": [self.start, top, next(ends)]})
            self.record = {"descent": {"ts_kcal": 60.0}, "grad_calls": 1, "stop": "TS + IRC"}

    monkeypatch.setattr(seg, "SEGSM", FakeSEGSM)
    res = discover_route(staggered, broken, None, ssm={}, chain_parameters=ChainInputs())
    assert len(res["steps"]) == 2 and res["stop"] == "a conformer repeats"
    (pair,) = res["pairs"]
    assert pair["conformer"] and pair["label"] == "A"
    assert res["steps"][0]["outcome"] == "split at another conformer"


def test_a_split_after_an_irc_descent_hands_its_ts_to_the_first_piece(monkeypatch):
    # The first piece (start -> where the IRC went down) is one step whose TS is already optimized and IRC-checked:
    # MSMEP's TS stage must reuse it, not optimize again from the piece's highest node (a geodesic gap node maybe).
    from types import SimpleNamespace

    import mepd.pathminimizers.segsm as seg
    from mepd.chain import Chain

    start, end = _ethane(0.0), _ethane(0.0, cc=4.0, e=-0.98)
    hydrogen_off = _ethane(0.0, e=-0.97)
    g = [list(x) for x in hydrogen_off.structure.geometry]
    g[2] = [g[2][0] - 20.0, g[2][1], g[2][2]]          # one C-H broken: neither end's molecule
    from qcdata import Structure

    hydrogen_off = type(hydrogen_off)(structure=Structure(symbols=list(hydrogen_off.structure.symbols), geometry=g))
    hydrogen_off._cached_energy = -0.97
    ts = _ethane(0.0, cc=1.9, e=-0.9)

    class FakeSEGSM:
        def __init__(self, initial_chain, engine, parameters, drive, gi_inputs=None):
            self.start, self.grad_calls_made, self.search_converged = initial_chain.nodes[0], 1, True

        def optimize_chain(self):
            self.optimized = Chain.model_validate({"nodes": [self.start, ts, hydrogen_off]})
            self.record = {"descent": {"ts_kcal": 60.0, "back": "the start", "down": "another molecule"}, "stop": "TS + IRC"}
            self.ts_node = ts

    monkeypatch.setattr(seg, "SEGSM", FakeSEGSM)
    try:
        first = seg.SEGSMPath(initial_chain=Chain.model_validate({"nodes": [start, end]}), engine=None,
                              parameters=SimpleNamespace(nnodes=30))
        res = first.optimize_chain()
        assert not res.is_elem_step and first.split_points == [hydrogen_off]
        piece = seg.SEGSMPath(initial_chain=Chain.model_validate({"nodes": [start, hydrogen_off]}), engine=None,
                              parameters=SimpleNamespace(nnodes=30))
        assert piece.optimize_chain().is_elem_step
        assert piece.ts_node is ts and piece.pseudo_irc["verdict"] == "elementary"
    finally:
        seg._DONE.pop(seg._key(start, hydrogen_off), None)


def test_msmep_keeps_a_piece_segsm_split_off_even_when_its_ends_are_one_molecule():
    from mepd.msmep import _segsm_piece
    from mepd.pathminimizers import segsm as seg

    a, b = _ethane(0.0), _ethane(60.0, e=-0.999)
    assert not _segsm_piece([a, b])
    seg._DONE[seg._key(a, b)] = {"path": [a, b], "ts": None}
    try:
        assert _segsm_piece([a, b])
    finally:
        seg._DONE.pop(seg._key(a, b), None)


def test_ts_plus_irc_is_the_descent_in_the_web_and_in_mepd():
    from mepd.inputs import RunInputs
    from mepd.web.operations import SegsmParams, generic_flags
    from mepd.web.profile_form import _apply_method

    new = {"path_min_method": "FSM-TS", "path_min_inputs": {}}
    _apply_method(new, "SE-GSM")
    assert new["path_min_inputs"]["descent"] == "irc"
    flags = generic_flags(SegsmParams())
    assert flags[flags.index("--descent") + 1] == "irc"
    # mepd's own default too since 2026-12-14 (Jan), also for parameters that do not name it
    from types import SimpleNamespace

    from mepd.pathminimizers.segsm import SEGSM

    assert RunInputs(path_min_method="SE-GSM").path_min_inputs.descent == "irc"
    assert SEGSM._irc(SimpleNamespace(parameters=SimpleNamespace(nnodes=30)))
    assert not SEGSM._irc(SimpleNamespace(parameters=SimpleNamespace(descent="gsm")))


def test_live_walk_keeps_each_branchs_string_apart(monkeypatch):
    # MSMEP searches split branches in threads that share one walk per pair. Each string writes to its own entry:
    # before, all wrote to "the newest string", and one branch's growth overwrote another's finished string.
    import threading

    import mepd.progress as progress
    from mepd.segsm_discover import LiveWalk

    monkeypatch.setattr(progress, "live_viewer_attached", lambda: False)
    walk = LiveWalk("segsm_t", tag="t", direction="forward", mechanism=0, symbols=["H", "H"], e_ref=-1.0,
                    start_label="start", target_label="end")
    start = _ethane()
    done = threading.Barrier(2)

    def branch(k):
        st = walk.begin(None, {"break": [], "add": []}, start, "piece")
        walk.grow([(float(k + i), [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74 + i]]) for i in range(3 + k)], st)
        done.wait()                                       # both strings exist before either finishes
        walk.string_done([-1.0] * (5 + k), [start] * (5 + k), "TS + IRC", entry=st)
        walk.grow([(99.0, [[0.0, 0.0, 0.0], [0.0, 0.0, 9.0]])], st)      # late growth: ignored
        walk.split("B", 4 + k, -1.0, "reached the end", entry=st)

    threads = [threading.Thread(target=branch, args=(k,)) for k in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    got = sorted((len(st["energies"]), st["split"]["image"], st["outcome"]) for st in walk.data["strings"])
    assert got == [(5, 4, "reached the end"), (6, 5, "reached the end")]


def test_a_descent_records_how_near_its_top_was_to_the_ts():
    from types import SimpleNamespace

    import numpy as np

    from mepd.pathminimizers.segsm import _top_vs_ts

    g = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4], [1.2, 0.0, 1.9]])
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])        # a rigid turn is no distance
    top = SimpleNamespace(coords=g @ rot.T + 3.0, _cached_gradient=np.array([[0.0, 0.0, 0.01], [0.0, 0.0, 0.0],
                                                                                [0.0, 0.0, -0.01]]))
    out = _top_vs_ts(top, SimpleNamespace(coords=g), engine=None)
    assert out["top_ts_rmsd_A"] == 0.0
    assert abs(out["top_fmax_eV_A"] - 0.01 * 27.211386245988 / 0.529177210903) < 1e-3
    moved = SimpleNamespace(coords=g + np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.3, 0.0]]),
                            _cached_gradient=None)
    eng = SimpleNamespace(compute_gradients=lambda nodes: np.zeros((1, 3, 3)))
    out = _top_vs_ts(moved, SimpleNamespace(coords=g), eng)
    assert 0 < out["top_ts_rmsd_A"] < 0.3 * 0.53 and out["top_fmax_eV_A"] == 0.0
    assert _top_vs_ts(SimpleNamespace(coords=None), SimpleNamespace(coords=g), None) == {}


def test_a_step_off_the_string_is_kept_and_the_pair_split_around_it_nearest_ends_matched(monkeypatch):
    """The top's TS + IRC joined two other minima: SE-GSM keeps that step (with its TS) and splits the pair at its
    ends, matched to the pair's ends by distance (here given the wrong way round: it is turned)."""
    from types import SimpleNamespace

    import numpy as np

    import mepd.compare
    from mepd.nodes.node import StructureNode
    from mepd.pathminimizers import segsm
    from qcdata import Structure

    def node(z, e):
        n = StructureNode(structure=Structure(symbols=["H", "C", "N"],
                                              geometry=np.array([[0, 0, z], [0, 0, 0], [0, 0, 2.2]])))
        n._cached_energy = e
        return n

    start, end = node(-2.0, -1.0), node(6.0, -1.1)
    near_end, ts, near_start = node(5.0, -0.9), node(2.0, -0.8), node(-2.5, -0.95)
    monkeypatch.setattr(mepd.compare, "same_molecule", lambda a, b: False)
    p = segsm.SEGSMPath.__new__(segsm.SEGSMPath)
    p.initial_chain = SimpleNamespace(parameters=None, nodes=[start, end])
    p.segsm_record, p._chain = {}, (lambda nodes: SimpleNamespace(nodes=list(nodes)))
    s = SimpleNamespace(off_path=([near_end, ts, near_start], 1), search_converged=True)
    res = p._split_around(s, start, start, end)
    assert not res.is_elem_step and p.split_points == [near_start, near_end]
    done = segsm._DONE[segsm._key(near_start, near_end)]
    assert done["path"][0] is near_start and done["ts"] is ts


def _geodesic_line(monkeypatch, energy):
    """growth = "geodesic" on a line: a node is H2 with its first atom at x = s (bohr); the geodesic between two
    nodes is the straight line in s (its length |s1 - s0|), FreezingNEB.grow_nodes puts the new node `dr` along it,
    its perpendicular relaxation keeps the node where it is (counted), and the engine's energy is `energy(s)`."""
    import numpy as np

    from types import SimpleNamespace

    import mepd.chainhelpers as chainhelpers
    from mepd.nodes.node import StructureNode
    from mepd.pathminimizers.fneb import FreezingNEB
    from qcdata import Structure

    def node(s):
        return StructureNode(structure=Structure(symbols=["H", "H"], geometry=[[s, 0.0, 0.0], [s + 1.4, 0.0, 0.0]]))

    def s_of(n):
        return float(np.asarray(n.coords)[0][0])

    class Engine:
        def compute_energies(self, nodes):
            return np.array([energy(s_of(n)) for n in nodes])

    calls = {"relaxed": 0}
    monkeypatch.setattr(chainhelpers, "run_geodesic",
                        lambda nodes, **kw: (None, SimpleNamespace(length=abs(s_of(nodes[-1]) - s_of(nodes[0])))))

    def grow(self, chain, dr, indices=None):
        a, b = s_of(chain[indices[0]]), s_of(chain[indices[1]])
        return [node(a + dr * (1 if b > a else -1))], [np.ones((2, 3))], (0,), None

    def relax(self, raw, tangent, i):
        calls["relaxed"] += 1
        self.grad_calls_made += 1
        return raw

    monkeypatch.setattr(FreezingNEB, "grow_nodes", grow)
    monkeypatch.setattr(FreezingNEB, "_min_node", relax)
    return node, s_of, Engine(), calls


def _geodesic_segsm(start, end, engine, **params):
    from types import SimpleNamespace

    from mepd.chain import Chain
    from mepd.pathminimizers.segsm import SEGSM

    s = SEGSM(initial_chain=Chain.model_validate({"nodes": [start, start]}), engine=engine,
              parameters=SimpleNamespace(growth="geodesic", **params), drive={"break": [[0, 1]], "add": []})
    s.target = end
    return s


def test_geodesic_growth_stops_once_past_the_top(monkeypatch):
    import math

    # a 20 kcal/mol hill at s = 4 on the way from s = 0 to s = 10
    node, s_of, engine, calls = _geodesic_line(
        monkeypatch, lambda s: -1.0 + 20 / KCAL * math.exp(-((s - 4.0) ** 2) / 2.0) - 0.002 * s)
    s = _geodesic_segsm(node(0.0), node(10.0), engine, geodesic_nodes=9)
    out = s._grow_geodesic(s.initial_chain.nodes[0])
    xs = [s_of(n) for n in out["chain"].nodes]
    assert out["status"] == "top" and out["rec"]["stop"] == "over the top" and not out["rec"]["converged"]
    assert out["rec"]["growth"] == "geodesic" and out["rec"]["dr_bohr"] == pytest.approx(1.0)
    assert xs == pytest.approx([0, 1, 2, 3, 4, 5])      # one dr a node; ends one node past the top at s = 4
    e = [float(n.energy) for n in out["chain"].nodes]
    assert max(range(len(e)), key=e.__getitem__) == 4 and (e[4] - e[-1]) * KCAL > 0.5
    assert calls["relaxed"] == 5 and out["rec"]["n_nodes"] == 6 and out["rec"]["grad_calls"] == 5


def test_geodesic_growth_reaches_the_end_when_there_is_no_top(monkeypatch):
    node, s_of, engine, calls = _geodesic_line(monkeypatch, lambda s: -1.0 + 0.001 * s)   # uphill all the way
    end = node(10.0)
    s = _geodesic_segsm(node(0.0), end, engine, geodesic_nodes=4)
    out = s._grow_geodesic(s.initial_chain.nodes[0])
    xs = [s_of(n) for n in out["chain"].nodes]
    assert out["status"] == "done" and out["rec"]["stop"] == "reached the end" and out["rec"]["converged"]
    assert out["chain"].nodes[-1] is end and xs == pytest.approx([0, 2, 4, 6, 8, 10])   # dr = 10 / (4 + 1)


def test_geodesic_growth_ignores_a_drop_below_split_drop_kcal(monkeypatch):
    import math

    # a 0.3 kcal/mol bump at s = 2, then uphill: under split_drop_kcal (0.5) it is not a top
    node, s_of, engine, _ = _geodesic_line(
        monkeypatch, lambda s: -1.0 + 0.3 / KCAL * math.exp(-((s - 2.0) ** 2) / 0.1) + (0.4 / KCAL) * max(0.0, s - 4))
    s = _geodesic_segsm(node(0.0), node(10.0), engine, geodesic_nodes=9, split_drop_kcal=0.5)
    out = s._grow_geodesic(s.initial_chain.nodes[0])
    assert out["status"] == "done" and out["rec"]["stop"] == "reached the end"


def test_geodesic_nodes_sets_the_step(monkeypatch):
    node, s_of, engine, calls = _geodesic_line(monkeypatch, lambda s: -1.0 + 0.001 * s)
    for n, dr in ((None, 10.0 / 16), (24, 10.0 / 25)):         # 15 nodes by default
        params = {} if n is None else {"geodesic_nodes": n}
        s = _geodesic_segsm(node(0.0), node(10.0), engine, **params)
        out = s._grow_geodesic(s.initial_chain.nodes[0])
        assert out["rec"]["dr_bohr"] == pytest.approx(dr, abs=1e-4)
        steps = [b - a for a, b in zip([s_of(x) for x in out["chain"].nodes], [s_of(x) for x in out["chain"].nodes][1:])]
        assert all(x == pytest.approx(dr) for x in steps[:-1]) and steps[-1] <= 1.5 * dr + 1e-9


def test_geodesic_growth_has_a_node_limit(monkeypatch):
    # a geodesic that never comes nearer the end (the tip's own geodesic is always as long): the loop stops at
    # 3 * (geodesic_nodes + 1) nodes, not never
    import mepd.chainhelpers as chainhelpers

    node, s_of, engine, _ = _geodesic_line(monkeypatch, lambda s: -1.0 + 0.001 * s)
    from types import SimpleNamespace
    import numpy as np

    from mepd.pathminimizers.fneb import FreezingNEB

    monkeypatch.setattr(chainhelpers, "run_geodesic", lambda nodes, **kw: (None, SimpleNamespace(length=10.0)))
    monkeypatch.setattr(FreezingNEB, "grow_nodes",
                        lambda self, chain, dr, indices=None: ([node(s_of(chain[0]) + dr)], [np.ones((2, 3))], (0,), None))
    s = _geodesic_segsm(node(0.0), node(10.0), engine, geodesic_nodes=3)
    out = s._grow_geodesic(s.initial_chain.nodes[0])
    assert out["status"] == "done" and out["rec"]["stop"] == "node limit" and not out["rec"]["converged"]
    assert out["rec"]["n_nodes"] == 1 + 3 * 4


def test_geodesic_growth_goes_down_by_ts_and_irc_without_a_molecularGSM_rerun(monkeypatch):
    import math

    from mepd.pathminimizers.segsm import SEGSM

    node, s_of, engine, _ = _geodesic_line(
        monkeypatch, lambda s: -1.0 + 20 / KCAL * math.exp(-((s - 4.0) ** 2) / 2.0) - 0.002 * s)
    seen = {}

    def descended(self, out, rerun, dx=None):
        seen["status"], seen["rerun"] = out["status"], rerun
        return out

    monkeypatch.setattr(SEGSM, "_descended", descended)
    monkeypatch.setattr(SEGSM, "_run", lambda *a, **k: pytest.fail("molecularGSM must not run"))
    s = _geodesic_segsm(node(0.0), node(10.0), engine, geodesic_nodes=9, descent="irc")
    s.optimize_chain()
    assert seen == {"status": "top", "rerun": None}
    assert s.record["growth"] == "geodesic" and len(s.optimized.nodes) == 6 and s.search_converged is False
