"""A negative barrier is a symptom (mixed levels, endpoints not minimized, a
path too sparse): it must always be reported, never silently turned into 0."""
from mepd.discovery.kinetics import Step, barriers, negative_barrier_warnings, raw_barriers
from mepd.web.results import _flag_negative_barriers, summarize

HARTREE = 1 / 627.509474


def test_kinetics_reports_the_raw_barrier_and_warns():
    steps = [Step(0, 1, -1.0 - 2 * HARTREE, "s1", {})]      # TS 2 kcal/mol below species 0
    energies = [-1.0, -1.0 - 10 * HARTREE]
    (fwd, rev), = raw_barriers(steps, energies)
    assert round(fwd, 3) == -2.0 and round(rev, 3) == 8.0
    assert barriers(steps, energies)[0][0] == 0.0             # the rates' clamp, still there...
    (w,) = negative_barrier_warnings(steps, energies)          # ...but never silent
    assert "Negative barrier" in w and "2.0 kcal/mol below species 0" in w
    assert negative_barrier_warnings([Step(0, 1, -0.9, "ok", {})], energies) == []


def test_an_unverified_step_below_an_end_is_said_to_be_another_motions_saddle():
    # No IRC has checked it: its ends are only the pair its TS search started between, and a TS below one of them
    # is the saddle of another motion -- not a sign of mixed levels or unminimized ends, as for a checked step.
    energies = [-1.0, -1.0 - 10 * HARTREE]
    unchecked = Step(0, 1, -1.0 - 2 * HARTREE, "fast_0_1", {"verified": False})
    (w,) = negative_barrier_warnings([unchecked], energies)
    assert w.startswith("Negative barrier for unverified step fast_0_1") and "2.0 kcal/mol below species 0" in w
    assert "other motion" in w and "different levels" not in w
    (w,) = negative_barrier_warnings([Step(0, 1, unchecked.ts_energy, "s", {"verified": True})], energies)
    assert "different levels" in w
    assert negative_barrier_warnings([Step(0, 1, -0.9, "ok", {"verified": False})], energies) == []


def test_results_warn_only_when_the_reported_barrier_is_negative():
    """A step or TS below the reactants is normal (a downhill route's later steps): no warning, no tag (Jan,
    2026-11-28). A negative reported barrier (the route's highest TS below the reactants) still warns."""
    entries = lambda: [{"id": "ts", "label": "ts", "note": "A ⇌ B", "barrier_kcal": -3.0, "frames": []},  # noqa: E731
                       {"id": "ts2", "label": "ts2", "note": "", "barrier_kcal": 12.0, "frames": []}]
    step_only = {"headline": "x", "barrier_kcal": 12.0, "warnings": ["some other warning", "step 2: negative barrier"],
                 "groups": [{"kind": "ts", "entries": entries()}]}
    _flag_negative_barriers(step_only)
    assert step_only["barrier_warnings"] == [] and step_only["warnings"] == ["some other warning"]
    assert step_only["groups"][0]["entries"][0]["note"] == "A ⇌ B"
    assert "negative_barrier" not in step_only["groups"][0]["entries"][0]
    result = {"headline": "x", "barrier_kcal": -3.0, "warnings": [], "groups": [{"kind": "ts", "entries": entries()}]}
    _flag_negative_barriers(result)
    assert len(result["barrier_warnings"]) == 1 and "reported barrier" in result["barrier_warnings"][0]
    assert "cannot happen" in summarize(result)["barrier_warning"]


def test_an_edge_with_a_ts_below_its_ends_gets_no_barrier_but_says_why(tmp_path):
    """A TS below one of its own ends is not this reaction's TS (a saddle of another motion, mostly never
    IRC-checked): the edge shows no barrier from it, and says why instead of hiding it."""
    from tests.test_expansion_steps_web import _ws

    ws, jobs, (s0, s1, _) = _ws(tmp_path)
    job = {"id": "j", "live_nodes": {"0": s0, "1": s1}}
    ev = {"event": "step", "a": 0, "b": 1, "label": "s", "barrier_kcal": [-2.5, 6.0]}
    assert jobs._adopt_step(job, ev, job["live_nodes"], ws.snapshot()["structures"])
    (edge,) = ws.snapshot()["edges"].values()
    assert edge["origin"].get("barrier_kcal") is None and edge["origin"]["ts_below_ends"]
    assert edge["origin"]["headline"].startswith("TS below its ends")
