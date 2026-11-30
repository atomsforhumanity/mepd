"""The IRC-driven path search (`[path_min_inputs] step_verdict = "irc"`) on g-xTB: one step on a single-step and
on a two-step reaction (seconds each), the tree a recursive search writes, and what a follow-up takes from it."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("axtb")

import mepd  # noqa: E402
from mepd import splitter  # noqa: E402
from mepd.inputs import RunInputs  # noqa: E402
from mepd.irc_step import StepResult, run_step, settings_from, structure_node  # noqa: E402

DATA = Path(__file__).parent / "data" / "irc_step"


def _pair(name, charge):
    return [mepd.load(DATA / f"{name}_{end}.xyz", charge=charge, multiplicity=1) for end in ("start", "end")]


@pytest.fixture(scope="module")
def ri():
    return RunInputs(path_min_inputs={"step_verdict": "irc"})


@pytest.fixture(scope="module")
def one_step(ri):
    a, b = _pair("one_step", -1)
    return a, b, run_step(a, b, ri.engine, settings_from(ri))


@pytest.fixture(scope="module")
def two_step_tree(ri):
    from mepd.msmep import MSMEP

    return MSMEP(inputs=ri).run_recursive_minimize(_pair("two_step", 0))


def test_one_step_reaction_is_elementary_with_its_ts_and_irc(one_step, ri):
    a, b, res = one_step
    assert res.verdict == "elementary" and sorted(res.labels) == ["A", "B"]
    assert res.ts["n_imaginary"] == 1 and res.ts["converged"] and len(res.ts["imaginary_cm"]) == 1
    assert all(e["minimized"] and e["frequency_check"] for e in res.irc["ends"])
    assert res.ts["energy"] > max(e["energy"] for e in res.irc["ends"])
    assert res.path["structures"][0]["symbols"] == list(a.structure.symbols)          # atom order kept
    if res.counts is not None:   # the engine's own tally (axtb_backend.call_counts, not on the paper build)
        assert set(res.counts) == {"path", "ts", "irc", "ends"} and res.counts["ts"]["hessians"] >= 1
        assert all(res.counts[s]["gradients"] > 0 for s in res.counts)
    assert "irc_step=3" in res.numerics_epoch and res.settings == settings_from(ri)
    assert StepResult.from_dict(json.loads(json.dumps(res.to_dict()))) == res


def test_the_step_is_the_follow_ups_own_calculation(one_step, ri):
    """The stored transition state and IRC are what `mepd.find_ts` and `mepd.irc` give for the same guess: a
    follow-up that takes them computes nothing else."""
    a, b, res = one_step
    path = [structure_node(s) for s in res.path["structures"]]
    e = mepd.energies(path, ri.engine)
    ts = mepd.find_ts(path[1 + int(np.argmax(e[1:-1]))], ri.engine, **ri.ts_inputs.find_ts_keywords(ri.engine))
    assert np.allclose(np.asarray(ts.coords), np.asarray(res.ts["structure"]["geometry"]), atol=1e-8)
    irc = mepd.irc(ts, ri.engine).path
    assert len(irc) == len(res.irc["path"]["structures"]) + 2
    for node, end in ((irc[0], res.irc["ends"][0]), (irc[-1], res.irc["ends"][1])):   # (the IRC is not bit-reproducible)
        assert np.allclose(np.asarray(node.coords), np.asarray(end["structure"]["geometry"]), atol=1e-3)
        assert abs(node.energy - end["energy"]) < 1e-7


def test_the_step_does_not_depend_on_anything_but_its_inputs(one_step, ri):
    a, b, res = one_step
    again = run_step(a, b, ri.engine, settings_from(ri))
    assert again.verdict == res.verdict and again.labels == res.labels
    assert np.allclose(again.path["energies"], res.path["energies"], atol=1e-10)
    # (a repeat in one process agrees to the last digits of the string, about 1e-8 bohr after the TS optimization
    # and the IRC: not bit for bit)
    assert np.allclose(again.ts["structure"]["geometry"], res.ts["structure"]["geometry"], atol=1e-6)
    assert abs(again.ts["energy"] - res.ts["energy"]) < 1e-9
    assert all(abs(x["energy"] - y["energy"]) < 1e-7 for x, y in zip(again.irc["ends"], res.irc["ends"]))


def test_two_step_reaction_keeps_the_first_ts_and_searches_the_rest(two_step_tree, tmp_path):
    tree = two_step_tree
    assert tree.parallel_failures == [] and tree.data.result.verdict == "split" and len(tree.children) == 2
    assert tree.irc_split_summary["step_calls"] == 2                  # the root's step, and one for the rest
    leaves = tree.ordered_leaves
    assert len(leaves) == 2 and all(lf.data.ts_node is not None and lf.data.irc_chain is not None for lf in leaves)
    kept = [lf for lf in leaves if lf.data.irc_step.get("kept_from") == 0]
    assert len(kept) == 1 and kept[0].data.result is tree.data.result
    for lf in leaves:                                                   # each leaf's path: its IRC, end to end
        chain, irc = lf.data.chain_trajectory[-1], lf.data.irc_chain
        assert len(chain) == len(irc) and lf.data.converged is True
        assert np.allclose(chain.energies, irc.energies) or np.allclose(chain.energies, irc.energies[::-1])
        assert lf.data.path_method_used == "FSM" and lf.data.fallback_reason is None
    a, b = _pair("two_step", 0)
    route = tree.output_chain
    assert mepd.same_molecule(route[0], a) and mepd.same_molecule(route[-1], b)

    tree.write_to_disk(tmp_path / "tree")
    records = {n["index"]: n for n in json.loads((tmp_path / "tree" / "tree.json").read_text())["nodes"]}
    assert records[0]["outcome"] == "split" and records[0]["split_criterion"] == "irc"
    assert all(records[lf.index]["converged"] is True and records[lf.index]["irc_step"]["verdict"] in ("split", "elementary")
               for lf in leaves)
    for lf in leaves:
        for suffix in (".xyz", "_ts.xyz", "_irc.xyz", "_step.json"):
            assert (tmp_path / "tree" / f"node_{lf.index}{suffix}").exists()
    step = json.loads((tmp_path / "tree" / f"node_{leaves[0].index}_step.json").read_text())
    assert StepResult.from_dict(step).verdict in ("split", "elementary")

    # what any reader of a tree folder gets back: the same leaves, each guess the stored transition state
    from mepd.cli_common import _ts_guess_tasks_from_tree
    from mepd.TreeNode import TreeNode

    back = TreeNode.read_from_disk(tmp_path / "tree", ends_only=True)
    tasks = _ts_guess_tasks_from_tree(back, "ts_")
    assert [t[0] for t in tasks] == [f"ts_leaf_{lf.index}" for lf in leaves]
    for (_, guess), lf in zip(tasks, leaves):
        assert np.allclose(np.asarray(guess.coords), np.asarray(lf.data.ts_node.coords), atol=1e-6)

    # the follow-up's files, under the follow-up's own labels; a second export changes nothing
    ts_dir = tmp_path / "ts"
    assert splitter.export_leaf_files(tmp_path / "tree", ts_dir, "ts_pair_0_1_") == [f"ts_pair_0_1_leaf_{lf.index}" for lf in leaves]
    before = {p.name: p.stat().st_mtime_ns for p in ts_dir.iterdir()}
    assert splitter.export_leaf_files(tmp_path / "tree", ts_dir, "ts_pair_0_1_") == []
    assert before == {p.name: p.stat().st_mtime_ns for p in ts_dir.iterdir()} and not list(ts_dir.glob(".*"))
    from mepd.channel_search import _load_ts_and_irc_from_disk

    for lf in leaves:
        got = _load_ts_and_irc_from_disk(ts_dir, f"ts_pair_0_1_leaf_{lf.index}", 0, 1)
        assert got is not None and len(got.irc_chain) == len(lf.data.irc_chain)
        assert abs(got.ts_node.energy - lf.data.ts_node.energy) < 1e-9


def test_parallel_entry_runs_the_same_search(ri, two_step_tree):
    from mepd.msmep import MSMEP

    tree = MSMEP(inputs=ri).run_parallel_recursive_minimize(_pair("two_step", 0), max_workers=2)
    assert tree.parallel_failures == []
    assert [n.index for n in tree.depth_first_ordered_nodes] == [n.index for n in two_step_tree.depth_first_ordered_nodes]


def test_budget_counts_step_calls_and_stops_the_route(tmp_path):
    from mepd import search_control
    from mepd.msmep import MSMEP

    ri = RunInputs(path_min_inputs={"step_verdict": "irc"})
    search_control.start_path_search_count(ri.path_min_inputs, tmp_path / "count", 1)
    tree = MSMEP(inputs=ri).run_recursive_minimize(_pair("two_step", 0))
    assert search_control.path_searches(ri.path_min_inputs) == 1
    statuses = [getattr(c, "leaf_status", None) for c in tree.children]
    assert "path_search_budget" in statuses and len(tree.ordered_leaves) == 1          # the kept step stays


def test_stop_request_before_the_first_step_searches_nothing(tmp_path, monkeypatch):
    from mepd.msmep import MSMEP

    (tmp_path / "stop").write_text("")
    monkeypatch.setenv("MEPD_STOP_FILE", str(tmp_path / "stop"))
    ri = RunInputs(path_min_inputs={"step_verdict": "irc"})
    tree = MSMEP(inputs=ri).run_recursive_minimize(_pair("one_step", -1))
    assert tree.data is None and tree.leaf_status == "stopped"


def test_ends_of_one_molecule_are_skipped_as_today(ri):
    from mepd.msmep import MSMEP

    a, _ = _pair("one_step", -1)
    tree = MSMEP(inputs=ri).run_recursive_minimize([a, a.copy()])
    assert tree.data is None and tree.leaf_status == "identical_endpoints"


@pytest.mark.skipif(__import__("shutil").which("gsm") is None and not __import__("os").getenv("GSM_EXECUTABLE"),
                    reason="no molecularGSM binary")
def test_the_gsm_fallback_step_is_the_same_step_on_a_gsm_string(ri):
    """run_step(path_method="GSM"): GSM's string (gsm_inputs over GSM's defaults, its own check off), then the same
    TS, IRC and verdict; the settings say which GSM ran."""
    ri500 = RunInputs(path_min_inputs={"step_verdict": "irc", "gsm_inputs": {"max_opt_iters": 500, "nnodes": 9,
                                                                             "node_threads": 1}})
    settings = settings_from(ri500)
    assert settings["gsm"]["max_opt_iters"] == 500 and settings["gsm"]["executable"] is None
    assert "gsm" not in settings_from(RunInputs(path_min_inputs={"step_verdict": "irc", "fallback": "none"}))
    a, b = _pair("one_step", -1)
    res = run_step(a, b, ri500.engine, settings, path_method="GSM")
    assert res.path_method == "GSM" and res.path["gsm_converged"] in (True, False)
    assert res.verdict == "elementary" and sorted(res.labels) == ["A", "B"] and res.ts["n_imaginary"] == 1
    with pytest.raises(ValueError):
        run_step(a, b, ri500.engine, settings, path_method="LST")


def test_an_irc_end_with_a_small_leftover_mode_is_kept_and_marked(ri, monkeypatch):
    """team47 B3 in the step: an end whose minimization leaves a mode between -10 and -35 cm^-1 stands, marked
    soft_mode (mepd.irc_ends.classify_irc_end); a larger one fails the step at "ends"."""
    import mepd.compute as compute
    from mepd.errors import WrongStationaryPointError

    real = compute.minimize
    for lowest, kept in ((-20.0, True), (-80.0, False)):
        calls = []

        def soft_last_end(node, engine, **kw):
            out = real(node, engine, **kw)
            calls.append(1)
            if len(calls) == 2:                                    # the step's second minimization: the last end
                w = np.array([lowest, *np.abs(out.frequencies.wavenumbers_cm[1:])])
                raise WrongStationaryPointError("a soft mode", structure=out,
                                                frequencies=compute.Frequencies(wavenumbers_cm=w))
            return out

        monkeypatch.setattr(compute, "minimize", soft_last_end)
        a, b = _pair("one_step", -1)
        res = run_step(a, b, ri.engine, settings_from(ri))
        last = res.irc["ends"][1]
        if kept:
            assert res.verdict == "elementary" and last["end_check"]["status"] == "soft_mode"
            assert last["frequency_check"] is True and last["problem"] is None
            assert res.irc["ends"][0]["end_check"]["status"] == "minimum"
        else:
            assert res.verdict == "failed" and res.stage == "ends" and last["end_check"]["status"] == "not_minimum"


def test_each_irc_end_records_its_branch_end_and_raw_force(one_step):
    """The engine's IRC records (7d15e721): each end's end_check carries its branch's end code and the largest
    force at the raw IRC end (eV/A), at or below the engine's IRC_FMAX for a branch that converged."""
    from mepd.engines.engine import IRC_FMAX

    _, _, res = one_step
    for end in res.irc["ends"]:
        chk = end["end_check"]
        assert "branch_end" in chk and chk["raw_fmax_ev_a"] is not None
        if str(chk["branch_end"] or "").startswith("converged") and "flat" not in str(chk["branch_end"]):
            assert chk["raw_fmax_ev_a"] <= IRC_FMAX * 1.0001


@pytest.mark.skipif(__import__("shutil").which("gsm") is None and not __import__("os").getenv("GSM_EXECUTABLE"),
                    reason="no molecularGSM binary")
def test_a_gsm_step_records_how_each_gsm_run_ended(ri):
    ri500 = RunInputs(path_min_inputs={"step_verdict": "irc", "gsm_inputs": {"nnodes": 9, "node_threads": 1}})
    a, b = _pair("one_step", -1)
    res = run_step(a, b, ri500.engine, settings_from(ri500), path_method="GSM")
    att = res.path["gsm_attempts"]
    assert att and all("stop" in x and "converged" in x for x in att)
    assert json.loads(json.dumps(res.to_dict()))["path"]["gsm_attempts"] == att


def test_a_geodesic_step_starts_the_ts_search_from_the_interpolation_itself(ri):
    """step_string = "geodesic": the string is the geodesic interpolation (gi_inputs.nimages images, nothing
    optimized), then the same TS, IRC and verdict as an FSM step."""
    a, b = _pair("one_step", -1)
    res = run_step(a, b, ri.engine, settings_from(ri), path_method="geodesic")
    assert res.path_method == "geodesic" and len(res.path["structures"]) == ri.gi_inputs.nimages
    assert res.verdict == "elementary" and sorted(res.labels) == ["A", "B"] and res.ts["n_imaginary"] == 1


def test_step_string_geodesic_runs_the_recursive_search_on_the_interpolation():
    from mepd.errors import InputsError
    from mepd.msmep import MSMEP

    with pytest.raises(InputsError):
        RunInputs(path_min_inputs={"step_verdict": "irc", "step_string": "lst"})
    ri = RunInputs(path_min_inputs={"step_verdict": "irc", "step_string": "geodesic"})
    tree = MSMEP(inputs=ri).run_recursive_minimize(_pair("one_step", -1))
    assert tree.data.path_method_used == "geodesic" and tree.data.result.verdict == "elementary"
    assert splitter.step_string_method(RunInputs(path_min_inputs={"step_verdict": "irc"}).path_min_inputs) == "FSM"


def test_an_neb_fallback_step_is_the_same_step_on_mepds_neb():
    """fallback = "NEB": the fallback string is mepd's NEB band (NEBInputs defaults, then neb_inputs; climbing
    image, the run's optimizer; its own step check off) from the same interpolation; then the same TS, IRC and
    verdict. An NEB that stops unconverged hands over its last band and says so (neb_converged False)."""
    ri = RunInputs(path_min_inputs={"step_verdict": "irc", "fallback": "NEB", "neb_inputs": {"max_steps": 300}})
    settings = settings_from(ri)
    assert "gsm" not in settings and settings["neb"]["max_steps"] == 300 and settings["neb"]["climb"] is True
    a, b = _pair("one_step", -1)
    res = run_step(a, b, ri.engine, settings, path_method="NEB")
    assert res.path_method == "NEB" and res.path["neb_converged"] in (True, False) and res.path["neb_steps"] >= 1
    assert res.verdict == "elementary" and sorted(res.labels) == ["A", "B"] and res.ts["n_imaginary"] == 1


def test_neb_inputs_core_runs_the_neb_step_on_neb_core(monkeypatch):
    """neb_inputs = { core = true }: the NEB step's band is team42's neb_core (irc_step.NEB_CORE_SETTINGS) from
    the same interpolation, every image through the engine; then the same TS, IRC and verdict."""
    from mepd import irc_step
    from mepd.pathminimizers import neb_core

    seen = []
    run = neb_core.run
    monkeypatch.setattr(neb_core, "run", lambda *a, **k: (seen.append(a[3]), run(*a, **k))[1])
    ri = RunInputs(path_min_inputs={"step_verdict": "irc", "fallback": "NEB", "neb_inputs": {"core": True}})
    settings = settings_from(ri)
    assert settings["neb"]["core"] is True
    a, b = _pair("one_step", -1)
    res = run_step(a, b, ri.engine, settings, path_method="NEB")
    s = seen[0]
    assert (s.optimizer, s.rigid_tangent, s.freeze, s.climb) == ("fire", True, "dyneb", "during")
    assert (s.k, s.delta_k) == (ri.chain_inputs.k, ri.chain_inputs.delta_k)
    assert res.path_method == "NEB" and res.path["neb_core"]["reason"] and res.path["neb_steps"] >= 1
    assert len(res.path["structures"]) == ri.gi_inputs.nimages and len(res.path["energies"]) == ri.gi_inputs.nimages
    assert res.verdict == "elementary" and sorted(res.labels) == ["A", "B"] and res.ts["n_imaginary"] == 1
    assert irc_step.NEB_CORE_SETTINGS == {"optimizer": "fire", "rigid_tangent": True, "freeze": "dyneb", "climb": "during"}
    rec = res.path["neb_core"]
    assert rec["n_images"] == ri.gi_inputs.nimages
    assert rec["band_max_final_eh"] == pytest.approx(max(res.path["energies"]))
    assert rec["band_max_seen_eh"] >= max(rec["band_max_initial_eh"], rec["band_max_final_eh"]) - 1e-12
    assert rec["max_image_rise_kcal"] >= 0.0


def test_neb_inputs_core_nimages_sets_the_neb_core_bands_image_count_only():
    """neb_inputs = { core = true, core_nimages = 10 }: the band is the geodesic interpolation at 10 images; the
    profile's gi nimages (the FSM strings' seed; 20 as in the paper's profile) is unchanged."""
    ri = RunInputs(path_min_inputs={"step_verdict": "irc", "fallback": "NEB", "neb_inputs": {"core": True, "core_nimages": 10}},
                   gi_inputs={"nimages": 20})
    settings = settings_from(ri)
    assert settings["gi"]["nimages"] == ri.gi_inputs.nimages == 20
    a, b = _pair("one_step", -1)
    res = run_step(a, b, ri.engine, settings, path_method="NEB")
    assert res.path["neb_core"]["n_images"] == 10 and len(res.path["structures"]) == 10
    assert res.verdict == "elementary" and sorted(res.labels) == ["A", "B"] and res.ts["n_imaginary"] == 1


def test_neb_core_is_off_by_default(monkeypatch):
    """Without the key the NEB step is mepd's NEB as before: neb_core is never called, no `core` in the settings."""
    from mepd.pathminimizers import neb_core

    def refuse(*a, **k):
        raise AssertionError("neb_core ran without neb_inputs core = true")

    monkeypatch.setattr(neb_core, "run", refuse)
    ri = RunInputs(path_min_inputs={"step_verdict": "irc", "fallback": "NEB", "neb_inputs": {"max_steps": 50}})
    settings = settings_from(ri)
    assert "core" not in settings["neb"]
    a, b = _pair("one_step", -1)
    res = run_step(a, b, ri.engine, settings, path_method="NEB")
    assert res.path_method == "NEB" and "neb_core" not in res.path


def test_fsm_grow_interpolation_is_geodesic_by_default(monkeypatch, one_step, ri):
    """Without `grow_interpolation` the FSM grows along the geodesic as before: IDPP / LST are never called, the key
    is not in the step's settings, and the step equals the module fixture's (same string, TS and verdict)."""
    from mepd import interpolation

    def refuse(*a, **k):
        raise AssertionError("IDPP / LST used without grow_interpolation")

    monkeypatch.setattr(interpolation, "idpp_path", refuse)
    monkeypatch.setattr(interpolation, "lst_path", refuse)
    settings = settings_from(ri)
    assert "grow_interpolation" not in settings["path"]
    a, b, ref = one_step
    res = run_step(a, b, ri.engine, settings)
    assert res.path["energies"] == ref.path["energies"] and res.ts["energy"] == ref.ts["energy"] and res.verdict == ref.verdict


@pytest.mark.parametrize("growth", ["idpp", "lst"])
def test_fsm_grows_along_idpp_or_lst(monkeypatch, growth):
    """[path_min_inputs] grow_interpolation = "idpp" / "lst": the FSM's new nodes come from that interpolation between
    the frontier nodes; the step still finds the one-step TS and joins A and B."""
    from mepd import interpolation

    calls = []
    fn = getattr(interpolation, f"{growth}_path")
    monkeypatch.setattr(interpolation, f"{growth}_path", lambda *a, **k: (calls.append(a[2]), fn(*a, **k))[1])
    ri = RunInputs(path_min_inputs={"step_verdict": "irc", "grow_interpolation": growth})
    settings = settings_from(ri)
    assert settings["path"]["grow_interpolation"] == growth
    a, b = _pair("one_step", -1)
    res = run_step(a, b, ri.engine, settings)
    assert calls and all(n == ri.gi_inputs.nimages for n in calls)
    assert res.verdict == "elementary" and sorted(res.labels) == ["A", "B"] and res.ts["n_imaginary"] == 1


def test_fsm_grow_interpolation_refuses_an_unknown_value():
    from types import SimpleNamespace

    from mepd.pathminimizers.fneb import FreezingNEB

    fsm = FreezingNEB.__new__(FreezingNEB)
    fsm.parameters = SimpleNamespace(grow_interpolation="cubic")
    with pytest.raises(ValueError):
        fsm._growth()


def test_three_ts_starts_keep_the_lowest_valid_ts_and_record_every_candidate():
    """[ts_inputs] ts_starts = 3: find_ts from the string's 3 highest interior images; the lowest-energy valid TS
    goes on to the IRC; every candidate's image, outcome, energy and imaginary mode is recorded."""
    ri3 = RunInputs(path_min_inputs={"step_verdict": "irc"}, ts_inputs={"ts_starts": 3})
    a, b = _pair("one_step", -1)
    res = run_step(a, b, ri3.engine, settings_from(ri3), path_method="geodesic")   # 20 images: 18 interior
    rec = res.ts_starts
    e = np.asarray(res.path["energies"])
    top3 = sorted(range(1, len(e) - 1), key=lambda i: -e[i])[:3]
    assert rec["n"] == 3 and [c["image"] for c in rec["candidates"]] == top3
    ok = [c for c in rec["candidates"] if c["outcome"] == "valid"]
    assert ok and rec["chosen_image"] in [c["image"] for c in ok]
    assert np.isclose(res.ts["energy"], min(c["energy"] for c in ok), atol=1e-6)
    assert res.verdict == "elementary" and res.ts["n_imaginary"] == 1


def test_ts_starts_one_is_the_highest_image_as_before(one_step):
    a, b, res = one_step
    e = np.asarray(res.path["energies"])
    assert res.ts_starts["n"] == 1 and res.ts_starts["chosen_image"] == 1 + int(np.argmax(e[1:-1]))


def test_the_tie_break_is_energy_then_the_lower_image():
    from mepd.irc_step import TS_TIE_HARTREE, choose_ts

    assert choose_ts([(-10.0, 5, "a"), (-10.0 - 0.5 * TS_TIE_HARTREE, 7, "b"), (-9.0, 2, "c")])[1] == 5   # a tie: 5
    assert choose_ts([(-10.0, 5, "a"), (-10.0 - 2 * TS_TIE_HARTREE, 7, "b")])[1] == 7                     # lower wins
    assert choose_ts([(-10.0, 9, "a"), (-10.0, 3, "b"), (-10.0, 6, "c")])[1] == 3


def test_no_valid_ts_from_any_start_fails_the_step_at_ts(monkeypatch):
    import mepd.compute as compute
    from mepd.errors import WrongStationaryPointError

    def never(node, engine, **kw):
        raise WrongStationaryPointError("2 imaginary modes (test)", structure=node, frequencies=None)

    monkeypatch.setattr(compute, "find_ts", never)
    ri3 = RunInputs(path_min_inputs={"step_verdict": "irc"}, ts_inputs={"ts_starts": 3})
    a, b = _pair("one_step", -1)
    res = run_step(a, b, ri3.engine, settings_from(ri3))
    n = min(3, len(res.path["energies"]) - 2)                     # as many starts as the string has interior images
    assert n >= 2 and res.ts_starts["n"] == n
    assert res.verdict == "failed" and res.stage == "ts" and res.reason.startswith(f"no valid TS from {n} starts")
    assert res.ts_starts["chosen_image"] is None and all(c["outcome"] == "not a TS" for c in res.ts_starts["candidates"])


def test_the_tree_record_lists_the_ts_starts(tmp_path):
    from mepd.msmep import MSMEP

    ri3 = RunInputs(path_min_inputs={"step_verdict": "irc"}, ts_inputs={"ts_starts": 3})
    tree = MSMEP(inputs=ri3).run_recursive_minimize(_pair("one_step", -1))
    tree.write_to_disk(tmp_path / "tree")
    rec = json.loads((tmp_path / "tree" / "tree.json").read_text())["nodes"][0]["irc_step"]["ts_starts"]
    assert rec["n"] >= 2 and rec["chosen_image"] in [c["image"] for c in rec["candidates"]]
    assert all(set(c) == {"image", "outcome", "energy", "imaginary_cm"} for c in rec["candidates"])
