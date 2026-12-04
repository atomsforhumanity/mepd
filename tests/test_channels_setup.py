"""The Reaction channels setup (#/channels/new): each species read before anything is added (its elements, so
the page can check both sides hold the same atoms), and the page's Find channels (the reaction SMILES it composes
from its rows, at the spin it shows, with each method's settings from the served schema) reaching the channels
command as shown, in the full app and in the demo."""
import pytest
from fastapi.testclient import TestClient

from mepd.web import chem
from mepd.web.app import create_app


@pytest.fixture(autouse=True)
def _isolated_recent_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("MEPD_WEB_STATE_DIR", str(tmp_path / "state"))


@pytest.fixture
def client(tmp_path):
    (tmp_path / "ws" / "profiles").mkdir(parents=True)
    (tmp_path / "ws" / "profiles" / "default.toml").write_text('engine_name = "gxtb"\n')
    with TestClient(create_app(tmp_path / "ws", max_concurrent=1)) as c:
        yield c


def test_the_preview_counts_each_element_hydrogens_included():
    assert chem.species_info("CC=O")["elements"] == {"C": 2, "O": 1, "H": 4}
    assert chem.species_info("[OH-]")["elements"] == {"O": 1, "H": 1}
    assert chem.species_info("water")["elements"] == {"O": 1, "H": 2}
    assert "elements" not in chem.species_info("C1CC")          # unreadable: an error, no counts


def _channels(c):
    return next(op for op in c.get("/api/state").json()["operations"] if op["key"] == "channels")


def _page_params(op, method_label, changed=None):
    """What Find channels sends: the served form's defaults (ParamForm's defaultsFor), the visitor's changes,
    then the chosen method's fixed values."""
    method = next(m for m in op["methods"] if m["label"] == method_label)
    values = {k: p.get("default") for k, p in op["schema"]["properties"].items() if k not in method["fixed"]}
    return {**values, **(changed or {}), **method["fixed"]}


def _find_channels(c, reaction, mult, params, dry_run=True):
    added = c.post("/api/structures", json={"text": reaction, "multiplicity": mult, "optimize": False}).json()
    edge = next(a["edge"] for a in added if a.get("edge"))
    r = c.post("/api/jobs", json={"op": "channels", "edges": [edge], "params": params, "profile": "default",
                                  "label": "Reaction channels: test", "dry_run": dry_run})
    assert r.status_code == 200, r.text
    return r.json()[0]["argv"]


def test_both_methods_run_at_the_pages_charge_spin_and_settings(client):
    op = _channels(client)
    assert [m["label"] for m in op["methods"]] == ["Sample conformers and mappings", "MINMAX"]
    assert all(m["short"] for m in op["methods"])                  # the cards' one line

    # SN2 with its counts written out (the page joins a row of 2 into two molecules): charge from the SMILES.
    a = _find_channels(client, "[Cl-].CBr>>ClC.[Br-]", 1, _page_params(op, "Sample conformers and mappings"))
    assert a[a.index("--charge") + 1] == "-1" and a[a.index("--multiplicity") + 1] == "1"
    assert "--method" not in a and a[a.index("--pairs-per-mechanism") + 1] == "3"

    a = _find_channels(client, "[Cl-].CBr>>ClC.[Br-]", 1,
                       _page_params(op, "MINMAX", {"minmax_rounds": 2, "minmax_completion": "all-to-all"}))
    assert a[a.index("--method") + 1] == "minmax"
    assert a[a.index("--minmax-rounds") + 1] == "2" and a[a.index("--minmax-completion") + 1] == "all-to-all"

    # A triplet (O2 written O=O counts as one): the spin the page shows reaches the command.
    a = _find_channels(client, "O=O.C=C>>C1COO1", 3, _page_params(op, "Sample conformers and mappings"))
    assert a[a.index("--multiplicity") + 1] == "3" and a[a.index("--charge") + 1] == "0"


def test_a_row_of_two_is_two_molecules_on_that_side(client):
    added = client.post("/api/structures", json={"text": "CC=O.O.O>>CC(O)O.O", "optimize": False}).json()
    start = next(a for a in added if a.get("edge"))
    edge = client.get("/api/state").json()["workspace"]["edges"][start["edge"]]
    ends = client.get("/api/state").json()["workspace"]["structures"]
    assert {ends[edge["source"]]["natoms"], ends[edge["target"]]["natoms"]} == {13}


def test_the_demo_takes_the_pages_defaults_for_either_method(tmp_path):
    from mepd.web.demo import DemoPolicy

    root = tmp_path / "demo"
    (root / "profiles").mkdir(parents=True)
    (root / "profiles" / "default.toml").write_text('engine_name = "gxtb"\n')
    app = create_app(root, demo=DemoPolicy(limit_compute=True), demo_password="pw")
    with TestClient(app, follow_redirects=False) as c:
        r = c.post("/login", data={"password": "pw"})
        c.cookies.set("mepd_visitor", r.cookies.get("mepd_visitor"))
        op = _channels(c)
        assert op["schema"]["properties"]["workers"]["default"] == 2       # the served form starts at the cap
        for label in ("Sample conformers and mappings", "MINMAX"):
            a = _find_channels(c, "[Cl-].CBr>>ClC.[Br-]", 1, _page_params(op, label))
            assert a[a.index("--workers") + 1] == "2"
        added = c.post("/api/structures", json={"text": "[Cl-].CBr>>ClC.[Br-]", "optimize": False}).json()
        edge = next(x["edge"] for x in added if x.get("edge"))
        r = c.post("/api/jobs", json={"op": "channels", "edges": [edge], "dry_run": True,
                                      "params": _page_params(op, "MINMAX", {"workers": 8})})
        assert r.status_code == 400 and "demo limit of 2" in r.json()["detail"]


def test_the_path_search_cap_and_time_reach_the_command(client):
    op = _channels(client)
    a = _find_channels(client, "[Cl-].CBr>>ClC.[Br-]", 1, _page_params(op, "Sample conformers and mappings", {
        "n_conformers": 8, "explore_mechanisms": 3, "max_path_searches": 12, "search_budget_min": 20}))
    assert a[a.index("--n-conformers") + 1] == "8" and a[a.index("--explore-mechanisms") + 1] == "3"
    assert a[a.index("--max-path-searches") + 1] == "12" and a[a.index("--search-budget") + 1] == "1200"
    a = _find_channels(client, "[Cl-].CBr>>ClC.[Br-]", 1, _page_params(op, "Sample conformers and mappings"))
    assert a[a.index("--max-path-searches") + 1] == "0" and "--search-budget" not in a      # defaults: no cap, no limit
    a = _find_channels(client, "[Cl-].CBr>>ClC.[Br-]", 1, _page_params(op, "MINMAX", {"max_path_searches": 5}))
    assert a[a.index("--max-path-searches") + 1] == "5" and a[a.index("--method") + 1] == "minmax"


def test_minmax_rounds_keep_the_cap_and_time_for_each_rounds_search():
    from mepd.minmax_rounds import round_args

    kept = round_args(["--method", "minmax", "--max-path-searches", "5", "--search-budget", "600", "--minmax-rounds", "4"])
    assert kept[kept.index("--max-path-searches") + 1] == "5" and kept[kept.index("--search-budget") + 1] == "600"
    assert "--minmax-rounds" not in kept


# ---- the guided setup (#/channels/new): its pools, its chosen paths, what the page reads ----------------------
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

HCN = [["H", -1.066, 0.0, 0.0], ["C", 0.0, 0.0, 0.0], ["N", 1.156, 0.0, 0.0]]
HNC = [["H", 2.15, 0.0, 0.0], ["C", 0.0, 0.0, 0.0], ["N", 1.17, 0.0, 0.0]]


def _xyz(frames):
    return "".join(f"{len(f)}\n\n" + "".join(f"{a[0]} {a[1]} {a[2]} {a[3]}\n" for a in f) for f in frames)


def test_a_search_pairs_file_is_checked_before_anything_runs(tmp_path):
    from mepd.channel_search import read_search_pairs
    from mepd.errors import InputsError

    fp = tmp_path / "pairs.json"
    for bad in ([], [{"start": 0, "end": 1}], [{"start": 0, "end": -1, "mechanism": "m"}],
                [{"start": 0, "end": 1, "mechanism": "m"}, {"start": 0, "end": 1, "mechanism": "m"}], {"start": 0}):
        fp.write_text(json.dumps(bad))
        with pytest.raises(InputsError):
            read_search_pairs(fp)
    fp.write_text(json.dumps([{"start": 2, "end": 5, "mechanism": "break C1-O2 | form C3-C4"}]))
    assert read_search_pairs(fp) == [(2, 5, "break C1-O2 | form C3-C4")]


def test_only_the_listed_mechanisms_of_the_listed_pairs_are_kept(monkeypatch):
    """--search-pairs maps each listed pair for its listed mechanisms only, and a mechanism its mapping does not
    give stops the run instead of searching something else."""
    import mepd.atom_mapping_selection as ams
    from mepd.channel_search import ChannelSearchError, _expand_pairs_by_mechanism

    def fake(start, end, metric, run_inputs, max_variants_per_mechanism=0, only_keys=None):
        keys = ["mech A", "mech B"] if only_keys is None else [k for k in ("mech A", "mech B") if k in only_keys]
        return [SimpleNamespace(key=k, score=1.0 + n, n_variants=1, winner=SimpleNamespace(end_structure=end, atom_map=None))
                for n, k in enumerate(keys)]
    monkeypatch.setattr(ams, "select_per_mechanism", fake)
    node = SimpleNamespace(structure=None)
    structures = [node, node, node, node]                       # 2 reactant + 2 product conformers
    run_inputs = SimpleNamespace(atom_mapping_inputs=SimpleNamespace(metric="endpoint-rmsd"))
    _, cands, summary = _expand_pairs_by_mechanism(structures, [(0, 3), (1, 2)], True, run_inputs, workers=1,
                                                   only_keys={(0, 3): {"mech B"}, (1, 2): {"mech A"}}, n_start=2)
    assert sorted(cands) == [(0, 3), (1, 2)] and summary["path_searches_per_mechanism"] == {"mech A": 1, "mech B": 1}
    with pytest.raises(ChannelSearchError, match="start 0, end 1: mech C"):
        _expand_pairs_by_mechanism(structures, [(0, 3)], True, run_inputs, workers=1, only_keys={(0, 3): {"mech C"}}, n_start=2)


def _setup_job(tmp_path, jid="j_setup", status="done"):
    out = tmp_path / jid / "output"
    (out / "conformers").mkdir(parents=True)
    for side, frames in (("start", [HCN]), ("end", [HNC])):
        (out / "conformers" / f"{side}_pool.xyz").write_text(_xyz(frames))
        (out / "conformers" / f"{side}_pool.energies").write_text("-93.1\n")
    return {"id": jid, "op": "channels", "status": status, "targets": {"structures": ["s_a", "s_b"], "edges": ["e_1"]},
            "params": {}, "charge": 0, "multiplicity": 1, "output_dir": str(out)}


def test_the_guided_run_takes_the_setup_jobs_pools_and_exactly_its_paths(tmp_path):
    from mepd.web.operations import ChannelsParams, _build_channels
    from mepd.web.workspace import WorkspaceError

    a = {"id": "s_a", "charge": 0, "multiplicity": 1, "name": "A"}
    b = {"id": "s_b", "charge": 0, "multiplicity": 1, "name": "B"}
    jdir = tmp_path / "j_run"

    def ctx(jobs):
        return SimpleNamespace(structures=[a, b], jobs=jobs, job_dir=jdir, output_dir=jdir / "output", level=lambda: {"key": "L"},
                               endpoint_flags=lambda mode: ["--start", "A.xyz", "--end", "B.xyz"], common_flags=lambda: [])
    paths = [{"start": 0, "end": 0, "mechanism": "break C1-H0 | form H0-N2"}]
    argv = _build_channels(ctx({"j_setup": _setup_job(tmp_path)}), ChannelsParams(pools_from="j_setup", search_pairs=paths))
    for side in ("start", "end"):
        copy = Path(argv[argv.index(f"--{side}-pool") + 1])
        assert copy.read_text() == (tmp_path / f"j_setup/output/conformers/{side}_pool.xyz").read_text()   # the unmerged pool
        assert copy.with_suffix(".energies").exists()
    assert json.loads(Path(argv[argv.index("--search-pairs") + 1]).read_text()) == paths
    with pytest.raises(WorkspaceError):           # the setup job is not finished (or not in this session)
        _build_channels(ctx({"j_setup": _setup_job(tmp_path, "j_busy", "running")}), ChannelsParams(pools_from="j_setup"))
    with pytest.raises(WorkspaceError):           # chosen paths are not MINMAX's
        _build_channels(ctx({}), ChannelsParams(search="minmax", search_pairs=paths))


def test_the_page_reads_conformers_mechanisms_and_pairs_in_conformer_terms(tmp_path):
    from qcdata import Structure

    from mepd.atom_mapping import mechanism_key
    from mepd.web.channel_guide import guide_view, mechanism_svg

    out = tmp_path / "out"
    assert guide_view(out, "running")["stage"] == "sampling"
    assert guide_view(out, "failed")["stage"] == "failed"
    (out / "conformers").mkdir(parents=True)
    (out / "conformers" / "start.xyz").write_text(_xyz([HCN]))
    (out / "conformers" / "start.energies").write_text("-93.10\n")
    (out / "conformers" / "end.xyz").write_text(_xyz([HNC, HNC]))
    (out / "conformers" / "end.energies").write_text("-93.07\n-93.06\n")
    assert guide_view(out, "running")["stage"] == "scoring"
    st = lambda f: Structure.from_xyz(_xyz([f]))           # noqa: E731
    key = mechanism_key(st(HCN), st(HNC))
    (out / "pair_mechanisms.json").write_text(json.dumps([
        {"pair": "pair_0_1", "start_conformer": 0, "end_structure": 1, "end_conformer": 0, "mechanism": key, "score": 0.9, "wrong_face": False},
        {"pair": "pair_0_3", "start_conformer": 0, "end_structure": 2, "mechanism": key, "score": 1.2},   # older table: no end_conformer
        {"pair": "pair_0_4", "start_conformer": 0, "end_structure": 2, "mechanism": "gone", "score": None, "not_in_this_run": True}]))
    v = guide_view(out, "done")
    assert v["stage"] == "ready" and len(v["start"]) == 1 and len(v["end"]) == 2
    assert v["pairs"] == [[0, 0, 0, 0.9, False], [0, 1, 0, 1.2, False]]
    (m,) = v["mechanisms"]
    assert m["key"] == key and m["n_pairs"] == 2
    assert m["atoms"] == {"break": [[0, 1]], "form": [[0, 2]]}           # H-C breaks, H-N forms
    assert "<svg" in mechanism_svg(v["symbols"], v["start"][0]["xyz"], m["atoms"])


def test_the_guide_endpoint_and_its_drawings(client, tmp_path):
    r = client.get("/api/jobs/j_nope/channel-guide")
    assert r.status_code == 400 and "unknown job" in r.json()["detail"]


def test_the_conformer_step_is_a_pools_only_job_and_the_comparison_keeps_a_choice(tmp_path):
    from mepd.web.channel_guide import guide_view
    from mepd.web.operations import ChannelsParams, _build_channels

    out = tmp_path / "out"
    (out / "conformers").mkdir(parents=True)
    (out / "conformers" / "start.xyz").write_text(_xyz([HCN]))
    (out / "conformers" / "end.xyz").write_text(_xyz([HNC]))
    assert guide_view(out, "done", pools_only=True)["stage"] == "pools"      # done: conformers to look at, not compared
    assert guide_view(out, "running", pools_only=True)["stage"] == "scoring"
    (out / "keep_conformers.json").write_text(json.dumps({"end": [0]}))
    assert guide_view(out, "running")["keep"] == {"end": [0]}

    a = {"id": "s_a", "charge": 0, "multiplicity": 1, "name": "A"}
    b = {"id": "s_b", "charge": 0, "multiplicity": 1, "name": "B"}
    jdir = tmp_path / "j_cmp"
    ctx = SimpleNamespace(structures=[a, b], jobs={"j_setup": _setup_job(tmp_path)}, job_dir=jdir, output_dir=jdir / "output",
                          level=lambda: {"key": "L"}, endpoint_flags=lambda mode: ["--start", "A.xyz", "--end", "B.xyz"],
                          common_flags=lambda: [])
    argv = _build_channels(ctx, ChannelsParams(pools_from="j_setup", keep_conformers={"start": [2, 0]}, conformers_only=True))
    assert json.loads(Path(argv[argv.index("--keep-conformers") + 1]).read_text()) == {"start": [0, 2]}
    argv = _build_channels(ctx, ChannelsParams(conformers_only=True, pools_only=True, reuse_conformers=False))
    assert "--pools-only" in argv and "--conformers-only" in argv


def test_a_final_pool_written_without_energies_takes_them_from_its_saved_pool(tmp_path):
    """Conformers matched to the saved pool by their coordinates get its energies, so the page never shows a whole
    pool at 0 kcal/mol (Jan's first local run, its final pool written without energies)."""
    from mepd.web.channel_guide import guide_view

    out = tmp_path / "out"
    (out / "conformers").mkdir(parents=True)
    (out / "conformers" / "start.xyz").write_text(_xyz([HCN]))
    (out / "conformers" / "end.xyz").write_text(_xyz([HNC, HCN]))
    (out / "conformers" / "end_pool.xyz").write_text(_xyz([HCN, HNC]))
    (out / "conformers" / "end_pool.energies").write_text("-93.10\n-93.05\n")
    v = guide_view(out, "done", pools_only=True)
    assert [c["energy"] for c in v["end"]] == [-93.05, -93.10] and v["start"][0]["energy"] is None


def test_the_guide_a_job_carries_never_reaches_its_command(tmp_path):
    """params.guide only says which guided setup a job belongs to (its page links back): not a flag."""
    from mepd.web.operations import ChannelsParams, _build_channels

    a = {"id": "s_a", "charge": 0, "multiplicity": 1, "name": "A"}
    b = {"id": "s_b", "charge": 0, "multiplicity": 1, "name": "B"}
    jdir = tmp_path / "j_run"
    ctx = SimpleNamespace(structures=[a, b], jobs={"j_setup": _setup_job(tmp_path)}, job_dir=jdir, output_dir=jdir / "output",
                          level=lambda: {"key": "L"}, endpoint_flags=lambda mode: ["--start", "A.xyz", "--end", "B.xyz"],
                          common_flags=lambda: [])
    guide = {"rx": "C#N>>[C-]#[NH+]", "job": "j_setup", "cmp": "j_cmp", "role": "run"}
    p = ChannelsParams(pools_from="j_setup", guide=guide)
    assert p.guide == guide
    argv = _build_channels(ctx, p)
    assert not any(str(x).startswith("--guide") or "role" in str(x) or guide["rx"] in str(x) for x in argv)


def test_the_run_view_follows_each_search_by_its_stream_and_says_where_its_ts_went(tmp_path, monkeypatch):
    """A run's path searches by their stream (the pair table's `pair` label: its second number is a label, not a
    product index), only the ones it was asked to search; once classified, each one's TSs with their kind and
    barrier from the run's floor."""
    from mepd.web import channel_guide
    from mepd.web.channel_guide import run_view

    out = tmp_path / "out"
    (out / "conformers").mkdir(parents=True)
    (out / "conformers" / "start.xyz").write_text(_xyz([HCN, HCN]))
    key = "break C1-H0 | form H0-N2"
    (out / "pair_mechanisms.json").write_text(json.dumps([
        {"pair": "pair_0_2", "start_conformer": 0, "end_structure": 2, "end_conformer": 0, "mechanism": key, "score": 1.0},
        {"pair": "pair_1_7", "start_conformer": 1, "end_structure": 2, "end_conformer": 0, "mechanism": key, "score": 1.2},
        {"pair": "pair_1_8", "start_conformer": 1, "end_structure": 3, "end_conformer": 1, "mechanism": key, "score": 2.0},
        {"pair": "pair_0_5", "start_conformer": 0, "end_structure": 3, "mechanism": key, "score": None, "not_in_this_run": True}]))
    (out / "search_pairs.json").write_text(json.dumps([{"start": 0, "end": 0, "mechanism": key},
                                                       {"start": 1, "end": 1, "mechanism": key}]))
    v = run_view(out, "running")
    assert [(p["stream"], p["start"], p["end"]) for p in v["pairs"]] == [("pair_0_2", 0, 0), ("pair_1_8", 1, 1)]
    assert not v["classified"] and all(p["outcomes"] == [] for p in v["pairs"])

    ch = out / "channels" / "channel_0"
    ch.mkdir(parents=True)
    (ch / "members.txt").write_text("connects: start -> end\nts_pair_0_2_leaf_0\nts_pair_1_8_leaf_1\n")
    (ch / "ts.energies").write_text("-93.00\n")
    off = out / "offtarget-exit-channels" / "offtarget_exit_channel_0"
    off.mkdir(parents=True)
    (off / "members.txt").write_text("ts_pair_1_8_leaf_0\n")
    (off / "ts.energies").write_text("-92.90\n")
    monkeypatch.setattr(channel_guide, "_run_floor", lambda output, charge, mult: -93.05)
    v = run_view(out, "done")
    by = {p["stream"]: p["outcomes"] for p in v["pairs"]}
    assert v["classified"]
    assert by["pair_0_2"] == [{"kind": "channel", "title": "Channel 1", "barrier_kcal": round(0.05 * 627.5094740631, 1)}]
    assert sorted(o["kind"] for o in by["pair_1_8"]) == ["channel", "offtarget"]


def test_a_live_plot_never_carries_nan_to_the_browser():
    """A string with one reported node has x = [NaN]: sent as NaN, the browser's JSON parser refused the update."""
    from mepd.web.jobs import _reduce_chain_payload

    out = _reduce_chain_payload({"plot": {"x": [float("nan")], "y": [0.0]},
                                 "monitors": {"branch-0": {"plot": {"x": [float("nan"), 1.0], "y": [0.0, float("inf")]}}}})
    assert json.loads(json.dumps(out, allow_nan=False))["plot"]["x"] == [None]
    assert out["monitors"]["branch-0"]["plot"] == {"x": [None, 1.0], "y": [0.0, None]}


# ---- a channel's distinct TS conformers (results._ts_conformers; Jan: "per channel, if we have multiple unique
# conformers we should also show them") -----------------------------------------------------------------------
def _ts_node(coords, hartree):
    import numpy as np
    from types import SimpleNamespace

    geom = np.asarray(coords, dtype=float)
    st = SimpleNamespace(geometry=geom, symbols=["C", "O", "C"], to_xyz=lambda: f"3\n\nC 0 0 0\nO 1 0 0\nC 2 0 0\n")
    return SimpleNamespace(structure=st, energy=hartree, _cached_energy=hartree)


def test_a_channel_lists_each_distinct_ts_conformer_once_lowest_first():
    from mepd.web.results import _ts_conformers

    chair = [[0, 0, 0], [2.6, 0, 0], [2.6, 3.4, 0]]
    boat = [[0, 0, 0], [2.6, 0, 0], [0.4, 3.9, 1.5]]
    floor = -1.0
    members = {
        "ts_pair_2_10_leaf_0": _ts_node(boat, floor + 37.7 / 627.5095),
        "ts_pair_1_7_leaf_0": _ts_node(chair, floor + 32.8 / 627.5095),
        "ts_pair_3_12_leaf_0": _ts_node(chair, floor + 32.8 / 627.5095 + 1e-7),   # the chair again, from another pair
        "ts_pair_9_9_leaf_0": None,                                                # a member whose TS file is gone
    }
    out = _ts_conformers(list(members), {k: v for k, v in members.items() if v is not None}, floor)
    assert [round(c["barrier_kcal"], 1) for c in out] == [32.8, 37.7]
    assert out[0]["members"] == ["ts_pair_1_7_leaf_0", "ts_pair_3_12_leaf_0"] and out[0]["id"] == "raw_ts_pair_1_7_leaf_0"
    assert out[1]["members"] == ["ts_pair_2_10_leaf_0"] and out[1]["xyz"].startswith("3\n")
    # within 0.1 kcal/mol but another geometry: still two conformers
    twin = _ts_conformers(["a", "b"], {"a": _ts_node(chair, floor), "b": _ts_node(boat, floor + 1e-6)}, floor)
    assert len(twin) == 2


# ---- partners built (Jan, 2026-12-03: "build product/reactant structures in the frame of the other") --------------
def test_the_page_reads_a_comparisons_built_pairs_each_its_own_reactant_and_product(tmp_path, monkeypatch):
    """A comparison run with --pair-from saves its ranked built pairs (built_pairs/): the page shows pair k as reactant k
    with product k, by rank, each named by what was built from what; the pools' keep list goes with the run."""
    import mepd.web.channel_guide as cg
    from qcdata import Structure

    from mepd.atom_mapping import mechanism_key

    out = tmp_path / "out"
    (out / "conformers").mkdir(parents=True)
    for side, frames, es in (("start", [HCN], "-93.10\n"), ("end", [HNC], "-93.07\n")):
        (out / "conformers" / f"{side}.xyz").write_text(_xyz(frames))
        (out / "conformers" / f"{side}_pool.xyz").write_text(_xyz(frames))
        (out / "conformers" / f"{side}_pool.energies").write_text(es)
    (out / "keep_conformers.json").write_text(json.dumps({"start": [0]}))
    st = lambda f: Structure.from_xyz(_xyz([f]))           # noqa: E731
    key = mechanism_key(st(HCN), st(HNC))
    bp = out / "built_pairs"
    bp.mkdir()
    # built_0: a product built from reactant 0; built_1: a reactant built from product 0 (its own geometry, no energy)
    moved = lambda f: [[a[0], a[1], a[2] + 0.01, a[3]] for a in f]     # noqa: E731
    (bp / "start.xyz").write_text(_xyz([HCN, moved(HCN)]))
    (bp / "end.xyz").write_text(_xyz([moved(HNC), HNC]))
    (bp / "built_pairs.json").write_text(json.dumps({"metric": "snap-gi-xtb", "floor_kcal": -1, "entries": [
        {"label": "built_0", "built_from": "start", "conformer": 0, "mechanism": key, "barrier_kcal": 40.0, "searched": False},
        {"label": "built_1", "built_from": "end", "conformer": 0, "mechanism": key, "barrier_kcal": 55.5, "searched": True}]}))
    v = cg.guide_view(out, "done")
    assert v["stage"] == "ready" and len(v["start"]) == 2 and len(v["end"]) == 2
    assert v["pairs"] == [[0, 0, 0, 40.0, False], [1, 1, 0, 55.5, False]]
    assert [b["label"] for b in v["built"]] == ["built_0", "built_1"] and v["built"][1]["from"] == "end"
    assert v["keep"] is None and v["pool_keep"] == {"start": [0]}
    assert v["start"][0]["energy"] == -93.10 and v["start"][1]["energy"] is None      # a sampled one, a built one
    monkeypatch.setattr(cg, "_run_floor", lambda *a, **k: None)
    r = cg.run_view(out, "running")
    assert [(p["stream"], p["start"], p["end"]) for p in r["pairs"]] == [("pair_1_3", 1, 1)]   # only built_1 searched


def test_the_guided_run_searches_chosen_built_pairs_from_the_comparison(tmp_path):
    from mepd.web.operations import ChannelsParams, _build_channels
    from mepd.web.workspace import WorkspaceError

    a = {"id": "s_a", "charge": 0, "multiplicity": 1, "name": "A"}
    b = {"id": "s_b", "charge": 0, "multiplicity": 1, "name": "B"}
    jdir = tmp_path / "j_run"
    cmp = _setup_job(tmp_path, "j_cmp")
    (Path(cmp["output_dir"]) / "built_pairs").mkdir()
    (Path(cmp["output_dir"]) / "built_pairs" / "built_pairs.json").write_text('{"entries": []}')

    def ctx(jobs):
        return SimpleNamespace(structures=[a, b], jobs=jobs, job_dir=jdir, output_dir=jdir / "output", level=lambda: {"key": "L"},
                               endpoint_flags=lambda mode: ["--start", "A.xyz", "--end", "B.xyz"], common_flags=lambda: [])
    jobs = {"j_setup": _setup_job(tmp_path), "j_cmp": cmp}
    argv = _build_channels(ctx(jobs), ChannelsParams(pools_from="j_setup", pair_from="start+end", built_pairs_from="j_cmp",
                                                    search_built=["built_1", "built_3"]))
    assert Path(argv[argv.index("--built-pairs") + 1]) == Path(cmp["output_dir"]) / "built_pairs"
    assert argv[argv.index("--search-built") + 1] == "built_1,built_3" and "--search-pairs" not in argv
    assert "--build-keep-apart" not in argv          # an option, off unless asked
    assert "--build-keep-apart" in _build_channels(ctx(jobs), ChannelsParams(pair_from="start+end", build_keep_apart=True,
                                                                            reuse_conformers=False))
    with pytest.raises(WorkspaceError):           # built pairs are searched with partners built
        _build_channels(ctx(jobs), ChannelsParams(pools_from="j_setup", built_pairs_from="j_cmp", search_built=["built_1"]))
    with pytest.raises(WorkspaceError):           # labels only
        _build_channels(ctx(jobs), ChannelsParams(pools_from="j_setup", pair_from="start+end", built_pairs_from="j_cmp",
                                                 search_built=["built_1; rm -rf /"]))
