"""mepd.stream_view: the live window's helper reads a channels folder as it fills (no engine calls)."""
import json
import re
import subprocess
import sys

import numpy as np

from mepd import stream_view
from mepd.stream_view import HARTREE_KCAL, Watcher

BOHR_A = 0.529177
SYM = ["C", "O", "H", "H", "H", "H"]
START = np.array([[0.0, 0.0, 0.0], [2.70, 0.0, 0.0], [-0.70, 1.94, 0.0], [-0.70, -0.97, 1.68],
                  [-0.70, -0.97, -1.68], [3.30, 1.70, 0.0]]) * BOHR_A          # methanol
END = START.copy()
END[5] = np.array([0.0, 0.0, 2.05]) * BOHR_A                                   # its O-H hydrogen on carbon


def frames(*xyzs):
    return "".join(f"{len(SYM)}\n\n" + "".join(f"{s} {x:.5f} {y:.5f} {z:.5f}\n" for s, (x, y, z) in zip(SYM, xyz))
                   for xyz in xyzs)


def channels_folder(out):
    (out / "conformers").mkdir(parents=True)
    (out / "conformers" / "start.xyz").write_text(frames(START, START + 0.01))
    (out / "conformers" / "start.energies").write_text("-1.000\n-1.010\n")
    (out / "conformers" / "end.xyz").write_text(frames(END))
    (out / "pairs" / "pair_0_0" / "tree").mkdir(parents=True)
    (out / "pairs" / "pair_0_0" / "tree" / "adj_matrix.txt").write_text("0\n")
    (out / "pairs" / "pair_1_0").mkdir(parents=True)                           # still running
    (out / "pair_mechanisms.json").write_text(json.dumps([{"pair": "pair_0_0", "mechanism": "break H5-O1"}]))
    ts = out / "ts"
    ts.mkdir()
    (ts / "ts_pair_0_0_leaf_0.xyz").write_text(frames((START + END) / 2))
    (ts / "ts_pair_0_0_leaf_0.energies").write_text("-0.950\n")
    (ts / "ts_pair_0_0_leaf_0_irc.xyz").write_text(frames(START, (START + END) / 2, END))


def test_a_running_folder_reads_as_searches_and_steps(tmp_path):
    channels_folder(tmp_path)
    w = Watcher(tmp_path, "channels", title="a → b", once=True)
    D = w.scan()
    assert (D["start"], D["end"]) == ("s0", "s1")
    by_id = {s["id"]: s for s in D["searches"]}
    assert by_id["pair_0_0"]["t1"] is not None and by_id["pair_1_0"]["t1"] is None
    assert by_id["pair_0_0"]["mechstr"] == "break H5-O1" and by_id["pair_0_0"]["outcome"] == "step"
    [leaf] = D["leaves"]
    assert {leaf["a"], leaf["b"]} == {"s0", "s1"} and leaf["kind"] == "direct"
    assert abs(leaf["kcal"] - (-0.950 + 1.010) * HARTREE_KCAL) < 0.01        # from the lowest start conformer
    assert not D["done"] and D["t_classify"] is None
    (tmp_path / "channels").mkdir()
    (tmp_path / "summary.json").write_text("{}")
    D = w.scan()
    assert D["done"] and D["t_classify"] is not None
    events = [json.loads(x)["event"] for x in (tmp_path / "stream" / "events.jsonl").read_text().splitlines()]
    assert events[0] == "session" and "irc_done" in events and "classify" in events


def test_a_continued_runs_old_summary_does_not_end_the_watch(tmp_path):
    channels_folder(tmp_path)
    (tmp_path / "summary.json").write_text("{}")
    import os
    import time

    old = time.time() - 3600
    os.utime(tmp_path / "summary.json", (old, old))
    assert not Watcher(tmp_path, "channels").scan()["done"]


def test_the_page_is_live_until_the_helper_writes_the_replay(tmp_path):
    channels_folder(tmp_path)
    page = stream_view.write_page(tmp_path)
    html = page.read_text()
    assert '<script id="data" type="application/json">null</script>' in html and "stream/timeline.js" in html
    assert "googleapis" not in html and "cdn.jsdelivr" not in html
    # a parent that is gone: one scan, then the replay
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    stream_view.watch(tmp_path, "channels", parent=dead.pid, title="a → b")
    html = page.read_text()
    data = json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
                      .group(1).replace("<\\/", "</"))
    assert data["live"] is False and len(data["leaves"]) == 1
    assert (tmp_path / "stream" / "timeline.js").read_text().startswith("window.mepdStream")


def test_a_running_search_shows_its_band_now_for_chain_methods_and_se_gsm(tmp_path):
    """A running search carries its current band (NEB, FSM-TS, GSM: <pair>.json) or SE-GSM string
    (segsm_<pair>.json): heights above the run's floor and the highest image; a finished file counts for nothing."""
    live = tmp_path / "live"
    live.mkdir()
    floor = -1.010
    xyz = frames(START)
    (live / "pair_0_1.json").write_text(json.dumps({
        "plot": {"y": [0.0, 30.0, 10.0], "energy_ref_hartree": -1.000, "caption": "step 7"},
        "geometry": {"frames": [xyz, xyz.replace("C ", "C  "), xyz], "ts_index": 1}, "finished": False}))
    b = Watcher._live(live, "pair_0_1", floor)
    base = 0.010 * HARTREE_KCAL
    assert b["band"]["peak"] == round(base + 30.0, 1) and len(b["band"]["kcal"]) == 3
    assert b["peakxyz"].startswith(f"{len(SYM)}") and "C  " in b["peakxyz"] and b["band"]["caption"] == "step 7"

    flat = [round(c, 4) for xyz3 in START for c in xyz3]
    (live / "segsm_pair_0_2.json").write_text(json.dumps({"kind": "segsm", "finished": False, "data": {
        "symbols": SYM, "status": "growing", "e_ref_hartree": -1.000,
        "strings": [{"energies": [0.0, 12.0], "frames": [flat, flat]}]}}))
    s = Watcher._live(live, "pair_0_2", floor)
    assert s["band"]["peak"] == round(base + 12.0, 1) and s["peakxyz"].splitlines()[2].startswith("C ")

    (live / "pair_0_3.json").write_text(json.dumps({"plot": {"y": [0.0, 5.0], "energy_ref_hartree": -1.0},
                                                    "finished": True}))
    assert Watcher._live(live, "pair_0_3", floor) == {} and Watcher._live(live, "pair_9_9", floor) == {}


def test_the_ends_are_drawn_before_their_conformers_exist(tmp_path):
    """start() records the two ends as given; the helper draws them before conformers/ exists."""
    from mepd.nodes.node import StructureNode
    from qcdata import Structure

    a = StructureNode(structure=Structure(symbols=SYM, geometry=START / BOHR_A))
    b = StructureNode(structure=Structure(symbols=SYM, geometry=END / BOHR_A))
    proc = stream_view.start(tmp_path, "channels", title="a.xyz → b.xyz", open_browser=False, ends=(a, b))
    try:
        given = json.loads((tmp_path / "stream" / "given.json").read_text())
        assert given["start"] and given["end"] and given["start"] != given["end"]
        D = Watcher(tmp_path, "channels", title="a.xyz → b.xyz").scan()
        assert {v["smiles"] for v in D["species"].values()} == {given["start"], given["end"]}
        assert all(v["svg"] for v in D["species"].values())
    finally:
        stream_view.stop(proc, timeout=10)


def test_an_elementary_step_shows_while_its_search_runs(tmp_path):
    """An elementary step a running search's split tree has found (mepd.tree_log's nodes.jsonl) is drawn between
    its band's two ends at the band's highest image, before its TS and IRC; started or split nodes are not."""
    trees = tmp_path / "stream" / "live" / "trees" / "pair_0_1"
    trees.mkdir(parents=True)
    xyz = frames(START) + frames(END)
    (trees / "node_3.xyz").write_text(xyz)
    (trees / "node_3.energies").write_text("-1.000\n-0.950\n-1.020\n")
    (trees / "node_4.xyz").write_text(xyz)
    (trees / "node_4.energies").write_text("-1.000\n-0.900\n-1.020\n")
    (trees / "nodes.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"event": "started", "key": 3}, {"event": "finished", "key": 3, "outcome": "elementary"},
        {"event": "finished", "key": 4, "outcome": "split"}]) + '\n{"event": "fin')    # a line being written
    w = Watcher(tmp_path, "channels")
    steps = w._band_steps(trees, "pair_0_1", -1.010)
    assert len(steps) == 1 and steps[0]["kcal"] == round(0.060 * HARTREE_KCAL, 2)
    assert steps[0]["a"] != steps[0]["b"] and steps[0]["search"] == "pair_0_1"
    # its barrier from each end, so a step that lies below the start still reads as a positive barrier
    assert steps[0]["from_a"] == round(0.050 * HARTREE_KCAL, 2) and steps[0]["from_b"] == round(0.070 * HARTREE_KCAL, 2)
    import shutil
    shutil.rmtree(trees)                     # removed at the end of the run: the steps stay in the replay
    assert w._band_steps(trees, "pair_0_1", -1.010) == steps
