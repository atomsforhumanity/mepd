"""mepd.channels_report: the HTML report of a finished channel search.

The fixture (tests/data/channels_report_claisen) is a trimmed g-xTB Claisen run (allyl vinyl ether ->
pent-4-enal): a few conformers per end and two direct channels, each IRC cut to 25 frames. Channel 1's
IRC is written product end first, channel 2's reactant end first. It keeps no orbitals, so the bond
orbitals come from axtb single points; those checks are skipped where axtb is missing.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

pytest.importorskip("rdkit")

from mepd import channels_report  # noqa: E402

FIXTURE = Path(__file__).parent / "data" / "channels_report_claisen"


def _have_axtb() -> bool:
    try:
        import axtb  # noqa: F401
        return True
    except Exception:
        return False


@pytest.fixture
def run(tmp_path) -> Path:
    out = tmp_path / "claisen"
    shutil.copytree(FIXTURE, out)
    return out


def _data(page: str) -> dict:
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)
    return json.loads(m.group(1))


def test_report_has_every_section(run, capsys):
    said = []
    fp = channels_report.write_report(run, progress=said.append)
    assert fp == run / "report.html" and fp.is_file()
    assert capsys.readouterr().out == ""                       # status goes to `progress` and logging only
    assert not list(run.glob(".report-*"))                     # no temporary file left behind
    assert said[0] == "reading the channel search" and said[-1].startswith("report written")
    page = fp.read_text()
    for anchor in ("reaction", "conformers", "pairs", "channels", "detail", "files"):
        assert f'<section id="{anchor}">' in page
    assert "could not be built" not in page
    assert "<b>g-xTB</b>" in page
    assert page.index('id="conformers"') < page.index('id="pairs"') < page.index('id="channels"')
    assert page.count('class="viewer"') == 3                  # conformers + one per channel
    assert "$3Dmol" in page and "<script src" not in page and "<link" not in page   # opens with no network
    # Both channels break the C3-O4 bond, whichever way their IRC was written.
    rows = re.findall(r'<tr class="main">(.*?)</tr>', page, re.S)
    assert len(rows) == 2
    assert all("C3–O4" in r for r in rows)
    assert "C1–C6" in rows[1] and "C3–C6" in rows[0]
    # Barriers are measured from the lowest start conformer (energies files, Hartree).
    import numpy as np

    ref = np.loadtxt(run / "conformers" / "start.energies").min()
    ts = float(np.loadtxt(run / "channels" / "channel_1" / "ts.energies"))
    assert f"{(ts - ref) * channels_report.KCAL:+.1f}" in rows[1]
    data = _data(page)
    assert [s["uid"] for s in data["steps"]] == ["direct-1-1", "direct-2-1"]
    for s in data["steps"]:
        assert s["kcal"][s["ts_pos"]] == max(k for k in s["kcal"] if k is not None)


@pytest.mark.skipif(not _have_axtb(), reason="axtb (in-process g-xTB) is not installed")
def test_arrows_2d_and_3d_agree(run):
    page = channels_report.write_report(run).read_text()
    data = _data(page)
    claisen = data["steps"][1]["arrows"]
    names = [a["name"] for a in claisen]
    # The [3,3] shift: both C=C pi bonds move, the C3-O4 bond becomes an O4 lone pair.
    assert "C5–C6 → C1–C6" in names and "C1–C2 → C2–C3" in names and "C3–O4 → O4 lone pair" in names
    for step in data["steps"]:
        section = page.split(f'id="{step["uid"]}"', 1)[1].split("</section>", 1)[0]
        drawn_2d = re.findall(r'<g class="arrow2d"><title>(.*?)</title>', section)
        assert drawn_2d == [a["name"] for a in step["arrows"]]
        colors_2d = re.findall(r'<g class="arrow2d"><title>.*?</title><path [^>]*stroke="(#[0-9a-f]{6})"', section)
        assert colors_2d == [a["color"] for a in step["arrows"]]


def test_zero_channels(run):
    shutil.rmtree(run / "channels")
    page = channels_report.write_report(run).read_text()
    assert "No channel found" in page
    assert "No channel has an IRC." in page
    assert '<section id="conformers">' in page and "could not be built" not in page


def test_missing_pieces_say_so(run):
    (run / "stats.json").unlink()
    (run / "channels" / "channel_0" / "irc.energies").unlink()
    page = channels_report.write_report(run).read_text()
    assert "Not available" not in page and "could not be built" not in page
    assert "No IRC energies." in page


def test_unreadable_irc_is_reported_not_raised(run):
    fp = run / "channels" / "channel_0" / "irc.xyz"
    text = fp.read_text()
    fp.write_text(text[: len(text) // 2 + 7])                 # cut mid-frame
    page = channels_report.write_report(run).read_text()
    assert "unreadable (" in page
    assert 'id="direct-2-1"' in page                          # the other channel is still drawn in full


def test_ts_frame_without_energies(run):
    # No IRC energies: the TS frame is the one most like ts.xyz, not the first.
    import numpy as np

    e = np.loadtxt(run / "channels" / "channel_1" / "irc.energies")
    (run / "channels" / "channel_1" / "irc.energies").unlink()
    data = _data(channels_report.write_report(run).read_text())
    step = data["steps"][1]
    assert step["frame"][step["ts_pos"]] == int(np.argmax(e))


def test_multistep_route_listed(run):
    # A route laid out as channel_search writes one (alternate-channels/alternate_channel_0/step_0 + path.txt),
    # made here from the Claisen channel: a synthetic layout, to exercise the reader and the table.
    route = run / "alternate-channels" / "alternate_channel_0"
    shutil.copytree(run / "channels" / "channel_1", route / "step_0")
    shutil.rmtree(run / "channels")
    (route / "path.txt").write_text("1 step(s), 0 intermediate(s)\n  C=CCOC=C\n  -> C=CCCC=O\n")
    lines = (route / "step_0" / "members.txt").read_text()
    (route / "step_0" / "members.txt").write_text("connects: C=CCOC=C <-> C=CCCC=O\n" + lines)
    shutil.copytree(route, run / "alternate-channels" / "alternate_channel_1")    # a second route, same step
    page = channels_report.write_report(run).read_text()
    routes = page.split('<section id="routes">', 1)[1].split("</section>", 1)[0]
    assert 'id="route-1"' in routes and 'id="route-2"' in routes and "Energy along the route" in routes
    assert "start → end" in routes
    # The step both routes share is drawn once; the second route links to it.
    assert 'id="multistep-1-1"' in page and 'id="multistep-2-1"' not in page
    assert "same TS as Route 1 step 1" in routes
    channels = page.split('<section id="channels">', 1)[1].split("</section>", 1)[0]
    assert "No single step joins start and end" in channels


def test_lowest_route_always_drawn(run, monkeypatch):
    # With no room for cards at all, the lowest route's steps are still drawn in full.
    route = run / "alternate-channels" / "alternate_channel_0"
    shutil.copytree(run / "channels" / "channel_1", route / "step_0")
    (route / "path.txt").write_text("1 step(s), 0 intermediate(s)\n  C=CCOC=C\n  -> C=CCCC=O\n")
    monkeypatch.setattr(channels_report, "MAX_DETAIL", 0)
    page = channels_report.write_report(run).read_text()
    routes = page.split('<section id="routes">', 1)[1].split("</section>", 1)[0]
    card = routes.split('<table class="steps">', 1)[1].split('href="#', 1)[1].split('"', 1)[0]
    assert f'id="{card}"' in page                     # the route's step links to a card that is drawn


def test_not_a_channels_folder(tmp_path):
    with pytest.raises(channels_report.ChannelsReportError):
        channels_report.write_report(tmp_path)
    with pytest.raises(channels_report.ChannelsReportError):
        channels_report.write_report(tmp_path / "missing")


def test_pairs_figure_data(run):
    """Every searched pair (pair_mechanisms.json) is a dot of its mechanism, best first, colored by the channel
    its search reached (members.txt); mechanisms are named with atom numbers from 1."""
    page = channels_report.write_report(run).read_text()
    section = page.split('<section id="pairs">', 1)[1].split("</section>", 1)[0]
    assert "<b>6</b> of 238 conformer pairs searched: the best 3 per mechanism by" in section
    rows = json.loads((run / "pair_mechanisms.json").read_text())
    dots = re.findall(r'<circle class="pair-dot"[^>]*><title>(pair_\d+_\d+): ([0-9.]+) → ([^<]+)</title>', section)
    assert sorted(d[0] for d in dots) == sorted(r["pair"] for r in rows)
    members = {m.split("_leaf")[0].removeprefix("ts_") for m in (run / "channels" / "channel_1" / "members.txt")
               .read_text().split()}
    assert all(route == "Channel 2" for pair, _, route in dots if pair in members - {
        m.split("_leaf")[0].removeprefix("ts_") for m in (run / "channels" / "channel_0" / "members.txt").read_text().split()})
    assert "break C3–O4 · form C1–C6" in section and "break C3–O4 · form C3–C6" in section
    # within each mechanism the dots run best (lowest score) first
    data = channels_report._pairs_data(rows, [], {"start": None}, 0, lambda r: None)
    for g in data["groups"]:
        scores = [d["score"] for d in g["dots"]]
        assert scores == sorted(scores)


@pytest.mark.skipif(not _have_axtb(), reason="axtb (in-process g-xTB) is not installed")
def test_orbital_cubes_for_every_arrow(run):
    import base64

    page = channels_report.write_report(run).read_text()
    for step in _data(page)["steps"]:
        surf = step["surf"]
        assert surf and len(surf["cubes"]) == len(step["arrows"]) > 0
        assert step["ts_pos"] in surf["pos"] and 0 in surf["pos"] and len(step["xyz"]) - 1 in surf["pos"]
        for cubes in surf["cubes"]:
            assert len(cubes) == len(surf["pos"]) == len(surf["grid"])
            for c, g in zip(cubes, surf["grid"]):
                assert len(base64.b64decode(c["q"])) == g[4] * g[5] * g[6]
                assert c["iso"] > 0 and c["s"] > 0


def test_pairs_figure_candidates_and_fallback(run):
    """With pair_candidates.json, every unsearched candidate is a hollow dot of its mechanism and a cutoff
    line sits after the K searched; without it (older runs), only the searched pairs are drawn."""
    rows = json.loads((run / "pair_mechanisms.json").read_text())
    section = lambda page: page.split('<section id="pairs">', 1)[1].split("</section>", 1)[0]
    old = section(channels_report.write_report(run).read_text())          # fallback: no candidates file
    assert 'class="cutoff"' not in old and "not searched" not in old
    cands = [{"start_conformer": r["start_conformer"], "end_conformer": r["end_conformer"], "mechanism": r["mechanism"],
              "score": r["score"]} for r in rows]
    extra = [{"start_conformer": 90 + k, "end_conformer": k, "mechanism": r["mechanism"], "score": r["score"] + 1 + k}
             for r in rows[:1] for k in range(5)]
    (run / "pair_candidates.json").write_text(json.dumps({"metric": "endpoint-rmsd", "rows": cands + extra}))
    new = section(channels_report.write_report(run).read_text())
    assert len(re.findall(r'<circle class="pair-dot"', new)) == len(rows)
    assert len(re.findall(r'<circle cx="[^"]+" cy="[^"]+" r="2.2" fill="none"', new)) == len(extra)
    assert new.count('class="cutoff"') == 1 and "not searched" in new
    data = channels_report._pairs_data(rows, [], {"start": None}, 0, lambda r: None, cands + extra)
    g = next(g for g in data["groups"] if g["key"] == rows[0]["mechanism"])
    k = len(g["dots"])
    every = sorted(c["score"] for c in cands + extra if c["mechanism"] == g["key"])
    assert g["others"] == sorted(e["score"] for e in extra)
    assert every[k - 1] < g["cutoff"] < every[k] and g["n_candidates"] == len(every)
