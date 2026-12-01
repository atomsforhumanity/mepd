"""mepd/species_paper.py against the paper's own code: 500 recorded comparisons of the channels paper's strict screen
(tests/data/species_paper_screen500.json.gz, made by the paper repo's work/data/species_one_test/make_fixtures.py:
lib16 + conv16 + pass16.do_screen on mepd c0d8d17, re-run and checked equal to the recorded rows; drawn by stratum,
seed 20261130). Each record holds the listed endpoints, the minimized IRC ends, the reaction SMILES, the atom map the
screen used for each side whose graphs differ (the dataset's numbering, which mepd does not have), and the verdicts.
"""
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from mepd import species_paper as SP

FIXTURE = Path(__file__).parent / "data" / "species_paper_screen500.json.gz"


def _node(text):
    from qcdata import Structure

    from mepd.structures import as_node
    from mepd.units import ANGSTROM_TO_BOHR

    lines = text.split("\n")
    n = int(lines[0])
    rows = [ln.split() for ln in lines[2:2 + n]]
    X = np.array([[float(v) for v in r[1:4]] for r in rows])
    return as_node(Structure(symbols=[r[0] for r in rows], geometry=X * ANGSTROM_TO_BOHR, charge=0, multiplicity=1))


@pytest.fixture(scope="module")
def records():
    with gzip.open(FIXTURE, "rt") as fh:
        data = json.load(fh)
    assert data["meta"]["recomputed_equal_recorded"] == data["meta"]["n"] == 500
    return data["records"]


def _verdicts(rec, maps):
    St = SP.St
    return SP.reaction(St(_node(rec["listed"]["start"])), St(_node(rec["listed"]["end"])), St(_node(rec["irc"]["first"])),
                       St(_node(rec["irc"]["last"])), rec["smiles"], maps)


def test_screen_verdicts_with_the_screens_maps(records):
    """The port gives the paper's verdicts, rule off and on, on all 500 (the screen's own atom maps)."""
    bad = []
    for rec in records:
        got = _verdicts(rec, rec["maps"])
        want = rec["expected"]
        if (got["off"], got["on"], got["reversed"]) != (want["off"], want["on"], want["reversed"]) or \
                got["rule"] != rec["expected_rule"]:
            bad.append((rec["id"], rec["stratum"], got["off"], got["on"], got["rule"], want, rec["expected_rule"]))
    assert not bad, f"{len(bad)} of {len(records)} differ: {bad[:5]}"


def test_screen_verdicts_with_min_edit_maps(records):
    """The same 500 with the structure-only map (min_edit), the one the search uses against --end: a record of how
    often the verdict depends on the dataset's numbering. Must agree on at least 98 %."""
    diff = Counter()
    for rec in records:
        if not rec["maps"]:
            continue
        got = _verdicts(rec, {})
        diff[(rec["expected"]["on"], got["on"])] += 1
    agree = sum(v for (a, b), v in diff.items() if a == b)
    total = sum(diff.values())
    assert agree >= 0.98 * total, dict(diff)


def test_side_verdicts_follow_the_screen(records, monkeypatch):
    """PaperTest.side, the call the search makes (listed endpoint = ref, IRC end = cand, the side's SMILES; min_edit
    patched to return the screen's own map for the side), never says "same" where the screen fails the reaction, and
    says "same" on both sides of every reaction the screen passes as it is (not only through the mirror)."""
    bad = []
    for rec in records:
        got = _verdicts(rec, rec["maps"])
        X = {"start": _node(rec["irc"]["last" if got["reversed"] else "first"]),
             "end": _node(rec["irc"]["first" if got["reversed"] else "last"])}
        L = {s: _node(rec["listed"][s]) for s in ("start", "end")}
        d = dict(zip(("start", "end"), rec["smiles"].split(">>")))
        sides = {}
        for s in ("start", "end"):
            test = SP.PaperTest()
            pi = rec["maps"].get(s)
            if isinstance(pi, list):
                monkeypatch.setattr(SP, "min_edit", lambda P, Q, pi=pi: {k: int(v) for k, v in enumerate(pi)})
            elif pi == "none":
                monkeypatch.setattr(SP, "min_edit", lambda P, Q: None)
            else:
                monkeypatch.undo()
            sides[s] = test.side(L[s], X[s], smiles=d[s], atom_map="min_edit")["verdict"]
        monkeypatch.undo()
        as_is_pass = rec["expected"]["on"] == "pass" and _passes_as_is(rec, got)
        if as_is_pass and not all(v == "same" for v in sides.values()):
            bad.append((rec["id"], rec["stratum"], sides, "screen passes as is"))
        if rec["expected"]["on"] == "fail" and all(v == "same" for v in sides.values()):
            bad.append((rec["id"], rec["stratum"], sides, "screen fails"))
    assert not bad, f"{len(bad)}: {bad[:5]}"


def _passes_as_is(rec, got):
    det = got.get("off_detail") or {}
    if got["off"] == "pass" and det.get("how") == "species test":
        return True
    if det.get("how") == "convention":
        return all(k in SP.SAME for k in det["as_is"].values())
    return got.get("rule") and all(v == "artifact" for v in got["rule"].values())


def test_identity_map_rule():
    """rule_side on a made-up pair: a contact read two ways (moves < 0.2 A) is an artifact; a clear bond is firm."""
    from qcdata import Structure

    from mepd.structures import as_node
    from mepd.units import ANGSTROM_TO_BOHR

    def h2(d):
        return SP.St(as_node(Structure(symbols=["H", "H"], geometry=np.array([[0, 0, 0], [d, 0, 0]]) * ANGSTROM_TO_BOHR,
                                       charge=0, multiplicity=1)))
    pi = {0: 0, 1: 1}
    assert SP.rule_side(h2(0.74), h2(3.0), pi)["state"] == "firm"
    near = SP.cutoff("H", "H")
    assert SP.rule_side(h2(near - 0.05), h2(near + 0.05), pi)["state"] == "artifact"
    assert SP.rule_side(h2(near - 0.05), h2(near + 0.25), pi)["state"] == "undecided"
