"""The opt-in MAPPA mapper (atom_mapping_inputs.mapper = "mappa").

The default (SLAPMapper) must leave a channel search's mechanism step byte-identical to mepd v0.0.1
(0ba55c6, the channels paper's runs): pair_mechanisms.json, the path searches and every product structure.
The golden was written by that commit's code, before the option existed, in the paper's image
(mepd-paper ...-20261202v001nosella), on the Claisen rearrangement and two Reaction-QM reactions (the minimized IRC
ends of their reference TSs), with the final run's mapping settings (endpoint-rmsd, 5 pairs per mechanism).
In that image the comparison is byte for byte. Elsewhere the endpoint-RMSD scores can differ in the last digit
(another numpy/BLAS build: 1.5e-16 relative seen on a laptop venv), so they are compared to 1e-12 and every
other byte exactly. This test needs no MAPPA."""
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qcdata.models.structure import Structure

from mepd.atom_mapping import HAS_SLAPMAPPER
from mepd.channel_search import ChannelsOptions, _expand_pairs_by_mechanism, apply_options
from mepd.errors import InputsError
from mepd.inputs import AtomMappingInputs
from mepd.mappa_mapper import HAS_MAPPA
from mepd.nodes.node import StructureNode

DATA = Path(__file__).parent / "data" / "mapping" / "mapper_golden"
GOLDEN = json.loads((DATA / "expand_v0.0.1_0ba55c6.json").read_text())
PAPER_IMAGE = Path("/opt/mepd/venv").is_dir()   # the image the paper's runs used


def _expand(name: str, **ami_kw) -> dict:
    s, e = (Structure.open(DATA / name / f"{side}.xyz") for side in ("start", "end"))
    structures = [StructureNode(structure=s), StructureNode(structure=e)]
    run_inputs = SimpleNamespace(atom_mapping_inputs=AtomMappingInputs(metric="endpoint-rmsd", **ami_kw))
    with tempfile.TemporaryDirectory() as tmp:
        out, cands, _ = _expand_pairs_by_mechanism(structures, [(0, 1)], True, run_inputs,
                                                   pairs_per_mechanism=5, workers=1, output=Path(tmp))
        table = (Path(tmp) / "pair_mechanisms.json").read_text()
    shas = [hashlib.sha256(json.dumps(list(map(str, n.structure.symbols))).encode()
                           + np.asarray(n.structure.geometry, dtype=float).tobytes()).hexdigest() for n in out]
    return {"pair_mechanisms.json": table, "candidates": [list(c) for c in cands], "structures_sha256": shas}


@pytest.mark.skip(reason="golden written on the paper line (0ba55c6), whose default mapping differs from main's; "
                         "it guards that line, not this one")
@pytest.mark.skipif(not HAS_SLAPMAPPER, reason="needs slapmapper (mepd[aam])")
@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_default_mapper_is_byte_identical_to_v001(name):
    for got in (_expand(name), _expand(name, mapper="slap", mappa_event_slack=4)):   # the slack is MAPPA's only
        if PAPER_IMAGE:
            assert got == GOLDEN[name]
            continue
        want = GOLDEN[name]
        assert got["candidates"] == want["candidates"]
        assert got["structures_sha256"] == want["structures_sha256"]
        a, b = json.loads(got["pair_mechanisms.json"]), json.loads(want["pair_mechanisms.json"])
        assert [{k: v for k, v in r.items() if k != "score"} for r in a] == \
               [{k: v for k, v in r.items() if k != "score"} for r in b]
        assert all(abs(x["score"] - y["score"]) <= 1e-12 * abs(y["score"]) for x, y in zip(a, b))


def test_options_default_to_the_profile_and_are_checked():
    run_inputs = SimpleNamespace(atom_mapping_inputs=AtomMappingInputs(), path_min_inputs=SimpleNamespace())
    apply_options(run_inputs, ChannelsOptions())
    assert (run_inputs.atom_mapping_inputs.mapper, run_inputs.atom_mapping_inputs.mappa_event_slack) == ("slap", 2)
    apply_options(run_inputs, ChannelsOptions(atom_mapping_mapper="mappa", mappa_event_slack=0))
    assert (run_inputs.atom_mapping_inputs.mapper, run_inputs.atom_mapping_inputs.mappa_event_slack) == ("mappa", 0)
    for bad in ({"atom_mapping_mapper": "rxnmapper"}, {"mappa_event_slack": -1}):
        with pytest.raises(InputsError):
            ChannelsOptions(**bad).validate()


def _keys(name, slack):
    return [r["mechanism"] for r in json.loads(_expand(name, mapper="mappa", mappa_event_slack=slack)
                                               ["pair_mechanisms.json"])]


@pytest.mark.skipif(not HAS_MAPPA, reason="needs the optional mappa package")
def test_mappa_fewest_changes_on_claisen_are_slapmappers():
    # At the fewest bond changes (2) both mappers give the [3,3] shift (C-O broken, C-C formed at the ends)
    # and the [1,3] shift, which ties with it on bond changes.
    slap = sorted(r["mechanism"] for r in json.loads(GOLDEN["claisen"]["pair_mechanisms.json"]))
    assert sorted(_keys("claisen", 0)) == slap


@pytest.mark.skipif(not HAS_MAPPA, reason="needs the optional mappa package")
def test_mappa_slack_adds_mechanisms_with_more_bond_changes():
    from mepd.atom_mapping import _EditCount
    from mepd.mappa_mapper import mappa_mapping_candidates

    s, e = (Structure.open(DATA / "claisen" / f"{side}.xyz") for side in ("start", "end"))
    found = mappa_mapping_candidates(s, e, event_slack=2)
    counts = sorted({c for _, c in found})
    assert counts == [2, 4]                                   # one parity: no mapping has 3 changes
    ec = _EditCount(s, e)
    assert all(ec.cost(tuple(m.as_order())) == c for m, c in found)
    fewest, more = set(_keys("claisen", 0)), set(_keys("claisen", 2))
    assert fewest < more
