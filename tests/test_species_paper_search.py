"""The search with the paper's species test (`species_test = "paper"`) and the engine-call cap
(`--max-engine-calls`), on HCN -> HNC with the paper's IRC-driven profile (FSM-TS, step_verdict "irc", NEB
fallback, one TS start, g-xTB through axtb)."""
import json

import numpy as np
import pytest

import mepd
from mepd.structures import as_node
from mepd.units import ANGSTROM_TO_BOHR

HCN = np.array([[0.0, 0.0, -1.065], [0.0, 0.0, 0.0], [0.0, 0.0, 1.156]])
HNC = np.array([[0.0, 0.0, 2.165], [0.0, 0.0, 0.0], [0.0, 0.0, 1.170]])
PROFILE = """engine_name = "gxtb"
write_qcio = false
print_stdout = false
path_min_method = "FSM-TS"

[path_min_inputs]
step_verdict = "irc"
fallback = "NEB"
{extra}

[ts_inputs]
ts_starts = 1

[gi_inputs]
nimages = 20

[gxtb_engine_kwds]
backend = "axtb"
n_parallel = 1
"""
OPTIONS = dict(n_conformers=1, atom_mapping=False, workers=1, parallel=False, validate_minima_with_hessian=False)


def _node(xyz):
    from qcdata import Structure

    return as_node(Structure(symbols=["H", "C", "N"], geometry=np.asarray(xyz) * ANGSTROM_TO_BOHR, charge=0,
                             multiplicity=1))


@pytest.fixture(scope="module")
def ends(tmp_path_factory):
    fp = tmp_path_factory.mktemp("profile") / "plain.toml"
    fp.write_text(_profile_text(""))
    return mepd.optimize([_node(HCN), _node(HNC)], mepd.engine_from_profile(str(fp)))


def _profile_text(extra):
    return PROFILE.format(extra=extra)


def _search(tmp_path, name, ends, extra="", **options):
    fp = tmp_path / f"{name}.toml"
    fp.write_text(_profile_text(extra))
    return mepd.channels(*ends, output=tmp_path / name, profile=str(fp), **{**OPTIONS, **options})


def _record(out):
    """Every JSON the search wrote that a comparison of two runs reads (stats.json without timings, the trees,
    the steps without wall seconds)."""
    rec = {}
    for fp in sorted(out.rglob("*.json")):
        d = json.loads(fp.read_text())
        rec[str(fp.relative_to(out))] = _strip(d)
    return rec


def _strip(d):
    if isinstance(d, dict):
        return {k: _strip(v) for k, v in d.items() if "seconds" not in k and k not in ("wall_s", "total_seconds", "t")}
    if isinstance(d, list):
        return [_strip(x) for x in d]
    return d


def test_paper_species_test_finds_the_same_channel(tmp_path, ends):
    """HCN -> HNC has no near-cutoff contact or stereo: the paper's test and mepd's give one channel, the same TS."""
    plain = _search(tmp_path, "mepd", ends)
    paper = _search(tmp_path, "paper", ends, 'species_test = "paper"\nspecies_smiles = "[H:1][C:2]#[N:3]>>[C-:2]#[N+:3][H:1]"')
    assert plain.routes and paper.routes
    assert float(paper.lowest().ts.energy) == pytest.approx(float(plain.lowest().ts.energy), abs=1e-8)
    stats = json.loads((tmp_path / "paper" / "stats.json").read_text())
    assert stats["yield"]["species_test"]["test"] == "paper" and stats["yield"]["species_test"]["smiles"]
    assert "species_test" not in json.loads((tmp_path / "mepd" / "stats.json").read_text())["yield"]
    step = next((tmp_path / "paper" / "pairs").rglob("node_0_step.json"))
    ends_rec = json.loads(step.read_text())["irc"]["ends"]
    assert {e["species_paper"]["A"]["verdict"] for e in ends_rec} | {e["species_paper"]["B"]["verdict"] for e in ends_rec} <= {"same", "other"}


def test_bad_species_test_is_refused(tmp_path, ends):
    with pytest.raises(Exception, match="species_test"):
        _search(tmp_path, "bad", ends, 'species_test = "other"')


def test_engine_call_cap_stops_at_the_same_call_and_is_off_by_default(tmp_path, ends):
    """A cap below the search's need stops it at the same call every time (WorkCapReached, a BaseException); a cap
    above it changes nothing the search writes."""
    from mepd.engines import axtb_backend
    from mepd.errors import WorkCapReached

    used = []
    for k in range(2):
        with pytest.raises(WorkCapReached):
            _search(tmp_path, f"capped{k}", ends, max_engine_calls=40)
        used.append(dict(axtb_backend._WORK))
    assert used[0]["cap"] is None and used[0]["points"] == used[1]["points"] and used[0]["units"] <= 40
    assert used[0]["units"] == used[1]["units"] > 0
    free = _search(tmp_path, "free", ends)
    capped = _search(tmp_path, "high_cap", ends, max_engine_calls=10 ** 7)
    assert float(capped.lowest().ts.energy) == float(free.lowest().ts.energy)
    assert _record(tmp_path / "free") == _record(tmp_path / "high_cap")
    with pytest.raises(Exception, match="max-engine-calls"):
        _search(tmp_path, "neg", ends, max_engine_calls=-1)
