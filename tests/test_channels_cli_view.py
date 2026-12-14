"""`mepd channels START END`: the ends by position, the output folder named after
the reaction (and kept to one reaction), the summary, and the stage view."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import typer

from mepd.cli_channels import (
    _claim_output, _default_output, _endpoint_inputs, _reaction_identity,
)
from mepd.cli_channels_view import summary_lines
from mepd.errors import InputsError


class _S:      # what _reaction_identity reads from a structure
    charge, multiplicity = 0, 1


def _identity(start, end, reaction=None):
    return _reaction_identity(start, end, reaction, _S())


def test_ends_by_position_by_option_or_as_one_reaction():
    assert _endpoint_inputs("CCO", "CC=O", None, None, None) == ("CCO", "CC=O", None)
    assert _endpoint_inputs(None, None, "CCO", "CC=O", None) == ("CCO", "CC=O", None)
    assert _endpoint_inputs("CCO>>CC=O", None, None, None, None) == (None, None, "CCO>>CC=O")
    with pytest.raises(typer.BadParameter, match="not both"):
        _endpoint_inputs("CCO", "CC=O", "CCO", None, None)
    with pytest.raises(typer.BadParameter, match="both START and END"):
        _endpoint_inputs("CCO", None, None, None, None)


def test_default_folder_is_named_after_the_reaction_and_holds_one_reaction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    claisen = _identity("C=CCOC=C", "O=CCCC=C")
    out = _default_output("C=CCOC=C", "O=CCCC=C", None, claisen)
    assert out == Path("C5H8O_to_C5H8O")
    _claim_output(out, claisen)
    (out / "stats.json").write_text("{}")
    # the same reaction (another spelling of the same molecules) continues in its folder
    assert _default_output("C=COCC=C", "C=CCCC=O", None, _identity("C=COCC=C", "C=CCCC=O")) == out
    # another reaction with the same formulas gets a folder of its own
    other = _identity("C1CCC(=O)C1", "O=CCCC=C")
    assert _default_output("C1CCC(=O)C1", "O=CCCC=C", None, other) == Path("C5H8O_to_C5H8O_2")
    # ... and is refused in the Claisen folder when that folder is given explicitly
    with pytest.raises(InputsError, match="holds the results of C=CCOC=C"):
        _claim_output(out, other)


def test_other_conformer_settings_get_their_own_folder(tmp_path, monkeypatch):
    """Rerun with another --n-conformers: the pools are numbered differently, so the earlier folder's
    pair_i_j folders would be read as other pairs. A new default folder; an explicit one is refused."""
    from mepd.channel_search import ChannelsOptions

    monkeypatch.chdir(tmp_path)
    a = _reaction_identity("C=CCOC=C", "O=CCCC=C", None, _S(), ChannelsOptions(n_conformers=3))
    b = _reaction_identity("C=CCOC=C", "O=CCCC=C", None, _S(), ChannelsOptions())
    more = _reaction_identity("C=CCOC=C", "O=CCCC=C", None, _S(), ChannelsOptions(n_conformers=3,
                                                                                   pairs_per_mechanism=10))
    out = _default_output("C=CCOC=C", "O=CCCC=C", None, a)
    _claim_output(out, a)
    (out / "stats.json").write_text("{}")
    assert _default_output("C=CCOC=C", "O=CCCC=C", None, more) == out      # more pairs: same pools, same folder
    assert _default_output("C=CCOC=C", "O=CCCC=C", None, b) == Path("C5H8O_to_C5H8O_2")
    with pytest.raises(InputsError, match="other conformer settings .*n_conformers 3 → "):
        _claim_output(out, b)


def test_an_xyz_end_is_its_own_structure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a, b = tmp_path / "reactant.xyz", tmp_path / "reactant_b.xyz"
    a.write_text("1\n\nH 0 0 0\n")
    b.write_text("1\n\nH 0 0 0.1\n")
    ida = _identity(str(a), "CCO")
    assert _default_output(str(a), "CCO", None, ida) == Path("reactant_to_C2H6O")
    assert ida != _identity(str(b), "CCO")
    assert _identity(str(a), "CCO")["start"] == ida["start"]


def _summary(**kw):
    s = {"reaction": {"start": "A", "end": "B"}, "level": "g-xTB", "wall_seconds": 12.0,
         "conformers": {"start": 3, "end": 2}, "path_searches": 4, "conformer_pairs": 6,
         "energies": {"reaction_kcal": -5.0},
         "channels": [], "multistep_routes": [], "offtarget_exits": [],
         "files": {"summary.json": "what was found", "mepd.log": "everything this run printed"}}
    s.update(kw)
    return s


def _step(kcal, broken, formed, n):
    return {"ts": "channels/channel_0/ts.xyz", "broken": broken, "formed": formed, "found_by": n,
            "ts_kcal": kcal}


def test_summary_says_what_was_found_and_where():
    from rich.text import Text

    def plain(s):
        return "\n".join(Text.from_markup(ln).plain for ln in summary_lines(s, "out"))

    none = plain(_summary())
    assert "No route found from A → B" in none and "out/" in none
    two = plain(_summary(channels=[
        {"name": "channel_0", "label": "Channel 1", "barrier_kcal": 30.0, "steps": [_step(30.0, ["C1–O2"], ["C3–C4"], 3)]},
        {"name": "channel_1", "label": "Channel 2", "barrier_kcal": 34.5, "steps": [_step(34.5, ["C1–O2"], ["C3–C4"], 1)]}]))
    assert "Found 2 channels" in two and "Channel 2" in two and "30.0" in two and "3 searches" in two and "1 search " in two + " "
    assert "TS conformers of one mechanism" in two
    assert "Searched 4 of 6 conformer pairs" in two
    assert "reaction energy -5.0 kcal/mol" in two


@pytest.fixture(scope="module")
def gxtb_ok():
    import numpy as np

    import mepd
    from mepd.structures import as_node
    from mepd.units import ANGSTROM_TO_BOHR
    from qcdata import Structure

    try:
        mepd.energies(as_node(Structure(symbols=["H", "C", "N"], charge=0, multiplicity=1,
                                        geometry=np.array([[0, 0, -1.065], [0, 0, 0], [0, 0, 1.156]]) * ANGSTROM_TO_BOHR)),
                      mepd.engine("gxtb", n_threads=1))
    except Exception as exc:
        pytest.skip(f"g-xTB unavailable: {exc}")


def test_mepd_channels_start_end_piped(tmp_path, gxtb_ok):
    """The whole command on HCN -> HNC from two xyz files, piped as an agent runs it: one line per
    stage, the summary, and a folder named after the files with summary.json and mepd.log."""
    (tmp_path / "hcn.xyz").write_text("3\n\nH 0 0 -1.065\nC 0 0 0\nN 0 0 1.156\n")
    (tmp_path / "hnc.xyz").write_text("3\n\nH 0 0 2.165\nC 0 0 0\nN 0 0 1.170\n")
    env = {**os.environ, "MEPD_NO_PROVENANCE": "1"}
    proc = subprocess.run([sys.executable, "-m", "mepd.cli", "channels", "hcn.xyz", "hnc.xyz", "--workers", "1"],
                          cwd=tmp_path, capture_output=True, text=True, env=env, timeout=900)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = proc.stdout
    for line in ("✓ Endpoints", "✓ Conformers", "✓ Path searches", "✓ Channels", "Results  hcn_to_hnc/"):
        assert line in out, out
    assert "FNEB" not in out and "Optimizing transition state" not in out    # the detail is in the log
    folder = tmp_path / "hcn_to_hnc"
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["channels"] and summary["channels"][0]["barrier_kcal"] > 0
    assert (folder / "mepd.log").stat().st_size > 0
    assert json.loads((folder / "reaction.json").read_text())["start"]["file"] == "hcn.xyz"
