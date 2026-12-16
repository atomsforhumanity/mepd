"""A reaction whose two ends hold different atoms is refused before any work, saying what is missing."""
import pytest
from typer.testing import CliRunner

from mepd.cli import app
from mepd.cli_common import check_same_atoms
from mepd.errors import InputsError

UGI_START = "O=Cc1ccccc1.CN.CC(=O)O.CC(C)(C)[N+]#[C-]"
UGI_NO_WATER = "CC(=O)N(C)C(C(=O)NC(C)(C)C)c1ccccc1"


def test_the_missing_molecule_is_named():
    with pytest.raises(InputsError) as e:
        check_same_atoms(["C", "O", "H", "H", "O", "H", "H"], ["C", "O", "H", "H"])
    assert "END is missing H2O: add '.O' to END." in str(e.value)
    with pytest.raises(InputsError) as e:
        check_same_atoms(["N", "H", "H", "H"], ["N", "H", "H", "H", "Cl", "H"])
    assert "START is missing ClH: add '.Cl' to START." in str(e.value)
    check_same_atoms(["C", "H", "O"], ["O", "C", "H"])        # same atoms, any order


@pytest.mark.parametrize("command", ["channels", "deep-channels"])
def test_an_ugi_product_without_its_water_is_refused(tmp_path, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(app, [command, UGI_START, UGI_NO_WATER])
    assert res.exit_code == 2
    assert "add '.O' to END" in " ".join(res.output.split()).replace("│", "")
    assert list(tmp_path.iterdir()) == []                      # no results folder
