"""Two g-xTB 2.0.1 points of the channels paper's strict IRCs whose SCF does not converge at accuracy 0.01, nor at
1000 or 3000 K (the program's ladder): the SCF wanders between residuals of 1e-5 and 5e-4 after reaching ~2e-6.
mepd then tries 0 K at accuracies 0.1 and 1.0 (axtb_backend.LOOSE_FALLBACKS): RXN_0000021924's converges at 0.1,
RXN_0000068133's only at 1.0. Without those rungs both raise, as they did in the paper's run."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("axtb")

from mepd.engines import axtb_backend  # noqa: E402
from mepd.errors import ElectronicStructureError  # noqa: E402

DATA = Path(__file__).parent / "data"
SETTINGS = axtb_backend.settings_from_args([])   # accuracy 0.01, as mepd's g-xTB engine


def _node(rid):
    """The point to the last bit (bohr): the SCF's path is that sensitive (an xyz round trip in Angstrom
    lets RXN_0000068133's converge at 0.1)."""
    from qcdata import Structure

    from mepd.nodes.node import StructureNode

    d = json.loads((DATA / f"gxtb_scf_stuck_{rid}.json").read_text())
    return StructureNode(structure=Structure(symbols=d["symbols"], geometry=np.asarray(d["geometry_bohr"]),
                                             charge=d["charge"], multiplicity=d["multiplicity"]))


@pytest.mark.parametrize("rid, accuracy", [("rxn_0000021924", 0.1), ("rxn_0000068133", 1.0)])
def test_stuck_scf_converges_on_a_looser_rung(rid, accuracy, caplog):
    node = _node(rid)
    out = axtb_backend.point(node, settings=dict(SETTINGS))
    assert np.isfinite(out["energy"]) and out["gradient"].shape == (len(node.structure.symbols), 3)
    assert f"converged at 0 K with SCF accuracy {accuracy}" in caplog.text


@pytest.mark.parametrize("rid", ["rxn_0000021924", "rxn_0000068133"])
def test_without_the_loose_rungs_the_scf_fails(rid, monkeypatch):
    monkeypatch.setattr(axtb_backend, "LOOSE_FALLBACKS", ())
    node = _node(rid)
    with pytest.raises(ElectronicStructureError, match="etemp': 3000.0"):
        axtb_backend.point(node, settings=dict(SETTINGS))


def test_a_fixed_temperature_keeps_its_one_rung():
    node = _node("rxn_0000068133")
    with pytest.raises(ElectronicStructureError) as err:
        axtb_backend.point(node, settings={**SETTINGS, "etemp": 1000.0})
    assert "accuracy': 0.1" not in str(err.value)
