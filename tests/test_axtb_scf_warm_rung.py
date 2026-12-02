"""The last SCF rung (axtb_backend.point): at a point where every fresh start wanders (the channels paper's strict
screen, RXN_0000122612, residual 1.1e-4 at accuracy 0.01, 0.1 and 1.0), one retry at the settings' accuracy from the
converged wavefunction of the nearest geometry this thread converged before (0.014 A away) converges, and is recorded.
With nothing converged nearby in this thread the point still fails."""
import json
import threading
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("axtb")

from qcdata import Structure  # noqa: E402

from mepd.engines import axtb_backend as A  # noqa: E402
from mepd.errors import ElectronicStructureError  # noqa: E402
from mepd.nodes.node import StructureNode  # noqa: E402

D = json.loads((Path(__file__).parent / "data/gxtb_scf_warm_rxn_0000122612.json").read_text())
SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 16: "S", 17: "Cl"}


def node(x):
    return StructureNode(structure=Structure(symbols=[SYM[z] for z in D["numbers"]], geometry=np.asarray(x),
                                             charge=D["charge"], multiplicity=1))


def in_thread(fn):
    out = {}

    def run():
        try:
            out["value"] = fn()
        except Exception as exc:  # noqa: BLE001
            out["error"] = exc
    t = threading.Thread(target=run)
    t.start()
    t.join()
    return out


def test_point_fails_on_every_rung_without_a_converged_neighbour(monkeypatch, tmp_path):
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    out = in_thread(lambda: A.point(node(D["fails_bohr"]), settings={"accuracy": 0.01}))
    assert isinstance(out.get("error"), ElectronicStructureError), out
    assert "{'accuracy': 1.0}: SCF not converged" in str(out["error"])
    assert not (tmp_path / "scf_warm_restarts.jsonl").exists()


def test_last_rung_starts_from_the_nearest_converged_wavefunction_and_is_recorded(monkeypatch, tmp_path):
    monkeypatch.setenv("OUT_DIR", str(tmp_path))

    def both():
        A.point(node(D["neighbour_bohr"]), settings={"accuracy": 0.01})
        r = A.point(node(D["fails_bohr"]), settings={"accuracy": 0.01})
        return r, A.warm_restarts()
    out = in_thread(both)
    assert "error" not in out, out.get("error")
    r, recs = out["value"]
    assert np.isfinite(r["energy"]) and r["gradient"].shape == (len(D["numbers"]), 3)
    assert len(recs) == 1 and recs[0]["ok"] and 0.01 < recs[0]["source_rmsd_A"] < 0.02
    lines = (tmp_path / "scf_warm_restarts.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["iterations"] == recs[0]["iterations"]
