"""A point whose g-xTB SCF fails on every rung (the channels paper's strict screen, RXN_0000122612, residual 1.1e-4 at
accuracy 0.01, 1000 K, 3000 K, 0.1 and 1.0) raises as before and leaves one JSON line in $OUT_DIR/scf_failures.jsonl:
the molecule, the geometry, each rung's message, the caller and $MEPD_CONTEXT. Without OUT_DIR nothing is written."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("axtb")

from qcdata import Structure  # noqa: E402

import mepd  # noqa: E402
from mepd.engines import axtb_backend as A  # noqa: E402
from mepd.errors import ElectronicStructureError  # noqa: E402
from mepd.nodes.node import StructureNode  # noqa: E402

D = json.loads((Path(__file__).parent / "data/gxtb_scf_fail_rxn_0000122612.json").read_text())
SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 16: "S", 17: "Cl"}


def node():
    return StructureNode(structure=Structure(symbols=[SYM[z] for z in D["numbers"]], geometry=np.asarray(D["fails_bohr"]),
                                             charge=D["charge"], multiplicity=1))


def test_a_point_failing_on_every_rung_raises_and_is_recorded(monkeypatch, tmp_path):
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    monkeypatch.setenv("MEPD_CONTEXT", "RXN_0000122612")
    with pytest.raises(ElectronicStructureError, match=r"\{'accuracy': 1.0\}: SCF not converged"):
        A.point(node(), settings={"accuracy": 0.01})
    (rec,) = [json.loads(l) for l in (tmp_path / "scf_failures.jsonl").read_text().splitlines()]
    assert rec["context"] == "RXN_0000122612" and rec["numbers"] == D["numbers"] and len(rec["rungs"]) == 5
    assert np.allclose(rec["geometry_bohr"], D["fails_bohr"], atol=1e-9) and rec["caller"] == "other"


def test_the_caller_is_named(monkeypatch, tmp_path):
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    from mepd.engines.gxtb import GXTBCalculator

    eng = GXTBCalculator(backend="axtb", n_parallel=1)
    with pytest.raises(Exception):
        mepd.optimize(node(), eng)
    recs = [json.loads(l) for l in (tmp_path / "scf_failures.jsonl").read_text().splitlines()]
    assert recs and recs[0]["caller"] == "minimization" and recs[0]["in_qcopt_optimizer"]


def test_nothing_is_written_without_out_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("OUT_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ElectronicStructureError):
        A.point(node(), settings={"accuracy": 0.01})
    assert not list(tmp_path.iterdir())
