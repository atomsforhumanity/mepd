"""IRCs from two soft g-xTB transition states of the channels paper's search, where qcopt 0.2.0 made no descent on
one side and mepd fell back to Sella ("sella (qcopt: ...)"). With the pinned qcopt (0.2.0+irc1: the TS is refined
and the IRC run once more) both stay in qcopt: the search's own IRC (RXN_0000008240, "did not go downhill") and the
strict chain's (RXN_0000144589, fmax 1e-4 eV/Angstrom, "no descent from the transition state")."""
from pathlib import Path

import pytest

pytest.importorskip("axtb")
pytest.importorskip("qcopt")

import mepd  # noqa: E402
from mepd.compute import _irc_raw_ends  # noqa: E402
from mepd.inputs import RunInputs  # noqa: E402

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def engine():
    return RunInputs(engine_name="gxtb", gxtb_engine_kwds={"backend": "axtb", "n_parallel": 1}).engine


@pytest.mark.parametrize("name, keywords", [
    ("gxtb_soft_ts_rxn_0000008240", None),
    ("gxtb_soft_ts_rxn_0000144589", {"fmax": 1e-4, "flat_energy": 1e-12}),
])
def test_irc_from_a_soft_ts_stays_in_qcopt(engine, name, keywords):
    ts = mepd.load(DATA / f"{name}.xyz", charge=0, multiplicity=1)
    chain = engine.compute_irc_chain(ts, keywords=keywords)
    ends = _irc_raw_ends(chain)
    for side in ("first", "last"):
        assert not (ends[side]["branch_end"] or "").startswith("sella"), ends[side]["branch_end"]
    e_ts = float(engine.compute_energies([ts])[0])
    assert chain.nodes[0].energy < e_ts and chain.nodes[-1].energy < e_ts
