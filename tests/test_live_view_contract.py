"""Every path method feeds the live view (--stream-results, mepd web) the same way, so none can silently drop out:
while it runs, its current band (<stream>.json, or SE-GSM's segsm_<stream>.json); as its split tree goes, a record
of each node (trees/<stream>/nodes.jsonl), with each elementary step's final band and energies. HCN -> HNC at
g-xTB, a few seconds per method."""
import copy
import json

import numpy as np
import pytest

from mepd.msmep import PATH_METHODS

A2B = 1 / 0.529177
NEEDS = {"NEB-DLF": "TeraChem (DL-Find runs through it)"}


@pytest.mark.parametrize("method", PATH_METHODS)
def test_every_path_method_reports_its_band_and_its_split_tree(method, tmp_path, monkeypatch):
    if method in NEEDS:
        pytest.skip(f"{method} needs {NEEDS[method]}")
    pytest.importorskip("axtb")
    monkeypatch.setenv("MEPD_DRIVE_CHAIN_DIR", str(tmp_path))
    monkeypatch.setenv("MEPD_DRIVE_TREES", "light")
    from qcdata import Structure

    from mepd import progress
    from mepd.chain import Chain
    from mepd.inputs import RunInputs
    from mepd.interpolation import initial_chain
    from mepd.msmep import MSMEP
    from mepd.nodes.node import StructureNode

    hcn = Structure(symbols=["H", "C", "N"], geometry=np.array([[0, 0, -1.07], [0, 0, 0], [0, 0, 1.16]]) * A2B)
    hnc = Structure(symbols=["H", "C", "N"], geometry=np.array([[0, 0, 2.15], [0, 0, 0], [0, 0, 1.17]]) * A2B)
    ri = RunInputs(engine_name="gxtb", program="xtb", path_min_method=method)
    seed = Chain.model_validate({"nodes": [StructureNode(structure=hcn), StructureNode(structure=hnc)],
                                 "parameters": copy.deepcopy(ri.chain_inputs)})
    progress.set_live_stream("pair_0_1")
    MSMEP(inputs=ri).run_recursive_minimize(initial_chain(seed, ri.chain_inputs, ri.gi_inputs))

    band = tmp_path / "pair_0_1.json"
    segsm = tmp_path / "segsm_pair_0_1.json"
    if method == "SE-GSM":
        assert json.loads(segsm.read_text())["data"]["strings"], "SE-GSM reported no string"
    else:
        assert len(json.loads(band.read_text())["plot"]["y"]) >= 3, f"{method} reported no band"
    tree = tmp_path / "trees" / "pair_0_1"
    rows = [json.loads(line) for line in (tree / "nodes.jsonl").read_text().splitlines()]
    assert any(r["event"] == "finished" for r in rows), f"{method} left no split-tree record"
    for r in rows:
        if r.get("outcome") == "elementary":
            assert (tree / f"node_{r['key']}.energies").is_file(), f"{method}: an elementary step without energies"
