"""Channel pairs when only one end is achiral (isoprene + methyl acrylate -> a chiral adduct): the achiral end's
pool gets every conformer's mirror image, since (R*, P) mirrors (R, P*), a pair with the enantiomer no pool
holds -- without it one approach is never searched (isoprene-free/NOTES.md, diag19). The mirror half of the
pairs gets its own quota per mechanism: its endpoint RMSDs run higher."""
import json
from types import SimpleNamespace

import numpy as np
from qcdata import Structure

from mepd import cli_channels
from mepd._qcinf_compat import snap_rmsd
from mepd.chain import Chain
from mepd.conformers import is_own_mirror_molecule, mirror_image, mirror_images_missing
from mepd.inputs import ChainInputs
from mepd.nodes.node import StructureNode

from test_channels_face_pairs import _chfcl_br
from test_cli_channels import _call_channels, _install_fake_gxtb_with_coordinate_dependent_energy, \
    _run_inputs_for_test


def _node(structure, energy=None):
    node = StructureNode(structure=structure)
    node._cached_energy = energy
    return node


def test_mirror_images_missing_closes_a_pool_once():
    chiral_conformer = _node(_chfcl_br(3.2, 0.0), -1.0)   # planar CHFCl, Br above: its mirror is another conformer
    added = mirror_images_missing([chiral_conformer], 0.1)
    assert len(added) == 1 and added[0].energy == -1.0
    assert snap_rmsd(added[0].structure, mirror_image(chiral_conformer.structure)) < 1e-6
    assert mirror_images_missing([chiral_conformer, *added], 0.1) == []   # closed: nothing more
    # a conformer that is its own mirror image (all atoms in one plane) adds nothing
    flat = Structure(symbols=["C", "H", "F", "Cl", "Br"], charge=0, multiplicity=1,
                     geometry=np.array([[0, 0, 0], [2.06, 0, 0], [-1.3, 2.2, 0], [-1.7, -2.9, 0], [6, 0, 0]], float))
    assert mirror_images_missing([_node(flat)], 0.1) == []


def test_chirality_of_an_end_is_its_molecule():
    assert not is_own_mirror_molecule(_node(_chfcl_br(1.95, 0.35)))      # CHFClBr: a stereocentre
    assert is_own_mirror_molecule(_node(_chfcl_br(3.2, 0.0)))            # CHFCl + Br: no stereocentre


def test_mirror_half_gets_its_own_quota(tmp_path, monkeypatch):
    product = _chfcl_br(1.95, 0.35)
    structures = [_node(_chfcl_br(3.2, 0.0)), _node(_chfcl_br(3.3, 0.0)),   # 0, 1: sampled
                  _node(mirror_image(_chfcl_br(3.2, 0.0))),                  # 2: an added mirror image
                  _node(product)]                                             # 3

    def choices(start, end, metric, run_inputs, max_variants_per_mechanism=None):
        score = 3.0 if start is structures[2].structure else 1.0             # the mirror half scores worse
        return [SimpleNamespace(key="form C-Br", score=score, n_variants=1,
                                winner=SimpleNamespace(end_structure=end, atom_map=None))]

    monkeypatch.setattr("mepd.atom_mapping_selection.select_per_mechanism", choices)
    run_inputs = SimpleNamespace(atom_mapping_inputs=SimpleNamespace(metric="endpoint-rmsd", n_candidates=4))
    pairs = [(0, 3), (1, 3), (2, 3)]
    _, shared, _ = cli_channels._expand_pairs_by_mechanism(structures, pairs, True, run_inputs,
                                                           pairs_per_mechanism=1, workers=1)
    assert len(shared) == 1 and shared[0][0] != 2                           # one cut over all: the mirror half lost
    _, split, _ = cli_channels._expand_pairs_by_mechanism(structures, pairs, True, run_inputs,
                                                          pairs_per_mechanism=1, workers=1, mirrors=frozenset({2}))
    assert len(split) == 2 and {i for i, _ in split} & {0, 1} and (2, 3) in split


def test_achiral_start_chiral_end_closes_the_start_pool(tmp_path, monkeypatch):
    """1-butanol -> (R)-2-butanol: every reactant conformer's mirror image is in the reactant pool (and so in the
    pairs), none was merged, and the product pool is as sampled."""
    _install_fake_gxtb_with_coordinate_dependent_energy(monkeypatch)
    inputs_fp = tmp_path / "inputs.toml"
    _run_inputs_for_test().save(inputs_fp)
    out = tmp_path / "out"
    _call_channels(start="CCCCO", end="CC[C@@H](C)O", inputs=inputs_fp, n_conformers=0, n_embed=0, max_pairs=0,
                   conformers_only=True, output=out)
    stats = json.loads((out / "stats.json").read_text())
    start, end = stats["conformers"]["start"], stats["conformers"]["end"]
    assert start["n_mirror_images_added"] > 0 and start["n_mirror_images_merged"] == 0
    assert "n_mirror_images_added" not in end
    pool = Chain.from_xyz(out / "conformers" / "start.xyz", ChainInputs()).nodes
    assert start["n_final"] == len(pool) == start["n_kept"] + start["n_mirror_images_added"]
    assert mirror_images_missing(list(pool), 0.1) == []
    assert stats["n_pairs"] == len(pool) * end["n_final"]


def test_both_ends_achiral_as_before(tmp_path, monkeypatch):
    _install_fake_gxtb_with_coordinate_dependent_energy(monkeypatch)
    inputs_fp = tmp_path / "inputs.toml"
    _run_inputs_for_test().save(inputs_fp)
    out = tmp_path / "out"
    _call_channels(start="CCCCO", end="CCOCC", inputs=inputs_fp, n_conformers=0, n_embed=0, max_pairs=0,
                   conformers_only=True, output=out)
    stats = json.loads((out / "stats.json").read_text())
    assert all("n_mirror_images_added" not in stats["conformers"][s] for s in ("start", "end"))


# ---- --mirror-closed: both ends achiral, the pool not merged is closed first

def test_mirror_closed_off_is_as_before_and_on_closes_the_other_pool(tmp_path, monkeypatch):
    _install_fake_gxtb_with_coordinate_dependent_energy(monkeypatch)
    inputs_fp = tmp_path / "inputs.toml"
    _run_inputs_for_test().save(inputs_fp)
    runs = {}
    for arm in ("default", "off", "on"):
        out = tmp_path / arm
        _call_channels(start="CCCCO", end="CCOCC", inputs=inputs_fp, n_conformers=0, n_embed=0, max_pairs=0,
                       conformers_only=True, output=out, **({} if arm == "default" else {"mirror_closed": arm == "on"}))
        stats = json.loads((out / "stats.json").read_text())
        pools = {s: Chain.from_xyz(out / "conformers" / f"{s}.xyz", ChainInputs()).nodes for s in ("start", "end")}
        runs[arm] = (stats, pools)
    (sd, pd), (so, po), (sn, pn) = runs["default"], runs["off"], runs["on"]
    assert "mirror_closed" not in so and so["n_pairs"] == sd["n_pairs"]
    for side in ("start", "end"):
        assert {k: so["conformers"][side].get(k) for k in ("n_final", "n_mirror_images_merged")} == \
            {k: sd["conformers"][side].get(k) for k in ("n_final", "n_mirror_images_merged")}
    assert all(len(po[s]) == len(pd[s]) for s in po)
    assert not (tmp_path / "off" / "mirror_closed").exists() and (tmp_path / "on" / "mirror_closed").exists()
    assert sn["mirror_closed"] is True
    merged = [s for s in ("start", "end") if sn["conformers"][s]["n_mirror_images_merged"]]
    closed = [s for s in ("start", "end") if s not in merged]
    for s in closed:                                  # the pool not merged is mirror-closed
        assert mirror_images_missing(list(pn[s]), 0.1) == []
    assert sn["n_pairs"] == len(pn["start"]) * len(pn["end"])


def _pool_run(tmp_path, name, start_pool, end_pool, mirror_closed, ends=("adduct.xyz", "product.xyz")):
    import mepd
    from mepd.inputs import RunInputs

    out = tmp_path / name
    a, b = mepd.load(_DATA / ends[0]), mepd.load(_DATA / ends[1])
    mepd.channels(a, b, output=out, profile=RunInputs(), workers=1, explore_mechanisms=2, pairs_per_mechanism=3,
                  start_pool=start_pool, end_pool=end_pool, pools_only=True, mirror_closed=mirror_closed)
    return ({s: [n.structure for n in Chain.from_xyz(out / "conformers" / f"{s}.xyz", ChainInputs()).nodes]
             for s in ("start", "end")}, json.loads((out / "stats.json").read_text()))


from pathlib import Path as _Path  # noqa: E402

# a call of the two-glycine runs (adduct NCC(O)(O)NCC(=O)O -> NCC(=[OH+])NCC(=O)[O-].O): its pre-merge pools,
# 49 start conformers (not mirror-closed) and 5 end conformers of which two are mirror twins of equal energy
_DATA = _Path(__file__).parent / "data" / "mirror_closed"


def _covered(raw, pools, cut=0.1):
    """For each sampled pair (r, p) of `raw`: whether it is a candidate of `pools` up to a mirror image of the
    whole pair."""
    match = {}
    for side in ("start", "end"):
        match[side] = [({k for k, s in enumerate(pools[side]) if snap_rmsd(s, r) < cut},
                        {k for k, s in enumerate(pools[side]) if snap_rmsd(s, mirror_image(r)) < cut})
                       for r in raw[side]]
    return [[bool((ms[0] and me[0]) or (ms[1] and me[1])) for me in match["end"]] for ms in match["start"]]


def _raw(fp):
    return [n.structure for n in Chain.from_xyz(fp, ChainInputs()).nodes]


def test_mirror_closed_covers_every_sampled_pair_whatever_the_twin_order(tmp_path):
    """Off, the merge keeps one end twin and the pairs of start conformers without a mirror image in their pool
    with the other twin are no candidates; on, every sampled pair is one up to mirror, and swapping the two twins'
    order in the end pool gives the same candidate set up to mirror."""
    from mepd.conformers import same_up_to_mirror

    sp, ep = _DATA / "start_pool.xyz", _DATA / "end_pool.xyz"
    raw = {"start": _raw(sp), "end": _raw(ep)}
    off, _ = _pool_run(tmp_path, "off", sp, ep, False)
    on, stats = _pool_run(tmp_path, "on", sp, ep, True)
    assert stats["mirror_closed"] is True
    assert all(all(row) for row in _covered(raw, on))
    assert not all(all(row) for row in _covered(raw, off))      # off: some sampled pairs are no candidate
    twins = next((i, j) for i in range(len(raw["end"])) for j in range(i + 1, len(raw["end"]))
                 if snap_rmsd(raw["end"][i], raw["end"][j]) >= 0.1 and same_up_to_mirror(raw["end"][i], raw["end"][j], 0.1))
    order = list(range(len(raw["end"])))
    order[twins[0]], order[twins[1]] = order[twins[1]], order[twins[0]]
    nodes = Chain.from_xyz(ep, ChainInputs()).nodes
    swapped = tmp_path / "end_pool_swapped.xyz"
    Chain.model_validate({"nodes": [nodes[k] for k in order], "parameters": ChainInputs()}).write_to_disk(swapped)
    on2, _ = _pool_run(tmp_path, "on_swapped", sp, swapped, True)
    assert len(on2["start"]) * len(on2["end"]) == len(on["start"]) * len(on["end"])
    assert all(all(row) for row in _covered(on, on2)) and all(all(row) for row in _covered(on2, on))
