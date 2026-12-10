"""Conformer changes (`mepd channels --conformer-changes`, opt-in; Jan, 2026-12-07: "a flag override so that
people who do want to study conformer rearrangements can"): off by default and a run is as before; with it,
butane's pairs leave out pairs of one conformer and repeats, its anti/gauche steps are kept and told apart by
conformer (mirror images apart, an exchange of equivalent atoms kept as degenerate), and the web runs it on one
structure twice."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from qcdata.models.structure import Structure
from qcref.constants import ANGSTROM_TO_BOHR
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from mepd import conformer_changes as cc
from mepd.chain import Chain
from mepd.channel_search import ChannelsOptions
from mepd.errors import InputsError
from mepd.inputs import ChainInputs, RunInputs
from mepd.nodes.node import StructureNode

HARTREE = 1 / 627.5094740631


def _butane(dihedral: float, energy_kcal: float = 0.0, *, swap_methyl_h: bool = False) -> StructureNode:
    """Butane at C-C-C-C `dihedral` (degrees), MMFF-relaxed with that dihedral held. `swap_methyl_h`: the same
    geometry with two hydrogens of a methyl exchanged (a methyl turned by 120 degrees, atoms relabelled)."""
    mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    props = AllChem.MMFFGetMoleculeProperties(mol)
    ff = AllChem.MMFFGetMoleculeForceField(mol, props)
    conf = mol.GetConformer()
    rdMolTransforms.SetDihedralDeg(conf, 0, 1, 2, 3, dihedral)
    ff = AllChem.MMFFGetMoleculeForceField(mol, props)
    ff.MMFFAddTorsionConstraint(0, 1, 2, 3, False, dihedral, dihedral, 1e4)
    ff.Minimize(maxIts=2000)
    xyz = conf.GetPositions() * ANGSTROM_TO_BOHR
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    if swap_methyl_h:
        hs = [n.GetIdx() for n in mol.GetAtomWithIdx(0).GetNeighbors() if n.GetSymbol() == "H"]
        xyz[[hs[0], hs[1], hs[2]]] = xyz[[hs[1], hs[2], hs[0]]]
    node = StructureNode(structure=Structure(geometry=xyz, symbols=symbols, charge=0, multiplicity=1))
    node._cached_energy = -158.0 + energy_kcal * HARTREE
    node._cached_gradient = np.zeros((len(symbols), 3))
    return node


@pytest.fixture(scope="module")
def butane():
    return {"anti": _butane(180.0, 0.0), "g+": _butane(65.0, 0.6), "g-": _butane(-65.0, 0.6)}


# --- off by default ------------------------------------------------------------------------------------------


def test_it_is_off_by_default_everywhere():
    from mepd.web.operations import ChannelsParams

    assert ChannelsOptions().conformer_changes is False
    assert ChannelsParams().conformer_changes is False


def test_it_needs_sampled_pairs():
    ChannelsOptions(conformer_changes=True).validate()
    with pytest.raises(InputsError, match="--conformer-changes"):
        ChannelsOptions(conformer_changes=True, method="minmax").validate()
    with pytest.raises(InputsError, match="--conformer-changes"):
        ChannelsOptions(conformer_changes=True, pair_from="start").validate()


# --- conformers told apart --------------------------------------------------------------------------------------


def test_conformers_are_told_apart_mirror_images_included(butane):
    known: list = []
    classes = [cc.register(known, butane[k], 0.1) for k in ("anti", "g+", "g-", "anti")]
    assert classes == [0, 1, 2, 0]
    assert cc.same_molecule(butane["anti"], butane["g+"])
    assert not cc.same_conformer(butane["g+"], butane["g-"], 0.1)       # mirror images: two conformers


def test_a_methyl_turned_is_the_same_conformer_with_atoms_exchanged(butane):
    turned = _butane(180.0, 0.0, swap_methyl_h=True)
    assert cc.same_conformer(butane["anti"], turned, 0.1)
    assert cc.permuted(butane["anti"], turned, 0.1)                     # degenerate: kept
    assert not cc.permuted(butane["anti"], butane["anti"], 0.1)         # atom for atom: a collapsed IRC


def test_butane_pairs_leave_out_one_conformer_and_repeats(butane):
    pool = [butane["anti"], butane["g+"], butane["g-"]]
    structures = pool + pool                                            # one pool on both sides
    candidates = [(i, 3 + j) for i in range(3) for j in range(3)]
    pairs, dropped = cc.pairs_to_search(structures, candidates, 0.1)
    names = {0: "anti", 1: "g+", 2: "g-"}
    kept = [(names[i], names[j - 3]) for i, j in pairs]
    assert kept == [("anti", "g+"), ("g+", "g-")]                       # anti-g- is anti-g+'s mirror image
    assert all(a != b for a, b in kept)
    assert dropped == {"n_same_conformer": 3, "n_repeats": 4}


def test_labels_number_conformers_by_energy(butane):
    labels = cc.labels([butane["g+"], butane["anti"], butane["g-"]], "CCCC")
    assert labels == ["CCCC conformer 2 (+0.6 kcal/mol)", "CCCC conformer 1 (0.0 kcal/mol)",
                      "CCCC conformer 3 (+0.6 kcal/mol)"]


# --- classification -----------------------------------------------------------------------------------------------


def _fake_steps(monkeypatch, tmp_path, ircs: dict):
    """Pair trees whose TS searches are replaced: leaf label -> its IRC (two nodes)."""
    import mepd.channel_search as cs
    from tests.test_cli_channels import _write_fake_pair_tree

    output = tmp_path / "out"
    for pair in ircs:
        _write_fake_pair_tree(output, pair)

    def fake(guess, run_inputs, out_dir, *, run_irc, label):
        pair = next(p for p in ircs if p in label)
        chain = Chain.model_validate({"nodes": list(ircs[pair]), "parameters": ChainInputs()})
        ts = chain[0].copy()
        ts._cached_energy = max(n._cached_energy for n in ircs[pair]) + 3.0 * HARTREE
        Chain.model_validate({"nodes": [ts], "parameters": ChainInputs()}).write_to_disk(out_dir / f"{label}.xyz")
        chain.write_to_disk(out_dir / f"{label}_irc.xyz")
        return cs.TsIrcResult(ts_node=ts, irc_chain=chain)

    monkeypatch.setattr(cs, "_optimize_ts_and_irc", fake)
    return output


def test_every_step_between_conformers_is_a_result_and_the_default_is_unchanged(tmp_path, monkeypatch, butane):
    import mepd.channel_search as cs

    turned = _butane(180.0, 0.0, swap_methyl_h=True)
    ircs = {"pair_0_1": (butane["anti"], butane["g+"]), "pair_1_2": (butane["g+"], butane["g-"]),
            "pair_0_3": (butane["anti"], turned), "pair_0_4": (butane["anti"], butane["anti"])}

    # Default (no flag): every IRC joins one molecule to itself, so nothing is a channel, as before.
    out = _fake_steps(monkeypatch, tmp_path / "off", ircs)
    cs._discover_channels(out, butane["anti"], butane["anti"], RunInputs(), charge=0, multiplicity=1)
    assert not (out / "channels").exists() or not any((out / "channels").iterdir())

    out = _fake_steps(monkeypatch, tmp_path / "on", ircs)
    cs._discover_channels(out, butane["anti"], butane["anti"], RunInputs(), charge=0, multiplicity=1,
                          conformer_changes=True, rmsd_cutoff=0.1)
    found = sorted((out / "channels").iterdir())
    members = [(d / "members.txt").read_text() for d in found]
    assert len(found) == 3                                              # the collapsed IRC is not a step
    assert any("pair_0_1" in m and "conformer 1" in m and "conformer 2" in m for m in members)
    assert any("pair_1_2" in m and "conformer 2" in m and "conformer 3" in m for m in members)
    assert any("pair_0_3" in m and "equivalent atoms exchanged" in m for m in members)
    assert not any("pair_0_4" in m for m in members)
    assert not (out / "offtarget-exit-channels").exists()


def test_two_given_conformers_are_a_reaction_between_them(tmp_path, monkeypatch, butane):
    import mepd.channel_search as cs

    ircs = {"pair_0_1": (butane["anti"], butane["g+"]), "pair_1_2": (butane["g+"], butane["g-"])}
    out = _fake_steps(monkeypatch, tmp_path, ircs)
    cs._discover_channels(out, butane["anti"], butane["g+"], RunInputs(), charge=0, multiplicity=1,
                          conformer_changes=True, rmsd_cutoff=0.1)
    (channel,) = sorted((out / "channels").iterdir())
    assert "pair_0_1" in (channel / "members.txt").read_text()
    (offtarget,) = sorted((out / "offtarget-exit-channels").iterdir())   # g+ -> g- leads elsewhere
    assert "pair_1_2" in (offtarget / "members.txt").read_text()


# --- the web: one structure twice ---------------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from mepd.web.app import create_app

    monkeypatch.setenv("MEPD_WEB_STATE_DIR", str(tmp_path / "state"))
    (tmp_path / "ws" / "profiles").mkdir(parents=True)
    (tmp_path / "ws" / "profiles" / "default.toml").write_text('engine_name = "gxtb"\n')
    with TestClient(create_app(tmp_path / "ws", max_concurrent=0)) as c:    # nothing starts
        yield c


def test_the_web_runs_one_molecule_twice_only_with_the_switch(client):
    added = client.post("/api/structures", json={"text": "CCCC>>CCCC", "multiplicity": 1, "optimize": False}).json()
    assert not any(a.get("edge") for a in added) and added[0]["id"] == added[-1]["id"]
    sid = added[0]["id"]
    body = {"op": "channels", "structures": [sid, sid], "profile": "default", "dry_run": False,
            "params": {"conformers_only": True, "pools_only": True}}
    r = client.post("/api/jobs", json=body)
    assert r.status_code >= 400                                         # off: no edge from a node to itself
    r = client.post("/api/jobs", json={**body, "params": {**body["params"], "conformer_changes": True}})
    assert r.status_code == 200, r.text
    job = r.json()[0]
    assert job["targets"] == {"structures": [sid, sid], "edges": []}
    argv = job["argv"]
    assert "--conformer-changes" in argv
    start, end = (Path(argv[argv.index(flag) + 1]).read_text() for flag in ("--start", "--end"))
    assert start == end                                                 # the one structure, as both ends
    assert not client.get("/api/state").json()["workspace"]["edges"]


def test_a_conformer_per_end_reaches_the_command(client, tmp_path):
    a, b = _butane(180.0), _butane(65.0)
    up = []
    for name, node in (("anti", a), ("gauche", b)):
        xyz = node.structure.to_xyz()
        files = {"files": (f"{name}.xyz", xyz, "chemical/x-xyz")}
        up += client.post("/api/structures/upload", files=files, data={"optimize": "false", "charge": "0",
                                                                        "multiplicity": "1"}).json()
    assert up[0]["id"] == up[1]["id"] and up[0]["added_conformer"] != up[1]["added_conformer"]
    sid = up[0]["id"]
    r = client.post("/api/jobs", json={"op": "channels", "structures": [sid, sid], "profile": "default",
                                       "conformers": [up[0]["added_conformer"], up[1]["added_conformer"]],
                                       "params": {"conformer_changes": True, "pools_only": True, "conformers_only": True}})
    assert r.status_code == 200, r.text
    argv = r.json()[0]["argv"]
    start = open(argv[argv.index("--start") + 1]).read()
    end = open(argv[argv.index("--end") + 1]).read()
    assert start != end                                                 # two conformers, one per end


def test_the_results_page_keeps_conformer_steps_apart(butane):
    """Two steps between different conformers stay two entries (the loose TS windows would merge them); without
    the flag, groups merge as before."""
    from mepd.web.results import _merge_same_ts

    def item(ts, connects):
        return {"ts": ts, "irc": None, "connects": connects, "members": [connects]}

    a = item(butane["g+"], "connects: CCCC conformer 1 <-> CCCC conformer 2")
    b = item(_butane(65.0, 0.7), "connects: CCCC conformer 2 <-> CCCC conformer 3")
    assert len(_merge_same_ts([dict(a), dict(b)])) == 1
    assert len(_merge_same_ts([dict(a), dict(b)], by_connects=True)) == 2


def test_an_input_without_energy_takes_its_conformers_energy_for_its_label(butane):
    """The guided setup's ends are snapshots never minimized: a class first seen there takes the energy of the
    minimized member (an IRC end) that joins it, so its label says how high it is."""
    bare = StructureNode(structure=butane["anti"].structure)            # no energy
    known: list = []
    assert cc.register(known, bare, 0.1) == 0
    assert cc.register(known, butane["anti"], 0.1) == 0 and known[0] is butane["anti"]
    cc.register(known, butane["g+"], 0.1)
    assert cc.labels(known, "CCCC") == ["CCCC conformer 1 (0.0 kcal/mol)", "CCCC conformer 2 (+0.6 kcal/mol)"]


def test_the_demo_takes_conformer_changes_too(tmp_path, monkeypatch):
    """mepd.afh.org runs the demo: the switch's one-structure-twice jobs pass its checks, under its caps."""
    from fastapi.testclient import TestClient

    from mepd.web.app import create_app
    from mepd.web.demo import DemoPolicy

    monkeypatch.setenv("MEPD_WEB_STATE_DIR", str(tmp_path / "state"))
    root = tmp_path / "demo"
    (root / "profiles").mkdir(parents=True)
    (root / "profiles" / "default.toml").write_text('engine_name = "gxtb"\n')
    app = create_app(root, demo=DemoPolicy(limit_compute=True), demo_password="pw", max_concurrent=0)
    with TestClient(app, follow_redirects=False) as c:
        r = c.post("/login", data={"password": "pw"})
        c.cookies.set("mepd_visitor", r.cookies.get("mepd_visitor"))
        added = c.post("/api/structures", json={"text": "CCCC>>CCCC", "multiplicity": 1, "optimize": False}).json()
        sid = added[0]["id"]
        # as the page sends them: the served form's values (workers at the demo's cap of 2)
        for params in ({"conformer_changes": True, "conformers_only": True, "pools_only": True, "workers": 2},
                       {"conformer_changes": True, "search": "all", "pair_from": "both", "atom_mapping": True,
                        "workers": 2}):
            r = c.post("/api/jobs", json={"op": "channels", "structures": [sid, sid], "profile": "default",
                                          "params": params})
            assert r.status_code == 200, r.text
            argv = r.json()[0]["argv"]
            assert "--conformer-changes" in argv and argv[argv.index("--workers") + 1] == "2"
        r = c.post("/api/jobs", json={"op": "channels", "structures": [sid, sid], "profile": "default",
                                      "params": {"conformer_changes": True, "workers": 8}})
        assert r.status_code == 400 and "demo limit of 2" in r.json()["detail"]
