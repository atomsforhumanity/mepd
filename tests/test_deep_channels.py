"""mepd.deep_channels: pool renumbering and the route value (no engine calls)."""
import math

import numpy as np
from qcdata import Structure

from mepd.deep_channels import KCAL, SpeciesRegistry, _route, map_pool, species_key
from mepd.minmax_rounds import bottleneck, path_to
from mepd.nodes.node import StructureNode

# methanol, Bohr
SYM = ["C", "O", "H", "H", "H", "H"]
XYZ = np.array([[0.0, 0.0, 0.0], [2.70, 0.0, 0.0], [-0.70, 1.94, 0.0], [-0.70, -0.97, 1.68],
                [-0.70, -0.97, -1.68], [3.30, 1.70, 0.0]])


def node(symbols, xyz):
    return StructureNode(structure=Structure(symbols=symbols, geometry=xyz, charge=0, multiplicity=1))


def test_map_pool_renumbers_to_the_target_and_keeps_energies():
    pool = [node(SYM, XYZ), node(SYM, XYZ + 0.05)]
    pool[0]._cached_energy, pool[1]._cached_energy = -1.0, -0.9
    perm = [1, 0, 5, 2, 3, 4]                      # target atom i is pool atom perm[i]
    target = node([SYM[p] for p in perm], XYZ[perm] + np.array([1.0, -2.0, 0.5]))
    mapped = map_pool(pool, target)
    assert mapped is not None and len(mapped) == 2
    assert list(mapped[0].structure.symbols) == list(target.structure.symbols)
    assert {frozenset(e) for e in mapped[0].graph.edges()} == {frozenset(e) for e in target.graph.edges()}
    assert [m._cached_energy for m in mapped] == [-1.0, -0.9]


def test_map_pool_refuses_another_molecule():
    far = XYZ.copy()
    far[5] = [0.0, 0.0, 2.05]                      # the O-H hydrogen on carbon: another bond graph
    assert map_pool([node(SYM, XYZ)], node(SYM, far)) is None


def test_route_takes_the_lowest_highest_ts():
    edges = [{"ids": ["s0", "s1"], "ts_e": -0.80}, {"ids": ["s0", "s2"], "ts_e": -0.95},
             {"ids": ["s2", "s1"], "ts_e": -0.90}]
    kcal, route = _route(edges, "s0", "s1", -1.0, bottleneck, path_to)
    assert route == ["s0", "s2", "s1"]
    assert math.isclose(kcal, round(0.10 * KCAL, 3))


def test_route_none_without_a_connection():
    assert _route([{"ids": ["s0", "s2"], "ts_e": -0.9}], "s0", "s1", -1.0, bottleneck, path_to) == (None, [])


def test_write_channels_folder_lays_out_a_run_as_channels_does(tmp_path):
    import json
    from pathlib import Path

    from mepd.deep_channels import _write_nodes, write_channels_folder

    out = tmp_path / "run"
    a, b = node(SYM, XYZ), node(SYM, XYZ + 0.02)
    a._cached_energy, b._cached_energy = -1.0, -0.99
    _write_nodes([a, b], out / "species" / "s0" / "pool.xyz")
    _write_nodes([a], out / "species" / "s1" / "pool.xyz")
    low = node(SYM, XYZ + 0.03)
    low._cached_energy = -1.2
    _write_nodes([low], out / "species" / "s0" / "floor.xyz")          # a split end below the pool

    def step(rel, members):
        d = out / rel
        _write_nodes([a], d / "ts.xyz")
        (d / "members.txt").write_text("connects: x\n" + "\n".join(members) + "\n")
        return str(Path("elsewhere") / rel)              # edges keep the folder as the run was given it

    edges = [
        {"ids": ["s0", "s1"], "ts_e": -0.5, "dir": step("decisions/d0/full/channels/channel_0", ["ts_pair_1_leaf0"]),
         "decision": "d0"},
        {"ids": ["s1", "s0"], "ts_e": -0.6, "dir": step("decisions/d4/cand0_0/offtarget-exit-channels/"
                                                         "offtarget_exit_channel_0", ["ts_pair_0_leaf0"]),
         "decision": "d4"},
        {"ids": ["s0", "s2"], "ts_e": -0.9, "dir": step("decisions/d1/full/channels/channel_0", ["ts_pair_2"]),
         "decision": "d1"},
        {"ids": ["s2", "s1"], "ts_e": -0.8, "dir": step("decisions/d2/full/channels/channel_0", ["ts_pair_3"]),
         "decision": "d2"},
    ]
    (out / "edges.jsonl").write_text("".join(json.dumps(e) + "\n" for e in edges))
    (out / "species" / "registry.json").write_text(json.dumps({"labels": {"s0": "A", "s1": "B", "s2": "I"}}))
    (out / "decisions" / "d0" / "full" / "stats.json").write_text(json.dumps({"n_pairs": 9, "n_path_searches": 3}))
    steps = [{"from": "s0", "to": "s2", "to_label": "I", "folder": edges[2]["dir"]},
             {"from": "s2", "to": "s1", "to_label": "B", "folder": edges[3]["dir"]}]
    (out / "run.json").write_text(json.dumps({"start_species": "s0", "end_species": "s1", "status": "budget",
                                              "path_searches": 40, "route_steps": steps}))
    got = write_channels_folder(out)
    assert got == {"channels": 2, "multistep_routes": 1, "offtarget_exits": 1}
    # direct channels lowest first, from any species pair's search; the other searches' pairs renamed
    assert (out / "channels" / "channel_0" / "members.txt").read_text().splitlines()[1] == "d4/ts_pair_0_leaf0"
    assert (out / "channels" / "channel_1" / "members.txt").read_text().splitlines()[1] == "ts_pair_1_leaf0"
    route = out / "alternate-channels" / "alternate_channel_0"
    assert sorted(p.name for p in route.iterdir()) == ["path.txt", "step_0", "step_1"]
    assert "-> I" in (route / "path.txt").read_text()
    assert (out / "offtarget-exit-channels" / "offtarget_exit_channel_0" / "ts.xyz").is_file()
    # the reactant pool carries the geometry the energies are measured from
    e = [float(x) for x in (out / "conformers" / "start.energies").read_text().split()]
    assert min(e) == -1.2 and len(e) == 3
    stats = json.loads((out / "stats.json").read_text())
    assert stats["n_path_searches"] == 40 and "n_pairs" not in stats


# NaOH and water: Na on the hydroxide O, or moved away from it
NA_SYM = ["Na", "O", "H", "O", "H", "H"]
NA_ON_OH = np.array([[0.0, 0.0, 0.0], [3.9, 0.0, 0.0], [5.7, 0.0, 0.0], [3.9, 8.0, 0.0], [5.7, 8.0, 0.0],
                     [3.0, 9.6, 0.0]])


def test_species_key_ignores_where_an_alkali_ion_sits():
    on_oh = node(NA_SYM, NA_ON_OH)
    away = NA_ON_OH.copy()
    away[0] = [-8.0, 0.0, 0.0]
    assert len(on_oh.graph.edges()) == len(node(NA_SYM, away).graph.edges()) + 1     # the Na-O bond
    assert species_key(on_oh) == species_key(node(NA_SYM, away))
    broken = NA_ON_OH.copy()
    broken[2] = [12.0, 0.0, 0.0]                # an O-H bond broken: another species
    assert species_key(on_oh) != species_key(node(NA_SYM, broken))


def test_representatives_keep_each_species_own_elements(tmp_path):
    reg = SpeciesRegistry(tmp_path)
    reg.id(node(SYM, XYZ))
    perm = [5, 1, 0, 2, 3, 4]
    far = XYZ.copy()
    far[5] = [0.0, 0.0, 2.05]
    reg.id(node([SYM[p] for p in perm], far[perm]))
    blocks = (tmp_path / "representatives.xyz").read_text().splitlines()
    assert [ln.split()[0] for ln in blocks[2:8]] == SYM
    assert [ln.split()[0] for ln in blocks[10:16]] == [SYM[p] for p in perm]
