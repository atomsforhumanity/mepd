"""mepd.deep_channels: pool renumbering and the route value (no engine calls)."""
import math

import numpy as np
from qcdata import Structure

from mepd.deep_channels import KCAL, _route, map_pool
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
