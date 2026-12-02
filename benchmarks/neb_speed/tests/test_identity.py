"""Species identity (common.same_species / stereo_same / end_label): signature + stereo, with trigonal-bipyramidal
and octahedral labels at 5- and 6-coordinate centres ignored (coordinator, 2026-11-17)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import stereo_same  # noqa: E402


@dataclass
class _C:                       # the fields of mepd.compare.Comparison the rule reads
    graph: bool
    stereo: bool | None
    smiles: tuple

    @property
    def same(self):
        return self.graph and self.stereo is True


# ms_zm087's last step: the IRC end vs the product (team42/split NOTES.md), Berry pseudorotamers at P(V)
TB7 = "[H]C1([H])O[P@TB7](C([H])([H])[H])(C([H])([H])[H])(C([H])([H])[H])C1([H])[H]"
TB6 = "[H]C1([H])O[P@TB6](C([H])([H])[H])(C([H])([H])[H])(C([H])([H])[H])C1([H])[H]"


def test_pseudorotamers_are_one_species():
    assert stereo_same(_C(True, False, (TB7, TB6)))
    assert stereo_same(_C(True, False, ("F[S@OH1](F)(F)(F)(F)Cl", "F[S@OH25](F)(F)(F)(F)Cl")))


def test_tetrahedral_and_double_bond_stereo_still_count():
    assert not stereo_same(_C(True, False, ("F[C@H](Cl)Br", "F[C@@H](Cl)Br")))
    assert not stereo_same(_C(True, False, ("F/C=C/F", "F/C=C\\F")))
    # a TB label difference does not hide a tetrahedral one beside it
    assert not stereo_same(_C(True, False, ("C[C@H](F)O[P@TB7](C)(C)(C)C", "C[C@@H](F)O[P@TB6](C)(C)(C)C")))


def test_stereo_differences_outside_the_smiles_still_count():
    # ms_isoprene_ma_para: identical SMILES, stereo False for "small-ring trans alkenes differ (1 vs 0)"
    s = "[H]C1=C(C)CC[C@@H](C(=O)OC)C1"
    assert not stereo_same(_C(True, False, (s, s)))


def test_undecidable_or_other_graph_is_not_same():
    assert not stereo_same(_C(True, None, (TB7, None)))
    assert not stereo_same(_C(False, False, (TB7, TB6)))
    assert stereo_same(_C(True, True, ("x", "x")))


def test_same_species_on_structures():
    mepd = pytest.importorskip("mepd")
    from common import end_label, same_species

    a = mepd.from_smiles("[C@H](F)(Cl)Br")
    X = np.asarray(a.coords, float)
    mirror = a.update_coords(X * np.array([-1.0, 1.0, 1.0]))
    shifted = a.update_coords(X + 1.0)
    assert same_species(a, shifted) and not same_species(a, mirror)
    assert end_label(shifted, a, mirror) == "R" and end_label(mirror, a, mirror) == "P"
