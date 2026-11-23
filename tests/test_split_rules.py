"""The IRC-driven path search's decision rules (mepd/split_rules.py), ported with their tests from the benchmark
harness that measured them."""
import pytest

from mepd.split_rules import (SplitParams, accept_minimum, after_connect, apply_shortcuts, band_split_points,
                              interior_minima, label_end, may_split, pieces, shortcut_side)

KCAL = 627.509474


def test_label_end():
    assert label_end("a", "a", "b") == "A"
    assert label_end("b", "a", "b") == "B"
    assert label_end("c", "a", "b", behind=("c",)) == "behind"
    assert label_end("d", "a", "b", behind=("c",), ahead=("d",)) == "ahead"
    assert label_end("x", "a", "b", behind=("c",)) == "new"


@pytest.mark.parametrize("labels,same,want", [
    (("A", "B"), False, "leaf"), (("B", "A"), False, "leaf"),
    (("A", "new"), False, "split"), (("new", "B"), False, "split"),
    (("new", "new"), False, "split2"), (("new", "new"), True, "retry"),
    (("A", "A"), False, "retry"), (("B", "B"), False, "retry"),
    (("A", "ahead"), False, "shortcut"), (("behind", "B"), False, "shortcut"),
    (("A", "behind"), False, "retry"), (("ahead", "B"), False, "retry"), (("ahead", "behind"), False, "retry"),
])
def test_after_connect(labels, same, want):
    assert after_connect(labels, same) == want


def test_pieces_in_path_order():
    assert pieces(("A", "new")) == [("leaf", "A", "e1"), ("todo", "e1", "B")]
    assert pieces(("new", "A")) == [("leaf", "A", "e0"), ("todo", "e0", "B")]
    assert pieces(("B", "new")) == [("todo", "A", "e1"), ("leaf", "e1", "B")]
    assert pieces(("new", "new"), first_nearer_a=False) == [("todo", "A", "e1"), ("leaf", "e1", "e0"), ("todo", "e0", "B")]
    with pytest.raises(ValueError):
        pieces(("A", "B"))


def test_accept_minimum_guards():
    p = SplitParams(max_minimum_kcal=150.0)
    assert accept_minimum(-1.0 + 10 / KCAL, -1.0 + 50 / KCAL, -1.0, p) == (True, "ok")
    assert not accept_minimum(-1.0 + 60 / KCAL, -1.0 + 50 / KCAL, -1.0, p)[0]          # above its TS
    assert not accept_minimum(-1.0 + 396 / KCAL, -1.0 + 400 / KCAL, -1.0, p)[0]        # SCF-failure-like end
    assert not accept_minimum(float("nan"), 0.0, -1.0, p)[0]


def test_may_split_limits():
    p = SplitParams(max_depth=2, max_leaves=3)
    assert may_split(0, 1, 1, p)[0]
    assert not may_split(2, 1, 1, p)[0]                  # depth
    assert may_split(0, 2, 1, p)[0] and not may_split(0, 3, 1, p)[0]   # 3 steps + 1 > 3


def test_band_split_points_dedupes_species_runs():
    assert band_split_points(["a", "x", "x", "b", "y", None], "a", "b") == [1, 4]
    assert band_split_points(["a", "b"], "a", "b") == []


def test_shortcut_side():
    assert shortcut_side(("A", "ahead")) == "forward"
    assert shortcut_side(("behind", "B")) == "backward"
    assert shortcut_side(("A", "behind")) is None
    assert shortcut_side(("A", "B")) is None and shortcut_side(None) is None


def test_apply_shortcuts():
    # route R-Y (shortcut: R->X found instead), Y-X, X-P: the Y-X leaf is bypassed
    keep, applied = apply_shortcuts(["R", "Y", "X"], ["X", "X", "P"], ["forward", None, None])
    assert keep == [0, 2] and applied == [(0, True)]
    # a forward shortcut straight to the route's end drops everything after it
    keep, _ = apply_shortcuts(["R", "Y"], ["P", "P"], ["forward", None])
    assert keep == [0]
    # backward: R-X, X-Y, (shortcut X->P found for piece Y-P): the X-Y leaf is bypassed
    keep, applied = apply_shortcuts(["R", "X", "X"], ["X", "Y", "P"], [None, None, "backward"])
    assert keep == [0, 2] and applied == [(2, True)]
    # a forward shortcut to a minimum that lies behind it does not apply
    keep, applied = apply_shortcuts(["R", "X", "Y"], ["X", "Y", "X"], [None, None, "forward"])
    assert keep == [0, 1, 2] and applied == [(2, False)]


def test_interior_minima_need_a_maximum_on_each_side():
    kcal = lambda *e: [x / KCAL for x in e]
    assert interior_minima(kcal(0, 10, 4, 12, 1)) == [2]
    assert interior_minima(kcal(0, 10, 9.8, 12, 1)) == []            # a 0.2 kcal/mol dip is not a minimum
    assert interior_minima(kcal(0, 5, 10, 5, 1)) == []
    assert interior_minima(kcal(0, 3, 10, 1)) == []                  # too short to hold one


def test_the_rules_module_needs_only_numpy():
    import ast
    import mepd.split_rules as m

    imported = {n.module if isinstance(n, ast.ImportFrom) else a.name for n in ast.walk(ast.parse(open(m.__file__).read()))
                if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    assert imported <= {"__future__", "dataclasses", "numpy"}
