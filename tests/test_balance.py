"""Balancing a reaction by its atoms (mepd/web/compose.py)."""
from mepd.web.compose import BALANCERS, balance_atoms

ACETIC = {"C": 2, "H": 4, "O": 2}
ETHANOL = {"C": 2, "H": 6, "O": 1}
ESTER = {"C": 4, "H": 8, "O": 2}


def name(found):
    return [(side, BALANCERS[b][0], n) for side, b, n in found["add"]]


def test_a_missing_small_molecule_is_added_on_the_side_that_lacks_it():
    got = balance_atoms([("a", ACETIC, 0, 1), ("e", ETHANOL, 0, 1)], [("x", ESTER, 0, 1)])
    assert got["reactants"] == {"a": 1, "e": 1} and got["products"] == {"x": 1} and name(got) == [("P", "Water", 1)]
    back = balance_atoms([("x", ESTER, 0, 1)], [("a", ACETIC, 0, 1), ("e", ETHANOL, 0, 1)])
    assert name(back) == [("R", "Water", 1)]


def test_counts_alone_when_they_are_enough_and_never_fewer_than_given():
    h2, o2, water = {"H": 2}, {"O": 2}, {"H": 2, "O": 1}
    got = balance_atoms([("h", h2, 0, 1), ("o", o2, 0, 1)], [("w", water, 0, 1)])
    assert got == {"reactants": {"h": 2, "o": 1}, "products": {"w": 2}, "add": []}
    more = balance_atoms([("h", h2, 0, 4), ("o", o2, 0, 1)], [("w", water, 0, 1)])
    assert more == {"reactants": {"h": 4, "o": 2}, "products": {"w": 4}, "add": []}


def test_balanced_already_is_left_alone_and_the_impossible_says_so():
    same = balance_atoms([("a", ACETIC, 0, 1)], [("b", ACETIC, 0, 1)])
    assert same == {"reactants": {"a": 1}, "products": {"b": 1}, "add": []}
    assert balance_atoms([("a", {"C": 1, "H": 4}, 0, 1)], [("b", {"Si": 1, "H": 4}, 0, 1)]) is None
    assert balance_atoms([("a", ACETIC, 0, 1)], [("b", ACETIC, -1, 1)]) is None      # the charges differ
