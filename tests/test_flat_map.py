"""The map (mepd/web/flat_map.py): one spot per species, the channels found between them."""
from pathlib import Path

import numpy as np

from mepd.web.flat_map import flat_map

HCN = "3\n\nH 0.0 0.0 -1.064\nC 0.0 0.0 0.0\nN 0.0 0.0 1.156\n"
HNC = "3\n\nH 0.0 0.0 2.150\nC 0.0 0.0 0.0\nN 0.0 0.0 1.170\n"
TS = "3\n\nH 1.10 0.0 0.60\nC 0.0 0.0 0.0\nN 0.0 0.0 1.190\n"


def _run(tmp: Path) -> dict:
    (tmp / "output" / "conformers").mkdir(parents=True)
    out = tmp / "output"
    (out / "ts").mkdir()
    (out / "conformers" / "start.xyz").write_text(HCN)
    (out / "conformers" / "start.energies").write_text("-93.40\n")
    (out / "conformers" / "end.xyz").write_text(HNC)
    (out / "conformers" / "end.energies").write_text("-93.38\n")
    for k in (0, 1):      # two searches that end in the same TS: one channel, counted twice
        (out / "ts" / f"ts_pair_0_{k + 1}_leaf_0_irc.xyz").write_text(HCN + TS + HNC)
        (out / "ts" / f"ts_pair_0_{k + 1}_leaf_0_irc.energies").write_text("-93.40\n-93.32\n-93.38\n")
    return {"id": "j_x", "out": str(out), "live": False, "targets": []}


def test_one_spot_per_species_and_one_channel_per_distinct_ts(tmp_path):
    (isl,) = flat_map([_run(tmp_path)])["islands"]
    assert len(isl["nodes"]) == 2 and all(n["known"] for n in isl["nodes"])
    (link,) = isl["links"]
    (chan,) = link["channels"]
    assert chan["searches"] == 2
    assert chan["barrier"] == round(0.08 * 627.5094740631, 2)      # above the lowest conformer of the species it started from
    assert max(chan["profile"]) == chan["barrier"]
    a, b = isl["nodes"]
    assert np.hypot(a["x"] - b["x"], a["y"] - b["y"]) > 5.0


def test_a_molecule_is_on_the_map_before_any_search_and_names_its_species(tmp_path):
    mol = {"id": "s_1", "name": "Hydrogen cyanide", "xyz": HCN, "energy": -93.40, "smiles": "C#N", "role": "minimum"}
    alone = flat_map([], [mol])
    assert [(n["name"], n["conformers"]) for i in alone["islands"] for n in i["nodes"]] == [("Hydrogen cyanide", 1)]
    (isl,) = flat_map([_run(tmp_path)], [mol])["islands"]
    assert sorted((n["name"], n["sid"]) for n in isl["nodes"]) == [("", ""), ("Hydrogen cyanide", "s_1")]


def test_a_folder_without_a_search_is_no_island(tmp_path):
    assert flat_map([{"id": "j_y", "out": str(tmp_path), "live": False}]) == {"islands": []}


def test_side_products_are_counted_not_shown_and_a_route_is(tmp_path):
    from mepd.web.flat_map import _lowest_route

    assert _lowest_route({("a", "x"): 1.0, ("x", "b"): 2.0, ("a", "y"): 0.5, ("y", "b"): 3.0}, "a", "b") == ["a", "x", "b"]
    assert _lowest_route({("a", "x"): 1.0}, "a", "b") == []
    (isl,) = flat_map([_run(tmp_path)])["islands"]
    assert isl["hidden"] == 0 and isl["side"] == 0 and isl["nothing"] == []


def test_a_reaction_found_in_steps_is_a_route_on_one_baseline(tmp_path):
    # asked: HCN -> HNC; found: HCN -> a third species -> HNC, and nothing between the two directly
    out = tmp_path / "output"
    (out / "conformers").mkdir(parents=True)
    (out / "ts").mkdir()
    ring = "3\n\nH 0.0 0.0 3.6\nC 0.0 0.0 0.0\nN 0.0 0.0 1.170\n"      # the hydrogen off both: a third species
    (out / "conformers" / "start.xyz").write_text(HCN)
    (out / "conformers" / "start.energies").write_text("-93.40\n")
    (out / "conformers" / "end.xyz").write_text(HNC)
    (out / "conformers" / "end.energies").write_text("-93.38\n")
    (out / "ts" / "ts_pair_0_1_leaf_0_irc.xyz").write_text(HCN + TS + ring)
    (out / "ts" / "ts_pair_0_1_leaf_0_irc.energies").write_text("-93.40\n-93.30\n-93.36\n")
    (out / "ts" / "ts_pair_0_1_leaf_1_irc.xyz").write_text(ring + TS.replace("1.10", "0.40") + HNC)
    (out / "ts" / "ts_pair_0_1_leaf_1_irc.energies").write_text("-93.36\n-93.33\n-93.38\n")
    mols = [{"id": "s_1", "name": "Hydrogen cyanide", "xyz": HCN, "energy": -93.40, "role": "minimum"},
            {"id": "s_2", "name": "Hydrogen isocyanide", "xyz": HNC, "energy": -93.38, "role": "minimum"}]
    (isl,) = flat_map([{"id": "j_r", "out": str(out), "live": False, "targets": ["s_1", "s_2"]}], mols)["islands"]
    assert len(isl["nodes"]) == 3 and len(isl["links"]) == 2 and isl["nothing"] == []
    (way,) = isl["routes"]
    via = [n for n in isl["nodes"] if n["via"]]
    assert len(way) == 3 and len(via) == 1 and isl["nodes"][way[1]] is via[0]
    assert len({n["y"] for n in isl["nodes"]}) == 1      # one row: every barrier stands on one baseline
    xs = [isl["nodes"][k]["x"] for k in way]
    assert xs == sorted(xs) or xs == sorted(xs, reverse=True)      # in the route's order
    # every step is read in the route's direction, whichever way its path was found
    for link in isl["links"]:
        (chan,) = link["channels"]
        assert way.index(chan["from"]) == min(way.index(link["a"]), way.index(link["b"])) and not link["extra"]


def test_reactions_of_one_formula_come_apart_and_keep_their_indices():
    from mepd.web.flat_map import _apart

    node = lambda k, x, y, run=False: {"id": k, "x": x, "y": y, "running": run}      # noqa: E731
    link = lambda a, b: {"a": a, "b": b, "extra": False, "channels": [{"from": a}]}      # noqa: E731
    isl = {"formula": "X", "nodes": [node(0, -6, 0), node(1, 6, 0), node(2, -6, -30), node(3, 6, -30), node(4, 0, -60), node(5, 0, -90)],
           "links": [link(0, 1), link(3, 2)], "routes": [], "hidden": 2, "side": 2, "searching": 0, "waiting": 0, "checking": False,
           "nothing": [], "asked": [[0, 1], [3, 2]], "live": []}
    one, two, lone = _apart(isl, [[0, 1], [2, 3], [4], [5]])
    assert [len(p["nodes"]) for p in (one, two, lone)] == [2, 2, 2] and (one["side"], two["side"]) == (2, 0)
    assert (two["links"][0]["a"], two["links"][0]["b"], two["links"][0]["channels"][0]["from"]) == (0, 1, 0) and two["asked"] == [[0, 1]]
    assert max(n["y"] for n in lone["nodes"]) == 0 and min(n["y"] for n in lone["nodes"]) == -30
    # a pair being searched between two reactions is a row of its own, with both molecules
    parts = _apart({**isl, "asked": isl["asked"] + [[1, 2]], "live": [[1, 2]]}, [[0, 1], [2, 3], [4], [5]])
    assert [len(p["nodes"]) for p in parts] == [2, 2, 2, 2] and parts[2]["live"] == [[0, 1]] and parts[0]["live"] == []


def test_one_reactant_asked_about_two_products_is_two_rows(tmp_path):
    # asked: HCN -> HNC and HCN -> a third species
    far = "3\n\nH 0.0 0.0 3.6\nC 0.0 0.0 0.0\nN 0.0 0.0 1.170\n"
    mols = [{"id": f"s_{k}", "name": n, "xyz": x, "energy": e, "role": "minimum"}
            for k, (n, x, e) in enumerate([("A", HCN, -93.40), ("B", HNC, -93.38), ("C", far, -93.36)])]
    runs = []
    for k, (end, e) in enumerate([(HNC, "-93.38"), (far, "-93.36")]):
        out = tmp_path / f"r{k}" / "output"
        (out / "conformers").mkdir(parents=True)
        (out / "ts").mkdir()
        (out / "conformers" / "start.xyz").write_text(HCN)
        (out / "conformers" / "start.energies").write_text("-93.40\n")
        (out / "conformers" / "end.xyz").write_text(end)
        (out / "conformers" / "end.energies").write_text(e + "\n")
        (out / "ts" / "ts_pair_0_1_leaf_0_irc.xyz").write_text(HCN + TS.replace("1.10", f"{1.10 - 0.5 * k:.2f}") + end)
        (out / "ts" / "ts_pair_0_1_leaf_0_irc.energies").write_text(f"-93.40\n-93.3{k}\n{e}\n")
        runs.append({"id": f"j_{k}", "out": str(out), "live": False, "targets": ["s_0", f"s_{k + 1}"]})
    one, two = flat_map(runs, mols)["islands"]      # one row each; A stands in both
    assert [[n["name"] for n in i["nodes"]] for i in (one, two)] == [["A", "B"], ["A", "C"]]
    assert all(len(i["links"]) == 1 and i["links"][0]["channels"][0]["from"] == 0 and i["asked"] == [[0, 1]] for i in (one, two))


def test_ghost_runs_reactant_to_product_and_lands_on_both(tmp_path):
    """The travelling molecule's frames: in the asked direction, the first laid on the reactant as the map
    draws it and the last on the product, however the path's own file is turned."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from mepd.web.flat_map import ghost

    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 3))
    B = A + rng.normal(scale=0.4, size=(5, 3))
    sym = ["C", "C", "O", "H", "H"]
    block = lambda X: f"{len(X)}\n\n" + "\n".join(f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, (x, y, z) in zip(sym, X)) + "\n"      # noqa: E731
    fp = tmp_path / "p_irc.xyz"
    fp.write_text("".join(block(A + (B - A) * t) for t in np.linspace(0, 1, 9)))
    turn = Rotation.from_euler("xyz", [40, -70, 15], degrees=True)
    a, b = block(turn.apply(A - A.mean(0))), block((turn * turn).apply(B - B.mean(0)) + 3.0)
    for rev, first, last in ((False, a, b), (True, b, a)):
        g = ghost(fp, rev, first, last, n=24)
        want = lambda x: (lambda X: X - X.mean(0))(np.array([[float(v) for v in r.split()[1:]] for r in x.strip().splitlines()[2:]]))      # noqa: E731
        F = np.array(g["frames"])
        assert g["symbols"] == sym and F.shape == (24, 5, 3)
        assert np.abs(F[0] - want(first)).max() < 2e-3 and np.abs(F[-1] - want(last)).max() < 2e-3
    assert np.abs(np.array(ghost(fp, False, "", "", n=9)["frames"])[4] - ((A + B) / 2 - ((A + B) / 2).mean(0))).max() < 2e-3
