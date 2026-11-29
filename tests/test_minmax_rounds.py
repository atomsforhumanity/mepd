"""MINMAX rounds (mepd.minmax_rounds): the bottleneck route over everything found, leads below it, what a round
repeats of the first run, and how mepd web continues and shows them."""
from __future__ import annotations

import json
import math

from mepd.minmax_rounds import Rounds, bottleneck, path_to, round_args


def _e(a, b, ts, kind="route"):
    return {"keys": [a, b], "ts_e": ts, "kind": kind}


def test_the_best_route_is_the_one_whose_highest_ts_is_lowest():
    # R -> P directly at 10, or R -> I (4) -> P (6): the two-step route's highest TS is lower.
    edges = [_e("R", "P", 10.0), _e("R", "I", 4.0), _e("I", "P", 6.0), _e("I", "X", 3.0, "offtarget")]
    b = bottleneck(edges, "R")
    assert b["P"][0] == 6.0 and [i for i, _, _ in path_to(b, "P")] == [1, 2]
    assert b["X"][0] == 4.0                      # reached over R -> I's 4, not its own 3
    assert path_to(b, "nowhere") == []


def _rounds(tmp_path, edges, completion="linear", searched=(), reactant="R", product="P"):
    r = Rounds(tmp_path)
    r.state = {"edges": edges, "reactant": reactant, "product": product, "completion": completion,
               "searched_pairs": [sorted(x) for x in searched], "pairs_followed": [sorted((reactant, product))],
               "floor": 0.0, "reactant_label": reactant, "product_label": product, "reactant_xyz": f"xyz {reactant}",
               "product_xyz": f"xyz {product}"}
    return r


def _pairs(r, peak):
    return [(c["a"], c["b"]) for c in r.candidates(peak)]


def test_completion_pairs_are_those_a_lower_route_could_go_through(tmp_path):
    # R -> P at 10. X: an off-target exit at 2. Y: only over 12, above the route. Q reaches P at 3 (an off-target
    # exit of the product). Z: reached at 0.5, but (Z, P) was searched already.
    edges = [_e("R", "P", 0.010), _e("R", "X", 0.002, "offtarget"), _e("R", "Y", 0.012, "offtarget"),
             _e("Q", "P", 0.003, "offtarget"), _e("R", "Z", 0.0005, "offtarget")]
    r = _rounds(tmp_path, edges, searched=[("Z", "P")])
    b, peak = r.best()
    assert peak == 0.010
    # Linear: each species with the product (X) and with the reactant (Q, the mirror), lowest bound first.
    assert _pairs(r, peak) == [("X", "P"), ("R", "Q")]
    assert [c["bound"] for c in r.candidates(peak)] == [0.002, 0.003]
    # All-to-all also pairs two species neither of which is an end, each searched from its reactant side.
    r.state["completion"] = "all-to-all"
    assert _pairs(r, peak) == [("X", "P"), ("R", "Q"), ("X", "Q"), ("Z", "Q")]
    # With no route to the product yet, any pair with a finite bound is worth a search (Y too).
    r = _rounds(tmp_path, edges[1:])
    b, peak = r.best()
    assert peak == math.inf and _pairs(r, peak) == [("Z", "P"), ("X", "P"), ("R", "Q"), ("Y", "P")]


class _Species:
    def __init__(self, key):
        self.key = key


def _fake_tree(monkeypatch, folder, pieces):
    """A MINMAX tree whose node_i.xyz holds just the species names of its piece's two ends."""
    import mepd.minmax_rounds as mr

    tree = folder / "pairs" / "pair_minmax" / "tree"
    tree.mkdir(parents=True)
    (tree / "tree.json").write_text(json.dumps({"nodes": [{"index": i} for i in range(len(pieces))]}))
    for i, (a, z) in enumerate(pieces):
        (tree / f"node_{i}.xyz").write_text(f"{a} {z}")
    monkeypatch.setattr(mr, "_frames", lambda path, charge, mult: [_Species(x) for x in path.read_text().split()])
    monkeypatch.setattr(mr, "species_key", lambda node: node.key)


def test_a_piece_that_split_again_leaves_its_intermediate_unsearched_to_the_product(tmp_path, monkeypatch):
    # Jan, 2026-11-28: A -> B splits at C (A -> C, C -> B), then A -> C splits at D (A -> D, D -> C). D -> B was
    # never searched: it is the pair to complete. C sits past the highest step (D -> C), and (A, C) was searched.
    from mepd.minmax_rounds import searched_pairs

    _fake_tree(monkeypatch, tmp_path, [("A", "B"), ("A", "C"), ("C", "B"), ("A", "D"), ("D", "C")])
    done = searched_pairs(tmp_path, 0, 1)
    assert done == {("A", "B"), ("A", "C"), ("B", "C"), ("A", "D"), ("C", "D")}
    edges = [_e("A", "D", 0.001), _e("D", "C", 0.009), _e("C", "B", 0.004)]
    for mode in ("linear", "all-to-all"):
        r = _rounds(tmp_path, edges, mode, done, "A", "B")
        assert _pairs(r, r.best()[1]) == [("D", "B")]


def test_the_mirror_a_late_intermediate_never_searched_from_the_reactant(tmp_path, monkeypatch):
    # A -> B splits at C, then C -> B splits at E; the highest step is the first (A -> C). (A, E) was never searched.
    from mepd.minmax_rounds import searched_pairs

    _fake_tree(monkeypatch, tmp_path, [("A", "B"), ("A", "C"), ("C", "B"), ("C", "E"), ("E", "B")])
    edges = [_e("A", "C", 0.009), _e("C", "E", 0.002), _e("E", "B", 0.003)]
    r = _rounds(tmp_path, edges, "linear", searched_pairs(tmp_path, 0, 1), "A", "B")
    assert _pairs(r, r.best()[1]) == [("A", "E")]


def test_a_round_searches_the_best_pair_from_its_reactant_side_and_records_it(tmp_path):
    def e(a, b, ts, kind):
        return {**_e(a, b, ts, kind), "labels": [f"{a}!", f"{b}!"], "ends_xyz": [f"xyz {a}", f"xyz {b}"]}

    r = _rounds(tmp_path, [e("R", "P", 0.010, "route"), e("R", "X", 0.002, "offtarget")])
    calls = []
    r._run = lambda sub, a, b, extra: (calls.append((a, b, extra)), (1, 0.0, sub / "out"))[1]
    rec = r.one_round()
    assert calls == [("xyz X", "xyz P", [])]
    assert rec["move"] == "pair" and rec["species"] == "X!" and rec["to"] == "P" and rec["via"] == "off-target exit"
    assert ["P", "X"] in r.state["pairs_followed"] and rec["outcome"] == "the search failed"
    assert r.candidates(r.best()[1]) == []                     # followed: not again


def test_rounds_saved_before_completion_are_recounted_from_their_searches(tmp_path, monkeypatch):
    # The old state counted every route species as searched onward (D included); a lead followed in round 1 was a
    # search from X to the product.
    _fake_tree(monkeypatch, tmp_path, [("A", "B"), ("A", "C"), ("C", "B"), ("A", "D"), ("D", "C")])
    (tmp_path / "rounds" / "round_1").mkdir(parents=True)
    (tmp_path / "rounds" / "round_1" / "start.xyz").write_text("X")
    (tmp_path / "rounds" / "network_rounds.json").write_text(json.dumps({
        "charge": 0, "multiplicity": 1, "reactant": "A", "product": "B", "folders": [str(tmp_path)],
        "searched_onward": ["A", "B", "C", "D", "X"], "records": [{"round": 0, "move": "MINMAX"},
                                                                {"round": 1, "move": "lead"}]}))
    st = Rounds(tmp_path).state
    assert "searched_onward" not in st and st["completion"] == "linear"
    assert st["pairs_followed"] == [["A", "B"], ["B", "X"]]
    assert ["B", "D"] not in st["searched_pairs"] and ["A", "D"] in st["searched_pairs"]


def test_a_round_repeats_the_first_runs_settings_but_not_its_ends_output_or_rounds():
    argv = ["/x/mepd/cli.py", "channels", "--start", "a.xyz", "--end", "b.xyz", "--method", "minmax",
            "--minmax-explore", "5", "--charge", "-1", "--multiplicity", "1", "--minmax-rounds", "4",
            "--minmax-patience", "2", "--minmax-completion", "all-to-all", "--workers", "4", "--output", "out",
            "-i", "p.toml", "--no-minimize-ends", "--start-pool", "s.xyz"]
    assert round_args(argv) == ["--method", "minmax", "--minmax-explore", "5", "--charge", "-1",
                                "--multiplicity", "1", "-i", "p.toml"]


def test_rounds_are_minmax_only():
    import pytest

    from mepd.channel_search import ChannelsOptions
    from mepd.errors import InputsError

    with pytest.raises(InputsError, match="minmax-rounds"):
        ChannelsOptions(method="conformers", minmax_rounds=2).validate()
    with pytest.raises(InputsError, match="patience"):
        ChannelsOptions(method="minmax", atom_mapping=True, minmax_rounds=2, minmax_patience=0).validate()
    with pytest.raises(InputsError, match="minmax-completion"):
        ChannelsOptions(method="conformers", minmax_completion="all-to-all").validate()
    with pytest.raises(InputsError, match="linear or all-to-all"):
        ChannelsOptions(method="minmax", atom_mapping=True, minmax_rounds=2, minmax_completion="star").validate()
    ChannelsOptions(method="minmax", atom_mapping=True, minmax_rounds=2, minmax_completion="all-to-all").validate()


def test_the_web_runs_rounds_after_minmax_and_sample_more_continues_them(tmp_path):
    from mepd.web.operations import ChannelsMoreParams, ChannelsParams, _build_channels_more, generic_flags

    flags = generic_flags(ChannelsParams(search="minmax"))
    assert flags[flags.index("--minmax-rounds") + 1] == "4"
    assert flags[flags.index("--minmax-completion") + 1] == "linear"
    assert "--minmax-rounds" not in generic_flags(ChannelsParams())

    class Ctx:
        source = {"argv": ["channels", "--method", "minmax", "--output", str(tmp_path)], "output_dir": str(tmp_path)}

    argv = _build_channels_more(Ctx(), ChannelsMoreParams(path_searches=2, workers=3))
    assert argv == ["minmax-more", str(tmp_path), "--rounds", "2", "--workers", "3"]


def test_results_list_the_rounds(tmp_path):
    from mepd.web.results import collect_channels

    (tmp_path / "rounds").mkdir()
    (tmp_path / "rounds" / "network_rounds.json").write_text(json.dumps({"records": [
        {"round": 0, "move": "MINMAX", "best_peak_kcal": 24.8},
        {"round": 1, "move": "re-choose", "decision": [str(tmp_path), 1], "alternative": "built_1",
         "score_above_chosen_kcal": 1.1, "lowest_new_ts_kcal": 24.1, "best_peak_before_kcal": 24.8,
         "best_peak_after_kcal": 24.1, "improved": True}]}))
    rows = collect_channels(tmp_path, 0, 1)["minmax_rounds"]
    assert rows[0]["best_after_kcal"] == 24.8 and rows[1]["decision"] == "node 1" and rows[1]["improved"]
