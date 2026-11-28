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


def test_leads_are_species_reached_below_the_best_route_and_not_yet_searched_onward(tmp_path):
    r = Rounds(tmp_path)
    r.state = {"edges": [_e("R", "P", 0.010), _e("R", "X", 0.002, "offtarget"), _e("R", "Y", 0.012, "offtarget"),
                         _e("R", "Z", 0.0005, "offtarget")],
               "reactant": "R", "product": "P", "searched_onward": ["R", "P", "Z"]}
    b, peak = r.best()
    assert peak == 0.010
    # X (reached at 0.002) leads; Y (only over 0.012, above the route) can't be on a lower route; Z was searched.
    assert [k for _, k in r.leads(b, peak)] == ["X"]
    # With no route to the product yet, everything reached and not searched is a lead.
    r.state["edges"] = r.state["edges"][1:]
    b, peak = r.best()
    assert peak == math.inf and [k for _, k in r.leads(b, peak)] == ["X", "Y"]


def test_a_round_repeats_the_first_runs_settings_but_not_its_ends_output_or_rounds():
    argv = ["/x/mepd/cli.py", "channels", "--start", "a.xyz", "--end", "b.xyz", "--method", "minmax",
            "--minmax-explore", "5", "--charge", "-1", "--multiplicity", "1", "--minmax-rounds", "4",
            "--minmax-patience", "2", "--workers", "4", "--output", "out", "-i", "p.toml", "--no-minimize-ends",
            "--start-pool", "s.xyz"]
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
    ChannelsOptions(method="minmax", atom_mapping=True, minmax_rounds=2).validate()


def test_the_web_runs_rounds_after_minmax_and_sample_more_continues_them(tmp_path):
    from mepd.web.operations import ChannelsMoreParams, ChannelsParams, _build_channels_more, generic_flags

    flags = generic_flags(ChannelsParams(search="minmax"))
    assert flags[flags.index("--minmax-rounds") + 1] == "4"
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
