"""The IRC-driven path search's driver (mepd/splitter.py: split_route) on a model surface, without an engine:
1-D, E(x) = h(x) (1 - cos 2 pi x) / 2 with minima at the integers. A step is a straight string of images, a
Newton search for the transition state from its highest image, and a steepest descent either side."""
import json

import numpy as np
import pytest

from mepd.irc_step import StepResult, verdict_if_ends_accepted
from mepd.split_rules import SplitParams, interior_minima
from mepd.splitter import split_route

KCAL = 627.509474


def S(x):
    return {"symbols": ["H"], "geometry": [[float(x), 0.0, 0.0]], "charge": 0, "multiplicity": 2}


def X(s):
    return s["geometry"][0][0]


def same(a, b):
    return round(X(a)) == round(X(b))


class Model:
    def __init__(self, h=lambda x: 1.0 + 0.5 * x, shift=lambda x: 0.0, n_images=4, bad_ts=0, soft_end=None, stuck=()):
        self.h, self.shift, self.n, self.bad_ts, self.soft_end, self.stuck = h, shift, n_images, bad_ts, soft_end, stuck
        self.calls = []

    def E(self, x):
        return float(self.h(x) * (1 - np.cos(2 * np.pi * x)) / 2 + self.shift(x))

    def dE(self, x, d=1e-6):
        return (self.E(x + d) - self.E(x - d)) / (2 * d)

    def descend(self, x):
        for _ in range(20000):
            g = self.dE(x)
            if abs(g) < 1e-8:
                break
            x -= 0.002 * g
        return x

    def step(self, a, b, band_split):
        self.calls.append((round(X(a)), round(X(b)), band_split))
        xs = np.linspace(X(a), X(b), self.n)
        E = [self.E(x) for x in xs]
        out = {"path": {"structures": [S(x) for x in xs], "energies": E}, "band_split": band_split}
        label = lambda s: "A" if same(s, a) else "B" if same(s, b) else "new"
        if band_split:
            mins, seen = [], round(X(a))
            for i in interior_minima(E):
                m = self.descend(xs[i])
                if round(m) not in (round(X(a)), round(X(b)), seen):
                    mins.append({"image": i, "structure": S(m), "energy": self.E(m)})
                    seen = round(m)
            if mins:
                return StepResult(verdict="band_minima", band_minima=mins, **out)
        if len([c for c in self.calls if not c[2] or True]) <= self.bad_ts:
            return StepResult(verdict="failed", stage="ts", reason="RuntimeError: the optimizer failed", **out)
        x = xs[1 + int(np.argmax(E[1:-1]))]
        for _ in range(50):
            x -= self.dE(x) / ((self.dE(x + 1e-4) - self.dE(x - 1e-4)) / 2e-4)
        if (round(X(a)), round(X(b))) in self.stuck:           # a transition state of another motion at A
            ends = [X(a) - 0.01, X(a) + 0.01]
        else:
            ends = [self.descend(x - 0.05), self.descend(x + 0.05)]
        recs = [{"structure": S(e), "energy": self.E(e), "minimized": True, "frequency_check": True, "lowest_cm": [50.0],
                 "label": label(S(e)), "problem": None} for e in ends]
        out["ts"] = {"structure": S(x), "energy": self.E(x), "converged": True, "n_imaginary": 1,
                     "imaginary_cm": [-500.0], "lowest_cm": [-500.0]}
        out["irc"] = {"path": {"structures": [S(x - 0.05), S(x), S(x + 0.05)],
                               "energies": [self.E(x - 0.05), self.E(x), self.E(x + 0.05)]},
                      "converged": True, "ts_index": 1, "ends": recs, "ends_same_molecule": same(S(ends[0]), S(ends[1]))}
        if self.soft_end is not None and round(ends[1]) == self.soft_end:
            recs[1].update(frequency_check=False, problem="WrongStationaryPointError: a soft mode", lowest_cm=[-25.0])
            return StepResult(verdict="failed", stage="ends", reason="the IRC's last end: a soft mode", **out)
        labels = sorted(r["label"] for r in recs)
        verdict = ("elementary" if labels == ["A", "B"] else
                   "split" if "new" in labels and not (labels == ["new", "new"] and out["irc"]["ends_same_molecule"])
                   else "unconnected")
        return StepResult(verdict=verdict, **out)


def route(m, x0=0.0, x1=2.0, p=SplitParams(), **kw):
    root, info = split_route(S(x0), S(x1), step=m.step, same=same, e_floor=min(m.E(x0), m.E(x1)), params=p, **kw)
    steps = [(round(X(lf.step[0])), round(X(lf.step[1]))) for lf in root.leaves if lf.step]
    return steps, root, info


def test_two_step_route_keeps_the_first_transition_state_and_searches_the_rest():
    m = Model()        # barriers at 0.5 and 1.5; the 4-image string rises to x = 4/3 and hides the minimum at 1
    steps, root, info = route(m)
    assert steps == [(1, 2), (0, 1)] or steps == [(0, 1), (1, 2)]
    assert sorted(steps) == [(0, 1), (1, 2)] and info["step_calls"] == 2
    kept = [n for n in root.nodes if n.kept]
    assert len(kept) == 1 and kept[0].result is root.result and kept[0].info["kept_from"] == root.index
    assert [n.index for n in root.nodes] == [0, 1, 2]              # numbered depth-first, in path order
    # the kept step and the remaining piece share the IRC's own minimized end
    todo = next(n for n in root.children if not n.kept)
    assert kept[0].step[0] is todo.end or kept[0].step[1] is todo.start


def test_single_step_is_one_leaf_with_one_step_call():
    steps, root, info = route(Model(), 0.0, 1.0)
    assert steps == [(0, 1)] and not root.children and info["step_calls"] == 1 and root.info["decision"] == "leaf"


def test_three_steps_and_the_limits_keep_the_verified_transition_state():
    h = lambda x: 1.0 + 0.3 * (x - 1.4) ** 2
    steps, root, info = route(Model(h=h, n_images=5), 0.0, 3.0)
    assert sorted(steps) == [(0, 1), (1, 2), (2, 3)] and root.info["decision"] == "split2"
    # leaf limit: the middle split would make 3 steps > 2. The verified middle step stays a leaf between its own
    # ends; the two pieces either side are not searched and say why
    steps, root, info = route(Model(h=h, n_images=5), 0.0, 3.0, SplitParams(max_leaves=2))
    assert steps == [(1, 2)] and info["step_calls"] == 1
    assert [c.status for c in root.children] == ["leaf_limit", "", "leaf_limit"] and root.children[1].kept
    steps, root, _ = route(Model(), 0.0, 2.0, SplitParams(max_depth=0))
    assert len(steps) == 1 and [c.status for c in root.children if not c.kept] == ["depth_limit"]


def test_ends_of_one_molecule_need_no_step():
    m = Model()
    _, root, info = route(m, 0.0, 0.02)
    assert root.status == "identical_endpoints" and info["step_calls"] == 0 and m.calls == []


def test_a_minimum_far_above_the_floor_is_not_searched_from_but_its_step_is_kept():
    m = Model(h=lambda x: 400 / KCAL, shift=lambda x: 200 / KCAL * np.exp(-((x - 1) / 0.6) ** 2))
    steps, root, _ = route(m)
    assert len(steps) == 1 and [c.status for c in root.children if not c.kept] == ["minimum_rejected"]
    assert "above the floor" in root.info["refused"]


def test_a_failed_transition_state_ends_the_piece_with_its_reason_and_no_second_try():
    m = Model(bad_ts=1)
    steps, root, info = route(m, 0.0, 1.0)
    assert steps == [] and root.status == "failed" and root.result.stage == "ts" and info["step_calls"] == 1


def test_an_unconnected_transition_state_is_kept_on_its_piece():
    m = Model(stuck=[(0, 1)])
    steps, root, info = route(m, 0.0, 1.0)
    assert steps == [] and root.status == "unconnected" and root.result.ts is not None
    assert root.info["labels"] == ["A", "A"] and info["step_calls"] == 1


def test_a_failing_end_check_fails_the_step_and_records_what_it_would_have_been():
    m = Model(soft_end=1)
    steps, root, _ = route(m, 0.0, 1.0)
    assert steps == [] and root.status == "failed" and root.result.stage == "ends"
    assert root.result.irc["ends"][1]["frequency_check"] is False and root.result.labels == ("A", "B")
    assert verdict_if_ends_accepted(root.result) == "elementary"


def test_string_minimum_splits_before_any_transition_state_only_where_a_split_is_allowed():
    m = Model(n_images=11)                     # an 11-image string holds an image at x = 1
    steps, root, info = route(m)
    assert sorted(steps) == [(0, 1), (1, 2)] and root.info["split"] == "minima" and root.result.verdict == "band_minima"
    assert m.calls == [(0, 2, True), (0, 1, True), (1, 2, True)]
    # no room to split: the driver says so before the call, and the step goes straight to the transition state
    m = Model(n_images=11)
    route(m, p=SplitParams(max_depth=0))
    assert m.calls == [(0, 2, False)]


def test_a_refused_string_split_is_a_second_step_call_and_counts_as_one():
    # two string minima (x = 1, 2) but room for one more step only: refused, then the step without band_split
    m = Model(h=lambda x: 1.0, n_images=16)
    started = []
    steps, root, info = route(m, 0.0, 3.0, SplitParams(max_leaves=2), started=lambda: started.append(1))
    assert m.calls[:2] == [(0, 3, True), (0, 3, False)] and len(started) == info["step_calls"]
    assert {"event": "band_split_refused", "piece": 0, "why": "leaf limit 2"} in info["events"]


def test_budget_is_asked_before_every_step_and_ends_the_route_there():
    m, n = Model(h=lambda x: 1.0 + 0.3 * (x - 1.4) ** 2, n_images=5), []
    steps, root, info = route(m, 0.0, 3.0, over=lambda: "path_search_budget" if len(m.calls) >= 1 else None,
                              started=lambda: n.append(1))
    assert info["step_calls"] == 1 and len(n) == 1 and steps == [(1, 2)]
    assert [c.status for c in root.children if not c.kept] == ["path_search_budget", "path_search_budget"]
    steps, root, info = route(Model(), over=lambda: "stopped")
    assert root.status == "stopped" and root.result is None and info["step_calls"] == 0


def test_direct_only_does_not_run_a_piece_between_two_other_molecules():
    m = Model(h=lambda x: 1.0 + 0.3 * (x - 1.4) ** 2, n_images=16)       # string minima at 1 and 2
    on_target = lambda a, b: any(round(X(s)) in (0, 3) for s in (a, b))
    steps, root, info = route(m, 0.0, 3.0, on_target=on_target)
    assert sorted(steps) == [(0, 1), (2, 3)] and len(root.rejected) == 1
    assert (1, 2, True) not in m.calls and (1, 2, False) not in m.calls


def test_a_shortcut_is_kept_and_the_step_it_bypasses_stays_in_the_tree():
    # route 0 -> 1 -> 2 by a string minimum at 1; the piece (1, 2) then finds the transition state 0 <-> 2?
    # Here: piece (0, 1)'s transition state leads from 0 to 2 (ahead of the piece): a forward shortcut.
    class Short(Model):
        def step(self, a, b, band_split):
            res = super().step(a, b, band_split)
            if (round(X(a)), round(X(b))) == (0, 1) and res.verdict == "elementary":
                ends = [dict(e) for e in res.irc["ends"]]
                far = next(e for e in ends if e["label"] == "B")
                far.update(structure=S(2.0), energy=self.E(2.0), label="new")
                return StepResult(verdict="split", path=res.path, ts=res.ts, irc={**res.irc, "ends": ends,
                                                                                    "ends_same_molecule": False})
            return res

    m = Short(n_images=11)
    steps, root, info = route(m)
    first, second = root.children
    assert first.info["shortcut"] == "forward" and first.info["shortcut_applies"] is True
    assert (round(X(first.step[0])), round(X(first.step[1]))) == (0, 2)
    assert second.step is not None and second.info.get("bypassed_by_shortcut") is True      # still a leaf


def test_step_result_goes_through_json_and_back():
    res = Model().step(S(0.0), S(2.0), False)
    again = StepResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert again == res and again.labels == res.labels
    with pytest.raises(Exception):
        res.verdict = "elementary"          # frozen
