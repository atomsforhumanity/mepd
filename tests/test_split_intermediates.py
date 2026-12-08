"""expand_network(split_intermediates="connected" / "optimistic"): the intermediates where a channel search split are species
at once, and each leg (pair of neighbouring minima) gets its own channel sampling while the barrier bound
reaches it. Stub engine, connector and refiner (no electronic structure)."""
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest

from mepd.discovery.network_expansion import expand_network
from mepd.nodes.nodehelpers import _connectivity_matches

from test_network_expansion import _GraphEngine, _node

KCAL = 627.509
CUT = 1.0   # kcal/mol: one bond lost (+0.63 on the stub surface) is within it, two (+1.25) are not


class _LowConnector:
    """A live connector whose TSs lie `ts_kcal` over the higher end."""
    live = True
    reports_pairs = True

    def __init__(self, ts_kcal=0.2):
        self.ts_kcal, self.calls = ts_kcal, []

    def __call__(self, pairs, nodes, search=False, on_found=None, relevant=None, on_pair_done=None):
        self.calls.append(list(pairs))
        for i, j in pairs:
            ts = nodes[i].copy()
            ts._cached_energy = max(nodes[i].energy, nodes[j].energy) + self.ts_kcal / KCAL
            on_found({"start": nodes[i], "end": nodes[j], "ts": ts, "label": f"{i}-{j}"})
            on_pair_done((i, j))
        return []


def _ts(a, b, kcal):
    ts = a.copy()
    ts._cached_energy = max(a.energy, b.energy) + kcal / KCAL
    return ts


class _Refiner:
    """A `refine` stub: `script(a, b)` -> (direct TS kcal over the higher end or None, [(start, end), ...] pieces
    left at the depth limit). Records which pairs it was asked for (as (a, b) nodes)."""

    def __init__(self, script):
        self.script, self.asked = script, []

    def __call__(self, items):
        out = []
        for a, b, label in items:
            self.asked.append((a, b, label))
            kcal, pieces = self.script(a, b)
            direct = [] if kcal is None else [{"start": a, "end": b, "ts": _ts(a, b, kcal), "label": f"ch_{label}",
                                               "files": {"verified": True}}]
            out.append({"direct": direct, "other": [], "conformers": [],
                        "deferred": [{"start": s.copy(), "end": e.copy(), "file": f"{label}_piece_{k}.xyz"}
                                     for k, (s, e) in enumerate(pieces)]})
        return out

    def asked_for(self, x, y) -> int:
        return sum(1 for a, b, _ in self.asked
                   if (_connectivity_matches(a, x) and _connectivity_matches(b, y))
                   or (_connectivity_matches(a, y) and _connectivity_matches(b, x)))


def _is(n, ref):
    return _connectivity_matches(n, ref)


def _run(refine, mode="optimistic", **kw):
    seed = kw.pop("seed", _node("CO"))
    return expand_network(seed, _GraphEngine(), rounds=1, steer="access", connect=_LowConnector(),
                          access_cutoff_kcal=CUT, max_products=2, refine=refine, kinetics={"threshold": 0.5},
                          split_intermediates=mode, **kw)


def _index(res, ref):
    return next(k for k, s in enumerate(res.species) if _is(s.node, ref))


def test_split_intermediates_register_at_once_and_each_leg_gets_its_own_sampling():
    seed, inter = _node("CO"), _node("[CH3].[OH]")      # the intermediate: +0.63 kcal/mol, within the cutoff

    def script(a, b):
        if _is(a, seed) and not _is(b, inter):          # a seed step: its search split at `inter`
            return 0.2, [(a, inter), (inter, b)]
        return 0.2, []                                  # a leg: one direct step
    refine = _Refiner(script)
    res = _run(refine, seed=seed)
    k = _index(res, inter)
    assert res.species[k].found_by["source"] == "split"
    ob = res.rounds[0]["obligations"]
    assert ob["opened"] >= 2 and ob["open"] == 0 and k in ob["species_from_splits"]
    legs = [r for r in ob["list"] if k in (r["a"], r["b"])]
    assert legs and all(r["status"] == "connected" for r in legs)
    assert refine.asked_for(seed, inter) == 1                   # the leg seed -> intermediate, once
    onward = [r for r in legs if 0 not in (r["a"], r["b"])]
    assert onward                                               # the intermediate's onward leg ...
    other = onward[0]["b"] if onward[0]["a"] == k else onward[0]["a"]
    assert refine.asked_for(inter, res.species[other].node) == 1   # ... has its own sampling, once
    assert any({st.a, st.b} == {0, k} for st in res.steps)      # a node of the network with its own step
    assert any(log.get("leg") for log in res.channels_log)


def test_default_leaves_an_unpopulated_intermediates_onward_leg_unsampled():
    """The same network at 5 K, where the kinetics leave the intermediate and the product empty: by default the
    piece between them is iced and never sampled; with "connected" it is once the first leg is verified, populated
    or not."""
    inter = _node("[CH3].[OH]")

    def script(a, b):
        if _is(a, seed) and not _is(b, inter):
            return 0.2, [(a, inter), (inter, b)]
        return 0.2, []

    def onward(refine):     # samplings of the intermediate with anything but the seed
        return sum(1 for a, b, _ in refine.asked if (_is(a, inter) and not _is(b, seed))
                   or (_is(b, inter) and not _is(a, seed)))
    cold = {"threshold": 0.01, "temperature": 5.0, "time_s": 1e-3}
    seed = _node("CO")
    by_default = _Refiner(script)
    res = expand_network(seed, _GraphEngine(), rounds=1, steer="access", connect=_LowConnector(),
                         access_cutoff_kcal=CUT, max_products=2, refine=by_default, kinetics=cold)
    assert onward(by_default) == 0
    assert any(d["iced"] for d in res.rounds[0]["deferred"])
    assert "obligations" not in res.rounds[0]
    assert all(getattr(s, "found_by", None) is None for s in res.species)
    seed = _node("CO")
    for mode in ("connected", "optimistic"):
        seed = _node("CO")
        gated = _Refiner(script)
        expand_network(seed, _GraphEngine(), rounds=1, steer="access", connect=_LowConnector(),
                       access_cutoff_kcal=CUT, max_products=2, refine=gated, kinetics=cold, split_intermediates=mode)
        assert onward(gated) == 1, mode


def test_a_leg_whose_far_end_lies_above_the_cutoff_is_registered_but_not_sampled():
    seed, high = _node("CO"), _node("[CH2].[OH].[H]")    # two bonds lost: +1.25 kcal/mol, above the cutoff

    def script(a, b):
        if _is(a, seed) and not _is(b, high):
            return 0.2, [(a, high)]
        return 0.2, []
    refine = _Refiner(script)
    res = _run(refine, seed=seed)
    k = _index(res, high)
    assert res.species[k].found_by is not None
    row = next(r for r in res.rounds[0]["obligations"]["list"] if k in (r["a"], r["b"]))
    assert row["status"] == "above_bound"
    assert refine.asked_for(seed, high) == 0


def test_a_confirmed_ts_above_the_cutoff_closes_what_lies_behind_it():
    seed, inter, behind = _node("CO"), _node("[CH3].[OH]"), _node("C=O.[H][H]")

    def script(a, b):
        if _is(a, seed) and _is(b, inter) or _is(a, inter) and _is(b, seed):
            return 5.0, [(inter, behind)]                # the leg's TS: 5 kcal/mol over, above the cutoff
        if _is(a, seed):
            return 0.2, [(a, inter)]
        return 0.2, []
    refine = _Refiner(script)
    res = _run(refine, seed=seed)
    ki, kb = _index(res, inter), _index(res, behind)
    rows = {frozenset((r["a"], r["b"])): r for r in res.rounds[0]["obligations"]["list"]}
    assert rows[frozenset((0, ki))]["status"] == "connected"
    assert rows[frozenset((ki, kb))]["status"] == "above_bound"
    assert refine.asked_for(inter, behind) == 0


def test_repeated_pieces_count_once_and_a_piece_that_minimizes_into_its_neighbour_adds_none():
    seed, inter = _node("CO"), _node("[CH3].[OH]")

    def script(a, b):
        if _is(a, seed) and not _is(b, inter):
            return 0.2, [(a, inter), (a, inter), (inter, inter)]
        return 0.2, []
    refine = _Refiner(script)
    res = _run(refine, seed=seed)
    ob = res.rounds[0]["obligations"]
    assert ob["split_collapsed"] >= 1 and ob["duplicate_pieces"] >= 1
    k = _index(res, inter)
    assert sum(1 for r in ob["list"] if {r["a"], r["b"]} == {0, k}) == 1
    assert refine.asked_for(seed, inter) == 1


def test_a_leg_that_connects_nothing_is_undecided_and_the_work_list_ends():
    seed, inter = _node("CO"), _node("[CH3].[OH]")

    def script(a, b):
        if _is(a, inter) or _is(b, inter):
            return None, [(inter, seed), (seed, inter)]   # no TS, and the same leg handed back again
        return 0.2, [(a, inter)]
    refine = _Refiner(script)
    res = _run(refine, seed=seed)
    k = _index(res, inter)
    row = next(r for r in res.rounds[0]["obligations"]["list"] if {r["a"], r["b"]} == {0, k})
    assert row["status"] == "undecided"
    assert refine.asked_for(seed, inter) == 1             # searched once, not again
    assert len({label for _, _, label in refine.asked}) == len(refine.asked)


def test_obligations_survive_a_resume(tmp_path):
    seed, inter = _node("CO"), _node("[CH3].[OH]")

    def script(a, b):
        if _is(a, seed) and not _is(b, inter):
            return 0.2, [(a, inter), (inter, b)]
        return 0.2, []
    res = _run(_Refiner(script), seed=seed, state_file=tmp_path / "state.pkl")
    state = pickle.load(open(tmp_path / "state.pkl", "rb"))
    assert state["obligations"] and state["fingerprint"]["split_intermediates"] == "optimistic"
    assert len(state["obligations"]) == res.rounds[0]["obligations"]["opened"]


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="split_intermediates"):
        _run(_Refiner(lambda a, b: (0.2, [])), mode="everything")


@pytest.mark.parametrize("keep", [False, True])
def test_a_step_whose_every_search_was_deferred_hands_its_pieces_back_only_when_asked(monkeypatch, tmp_path, keep):
    """mepd channels raises ChannelSearchError when every pair's search split and was deferred. By default the
    explorer's refiner then returns None (the step keeps its single TS, its pieces unseen); with
    keep_all_deferred (--split-intermediates connected/optimistic) it returns the pieces."""
    import mepd
    from mepd.channel_search import ChannelSearchError
    from mepd.discovery.cli_expand import _channels_refiner

    a, b = _node("CO"), _node("C=O.[H][H]")

    def channels(start, end, output=None, **kw):
        tree = output / "pairs" / "pair_0_0" / "tree"
        tree.mkdir(parents=True)
        mepd.write_xyz(tree / "node_0_deferred_0.xyz", [start.structure, end.structure])
        raise ChannelSearchError("No pairs completed successfully; nothing to build a network from.")
    monkeypatch.setattr(mepd, "channels", channels)
    run_inputs = SimpleNamespace(engine=SimpleNamespace(), path_min_inputs=SimpleNamespace())
    out = _channels_refiner(run_inputs, tmp_path, 1, {}, keep_all_deferred=keep)([(a, b, "0_1")])[0]
    if keep:
        assert out["direct"] == [] and len(out["deferred"]) == 1 and out["deferred"][0]["file"].endswith(".xyz")
    else:
        assert out is None


# ---- split_intermediates="connected": a leg needs one end connected to the seed by verified steps under the cutoff

def _chain_script(first_leg_kcal, together=False):
    """seed -> product sampling splits at `inter`; inter's onward piece goes to `beyond` (handed back by the leg
    seed -> inter, or with `together` by the seed's own sampling at once). The leg seed -> inter has a direct TS
    `first_leg_kcal` over its higher end (None: no TS, the leg stays undecided)."""
    seed, inter, beyond = _node("CO"), _node("[CH3].[OH]"), _node("[CH2]O.[H]")

    def script(a, b):
        if (_is(a, seed) and _is(b, inter)) or (_is(a, inter) and _is(b, seed)):
            return first_leg_kcal, [] if together else [(inter, beyond)]
        if _is(a, seed):
            return 0.2, [(a, inter)] + ([(inter, beyond)] if together else [])
        return 0.2, []
    return seed, inter, beyond, script


@pytest.mark.parametrize("first_leg_kcal", [None, 5.0])
def test_connected_a_leg_behind_an_unverified_or_too_high_first_leg_is_not_searched(first_leg_kcal):
    seed, inter, beyond, script = _chain_script(first_leg_kcal)
    refine = _Refiner(script)
    res = _run(refine, mode="connected", seed=seed)
    ki, kb = _index(res, inter), _index(res, beyond)
    ob = res.rounds[0]["obligations"]
    assert ob["mode"] == "connected" and ki not in ob["connected_species"]
    assert refine.asked_for(seed, inter) == 1 and refine.asked_for(inter, beyond) == 0
    row = next(r for r in ob["list"] if {r["a"], r["b"]} == {ki, kb})
    assert row["status"] == "no_connected_end" and row["connected_end"] == [False, False]
    first = next(r for r in ob["list"] if {r["a"], r["b"]} == {0, ki})
    assert first["status"] == ("undecided" if first_leg_kcal is None else "connected")
    assert ob["front"]["open"] == 0
    if first_leg_kcal is None:
        assert any({x["a"], x["b"]} == {0, ki} for x in ob["front_undecided"])


def test_connected_the_onward_leg_is_searched_once_the_first_verifies_under_the_cutoff():
    seed, inter, beyond, script = _chain_script(0.2)
    refine = _Refiner(script)
    res = _run(refine, mode="connected", seed=seed)
    ki, kb = _index(res, inter), _index(res, beyond)
    ob = res.rounds[0]["obligations"]
    assert ki in ob["connected_species"] and kb in ob["connected_species"]
    assert refine.asked_for(inter, beyond) == 1
    assert next(r for r in ob["list"] if {r["a"], r["b"]} == {ki, kb})["status"] == "connected"


@pytest.mark.parametrize("mode,searched", [("optimistic", 1), ("connected", 0)])
def test_a_chain_split_at_once_optimistic_searches_every_leg_connected_only_the_front(mode, searched):
    seed, inter, beyond, script = _chain_script(None, together=True)
    refine = _Refiner(script)
    _run(refine, mode=mode, seed=seed)
    assert refine.asked_for(inter, beyond) == searched


def test_connected_a_leg_to_a_minimum_above_the_cutoff_is_listed_not_searched():
    seed, high = _node("CO"), _node("[CH2].[OH].[H]")

    def script(a, b):
        if _is(a, seed) and not _is(b, high):
            return 0.2, [(a, high)]
        return 0.2, []
    refine = _Refiner(script)
    res = _run(refine, mode="connected", seed=seed)
    k = _index(res, high)
    row = next(r for r in res.rounds[0]["obligations"]["list"] if k in (r["a"], r["b"]))
    assert row["status"] == "above_cutoff" and refine.asked_for(seed, high) == 0


def test_connected_ends_when_legs_keep_coming_back():
    seed, inter = _node("CO"), _node("[CH3].[OH]")

    def script(a, b):
        if _is(a, inter) or _is(b, inter):
            return 0.2, [(inter, seed), (seed, inter), (a, b)]
        return 0.2, [(a, inter), (inter, b)]
    refine = _Refiner(script)
    res = _run(refine, mode="connected", seed=seed)
    labels = [label for _, _, label in refine.asked]
    assert len(labels) == len(set(labels))                  # each pair sampled once
    assert res.rounds[0]["obligations"]["front"]["open"] == 0


# ---- connected uses the explorer's own reach (the route's largest climb out of a preceding well), not the TS height

class _MapEngine(_GraphEngine):
    """The stub surface with some species placed by hand (kcal/mol above `base`, by their bond graph)."""

    def __init__(self, table, base):
        super().__init__()
        from mepd.discovery.network_expansion import graph_edges

        self.table = {frozenset(graph_edges(n)): base + kcal / KCAL for n, kcal in table}

    def _energize(self, node):
        from mepd.discovery.network_expansion import graph_edges

        node = super()._energize(node)
        key = frozenset(graph_edges(node))
        if key in self.table:
            node._cached_energy = self.table[key]
        return node


def test_connected_measures_a_leg_from_a_well_below_the_seed_by_its_climb_out_of_the_well():
    """seed (0) -> well W (-5, TS +0.5). From W: a leg to X (-3.5) climbs 1.5 out of the well (cutoff 1.0): not
    searched, though X and the leg's top lie below the seed; a leg to Y (-4.5) climbs 0.5: searched."""
    seed, well, x, y = _node("CO"), _node("[CH3].[OH]"), _node("[CH2]O.[H]"), _node("C=O.[H][H]")
    engine = _MapEngine([(well, -5.0), (x, -3.5), (y, -4.5)], base=-5e-3)   # -5 mHa: the seed's own (5 bonds)

    def script(a, b):
        if (_is(a, seed) and _is(b, well)) or (_is(a, well) and _is(b, seed)):
            return 0.5, [(well, x), (well, y)]
        if _is(a, seed):
            return 0.2, [(a, well)]
        return 0.2, []
    refine = _Refiner(script)
    res = expand_network(seed, engine, rounds=1, steer="access", connect=_LowConnector(), access_cutoff_kcal=CUT,
                         max_products=2, refine=refine, kinetics={"threshold": 0.5}, split_intermediates="connected")
    kw, kx = _index(res, well), _index(res, x)
    ob = res.rounds[0]["obligations"]
    assert kw in ob["connected_species"]
    assert refine.asked_for(well, x) == 0 and refine.asked_for(well, y) == 1
    assert next(r for r in ob["list"] if {r["a"], r["b"]} == {kw, kx})["status"] == "above_cutoff"


# ---- leg_filter="band": the leg's top estimated from the band it was split from

def _write_band(tmp_path, name, start, end, e_start, e_end, rise_kcal):
    """A parent band start -> midpoint -> end with its top `rise_kcal` above the start, and the piece cut from it."""
    import mepd
    import numpy as np

    tree = tmp_path / name / "tree"
    tree.mkdir(parents=True)
    mid = start.structure.model_copy(update={"geometry": (np.asarray(start.structure.geometry)
                                                          + np.asarray(end.structure.geometry)) / 2})
    mepd.write_xyz(tree / "node_0_rejected.xyz", [start.structure, mid, end.structure])
    np.savetxt(tree / "node_0_rejected.energies", [e_start, e_start + rise_kcal / KCAL, e_end])
    mepd.write_xyz(tree / "node_0_deferred_0.xyz", [start.structure, end.structure])
    np.savetxt(tree / "node_0_deferred_0.energies", [e_start, e_end])
    return str(tree / "node_0_deferred_0.xyz")


def test_piece_band_deltas_locates_the_piece_in_its_parent_band(tmp_path):
    from mepd.discovery.network_expansion import piece_band_deltas

    a, b = _node("CO"), _node("[CH3].[OH]")
    fp = _write_band(tmp_path, "p", a, b, -1.0, -1.0 + 2.0 / KCAL, 7.0)
    d = piece_band_deltas(fp)
    assert d is not None and abs(d[0] - 7.0) < 1e-3 and abs(d[1] - 5.0) < 1e-3


@pytest.mark.parametrize("leg_filter,searched_high", [("off", 1), ("band", 0)])
def test_band_filter_keeps_a_leg_whose_band_rises_above_the_cutoff_out_and_lists_it(tmp_path, leg_filter, searched_high):
    seed, low, high = _node("CO"), _node("[CH3].[OH]"), _node("[CH2]O.[H]")   # both +0.63 on the stub surface
    files = {}

    class _BandRefiner(_Refiner):
        def __call__(self, items):
            out = super().__call__(items)
            for (a, b, label), rec in zip(items, out):
                for p in rec["deferred"]:
                    which = "low" if _is(p["end"], low) else "high"
                    rise = 0.3 if which == "low" else 5.0           # the high one's band climbs 5 > cutoff 1.0
                    if which not in files:
                        files[which] = _write_band(tmp_path, which, p["start"], p["end"], float(a.energy),
                                                   float(a.energy) + 0.63 / KCAL, rise)
                    p["file"] = files[which]
            return out

    def script(a, b):
        if _is(a, seed) and not (_is(b, low) or _is(b, high)):
            return 0.2, [(a, low), (a, high)]
        return 0.2, []
    refine = _BandRefiner(script)
    res = expand_network(seed, _GraphEngine(), rounds=1, steer="access", connect=_LowConnector(),
                         access_cutoff_kcal=CUT, max_products=2, refine=refine, kinetics={"threshold": 0.5},
                         split_intermediates="connected", leg_filter=leg_filter)
    assert refine.asked_for(seed, low) == 1
    assert refine.asked_for(seed, high) == searched_high
    ob = res.rounds[0]["obligations"]
    if leg_filter == "band":
        kh = _index(res, high)
        row = next(r for r in ob["list"] if {r["a"], r["b"]} == {0, kh})
        assert row["status"] == "above_estimate" and abs(row["est_kcal"] - 5.0) < 0.05
        assert ob["above_estimate"] == 1
        passes = res.rounds[0]["obligation_passes"]
        assert passes and passes[-1]["estimate_passing_unsearched"] == 0 and passes[-1]["gate_passing_unsearched"] == 1
    else:
        assert "above_estimate" not in ob and "obligation_passes" not in res.rounds[0]


def test_an_unknown_leg_filter_is_refused():
    with pytest.raises(ValueError, match="leg_filter"):
        _run(_Refiner(lambda a, b: (0.2, [])), mode="connected", leg_filter="nope")


# ---- leg_order="scout" / leg_batch: an order on the front, never a filter (the scout itself stubbed)

def _moved(node, atoms, shift_bohr=6.0):
    """`node` with `atoms` moved together along x (bonds to the rest broken), same atom order."""
    import numpy as np

    X = np.array(node.structure.geometry, dtype=float)
    X[list(atoms), 0] += shift_bohr
    return node.__class__(structure=node.structure.model_copy(update={"geometry": X}))


def _three_legs_script():
    seed = _node("CO")
    sym = list(seed.structure.symbols)
    o = sym.index("O")
    hs = [i for i, x in enumerate(sym) if x == "H"]
    X = __import__("numpy").array(seed.structure.geometry)
    h_o = min(hs, key=lambda i: ((X[i] - X[o]) ** 2).sum())          # the hydroxyl H
    h_c = next(i for i in hs if i != h_o)
    # three intermediates, one bond broken each (+0.63 on the stub surface, within the cutoff), same atom order
    inters = [_moved(seed, [o, h_o]), _moved(seed, [h_c]), _moved(seed, [h_o])]

    def script(a, b):
        if _is(a, seed) and not any(_is(b, x) for x in inters):
            return 0.2, [(a, x) for x in inters]          # pieces 0, 1, 2 of the seed's step
        return 0.2, []
    return seed, inters, script


def _stub_scouts(monkeypatch, values):
    """values: piece index -> scout kcal above the seed (None: the scout fails)."""
    import mepd.discovery.network_expansion as ne

    def fake(files, engine, charge=0, multiplicity=1, nimages=10):
        out = {}
        for f in files:
            k = int(f.rsplit("_piece_", 1)[1].split(".")[0])
            v = values.get(k)
            out[f] = "RuntimeError: stub failure" if v is None else (-5e-3 + v / KCAL, -5e-3, -5e-3, 6)
        return out
    monkeypatch.setattr(ne, "scout_pieces", fake)


def _legs_per_pass(res):
    return [[(x["a"], x["b"]) for x in p["legs_searched"]] for p in res.rounds[0].get("obligation_passes", [])
            if p.get("legs_searched")]


def test_scout_order_with_a_batch_searches_lowest_scout_first_and_leaves_the_rest_open_for_later_passes(monkeypatch):
    seed, inters, script = _three_legs_script()
    _stub_scouts(monkeypatch, {0: 30.0, 1: 10.0, 2: None})
    refine = _Refiner(script)
    res = _run(refine, mode="connected", seed=seed, leg_order="scout", leg_batch=1)
    k0, k1, k2 = (_index(res, x) for x in inters)
    passes = _legs_per_pass(res)
    assert [len(p) for p in passes] == [1, 1, 1]                       # one leg per pass, the rest waited
    assert [set(p[0]) for p in passes] == [{0, k1}, {0, k0}, {0, k2}]  # 10, then 30, then the failed scout last
    assert all(refine.asked_for(seed, x) == 1 for x in inters)         # nothing pruned
    rows = {frozenset((r["a"], r["b"])): r for r in res.rounds[0]["obligations"]["list"]}
    assert rows[frozenset((0, k1))]["scout_kcal"] == pytest.approx(10.0, abs=1e-3)
    assert rows[frozenset((0, k2))]["scout_kcal"] is None and "stub failure" in rows[frozenset((0, k2))]["scout_error"]
    waits = [p["gate_passing_waiting"] for p in res.rounds[0]["obligation_passes"] if p.get("legs_searched")]
    assert waits == [2, 1, 0]
    assert res.rounds[0]["obligations"]["leg_order"] == "scout" and res.rounds[0]["obligations"]["leg_batch"] == 1


def test_registered_order_with_a_batch_also_limits_each_pass():
    seed, inters, script = _three_legs_script()
    refine = _Refiner(script)
    res = _run(refine, mode="connected", seed=seed, leg_batch=2)
    assert [len(p) for p in _legs_per_pass(res)] == [2, 1]
    assert all(refine.asked_for(seed, x) == 1 for x in inters)


def test_scout_order_without_a_batch_searches_the_same_legs_per_pass_as_registered(monkeypatch):
    seed, inters, script = _three_legs_script()
    plain = _Refiner(script)
    _run(plain, mode="connected", seed=seed)
    _stub_scouts(monkeypatch, {0: 30.0, 1: 10.0, 2: 20.0})
    seed2, inters2, script2 = _three_legs_script()
    scouted = _Refiner(script2)
    res = _run(scouted, mode="connected", seed=seed2, leg_order="scout")
    assert sorted(l for _, _, l in plain.asked) == sorted(l for _, _, l in scouted.asked)
    passes = _legs_per_pass(res)
    assert len(passes) == 1 and len(passes[0]) == 3


def test_an_unknown_leg_order_is_refused():
    with pytest.raises(ValueError, match="leg_order"):
        _run(_Refiner(lambda a, b: (0.2, [])), mode="connected", leg_order="nope")


def test_one_failed_image_fails_only_its_own_piece_not_the_whole_batch(tmp_path):
    """scout_pieces: the batch energy call raises when any image of the bad piece is in it; the retry piece by
    piece keeps the good pieces' values."""
    import mepd
    from mepd.discovery.network_expansion import scout_pieces

    good, bad = _node("CO"), _node("O")
    gfp, bfp = tmp_path / "good_deferred_0.xyz", tmp_path / "bad_deferred_0.xyz"
    mepd.write_xyz(gfp, [good.structure, _moved(good, [0]).structure])
    mepd.write_xyz(bfp, [bad.structure, _moved(bad, [0]).structure])

    class _Flaky(_GraphEngine):
        def compute_energies(self, nodes):
            if any(len(n.structure.symbols) == 3 for n in nodes):
                raise RuntimeError("SCF not converged")
            return super().compute_energies(nodes)
    out = scout_pieces([str(gfp), str(bfp)], _Flaky())
    assert isinstance(out[str(bfp)], str) and "SCF" in out[str(bfp)]
    assert isinstance(out[str(gfp)], tuple)


def test_a_leg_keeps_its_scout_from_a_good_piece_when_another_piece_failed(monkeypatch):
    import mepd.discovery.network_expansion as ne

    seed, inters, script = _three_legs_script()

    def two_pieces(a, b):
        kcal, pieces = script(a, b)
        return kcal, pieces + ([(a, inters[0])] if pieces else [])      # piece 3: a second piece of leg 0
    def fake(files, engine, charge=0, multiplicity=1, nimages=10):
        vals = {0: None, 1: 10.0, 2: None, 3: 5.0}                     # leg 0: one failed, one good piece
        return {f: ("RuntimeError: stub" if vals[int(f.rsplit("_piece_", 1)[1].split(".")[0])] is None else
                    (-5e-3 + vals[int(f.rsplit("_piece_", 1)[1].split(".")[0])] / KCAL, -5e-3, -5e-3, 6)) for f in files}
    monkeypatch.setattr(ne, "scout_pieces", fake)
    refine = _Refiner(two_pieces)
    res = _run(refine, mode="connected", seed=seed, leg_order="scout", leg_batch=1)
    k0, k1, k2 = (_index(res, x) for x in inters)
    assert [set(p[0]) for p in _legs_per_pass(res)] == [{0, k0}, {0, k1}, {0, k2}]   # 5, 10, failed last
    rows = {frozenset((r["a"], r["b"])): r for r in res.rounds[0]["obligations"]["list"]}
    assert rows[frozenset((0, k0))]["scout_kcal"] == pytest.approx(5.0, abs=1e-3)


def _explore_run(monkeypatch, explore):
    seed, inters, script = _three_legs_script()
    _stub_scouts(monkeypatch, {0: 30.0, 1: 10.0, 2: 20.0})
    refine = _Refiner(script)
    res = _run(refine, mode="connected", seed=seed, leg_order="scout", leg_batch=1, leg_explore=explore)
    return res, refine, seed, inters


def test_leg_explore_adds_random_legs_from_outside_the_best_and_repeats_its_draw(monkeypatch):
    res, refine, seed, inters = _explore_run(monkeypatch, 1)
    k0, k1, k2 = (_index(res, x) for x in inters)
    first = next(p for p in res.rounds[0]["obligation_passes"] if p.get("legs_searched"))
    picks = [(x["pick"], {x["a"], x["b"]}) for x in first["legs_searched"]]
    assert [pk for pk, _ in picks] == ["scout", "random"]
    assert picks[0][1] == {0, k1}                                  # the best scout (10)
    assert picks[1][1] in ({0, k0}, {0, k2})                       # one of the other two
    assert all(refine.asked_for(seed, x) == 1 for x in inters)     # everything searched in the end
    assert res.rounds[0]["obligations"]["leg_explore"] == 1
    again, _, _, inters2 = _explore_run(monkeypatch, 1)
    first2 = next(p for p in again.rounds[0]["obligation_passes"] if p.get("legs_searched"))
    assert [(x["pick"], x["a"], x["b"]) for x in first2["legs_searched"]] == \
        [(x["pick"], x["a"], x["b"]) for x in first["legs_searched"]]


def test_leg_explore_takes_what_exists_and_is_inert_without_a_batch(monkeypatch):
    res, refine, seed, inters = _explore_run(monkeypatch, 5)          # 5 asked, 2 others exist: 2 drawn
    first = next(p for p in res.rounds[0]["obligation_passes"] if p.get("legs_searched"))
    assert [x["pick"] for x in first["legs_searched"]] == ["scout", "random", "random"]
    seed, inters, script = _three_legs_script()
    _stub_scouts(monkeypatch, {0: 30.0, 1: 10.0, 2: 20.0})
    res = _run(_Refiner(script), mode="connected", seed=seed, leg_order="scout", leg_explore=2)   # no batch
    assert "leg_explore" not in res.rounds[0]["obligations"]
    assert all("pick" not in x for p in res.rounds[0]["obligation_passes"] for x in p.get("legs_searched", []))


# ---- keep_lower_ts: an earlier verified TS clearly lower than the sampling's direct channels stays

class _VerifiedConnector(_LowConnector):
    """As _LowConnector, its steps IRC-verified."""

    def __call__(self, pairs, nodes, search=False, on_found=None, relevant=None, on_pair_done=None):
        self.calls.append(list(pairs))
        for i, j in pairs:
            ts = nodes[i].copy()
            ts._cached_energy = max(nodes[i].energy, nodes[j].energy) + self.ts_kcal / KCAL
            on_found({"start": nodes[i], "end": nodes[j], "ts": ts, "label": f"fast_{i}_{j}",
                      "files": {"verified": True}})
            on_pair_done((i, j))
        return []


@pytest.mark.parametrize("keep,direct_kcal,kept", [(False, 0.5, False), (True, 0.5, True), (True, 0.25, False)])
def test_keep_lower_ts_keeps_an_earlier_step_more_than_a_tenth_below_the_direct_channels(keep, direct_kcal, kept):
    seed = _node("CO")
    refine = _Refiner(lambda a, b: (direct_kcal, []))
    res = expand_network(seed, _GraphEngine(), rounds=1, steer="access", connect=_VerifiedConnector(0.2),
                         access_cutoff_kcal=CUT, max_products=2, refine=refine, kinetics={"threshold": 0.5},
                         keep_lower_ts=keep)
    labels = [st.label for st in res.steps]
    assert any(l.startswith("ch_") for l in labels)
    assert any(l.startswith("fast_") for l in labels) == kept
    log = res.channels_log[0]
    if keep:
        assert [k["label"].startswith("fast_") for k in log["kept_lower"]] == ([True] if kept else [])
    else:
        assert "kept_lower" not in log


# ---- channels_retry="neb": one NEB retry of a call that rejected a same-species saddle within the cutoff

SAME = "both IRC ends are the same species, so this TS joins no two species: a saddle of another motion"


def _call_folder(tmp_path, name, saddle_kcal, reason=SAME):
    import json

    d = tmp_path / name
    (d / "ts").mkdir(parents=True)
    (d / "pair_mechanisms.json").write_text(json.dumps([{"pair": "pair_1_7", "start_conformer": 1,
                                                          "end_structure": 3, "end_conformer": 2, "mechanism": "m0"}]))
    if saddle_kcal is not None:
        (d / "ts" / "ts_pair_1_7_leaf_0_check_failed.txt").write_text(reason)
        (d / "ts" / "ts_pair_1_7_leaf_0.energies").write_text(f"{-5e-3 + saddle_kcal / KCAL}\n")
    return str(d)


class _RetryRefiner(_Refiner):
    """A refiner whose calls carry a channels folder; `.retry` records its jobs and returns `retry_direct` kcal
    direct channels (None: nothing)."""

    def __init__(self, script, folder, retry_direct):
        super().__init__(script)
        self.folder, self.retry_direct, self.retries = folder, retry_direct, []

    def __call__(self, items):
        out = super().__call__(items)
        for rec in out:
            rec["folder"] = self.folder
        return out

    def retry(self, jobs):
        out = []
        for (a, b, label), spec in jobs:
            self.retries.append((label, spec))
            direct = [] if self.retry_direct is None else [
                {"start": a, "end": b, "ts": _ts(a, b, self.retry_direct), "label": f"ch_{label}_retry_neb_0",
                 "files": {"verified": True}}]
            out.append({"direct": direct, "other": [], "conformers": [], "deferred": []})
        return out


@pytest.mark.parametrize("case", ["qualifies", "off", "direct_within", "no_saddle", "saddle_above", "other_reason"])
def test_channels_retry_triggers_only_when_every_condition_holds(tmp_path, case):
    seed = _node("CO")
    direct = 0.2 if case == "direct_within" else 5.0     # a direct channel within (+0.83) / above the cutoff
    saddle = None if case == "no_saddle" else 3.0 if case == "saddle_above" else 0.5
    folder = _call_folder(tmp_path, "call", saddle, "some other rejection" if case == "other_reason" else SAME)
    refine = _RetryRefiner(lambda a, b: (direct, []), folder, retry_direct=0.3)
    res = expand_network(seed, _GraphEngine(), rounds=1, steer="access", connect=_LowConnector(),
                         access_cutoff_kcal=CUT, max_products=2, refine=refine, kinetics={"threshold": 0.5},
                         channels_retry="none" if case == "off" else "neb")
    if case != "qualifies":
        assert refine.retries == [] and "channels_retries" not in res.rounds[0]
        return
    assert len(refine.retries) == 1                                   # one retry per call
    label, spec = refine.retries[0]
    assert spec["pairs"] == [{"start": 1, "end": 2, "mechanism": "m0"}]
    info = res.channels_log[0]["retry"]
    assert info["found"] is True and info["saddles"][0]["pair"] == "pair_1_7"
    assert any(st.label.endswith("_retry_neb_0") for st in res.steps)
    assert res.rounds[0]["channels_retries"][0]["found"] is True


def test_a_retry_that_finds_nothing_is_recorded_and_not_repeated(tmp_path):
    seed = _node("CO")
    refine = _RetryRefiner(lambda a, b: (5.0, []), _call_folder(tmp_path, "call", 0.5), retry_direct=None)
    res = expand_network(seed, _GraphEngine(), rounds=1, steer="access", connect=_LowConnector(),
                         access_cutoff_kcal=CUT, max_products=2, refine=refine, kinetics={"threshold": 0.5},
                         channels_retry="neb")
    assert len(refine.retries) == 1
    assert res.channels_log[0]["retry"]["found"] is False and res.channels_log[0]["retry"]["direct_ts_kcal"] == []


def test_a_leg_whose_retry_finds_the_step_is_connected(tmp_path):
    seed, inters, script = _three_legs_script()
    leg_folder = _call_folder(tmp_path, "leg", 0.5)

    class _LegRetry(_RetryRefiner):
        def __call__(self, items):
            out = _Refiner.__call__(self, items)
            for (a, b, label), rec in zip(items, out):
                if _is(b, inters[0]) or _is(a, inters[0]):
                    rec["direct"] = []                                   # the leg's own call: nothing direct
                    rec["folder"] = self.folder
            return out
    refine = _LegRetry(script, leg_folder, retry_direct=0.3)
    res = _run(refine, mode="connected", seed=seed, channels_retry="neb")
    k0 = _index(res, inters[0])
    row = next(r for r in res.rounds[0]["obligations"]["list"] if {r["a"], r["b"]} == {0, k0})
    assert row["status"] == "connected" and len(refine.retries) == 1


def test_an_unknown_channels_retry_is_refused():
    with pytest.raises(ValueError, match="channels_retry"):
        _run(_Refiner(lambda a, b: (0.2, [])), mode="connected", channels_retry="gsm")


# ---- the retry's pools: the call's pre-merge pools, checked before the search

def _retry_call_folder(tmp_path, drop_end=False):
    import shutil

    data = Path(__file__).parent / "data" / "split_retry"
    conf = tmp_path / "call" / "conformers"
    conf.mkdir(parents=True)
    for f in data.iterdir():
        if f.stem in ("start", "end", "start_pool", "end_pool"):
            shutil.copy(f, conf / f.name)
    if drop_end:                       # a call whose final end pool no longer matches what its pools give
        lines = (conf / "end.xyz").read_text().splitlines()
        n = int(lines[0])
        (conf / "end.xyz").write_text("\n".join(lines[:2 * (n + 2)]) + "\n")
    return tmp_path / "call", data


@pytest.mark.parametrize("drop_end", [False, True])
def test_the_retry_searches_from_the_pre_merge_pools_and_refuses_pools_that_differ(monkeypatch, tmp_path, drop_end):
    import mepd
    from mepd.discovery.cli_expand import _channels_refiner
    from mepd.inputs import RunInputs

    src, data = _retry_call_folder(tmp_path, drop_end)
    a = mepd.load(data / "glycine.xyz")
    b = mepd.load(data / "complex.xyz")
    real, searched = mepd.channels, []

    def channels(start, end, **kw):
        if kw.get("pools_only"):
            return real(start, end, **kw)
        searched.append(kw)
        raise RuntimeError("stub search")
    monkeypatch.setattr(mepd, "channels", channels)
    refine = _channels_refiner(RunInputs(), tmp_path / "out", 1, {}, retry_neb=True)
    back = refine.retry([((a, b, "0_30"), {"folder": str(src),
                                            "pairs": [{"start": 1, "end": 0, "mechanism": "m"}]})])[0]
    if drop_end:
        assert searched == [] and "differ" in back["error"]
    else:
        assert len(searched) == 1 and back is None                   # the stub search failed: no record
        assert searched[0]["start_pool"].name == "start_pool.xyz" and searched[0]["end_pool"].name == "end_pool.xyz"


def test_a_retry_only_adds_to_the_pair_it_never_replaces_the_calls_own_channels(tmp_path):
    seed = _node("CO")
    refine = _RetryRefiner(lambda a, b: (5.0, []), _call_folder(tmp_path, "call", 0.5), retry_direct=6.0)
    res = expand_network(seed, _GraphEngine(), rounds=1, steer="access", connect=_LowConnector(),
                         access_cutoff_kcal=CUT, max_products=2, refine=refine, kinetics={"threshold": 0.5},
                         channels_retry="neb")
    labels = {st.label for st in res.steps if {st.a, st.b} == {0, 1}}
    assert "ch_0_1" in labels and "ch_0_1_retry_neb_0" in labels      # the call's 5.0 stays beside the retry's 6.0


# --- the closure ladder (close_rungs / close_at) ---------------------------------------------------------------------

def _ladder_chain():
    """seed -> product sampling splits at `inter` (one bond lost, +0.63); the leg seed -> inter verifies with its TS
    at 0.93, so inter is connected at 1.0 but not at 0.9, and its onward leg inter -> beyond passes the gate only at
    the rung 1.0 (the cutoff). The known steps (TS +0.83) and the leg seed -> inter (top +0.63) pass at 0.9."""
    return _chain_script(0.3)


def test_check_close_rungs_appends_the_cutoff_and_refuses_what_cannot_be_closed():
    from mepd.discovery.network_expansion import check_close_rungs

    assert check_close_rungs([0.5, 0.9], CUT) == [0.5, 0.9, CUT]
    assert check_close_rungs([0.5, CUT], CUT) == [0.5, CUT]
    assert check_close_rungs([CUT], CUT) == [CUT]
    with pytest.raises(ValueError, match="never proposed"):
        check_close_rungs([0.5, 1.5], CUT)
    with pytest.raises(ValueError, match="rise"):
        check_close_rungs([0.9, 0.5], CUT)
    with pytest.raises(ValueError, match="rise"):
        check_close_rungs([0.5, 0.5], CUT)
    with pytest.raises(ValueError, match="connected"):
        check_close_rungs([0.5], CUT, "optimistic")
    with pytest.raises(ValueError, match="cutoff"):
        check_close_rungs([0.5], None)
    seed, _, _, script = _ladder_chain()
    with pytest.raises(ValueError, match="not one of the rungs"):
        _run(_Refiner(script), mode="connected", seed=seed, close_rungs=[0.9], close_at=0.8)
    with pytest.raises(ValueError, match="needs close_rungs"):
        _run(_Refiner(script), mode="connected", seed=seed, close_at=0.9)
    with pytest.raises(ValueError, match="connected"):
        _run(_Refiner(script), mode="populated", seed=seed, close_rungs=[0.9])


def test_a_low_rung_closes_before_the_leg_only_the_next_rung_lets_through_and_the_calls_nest():
    seed, inter, beyond, script = _ladder_chain()
    plain = _Refiner(script)
    _run(plain, mode="connected", seed=seed)
    refine = _Refiner(script)
    events = []
    res = _run(refine, mode="connected", seed=seed, close_rungs=[0.9],
               on_event=lambda ev, p: events.append(p) if ev == "ladder" else None)
    ki, kb = _index(res, inter), _index(res, beyond)
    rec = res.rounds[0]
    # the round's refinement, then the final one after the rounds (it restarts at the first rung, finds nothing new)
    assert [(e["refinement"], e["rung"]) for e in rec["ladder"]] == [(1, 0.9), (1, CUT), (2, 0.9), (2, CUT)]
    low, top, again_low, again_top = rec["ladder"]
    assert again_low["calls"] == again_top["calls"] == top["calls"]
    # at 0.9: the known steps and the leg seed -> inter searched; inter not connected, its onward leg ahead
    assert ki not in low["connected"] and ki in top["connected"] and kb in top["connected"]
    assert low["front_next_rung"] == 1 and low["front_cutoff"] == 1 and top["front_next_rung"] is None
    assert top["front_cutoff"] == 0 and low["calls"] < top["calls"]
    # the onward leg is searched only after the rung 0.9 closed
    onward = next(k for k, (a, b, _) in enumerate(refine.asked)
                  if (_is(a, inter) and _is(b, beyond)) or (_is(a, beyond) and _is(b, inter)))
    assert onward >= low["calls"]
    # the same searches as without the ladder (calls nest; the ladder only orders them)
    def pairs(r):
        return sorted(tuple(sorted(round(float(x.energy), 9) for x in (a, b))) for a, b, _ in r.asked)
    assert len(refine.asked) == len(plain.asked) == top["calls"]
    assert pairs(refine) == pairs(plain)
    # every pass carries its rung; a closing pass is marked closed at that rung
    passes = rec["obligation_passes"]
    assert all("rung" in p for p in passes)
    assert [p["rung"] for p in passes if p.get("closed")] == [0.9, CUT, 0.9, CUT]
    assert [p["pass"] for p in passes if p.get("closed")] == [e["pass"] for e in rec["ladder"]]
    assert [e["why"] for e in rec["ladder_end"]] == ["every rung closed"] * 2 and res.ladder["closed_to_kcal"] == CUT
    assert [e["rung"] for e in events] == [0.9, CUT, 0.9, CUT]


def test_at_an_early_stop_the_ledger_is_judged_at_the_cutoff_not_at_the_rung(monkeypatch):
    from mepd import search_control

    seed, inter, beyond, script = _ladder_chain()
    closed = []
    monkeypatch.setattr(search_control, "stop_requested", lambda: bool(closed))
    refine = _Refiner(script)
    res = _run(refine, mode="connected", seed=seed, close_rungs=[0.9],
               on_event=lambda ev, p: closed.append(p["rung"]) if ev == "ladder" else None)
    ki, kb = _index(res, inter), _index(res, beyond)
    rec = res.rounds[0]
    # the cutoff's rung is left open by the stop, in the round's refinement and in the final one
    assert [(e["refinement"], e["rung"]) for e in rec["ladder"]] == [(1, 0.9), (2, 0.9)]
    assert rec["obligations_stopped"] == "stop requested"
    assert rec["ladder_end"] == [{"refinement": k, "closed_to_kcal": 0.9, "why": "stop requested", "open_rung": CUT}
                                 for k in (1, 2)]
    assert res.ladder["closed_to_kcal"] == 0.9
    assert refine.asked_for(inter, beyond) == 0
    ob = rec["obligations"]
    assert ki in ob["connected_species"]                          # connected at the cutoff (not at 0.9)
    row = next(r for r in ob["list"] if {r["a"], r["b"]} == {ki, kb})
    assert row["status"] == "open" and ob["front"]["open"] == 1


def test_close_at_ends_the_refinement_once_its_rung_is_closed():
    seed, inter, beyond, script = _ladder_chain()
    refine = _Refiner(script)
    res = _run(refine, mode="connected", seed=seed, close_rungs=[0.5, 0.9], close_at=0.9)
    rec = res.rounds[0]
    assert [(e["refinement"], e["rung"]) for e in rec["ladder"]] == [(1, 0.5), (1, 0.9), (2, 0.5), (2, 0.9)]
    assert rec["ladder"][0]["calls"] < rec["ladder"][1]["calls"]   # the leg seed -> inter waits for 0.9
    assert [e["why"] for e in rec["ladder_end"]] == ["close_at 0.9 closed"] * 2
    assert res.ladder["closed_to_kcal"] == 0.9
    assert refine.asked_for(inter, beyond) == 0 and refine.asked_for(seed, inter) == 1
    assert "obligations_stopped" not in rec


def test_without_close_rungs_nothing_new_is_recorded():
    seed, _, _, script = _ladder_chain()
    res = _run(_Refiner(script), mode="connected", seed=seed)
    rec = res.rounds[0]
    assert not {"ladder", "ladder_end"} & set(rec) and "obligation_passes" not in rec
    assert getattr(res, "ladder", None) is None


def test_closure_bound_is_the_fraction_a_first_order_route_carries():
    import math

    from mepd.network_aware import closure_bound, eyring_cutoff_kcal

    T, t = 523.15, 1000.0
    assert closure_bound(eyring_cutoff_kcal(T, t), T, t) == pytest.approx(0.5)     # the half-life barrier
    assert closure_bound(43.18, T, t) == pytest.approx(0.01, abs=1e-3)
    assert closure_bound(80.0, T, t) < 1e-15 and closure_bound(0.0, T, t) == 1.0
    assert 0 < closure_bound(45.0, T, t) < closure_bound(43.18, T, t)
    assert not math.isnan(closure_bound(200.0, T, t))


def _cli_ladder(tmp_path, monkeypatch, extra, ladder=None):
    """`mepd discovery expand` on the stub engine with `extra` flags; expand_network runs for real without refine
    (and reports `ladder` as its last refinement's when given). Returns (CliRunner result, expand kwargs)."""
    from typer.testing import CliRunner

    import mepd.cli_common as cli_common
    import mepd.discovery.network_expansion as ne
    from mepd.cli import app
    from mepd.inputs import RunInputs

    real, seen = ne.expand_network, {}

    def expand(*a, **kw):
        seen.update(kw)
        res = real(*a, **{**kw, "connect": _LowConnector(), "verify": None, "refine": None})
        if ladder is not None:
            res.ladder = ladder
        return res

    def run_inputs(_path):
        ri = RunInputs()
        ri.engine = _GraphEngine()
        return ri

    monkeypatch.setattr(cli_common, "_open_run_inputs", run_inputs)
    monkeypatch.setattr(ne, "expand_network", expand)
    out = tmp_path / "out"
    res = CliRunner().invoke(app, ["discovery", "expand", "C#N", "--allow-zwitterions", "--steer", "access",
                                   "--barrier-cutoff", "30", "--temperature", "523.15", "--time", "1000",
                                   "-o", str(out), *extra])
    return res, seen, out


@pytest.mark.parametrize("extra,msg", [
    (["--close-rungs", "20,25"], "connected"),
    (["--split-intermediates", "connected", "--close-rungs", "25,20"], "rise"),
    (["--split-intermediates", "connected", "--close-rungs", "20,35"], "never proposed"),
    (["--split-intermediates", "connected", "--close-rungs", "20,x"], "close-rungs"),
    (["--split-intermediates", "connected", "--close-rungs", "20,25", "--close-at", "22"], "not one of the rungs"),
    (["--split-intermediates", "connected", "--close-at", "20"], "needs --close-rungs"),
])
def test_the_cli_refuses_rungs_it_cannot_use(tmp_path, monkeypatch, extra, msg):
    res, seen, _ = _cli_ladder(tmp_path, monkeypatch, extra)
    assert res.exit_code != 0 and msg in res.output and not seen


def test_the_cli_passes_the_rungs_and_the_summary_carries_the_closure(tmp_path, monkeypatch):
    import json

    from mepd.network_aware import closure_bound

    res, seen, out = _cli_ladder(tmp_path, monkeypatch, ["--split-intermediates", "connected", "--close-rungs",
                                                         "20,25", "--close-at", "25"],
                                 ladder={"closed_to_kcal": 25.0, "why": "close_at 25.0 closed"})
    assert res.exit_code == 0, res.output
    assert seen["close_rungs"] == [20.0, 25.0, 30.0] and seen["close_at"] == 25.0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["closed_to_kcal"] == 25.0 and summary["ladder_end"] == "close_at 25.0 closed"
    assert summary["closed_bound"] == pytest.approx(closure_bound(25.0, 523.15, 1000.0))
    assert summary["settings"]["close_rungs"] == [20.0, 25.0, 30.0] and summary["settings"]["close_at"] == 25.0


def test_without_close_rungs_the_summary_has_no_closure_keys(tmp_path, monkeypatch):
    import json

    res, seen, out = _cli_ladder(tmp_path, monkeypatch, ["--split-intermediates", "connected"])
    assert res.exit_code == 0, res.output
    assert "close_rungs" not in seen and "close_at" not in seen
    summary = json.loads((out / "summary.json").read_text())
    assert not {"closed_to_kcal", "closed_bound", "ladder_end"} & set(summary)
    assert not {"close_rungs", "close_at"} & set(summary["settings"])
