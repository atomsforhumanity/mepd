"""The IRC-driven path search (`[path_min_inputs] step_verdict = "irc"`): the driver.

A recursive path search works piece by piece. For a piece (A, B) one step (mepd/irc_step.py) grows a string,
optimizes the transition state from it, follows its IRC and labels the two minimized ends against the piece.
This module owns everything about the route and decides with mepd/split_rules.py:

  A + B                       the piece is one elementary step: a leaf with its transition state and IRC
  A (or B) + a new minimum X  the step A-X is done and kept as a leaf; X-B is a new piece
  two new minima X, Y         X-Y is done and kept; A-X and Y-B are new pieces
  A + a route minimum ahead   a shortcut: kept as a leaf between its own ends
  anything else               "unconnected": the piece ends there, its transition state and IRC stored
  a stage failed              the piece ends as failed, with the stage and the reason
  string minima               (only where the piece may still split) the pieces between them are searched

GSM fallback (FSM-TS's `fallback = "GSM"`, its default; `fallback = "none"` turns it off): when a piece's FSM step
gives neither an accepted step nor a split (a failed stage, or an IRC the rules call "retry": both ends A, both
B, two new ends of one molecule, A + a route minimum behind or B + one ahead, both ends route minima), the same
step is run once more on the piece with a GSM string (`gsm_inputs`, GSM's own step check and early stop off) and
decided by the same rules, the band-minima split included. The case is recorded (`fallback_case`). The IRC verdict stays the only verdict. The piece keeps the GSM step, or the FSM step when GSM failed
and FSM had a converged TS and IRC; the other attempt is kept in the step's record (`other_attempt`). Each node
records `path_method_used` ("FSM" | "GSM") and `fallback_reason`. The fallback step counts as one more path
search.

A converged transition state with one imaginary mode is never dropped: it is a leaf between its own IRC ends,
or stored on the leaf of the piece it did not join. Stop rules: depth and step limits, new minima below their
transition state and at most 150 kcal/mol above the route's floor, pieces whose ends are one molecule are
skipped (a conformer split is never made). Budgets (`--max-path-searches`, `--search-budget`, Stop & analyze)
are asked before every step; each step counts as one path search. `--direct-only` does not run a remaining
piece neither of whose ends is the root's start or end molecule.

`split_route` is the recursion on plain data (structures as irc_step's dicts, a `step` callable), so it runs on
a model surface in the tests; `run_tree` wires it to a profile and returns the usual TreeNode tree. Each leaf's
data object writes, beside node_<k>.xyz, its transition state (node_<k>_ts.xyz), its IRC (node_<k>_irc.xyz, the
chain `mepd.irc` returns) and the step's record (node_<k>_step.json); `export_leaf_files` copies the first two
to where a follow-up looks for a leaf's finished transition state and IRC.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from mepd.irc_step import StepResult, _Key, plain_structure, structure_node
from mepd.split_rules import (SplitParams, accept_minimum, after_connect, apply_shortcuts, label_end, may_split,
                              pieces, shortcut_side)

SAME_ENDS_NOTE = ("both IRC ends are the same species, so this TS joins no two species: a saddle of "
                  "another motion (a conformer change, a side chain or the environment), not a reaction")


HONOURED_PATH_KEYS = ("step_verdict", "band_min_drop_kcal", "max_min_iter", "max_grow_iter", "verbosity", "grad_tol",
                      "barrier_thre", "tangent", "tangent_alpha", "use_xtb_grow", "distance_metric", "min_images",
                      "todd_way", "dist_err", "phi", "drstep", "skip_identical_graphs", "direct_only",
                      "recursive_split_max_depth", "recursive_split_deadline", "max_path_searches",
                      "path_search_counter", "fallback", "gsm_inputs", "neb_inputs", "step_string",
                      "grow_interpolation", "species_test", "species_smiles")


def enabled(inputs) -> bool:
    """The profile asks for the IRC-driven path search (`[path_min_inputs] step_verdict = "irc"`)."""
    return str(getattr(getattr(inputs, "path_min_inputs", None), "step_verdict", "band") or "band").lower() == "irc"


def step_string_method(pmi) -> str:
    """The first string of every step: `[path_min_inputs] step_string` "fsm" (the default: FSM-TS's freezing
    string) or "geodesic" (the geodesic interpolation itself, as the network builder's fast TS search starts)."""
    value = str(getattr(pmi, "step_string", "fsm") or "fsm").lower()
    return {"fsm": "FSM", "geodesic": "geodesic"}[value]


def check_profile(inputs, given_keys=()) -> None:
    """At profile load: `step_verdict` is "band" or "irc"; with "irc", refuse what was not measured with it (a
    path method other than FSM-TS, QM/MM or frozen atoms, a barrier cutoff, deferred split pieces) and name,
    in one logged line, the [path_min_inputs] keys the profile sets that the step ignores."""
    from mepd.errors import InputsError

    pmi = inputs.path_min_inputs
    from mepd.species_paper import test_name

    test_name(inputs)                      # species_test "mepd" (default) or "paper"; anything else is refused
    value = str(getattr(pmi, "step_verdict", "band") or "band").lower()
    if value not in ("band", "irc"):
        raise InputsError(f'[path_min_inputs] step_verdict must be "band" or "irc", not {value!r}.')
    if value != "irc":
        return
    from mepd.inputs import _normalized_path_method
    from mepd.network_aware import resolve_cutoff

    method = _normalized_path_method(inputs.path_min_method)
    if method != "FSM-TS":
        raise InputsError(f'step_verdict = "irc" was measured with path_min_method = "FSM-TS" only (its string '
                          f'stage grows the path); this profile has {inputs.path_min_method!r}. Use FSM-TS, or '
                          'step_verdict = "band".')
    if getattr(inputs, "qmmm", None) or type(getattr(inputs, "engine", None)).__name__ == "FrozenAtomsEngine":
        raise InputsError('step_verdict = "irc" does not run with QM/MM or frozen atoms (their transition states '
                          'and IRCs are checked another way); use step_verdict = "band".')
    if resolve_cutoff(pmi) is not None:
        raise InputsError('step_verdict = "irc" does not run with a barrier cutoff (network-aware search); drop '
                          'the cutoff or use step_verdict = "band".')
    if getattr(pmi, "defer_split_pieces", False):
        raise InputsError('step_verdict = "irc" does not run with defer_split_pieces; use step_verdict = "band".')
    from mepd.irc_step import fallback_method

    if str(getattr(pmi, "step_string", "fsm") or "fsm").lower() not in ("fsm", "geodesic"):
        raise InputsError(f'step_string must be "fsm" or "geodesic", not {getattr(pmi, "step_string", None)!r}.')
    if fallback_method(pmi) not in (None, "GSM", "NEB"):
        raise InputsError(f'step_verdict = "irc" falls back to GSM, NEB or nothing; fallback = '
                          f'{getattr(pmi, "fallback", None)!r} is not supported (use "GSM", "NEB" or "none").')
    ignored = sorted(k for k in given_keys if k not in HONOURED_PATH_KEYS)
    if ignored:
        import logging

        logging.getLogger(__name__).warning(
            'step_verdict = "irc": these [path_min_inputs] keys are set but not used by it: %s', ", ".join(ignored))


@dataclass
class Piece:
    """A node of the route's tree. `result`: the step run for this piece (None: none was run; `status` says
    why). `step`: the verified step this node stands for, (start, end, energies) in path order, for a leaf.
    `kept`: the step comes from the parent's transition state (no search of its own)."""
    start: dict
    end: dict
    depth: int
    index: int = 0
    result: Optional[StepResult] = None
    status: str = ""
    step: Optional[tuple] = None
    kept: bool = False
    children: list = field(default_factory=list)
    rejected: list = field(default_factory=list)     # (start, end) of pieces --direct-only did not run
    info: dict = field(default_factory=dict)

    @property
    def leaves(self) -> list:
        return [self] if not self.children else [lf for c in self.children for lf in c.leaves]

    @property
    def nodes(self) -> list:
        return [self] + [n for c in self.children for n in c.nodes]


@dataclass
class _Route:
    p: SplitParams
    e_floor: float
    step: Callable
    same: Callable
    over: Callable
    started: Callable
    on_target: Callable
    on_piece: Callable
    fallback_step: Optional[Callable] = None   # step(a, b, band_split) with a GSM string; None: no fallback
    identity: Callable = lambda a, b: False      # one molecule at both ends with other atoms bonded (A1)
    fallback_name: str = "GSM"                   # what fallback_step runs (for the record)
    n_steps: int = 1          # steps found + pieces still to search
    calls: int = 0
    next_index: int = 0
    events: list = field(default_factory=list)

    def new(self, start, end, depth, **kw) -> Piece:
        piece = Piece(start=start, end=end, depth=depth, index=self.next_index, **kw)
        self.next_index += 1
        return piece


def split_route(start: dict, end: dict, *, step: Callable, same: Callable, e_floor: float,
                params: SplitParams = SplitParams(), over: Callable = lambda: None, started: Callable = lambda: None,
                on_target: Callable = lambda a, b: True, on_piece: Callable = lambda piece, parent, event: None,
                first_index: int = 0, fallback_step: Optional[Callable] = None,
                identity: Callable = lambda a, b: False, fallback_name: str = "GSM") -> tuple[Piece, dict]:
    """The route from `start` to `end` as a tree of pieces, and a summary.

    step(a, b, band_split) -> StepResult; same(a, b) -> the two structures are one molecule; `e_floor`: the
    lower of the two ends' energies (Hartree); over() -> why no more steps may start, or None; started() is
    called as each step starts; on_target(a, b) -> a remaining piece may be searched (--direct-only);
    on_piece(piece, parent_index, "started" | "finished") as each piece's search starts and as it is decided
    (before its children are searched). `fallback_step(a, b, band_split) -> StepResult`: the same step with a GSM
    string, run when the first step gives no accepted step and no split (None: no fallback). identity(a, b) -> the
    two are one molecule with other atoms bonded (an identity reaction, searched rather than skipped)."""
    st = _Route(p=params, e_floor=float(e_floor), step=step, same=same, over=over, started=started,
                on_target=on_target, on_piece=on_piece, next_index=int(first_index), fallback_step=fallback_step,
                identity=identity, fallback_name=fallback_name)
    root = _piece(st.new(start, end, 0), None, (), (), st)
    leaves = [lf for lf in root.leaves if lf.status != "identical_endpoints"]
    marks = [lf.info.get("shortcut") for lf in leaves]
    if any(marks):
        key = lambda s: _Key(s, same)
        ends = [lf.step[:2] if lf.step else (lf.start, lf.end) for lf in leaves]
        keep, applied = apply_shortcuts([key(a) for a, _ in ends], [key(b) for _, b in ends], marks)
        for k, ok in applied:
            leaves[k].info["shortcut_applies"] = bool(ok)
        for k in range(len(leaves)):
            if k not in keep:
                leaves[k].info["bypassed_by_shortcut"] = True      # still a leaf: a verified step is never removed
        st.events.append({"event": "shortcuts", "applied": applied,
                          "bypassed": [leaves[k].index for k in range(len(leaves)) if k not in keep]})
    return root, {"step_calls": st.calls, "n_leaves": len(leaves), "depth": max(n.depth for n in root.nodes),
                  "events": st.events}


def _unsearched(st: _Route, start, end, depth, status, parent) -> Piece:
    piece = st.new(start, end, depth, status=status)
    st.on_piece(piece, parent, "started")
    st.on_piece(piece, parent, "finished")
    return piece


def _search_children(piece: Piece, seq: list, plan: Optional[list], behind: tuple, ahead: tuple, st: _Route,
                     make_kept: Optional[Callable] = None, refuse: Optional[str] = None) -> None:
    """The children of a split, in path order. `seq`: the minima A, ..., B; `plan`: per consecutive pair "leaf"
    (the step the parent's transition state makes) or "todo". With `refuse`, the todo pieces are not searched
    and carry that status."""
    keys = [_Key(s, st.same) for s in seq]
    todo = []
    for i in range(len(seq) - 1):
        x, y = seq[i], seq[i + 1]
        kind = plan[i] if plan else "todo"
        if kind == "leaf":
            child = make_kept(st.new(x, y, piece.depth + 1, kept=True))
            st.on_piece(child, piece.index, "started")
            st.on_piece(child, piece.index, "finished")
            piece.children.append(child)
        elif refuse:
            piece.children.append(_unsearched(st, x, y, piece.depth + 1, refuse, piece.index))
        elif not st.on_target(x, y):
            st.n_steps -= 1
            piece.rejected.append((x, y))
            st.events.append({"event": "direct_only_not_run", "parent": piece.index})
        else:
            child = st.new(x, y, piece.depth + 1)
            piece.children.append(child)
            todo.append((child, behind + tuple(keys[:i]), tuple(keys[i + 2:]) + ahead))
    for child, bh, ah in todo:
        _piece(child, piece.index, bh, ah, st)


def _piece(piece: Piece, parent: Optional[int], behind: tuple, ahead: tuple, st: _Route) -> Piece:
    """Search `piece`; `behind` / `ahead`: the route's minima before its start / after its end (species keys)."""
    A, B, depth = piece.start, piece.end, piece.depth
    st.on_piece(piece, parent, "started")
    if st.same(A, B) and not st.identity(A, B):      # an identity piece (team47 A1) is searched
        st.n_steps -= 1
        piece.status = "identical_endpoints"
        st.on_piece(piece, parent, "finished")
        return piece

    def run(step: Callable, band_split: bool) -> Optional[StepResult]:
        why = st.over()
        if why:
            piece.status = why
            return None
        st.started()
        st.calls += 1
        return step(A, B, band_split)

    def attempt(step: Callable) -> tuple[Optional[StepResult], bool]:
        """One step of this piece (two when a band split is refused); (result, True) when the piece was split
        at the string's minima (its children are searched then)."""
        res = run(step, may_split(depth, st.n_steps, 1, st.p)[0])
        if res is not None and res.verdict == "band_minima":
            e_top = float(np.max(res.path["energies"]))
            mins = [m for m in res.band_minima if accept_minimum(float(m["energy"]), e_top, st.e_floor, st.p)[0]]
            ok, why = may_split(depth, st.n_steps, len(mins), st.p) if mins else (False, "no minimum accepted")
            if ok:
                piece.result = res
                piece.info.update(split="minima", n_children=len(mins) + 1)
                st.n_steps += len(mins)
                st.events.append({"event": "split_band", "piece": piece.index, "n": len(mins)})
                st.on_piece(piece, parent, "finished")
                _search_children(piece, [A, *[m["structure"] for m in mins], B], None, behind, ahead, st)
                return res, True
            st.events.append({"event": "band_split_refused", "piece": piece.index, "why": why})
            piece.result = res                     # kept if a budget ends the piece before its second step
            res = run(step, False)
        return res, False

    def decide(res: StepResult) -> tuple:
        """The step labelled its IRC ends against this piece; here against the route."""
        ends = [e["structure"] for e in res.irc["ends"]]
        labels = tuple(lab if lab != "new" else label_end(_Key(s, st.same), _Key(A, st.same), _Key(B, st.same),
                                                          behind, ahead)
                       for lab, s in zip(res.labels, ends))
        return labels, after_connect(labels, bool(res.irc.get("ends_same_molecule")))

    res, split_at_minima = attempt(st.step)
    if split_at_minima:
        return piece
    if res is not None:
        # the fallback's trigger: the FSM step gave no accepted step and no split (a failed stage, or "retry")
        case = fallback_case(res, *decide(res)) if res.verdict != "failed" else fallback_case(res, None, None)
        if st.fallback_step is not None and case is not None:
            first = res
            reason = (f"[{case}] {res.path_method} step failed at stage {res.stage}: {res.reason}" if res.verdict == "failed"
                      else f"[{case}] {res.path_method} step unconnected: IRC ends {list(decide(res)[0])}")[:500]
            piece.result = res                     # kept if a budget stops the fallback
            st.events.append({"event": "fallback", "piece": piece.index, "method": st.fallback_name, "reason": reason})
            res, split_at_minima = attempt(st.fallback_step)
            if res is not None:
                res = dataclasses.replace(res, fallback_reason=reason, fallback_case=case, other_attempt=first.to_dict())
                if split_at_minima:
                    piece.result = res
                    return piece
                if res.verdict == "failed" and first.verdict != "failed":
                    # GSM got less far than FSM: the piece keeps the FSM step, whose converged TS and IRC are
                    # stored with it; the GSM attempt is its record
                    res = dataclasses.replace(first, fallback_reason=reason, fallback_case=case,
                                              other_attempt=res.to_dict())
            else:                                  # a budget stopped the fallback: the FSM step stands
                piece.info["fallback_not_run"] = piece.status
                piece.status = ""
                res = dataclasses.replace(first, fallback_reason=reason, fallback_case=case)
    if res is None:
        st.on_piece(piece, parent, "finished")
        return piece
    piece.result = res
    if res.verdict == "failed":
        piece.status = "failed"
        st.on_piece(piece, parent, "finished")
        return piece

    ends = [e["structure"] for e in res.irc["ends"]]
    e_ends = [float(e["energy"]) for e in res.irc["ends"]]
    e_ts = float(res.ts["energy"])
    labels, decision = decide(res)
    piece.info.update(labels=list(labels), decision=decision)
    st.events.append({"event": "piece", "piece": piece.index, "depth": depth, "labels": list(labels),
                      "decision": decision})
    named = {"A": A, "B": B, "e0": ends[0], "e1": ends[1]}
    energies = {"e0": e_ends[0], "e1": e_ends[1]}
    for k, lab in zip(("e0", "e1"), labels):       # the IRC's own end stands for A or B in the step it makes
        if lab in ("A", "B"):
            energies[lab] = energies[k]

    if decision == "leaf":
        a, b = ("e0", "e1") if labels[0] == "A" else ("e1", "e0")
        piece.step = (named[a], named[b], (energies[a], e_ts, energies[b]))
    elif decision == "shortcut":
        side = shortcut_side(labels)
        a, b = ("e0", "e1") if (labels[0] == "A") == (side == "forward") else ("e1", "e0")
        piece.step = (named[a], named[b], (energies[a], e_ts, energies[b]))
        piece.info["shortcut"] = side
    elif decision in ("split", "split2"):
        first_nearer_a = _distance(ends[0], A) <= _distance(ends[1], A)
        plan = pieces(labels, first_nearer_a)
        refuse = None
        for k, lab in zip(("e0", "e1"), labels):
            if lab == "new" and refuse is None:
                ok, why = accept_minimum(energies[k], e_ts, st.e_floor, st.p)
                refuse = None if ok else "minimum_rejected"
                if not ok:
                    piece.info["refused"] = f"{k} {why}"
        if refuse is None:
            ok, why = may_split(depth, st.n_steps, len(plan) - 1, st.p)
            if ok:
                st.n_steps += len(plan) - 1
            else:
                refuse = "depth_limit" if "depth" in why else "leaf_limit"
                piece.info["refused"] = why
        if refuse:
            st.events.append({"event": "split_refused", "piece": piece.index, "why": piece.info["refused"]})
        piece.info.update(split="irc", n_children=len(plan))
        if decision == "split2":       # two new molecules X -> Y: the step may belong to an unrelated channel
            piece.info["off_path_step"] = True
            st.events.append({"event": "off_path_step", "piece": piece.index})
        st.on_piece(piece, parent, "finished")

        def make_kept(child: Piece) -> Piece:
            # the IRC ends themselves, in path order (an end labelled A or B is the IRC's conformer of it)
            x, y = next((pc[1], pc[2]) for pc in plan if pc[0] == "leaf")
            ex = {"A": "e0" if labels[0] == "A" else "e1", "B": "e0" if labels[0] == "B" else "e1"}
            x, y = ex.get(x, x), ex.get(y, y)
            child.result, child.step = res, (named[x], named[y], (energies[x], e_ts, energies[y]))
            child.info.update(labels=list(labels), decision=decision, kept_from=piece.index)
            if decision == "split2":
                child.info["off_path_step"] = True
            return child

        seq = [named[plan[0][1]]] + [named[pc[2]] for pc in plan]
        _search_children(piece, seq, [pc[0] for pc in plan], behind, ahead, st, make_kept, refuse)
        return piece
    else:
        piece.status = "unconnected"
    st.on_piece(piece, parent, "finished")
    return piece


def fallback_case(res: StepResult, labels, decision) -> Optional[str]:
    """Why a step gives the piece neither an accepted step nor a split (the GSM fallback's case code), or None:
    "failed_<stage>"; for an IRC whose ends are labelled against the route: "same_A" / "same_B" (both ends the
    piece's start / end), "same_new" (two new ends of one molecule), "back" (A + a route minimum behind, or B +
    one ahead), "route_minima" (both ends route minima outside the piece), "other_<labels>"."""
    if res.verdict == "failed":
        return f"failed_{res.stage}"
    if decision != "retry":
        return None
    lab = sorted(labels)
    if lab in (["A", "A"], ["B", "B"]):
        return f"same_{lab[0]}"
    if lab == ["new", "new"]:
        return "same_new"
    if lab in (["A", "behind"], ["B", "ahead"]):
        return "back"
    if all(x in ("ahead", "behind") for x in lab):
        return "route_minima"
    return "other_" + "_".join(lab)


def _distance(a: dict, b: dict) -> float:
    return float(np.linalg.norm(np.asarray(a["geometry"], float) - np.asarray(b["geometry"], float)))


# ---------------------------------------------------------------- the tree a profile's run writes
_STATUS = {"depth_limit": "depth_limit_reached", "leaf_limit": "leaf_limit_reached"}


class StepData:
    """What a tree node holds for one step of the splitter: the paths (`chain_trajectory`, the last one is the
    node's path), the transition state (`ts_node`) and the IRC (`irc_chain`) when the node is a leaf with one,
    the step's record. `converged`: the transition state converged with one imaginary mode and its IRC and both
    end checks finished."""

    path_method_used = "FSM"
    fallback_reason = None

    def __init__(self, chains: list, result: StepResult, *, ts_node=None, irc_chain=None, irc_failed=None,
                 record: Optional[dict] = None):
        self.chain_trajectory = list(chains)
        self.optimized = self.chain_trajectory[-1]
        self.initial_chain = self.chain_trajectory[0]
        self.result, self.ts_node, self.irc_chain, self.irc_failed = result, ts_node, irc_chain, irc_failed
        self.irc_step = record or {}
        self.path_method_used = result.path_method            # tree.json: which string the node's step used
        self.fallback_reason = result.fallback_reason
        self.converged = bool(result.verdict in ("elementary", "split", "unconnected"))
        self.search_converged = self.converged                # what tree.json's `converged` reads (tree_log)

    def write_to_disk(self, fp: Path, write_history=True, write_qcio: bool = False):
        from mepd.chain import Chain
        from mepd.pathminimizers.pathminimizer import PathMinimizer

        fp = Path(fp)
        PathMinimizer.write_to_disk(self, fp, write_history=write_history, write_qcio=write_qcio)
        stem = fp.parent / fp.stem
        if self.ts_node is not None:
            Chain.model_validate({"nodes": [self.ts_node], "parameters": self.optimized.parameters}).write_to_disk(
                Path(f"{stem}_ts.xyz"))
        if self.irc_chain is not None:
            self.irc_chain.write_to_disk(Path(f"{stem}_irc.xyz"))
        if self.irc_failed:
            # the follow-up's own format (cli_common): the reason, then the IRC numerics it failed under, so
            # mepd channels does not count this IRC as owed and run it again
            from mepd.cli_common import IRC_FAILED_EPOCH_PREFIX, _irc_epoch

            Path(f"{stem}_irc_failed.txt").write_text(f"{self.irc_failed}\n{IRC_FAILED_EPOCH_PREFIX}{_irc_epoch()}\n")
        Path(f"{stem}_step.json").write_text(json.dumps({"irc_step": self.irc_step, **self.result.to_dict()}))


def _node(structure: dict, energy: Optional[float]):
    """A StructureNode of a step result's structure, carrying the energy the step recorded for it (so paths
    made of it are written with their energies and no engine is asked again)."""
    node = structure_node(structure)
    if energy is not None:
        node._cached_energy = float(energy)
    return node


def _chain(structures, energies, parameters):
    from mepd.chain import Chain

    return Chain.model_validate({"nodes": [_node(s, e) for s, e in zip(structures, energies)], "parameters": parameters})


def _record(piece: Piece) -> dict:
    res = piece.result
    rec = {"verdict": res.verdict, "stage": res.stage, "reason": res.reason, "end_labels": piece.info.get("labels"),
           "decision": piece.info.get("decision"), "path_method": res.path_method,
           "fallback_reason": res.fallback_reason, "fallback_case": res.fallback_case}
    if res.other_attempt:
        rec["other_attempt"] = {k: res.other_attempt.get(k) for k in ("path_method", "verdict", "stage", "reason")}
    if res.ts_starts:   # the TS search's starts: each candidate's image, outcome, energy, imaginary mode; the chosen one
        rec["ts_starts"] = {"n": res.ts_starts.get("n"), "chosen_image": res.ts_starts.get("chosen_image"),
                            "candidates": [{k: c.get(k) for k in ("image", "outcome", "energy", "imaginary_cm")}
                                           for c in res.ts_starts.get("candidates") or []]}
    for k in ("shortcut", "shortcut_applies", "bypassed_by_shortcut", "kept_from", "refused", "fallback_not_run",
              "off_path_step"):
        if k in piece.info:
            rec[k] = piece.info[k]
    return rec


def tree_node(piece: Piece, parameters, with_children: bool = True):
    """The TreeNode of a piece (and, with `with_children`, of everything below it)."""
    from mepd.TreeNode import TreeNode

    res = piece.result
    node = TreeNode(data=None, children=[], index=int(piece.index))
    string = (_chain(res.path["structures"], res.path["energies"], parameters)
              if res is not None and res.path and res.path.get("structures") else None)
    ends = _chain([piece.start, piece.end], [None, None], parameters)
    if res is None:
        node.leaf_status = _STATUS.get(piece.status, piece.status)
    elif piece.status == "failed" and res.stage in ("path", "ts"):
        node.leaf_status = f"{res.stage}_failed"
        node.leaf_error_type, node.leaf_error, node.leaf_traceback = f"stage {res.stage}", res.reason, ""
        node.failed_chain = string if string is not None else ends
        node.step_record = {"path_method_used": res.path_method, "fallback_reason": res.fallback_reason,
                            "irc_step": _record(piece)}        # tree.json (tree_log.node_record): which attempts failed
    else:
        ts = irc = failed = None
        chains = [string]
        if res.ts and res.ts.get("energy") is not None and not piece.children:
            ts = _node(res.ts["structure"], res.ts["energy"])
            ts.converged = True
        if ts is not None and res.irc and res.verdict != "failed":
            e = res.irc["ends"]
            irc = _chain([e[0]["structure"], *res.irc["path"]["structures"], e[1]["structure"]],
                         [e[0]["energy"], *res.irc["path"]["energies"], e[1]["energy"]], parameters)
        if piece.status == "failed":
            failed = f"stage {res.stage}: {res.reason}"
            node.leaf_status = "irc_failed"
        elif piece.status:
            node.leaf_status = _STATUS.get(piece.status, piece.status)
        if piece.step is not None:
            # An accepted step's path is its IRC, minimized end to minimized end, in path order (x -> y); the
            # string stays in the node's history and in node_<k>_step.json ("path", the string).
            x, y, (ex, e_ts, ey) = piece.step
            e = res.irc["ends"] if res.irc else None
            if irc is not None and x is e[0]["structure"] and y is e[1]["structure"]:
                step_chain = irc
            elif irc is not None and x is e[1]["structure"] and y is e[0]["structure"]:
                step_chain = _chain([e[1]["structure"], *reversed(res.irc["path"]["structures"]), e[0]["structure"]],
                                    [e[1]["energy"], *reversed(res.irc["path"]["energies"]), e[0]["energy"]], parameters)
            else:   # no IRC on the node (should not happen for an accepted step): its three points
                step_chain = _chain([x, res.ts["structure"], y], [ex, e_ts, ey], parameters)
            chains = [step_chain] if piece.kept else [string, step_chain]
        node.data = StepData(chains, res, ts_node=ts, irc_chain=irc, irc_failed=failed, record=_record(piece))
        if piece.children or piece.rejected:
            node.split_criterion = piece.info.get("split", "irc")
    if piece.rejected:
        node.rejected_chains = [_chain([a, b], [None, None], parameters) for a, b in piece.rejected]
        if not piece.children:
            node.rejected_chain = node.data.optimized if node.data is not None else ends
            node.data, node.leaf_status = None, "offtarget_split_rejected"
    if with_children:
        node.children = [tree_node(c, parameters) for c in piece.children]
    return node


def run_tree(inputs, input_chain, tree_node_index: int = 0):
    """The recursive path search of `input_chain`'s two ends with the profile `inputs` (RunInputs, step_verdict
    "irc"): the TreeNode tree MSMEP's callers write and read."""
    from mepd import search_control, tree_log
    from mepd.chain import Chain
    from mepd.compare import same_molecule
    from mepd.compute import energies
    from mepd.irc_step import fallback_method, is_identity_pair, run_step, settings_from
    from mepd.species_paper import from_inputs as paper_species_test

    if isinstance(input_chain, list):
        input_chain = Chain.model_validate({"nodes": input_chain, "parameters": inputs.chain_inputs})
    pmi, engine, parameters = inputs.path_min_inputs, inputs.engine, inputs.chain_inputs
    settings = settings_from(inputs)
    start, end = input_chain[0], input_chain[-1]
    limit = getattr(pmi, "recursive_split_max_depth", None)
    params = SplitParams(band_min_drop_kcal=settings["band_min_drop_kcal"])
    if limit is not None:
        params = SplitParams(max_depth=min(params.max_depth, max(0, int(limit))), band_min_drop_kcal=params.band_min_drop_kcal)

    nodes: dict = {}                       # id of a plain structure -> its StructureNode (bond graphs are built once)

    def as_node(s: dict):
        if id(s) not in nodes:
            nodes[id(s)] = (s, structure_node(s))
        return nodes[id(s)][1]

    a, b = plain_structure(start), plain_structure(end)
    nodes[id(a)], nodes[id(b)] = (a, start), (b, end)
    # [path_min_inputs] species_test = "paper": the paper's species test decides (mepd/species_paper.py); the
    # convention reads the dataset's SMILES of a side only against this pair's own ends, the search's species
    species = paper_species_test(inputs)
    side_smiles = species.side_smiles if species is not None else {}

    def smiles_of(x: dict):
        return side_smiles.get("start") if x is a else side_smiles.get("end") if x is b else None

    def same(x: dict, y: dict, stereo: bool = True) -> bool:
        if x is y:
            return True
        if species is not None and stereo:
            if y is a or y is b:
                x, y = y, x           # a pair end plays the listed endpoint
            return species.same(as_node(x), as_node(y), smiles=smiles_of(x))
        return bool(same_molecule(as_node(x), as_node(y), stereo=stereo))
    direct_only = bool(getattr(pmi, "direct_only", False))
    step_string = step_string_method(pmi)
    fallback = fallback_method(pmi)            # "GSM" (default), "NEB" or None

    def on_target(x: dict, y: dict) -> bool:
        return not direct_only or any(same(s, q, stereo=False) for s in (x, y) for q in (a, b))

    def on_piece(piece: Piece, parent: Optional[int], event: str) -> None:      # the live record `mepd web` reads
        try:
            if event == "started":
                tree_log.started(piece.index, parent, piece.depth,
                                 _chain([piece.start, piece.end], [None, None], parameters))
            else:
                tree_log.finished(piece.index, tree_node(piece, parameters, with_children=False),
                                  piece.info.get("n_children"))
        except Exception:
            pass

    def identity(x: dict, y: dict) -> bool:
        if species is not None:
            return x is not y and species.identity(as_node(x), as_node(y))
        return x is not y and is_identity_pair(as_node(x), as_node(y))

    paper = {} if species is None else {"species": species}

    def ends_smiles(x: dict, y: dict) -> dict:
        return {} if species is None else {"end_smiles": (smiles_of(x), smiles_of(y))}

    if same(a, b) and not identity(a, b):
        e_floor = 0.0                      # nothing is searched: the root is "identical_endpoints", as today
    else:
        e_floor = float(np.min(energies([start, end], engine)))
    root, summary = split_route(
        a, b, step=lambda x, y, band_split: run_step(as_node(x), as_node(y), engine, settings, band_split=band_split,
                                                     path_method=step_string, **paper, **ends_smiles(x, y)),
        same=same, e_floor=e_floor, params=params, over=lambda: search_control.search_over(pmi),
        started=lambda: search_control.count_path_search(pmi), on_target=on_target, on_piece=on_piece,
        first_index=int(tree_node_index),
        fallback_step=(lambda x, y, band_split: run_step(as_node(x), as_node(y), engine, settings, band_split=band_split,
                                                         path_method=fallback, **paper, **ends_smiles(x, y)))
        if fallback else None,
        identity=identity, fallback_name=fallback or "GSM")
    tree = tree_node(root, parameters)
    if species is not None:
        summary["species_test"] = species.summary()      # how the paper's test decided (a record)
    tree.irc_split_summary = summary
    if tree.data is not None:
        tree.data.irc_step["route"] = summary          # into node_<root>_step.json and tree.json
    tree.parallel_failures = []
    return tree


def export_leaf_files(tree_dir: Path, ts_dir: Path, label_prefix: str) -> list[str]:
    """Copy each leaf's stored transition state and IRC from a tree folder to `ts_dir` as <label>.xyz and
    <label>_irc.xyz (with their energy files), where a follow-up looks for a leaf's finished results; an IRC
    that failed leaves <label>_irc_failed.txt. The labels are `_ts_guess_tasks_from_tree`'s, the follow-up's
    own. A file already there is never overwritten; each file is written under a temporary name and moved into
    place (readers may be looking while pairs still run), the transition state last (it marks the leaf as
    done). Nothing happens for a tree without stored files. Returns the labels written."""
    import os
    from types import SimpleNamespace

    from mepd.cli_common import _ts_guess_tasks_from_tree

    tree_dir, ts_dir = Path(tree_dir), Path(ts_dir)
    written = []
    for ts_fp in sorted(tree_dir.glob("node_*_ts.xyz")):
        k = int(ts_fp.stem.split("_")[1])
        leaf = SimpleNamespace(index=k, data=SimpleNamespace(chain_trajectory=[SimpleNamespace(get_ts_node=lambda: None)]))
        label = _ts_guess_tasks_from_tree(SimpleNamespace(ordered_leaves=[leaf]), label_prefix)[0][0]
        if (ts_dir / f"{label}.xyz").exists():
            continue
        ts_dir.mkdir(parents=True, exist_ok=True)

        def put(src: Path, dst: Path, text: Optional[str] = None) -> None:
            if dst.exists() or (text is None and not src.exists()):
                return
            tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
            tmp.write_text(text) if text is not None else shutil.copyfile(src, tmp)
            os.replace(tmp, dst)

        try:
            step = json.loads((tree_dir / f"node_{k}_step.json").read_text())
            same_ends = bool((step.get("irc") or {}).get("ends_same_molecule"))
        except Exception:
            same_ends = False
        for src, dst in ((f"node_{k}_irc", f"{label}_irc"), (f"node_{k}_ts", label)):
            for suffix in (".energies", ".gradients", "_grad_shapes.txt", ".xyz"):
                if dst == label and suffix == ".xyz":      # before the file that marks "done": the notes beside it
                    put(tree_dir / f"node_{k}_irc_failed.txt", ts_dir / f"{label}_irc_failed.txt")
                    if same_ends and (ts_dir / f"{label}_irc.xyz").exists():
                        put(Path(), ts_dir / f"{label}_check_failed.txt", SAME_ENDS_NOTE + "\n")
                put(tree_dir / f"{src}{suffix}", ts_dir / f"{dst}{suffix}")
        written.append(label)
    return written
