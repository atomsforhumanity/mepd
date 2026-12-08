"""MODEL-TS: a generative model's TS guess in place of the freezing string.

    path_min_method = "MODEL-TS"
    [path_min_inputs]
    model = "geodesic"          # a `mepd generate models` name, a model .toml, or pkg.mod:func
    n_guesses = 1               # guesses asked for; tried in the model's order until one joins or splits the pair
    fallback = "FSM-TS"         # FSM-TS | GSM | NEB | none: what searches the pair when no guess does

Everything after the guess is FSM-TS's: the TS optimization, one imaginary mode, the pseudo-IRC and its verdict
(elementary step, split at a new species, or not connected). So wherever FSM-TS runs (`mepd run`, channels,
networks), a model can stand in for the string, and `path_method_used` in the tree log says which made each step
(MODEL-TS, or the fallback's name).
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from mepd.chain import Chain
from mepd.elementarystep import ElemStepResults
from mepd.pathminimizers.fsm_ts import FSMTS, fsm_ts_defaults


def model_ts_defaults() -> dict:
    return {**fsm_ts_defaults(), "model": None, "model_options": {}, "n_guesses": 1, "model_seed": 0,
            "fallback": "FSM-TS"}


class _Rejected(Exception):
    """A guess did not give a TS that joins or splits the pair (there are more guesses to try)."""


@dataclass
class ModelTS(FSMTS):
    def __post_init__(self):
        super().__post_init__()
        for k, v in model_ts_defaults().items():
            if not hasattr(self.parameters, k):
                setattr(self.parameters, k, v)
        self.path_method_used = "MODEL-TS"
        self.log_name = "MODEL-TS"
        self.model_run: dict = {}
        self._more_guesses = False

    def _p(self, key: str):
        return getattr(self.parameters, key, model_ts_defaults().get(key))

    def _guess_line(self, chain, peak: float) -> str:
        return f"optimizing the TS from the model's guess ({peak:.1f} kcal/mol above the start)"

    def _guesses(self) -> list:
        from mepd.generative import pair_request, run
        from mepd.nodes.node import StructureNode
        from mepd.structures import load

        model = self._p("model")
        if not model:
            raise ValueError("MODEL-TS needs path_min_inputs.model (see `mepd generate models`).")
        start, end = self.initial_chain[0], self.initial_chain[-1]
        req = pair_request(StructureNode(structure=start.structure), StructureNode(structure=end.structure),
                           n=int(self._p("n_guesses") or 1), seed=int(self._p("model_seed") or 0))
        with tempfile.TemporaryDirectory(prefix="mepd-model-ts-") as tmp:
            resp = run(str(model), req, tmp, engine=self.engine, options=dict(self._p("model_options") or {}))
            answers = sorted(resp.answers, key=lambda a: -(a.score if a.score is not None else float("-inf")))
            nodes = []
            for a in answers:
                g = load(Path(resp.folder) / a.file, charge=int(start.structure.charge),
                         multiplicity=int(start.structure.multiplicity))
                if list(g.structure.symbols) == list(start.structure.symbols):
                    nodes.append(g)
        self.model_run = {"model": str(model), "answers": len(resp.answers), "usable": len(nodes)}
        return nodes

    def optimize_chain(self) -> ElemStepResults:
        if not self._p("do_elem_step_checks"):
            return super().optimize_chain()     # no TS check asked for: nothing for a guess to do
        try:
            guesses = self._guesses()
        except Exception as exc:
            return self._fallback(f"the model gave no guess ({type(exc).__name__}: {exc})"[:300])
        if not guesses:
            return self._fallback("the model gave no guess in the pair's atom order")
        self._log(f"{len(guesses)} TS guess(es) from model {self._p('model')}")
        start, end = self.initial_chain[0], self.initial_chain[-1]
        for k, g in enumerate(guesses):
            chain = Chain.model_validate({"nodes": [start.copy(), g, end.copy()],
                                          "parameters": self.initial_chain.parameters})
            self.engine.compute_energies(list(chain.nodes))
            # FSM-TS takes the chain's highest image as the guess: the model's must be it
            guess_chain = _GuessChain(chain)
            self.chain_trajectory = [chain]
            self._more_guesses = k < len(guesses) - 1
            try:
                result = self._ts_and_pseudo_irc(guess_chain)
            except _Rejected as exc:
                self._log(f"guess {k + 1} of {len(guesses)}: {exc}; trying the next")
                continue
            self.model_run["used"] = k
            return result
        raise AssertionError("unreachable")   # the last guess falls back or returns

    def _fallback_method(self):
        method = str(self._p("fallback") or "none").upper().replace("_", "-")
        return "FSM-TS" if method in ("FSM-TS", "FSMTS", "FSM") else super()._fallback_method()

    def _fallback(self, reason: str, fsm_chain=None) -> ElemStepResults:
        if self._more_guesses:
            raise _Rejected(reason)
        if self._fallback_method() != "FSM-TS":
            if isinstance(fsm_chain, _GuessChain):
                fsm_chain = fsm_chain.chain
            return super()._fallback(reason, fsm_chain)
        self._log(f"{reason}; searching this pair with FSM-TS", level="warning")
        first_reason = reason
        own = fsm_ts_defaults()
        from types import SimpleNamespace

        params = SimpleNamespace(**{**{k: getattr(self.parameters, k, v) for k, v in own.items()},
                                    **{k: v for k, v in vars(self.parameters).items()
                                       if k not in model_ts_defaults()},
                                    "fallback": "GSM"})
        fsm = FSMTS(initial_chain=self.initial_chain, engine=self.engine, optimizer=self.optimizer,
                    parameters=params, gi_inputs=self.gi_inputs, neb_optimizer=self.neb_optimizer)
        try:
            result = fsm.optimize_chain()
        finally:
            self.chain_trajectory = list(fsm.chain_trajectory) or self.chain_trajectory
            self.optimized = fsm.optimized
            self.grad_calls_made += fsm.grad_calls_made
            self.geom_grad_calls_made += fsm.geom_grad_calls_made
            self.ts_node, self.pseudo_irc = fsm.ts_node, fsm.pseudo_irc
            self.path_method_used = "FSM-TS" if fsm.path_method_used == "FSM" else fsm.path_method_used
            self.fallback_reason = first_reason + (f"; then {fsm.fallback_reason}" if fsm.fallback_reason else "")
        return result


class _GuessChain:
    """[start, guess, end] whose `get_ts_node()` is the guess even when an end lies higher."""

    def __init__(self, chain: Chain):
        self.chain = chain

    def get_ts_node(self):
        return self.chain[1]

    def __getattr__(self, name):
        return getattr(self.chain, name)

    def __getitem__(self, i):
        return self.chain[i]

    def __len__(self):
        return len(self.chain)
