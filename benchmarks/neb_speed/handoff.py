"""team42/handoff: today's NEB (mepd neb.py, CG, `mepd run` defaults) with the climbing image switched on
during the run and a gated early stop that hands the climbing image to a single-ended TS refiner, with a
fall-back to the band (handoff_gate.py holds the rule, as pure functions).

neb.py is not edited: `HandoffNEB` subclasses mepd's NEB and only wraps `update_chain` (one band evaluation
per call). After each evaluation it reads the band's arrays (X, E, G), asks the gate, and either
  - marks the highest image as climbing (do_climb) from the next step on (optimizer history reset once),
  - computes one axtb Hessian at the climbing image (the mode check; counted at the evaluate boundary as
    `mode_check`; when the gate passes, the refiner's own starting Hessian at that geometry is the cached one),
  - or stops the band by raising `HandOff` (a search_control.SearchStopped: MSMEP keeps the path as it stood).
The refiner is run_one's (mepd.find_ts at `mepd ts` defaults, qcopt) or Sella (same keywords, exact Hessian).
`fallback`: when the refiner fails, the TS is not first order, or its verified ends are R+R / P+P / two new
minima, the stopped band continues (climbing on, gate spent) to mepd's own convergence and its highest image
is refined again. A TS joining one end to a new minimum is not a fall-back: it is an intermediate for the
splitter (handoff_gate.after_refine).
"""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from handoff_gate import GateParams, GateState, gate_step, mode_check
from methods import Band, Method, _initial_chain, _plain, _run_inputs


def _neb_classes():
    from mepd.msmep import MSMEP
    from mepd.neb import NEB
    from mepd.search_control import SearchStopped

    class HandOff(SearchStopped):
        """The gate stopped the band; `chain` is the band at the hand-off, `ci` its climbing image."""

        def __init__(self, chain, ci: int):
            super().__init__(chain)
            self.ci = ci

    class HandoffNEB(NEB):
        gate: GateParams | None = None
        gate_state: GateState = GateState()

        def _start_gate(self, gate: GateParams | None, state: GateState | None = None):
            self.gate = gate
            self.gate_state = state or GateState()
            self.gate_events: list[dict] = []
            self._next_id = 0
            self._chain_ids: list = []
            self.handoff_ci = None

        def _ids(self, n: int) -> list:
            """Image ids of the band just evaluated: the images keep theirs while the band keeps its size
            (the optimizer moves them); when it changes size (upsampling, insertion) all get new ids."""
            if len(self._chain_ids) != n:
                self._chain_ids = list(range(self._next_id, self._next_id + n))
                self._next_id += n
            return list(self._chain_ids)

        def _mark_climbing(self, chain):
            ci = int(np.argmax(chain.energies[1:-1])) + 1
            for i, node in enumerate(chain.nodes):
                node.do_climb = i == ci
            chain.nodes[ci].converged = False            # a climbing image is never frozen

        def update_chain(self, chain):
            if self.gate_state.climbing:
                if not chain._energies_already_computed:     # (a restarted band) needed for this step anyway
                    self.engine.compute_gradients(chain)
                self._mark_climbing(chain)
            new = super().update_chain(chain)
            if self.gate is None or self.gate_state.stopped:
                return new
            X = np.asarray(new.coordinates, float)
            E = np.asarray(new.energies, float)
            G = np.asarray(new.gradients, float)
            if self.gate_state.f0 is None:               # F0: the first band evaluated (the start path)
                s0, _, i0 = gate_step(GateState(), self.gate, chain.coordinates, chain.energies,
                                      np.asarray(chain.gradients, float))
                self.gate_state = replace(self.gate_state, f0=i0["fmax"])
            self.gate_state, action, info = gate_step(self.gate_state, self.gate, X, E, G, self._ids(len(new)))
            info["action"] = action
            if action == "climb_on":
                self._reset_optimizer_history()
            elif action == "check_mode":
                H = self._handoff_mode_check(new[info["ci"]])
                self.gate_state, ok, minfo = mode_check(self.gate_state, self.gate, H, X, E, info["ci"], info["f_ci"])
                info.update(minfo)
                action = "stop" if ok else "continue"
            info["step"] = len(self.chain_trajectory)
            self.gate_events.append({k: _plain(v) for k, v in info.items()})
            if action == "stop":
                self.handoff_ci = info["ci"]
                raise HandOff(new, info["ci"])
            return new

        def _handoff_mode_check(self, node):
            return np.asarray(self.engine.compute_hessian(node), dtype=float)

    class HandoffMSMEP(MSMEP):
        gate: GateParams | None = None

        def _construct_path_minimizer(self, initial_chain):
            n = HandoffNEB(initial_chain=initial_chain, parameters=self.inputs.path_min_inputs,
                           optimizer=self._build_neb_optimizer(), engine=self.inputs.engine)
            n._start_gate(self.gate)
            return n

    return HandOff, HandoffNEB, HandoffMSMEP


def _guess_of(chain, eng, ci=None):
    if chain is None or len(chain) <= 2:
        return None
    guess = chain[ci] if ci is not None else chain.get_ts_node()
    if guess._cached_energy is None:
        eng.compute_energies([guess])
    return guess


def handoff_method(name: str, gate: GateParams, refiner: str = "qcopt") -> Method:
    def settings(seed):
        ri = _run_inputs("NEB", seed)
        return {"kind": "mepd+handoff", "path_min_method": "NEB", "path_min_inputs": _plain(vars(ri.path_min_inputs)),
                "optimizer": _plain(ri.optimizer), "chain_inputs": _plain(ri.chain_inputs),
                "gi_inputs": _plain(ri.gi_inputs), "gate": asdict(gate), "gate_force": "max atomic |g_perp|, Eh/bohr",
                "mode_estimate": "axtb analytic Hessian at the climbing image (rigid-body projected)",
                "refiner": {"program": refiner, "keywords": "TSInputs().find_ts_keywords (mepd ts defaults)"},
                "fallback": "continue the stopped band (climbing on, gate spent) to mepd's convergence; refine its "
                            "highest image; on refine failure, not first order, or ends R+R/P+P/other+other"}

    def run_band(R, P, eng, seed, outdir):
        _, _, HandoffMSMEP = _neb_classes()
        ri = _run_inputs("NEB", seed)
        ri.engine = eng
        msmep = HandoffMSMEP(inputs=ri)
        msmep.gate = gate
        n, elem = msmep.run_minimize_chain(_initial_chain(R, P, ri))
        chain = getattr(n, "optimized", None) or (n.chain_trajectory[-1] if n.chain_trajectory else None)
        handed = n.handoff_ci is not None
        guess = _guess_of(chain, eng, n.handoff_ci if handed else None)
        info = {"handed_off": handed, "converged": bool(getattr(n, "converged", False)),
                "guess_from": "climbing_image_at_handoff" if handed else "highest_image",
                "is_elem_step": getattr(elem, "is_elem_step", None),
                "splitting_criterion": getattr(elem, "splitting_criterion", None),
                "n_images": len(chain) if chain is not None else None, "gate_events": n.gate_events,
                "gate_final": {k: _plain(v) for k, v in asdict(n.gate_state).items() if k != "log"},
                "steps": {"chain_trajectory": len(n.chain_trajectory or [])}}
        return Band(chain=chain, guess=guess, info=info, resume=n if handed else None)

    def fallback(band, eng, outdir):
        """Continue the stopped band to mepd's own convergence (climbing on, no more hand-off)."""
        from mepd.errors import NoneConvergedException

        prev = band.resume
        if prev is None:
            return None
        _, HandoffNEB, _ = _neb_classes()
        start = band.chain.copy()
        n = HandoffNEB(initial_chain=start, parameters=prev.parameters, optimizer=prev.optimizer, engine=eng)
        n._start_gate(None, replace(prev.gate_state, climbing=True, stopped=True))
        n._reset_optimizer_history()
        converged = True
        try:
            n.optimize_chain()
        except NoneConvergedException:
            converged = False
        chain = n.optimized or (n.chain_trajectory[-1] if n.chain_trajectory else start)
        guess = _guess_of(chain, eng)
        info = {**band.info, "fallback": {"converged": converged, "steps": len(n.chain_trajectory or []),
                                          "n_images": len(chain)}}
        return Band(chain=chain, guess=guess, info=info)

    refine = None
    if refiner == "sella":
        def refine(guess, eng):
            import mepd
            from mepd.inputs import TSInputs

            old = eng.ts_optimizer
            eng.ts_optimizer = "sella"
            try:
                return mepd.find_ts(guess, eng, **TSInputs().find_ts_keywords(eng))
            finally:
                eng.ts_optimizer = old
    return Method(name=name, run_band=run_band, settings=settings, refine=refine, fallback=fallback)


def register(methods: dict) -> None:
    """The arm's named configurations (thresholds fixed here; the sweep adds its own names)."""
    for m in [
        handoff_method("handoff_rec", GateParams()),                       # the recommended setting
        handoff_method("handoff_rec_sella", GateParams(), refiner="sella"),
        # the first setting tried (runs/ho-s0-a), kept under its names for its recorded results
        handoff_method("handoff", GateParams(stop_frac=0.2, cos_min=0.85)),
        handoff_method("handoff_sella", GateParams(stop_frac=0.2, cos_min=0.85), refiner="sella"),
        handoff_method("handoff_noalign", GateParams(stop_frac=0.2, cos_min=None)),
    ]:
        methods[m.name] = m
    for cf in (0.5, 0.65, 0.8):
        for sf in (0.05, 0.1, 0.2, 0.31, 0.5, 0.65, 0.8):
            for cm in (0.5, 0.7, 0.85, 0.95, None):
                for lt in (1, 2):
                    nm = f"ho_c{cf:g}_s{sf:g}_a{cm if cm is not None else 'off'}_l{lt}"
                    methods[nm] = handoff_method(nm, GateParams(climb_frac=cf, stop_frac=sf, cos_min=cm, latch=lt))
                    methods[nm + "_sella"] = handoff_method(nm + "_sella", GateParams(
                        climb_frac=cf, stop_frac=sf, cos_min=cm, latch=lt), refiner="sella")
