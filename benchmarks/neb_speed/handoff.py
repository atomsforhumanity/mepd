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

`core_handoff_method`: the same gate on team42/core's portable NEB (mepd/pathminimizers/neb_core.py, its
recommended FIRE 2.0 + rigid-motion-free tangent + DyNEB + climbing during the run), through neb_core.run's
hooks only (evaluate, progress, stop): neb_core is not edited.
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


def _sella_refine(guess, eng):
    """mepd.find_ts at `mepd ts` defaults with the engine's Sella route (exact starting Hessian)."""
    import mepd
    from mepd.inputs import TSInputs

    old = eng.ts_optimizer
    eng.ts_optimizer = "sella"
    try:
        return mepd.find_ts(guess, eng, **TSInputs().find_ts_keywords(eng))
    finally:
        eng.ts_optimizer = old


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

    return Method(name=name, run_band=run_band, settings=settings, refine=_sella_refine if refiner == "sella" else None,
                  fallback=fallback)


# ---------------------------------------------------------------- the gate on team42/core's portable NEB (neb_core)
def _handoff_mode_check(eng, node):
    """One axtb Hessian at the climbing image (labelled mode_check at the evaluate boundary)."""
    return np.asarray(eng.compute_hessian(node), dtype=float)


class _CoreGate:
    """The gate beside neb_core.run, through its hooks only: `evaluate` (records each image's last computed
    X, E, G by id), `progress` (one gate decision per step on the band just evaluated) and `stop` (True once
    the gate handed off). neb_core switches its own climbing image on (climb="during", its absolute
    threshold); the gate decides only the stop and treats every step as a candidate step (its climb rule
    on the band's largest force does not apply: DyNEB keeps far images frozen with their forces)."""

    def __init__(self, eng, template, gate: GateParams | None, state: GateState | None = None):
        self.eng, self.template, self.gate = eng, template, gate
        self.state = state or GateState()
        self.values: dict = {}
        self.events: list[dict] = []
        self.handoff = None                    # (ids, X, E, G, ci) of the band handed off

    def evaluate(self, X_list, ids):
        E, G = self.eng.evaluate(X_list, ids)
        for i, x, e, g in zip(ids, X_list, E, G):
            self.values[i] = (np.asarray(x, float).copy(), float(e), np.asarray(g, float))
        return E, G

    def band(self, ids):
        X = np.array([self.values[i][0] for i in ids])
        E = np.array([self.values[i][1] for i in ids])
        G = np.array([self.values[i][2] for i in ids])
        return X, E, G

    def progress(self, ev):
        if self.gate is None or self.state.stopped or self.handoff is not None or ev.get("phase") != "band":
            return
        ids = list(ev["ids"])
        X, E, G = self.band(ids)
        self.state = replace(self.state, climbing=True)
        self.state, action, info = gate_step(self.state, self.gate, X, E, G, ids)
        if action == "check_mode":
            node = self.template.update_coords(X[info["ci"]])
            H = _handoff_mode_check(self.eng, node)
            self.state, ok, minfo = mode_check(self.state, self.gate, H, X, E, info["ci"], info["f_ci"])
            info.update(minfo)
            action = "stop" if ok else "continue"
        info.update(action=action, step=ev.get("step"))
        self.events.append({k: _plain(v) for k, v in info.items()})
        if action == "stop":
            self.handoff = (ids, X, E, G, info["ci"])

    def stop(self):
        return self.handoff is not None


def _nodes_of(template, X, E, G):
    from mepd.fakeoutputs import FakeQCIOOutput, FakeQCIOResults
    from mepd.nodes.nodehelpers import update_node_cache

    nodes = []
    for x, e, g in zip(X, E, G):
        nd = template.update_coords(np.asarray(x))
        update_node_cache([nd], [FakeQCIOOutput.model_validate({"results": FakeQCIOResults.model_validate(
            {"energy": float(e), "gradient": g})})])
        nodes.append(nd)
    return nodes


def core_handoff_method(name: str, gate: GateParams, refiner: str = "qcopt", **core_settings) -> Method:
    """The gate on neb_core (team42/core), its recommended NEB by default: FIRE 2.0, rigid-motion-free
    tangent, DyNEB freezing, climbing image during the run. The gate's own climb rule is off (neb_core
    climbs); its forces use the same rigid-motion-free tangent. F0: the climbing-candidate force is
    relative to the largest perpendicular force of the start path, as on neb.py."""
    core_settings = {"optimizer": "fire", "rigid_tangent": True, "freeze": "dyneb", "climb": "during", **core_settings}
    gate = replace(gate, climb_frac=0.0, rigid_tangent=True)

    def _settings_obj():
        from mepd.pathminimizers.neb_core import NEBSettings

        return NEBSettings(**core_settings)

    def settings(seed):
        ri = _run_inputs("NEB", seed)
        return {"kind": "neb_core+handoff", "neb_core": asdict(_settings_obj()), "gate": asdict(gate),
                "gate_force": "max atomic |g_perp| (rigid-motion-free tangent), Eh/bohr",
                "mode_estimate": "axtb analytic Hessian at the climbing image (rigid-body projected)",
                "initial_path": "mepd geodesic, GIInputs defaults", "gi_inputs": _plain(ri.gi_inputs),
                "refiner": {"program": refiner, "keywords": "TSInputs().find_ts_keywords (mepd ts defaults)"},
                "fallback": "continue neb_core from the stopped band (gate off); refine its ts_index image; on refine "
                            "failure, not first order, or ends R+R/P+P/other+other"}

    def _run(eng, template, X0, ids, cg: _CoreGate, known=None):
        from mepd.errors import ElectronicStructureError
        from mepd.helper_functions import get_mass
        from mepd.pathminimizers import neb_core

        masses = np.array([get_mass(sym) for sym in template.symbols])
        return neb_core.run(X0, ids, cg.evaluate, _settings_obj(), masses=masses, known=known,
                            retry_on=(ElectronicStructureError,), progress=cg.progress, stop=cg.stop)

    def run_band(R, P, eng, seed, outdir):
        from mepd.chain import Chain
        from mepd.msmep import MSMEP

        ri = _run_inputs("NEB", seed)
        ri.engine = eng
        path = MSMEP(inputs=ri)._create_interpolation(_initial_chain(R, P, ri))
        template = path.nodes[0]
        X0 = np.array([nd.coords for nd in path.nodes])
        cg = _CoreGate(eng, template, gate)
        res = _run(eng, template, X0, list(range(len(X0))), cg)
        if cg.handoff is not None:
            ids, X, E, G, ci = cg.handoff
        else:
            ids, X, E, G, ci = list(res.ids), res.X, res.E, res.G, res.ts_index
        nodes = _nodes_of(template, X, E, G)
        chain = Chain.model_validate({"nodes": nodes, "parameters": ri.chain_inputs})
        info = {"handed_off": cg.handoff is not None, "reason": res.reason, "climb_reason": res.climb_reason,
                "guess_from": "climbing_image_at_handoff" if cg.handoff is not None else "ts_index",
                "n_images": len(nodes), "gate_events": cg.events,
                "gate_final": {k: _plain(v) for k, v in asdict(cg.state).items() if k != "log"},
                "steps": {"band": res.steps["band"], "climb": res.steps["climb"]}, "evaluations": res.evaluations}
        resume = (template, ri, ids, X, E, G, cg.state) if cg.handoff is not None else None
        return Band(chain=chain, guess=nodes[ci], info=info, resume=resume)

    def fallback(band, eng, outdir):
        from mepd.chain import Chain

        if band.resume is None:
            return None
        template, ri, ids, X, E, G, state = band.resume
        cg = _CoreGate(eng, template, None, replace(state, stopped=True))
        known = {i: (e, g) for i, e, g in zip(ids, E, G)}
        res = _run(eng, template, X, ids, cg, known=known)
        nodes = _nodes_of(template, res.X, res.E, res.G)     # a run that ends (not stopped) ends on its evaluated band
        chain = Chain.model_validate({"nodes": nodes, "parameters": ri.chain_inputs})
        info = {**band.info, "fallback": {"reason": res.reason, "climb_reason": res.climb_reason,
                                          "steps": res.steps, "n_images": len(nodes)}}
        return Band(chain=chain, guess=nodes[res.ts_index], info=info)

    return Method(name=name, run_band=run_band, settings=settings, refine=_sella_refine if refiner == "sella" else None,
                  fallback=fallback)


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
    # on team42/core's portable NEB (its recommended setting; its own climbing rule)
    methods["core_handoff"] = core_handoff_method("core_handoff", GateParams())
    methods["core_handoff_sella"] = core_handoff_method("core_handoff_sella", GateParams(), refiner="sella")
    for sf in (0.2, 0.31, 0.5, 0.8):
        for cm in (0.5, 0.7, 0.85, None):
            nm = f"coreho_s{sf:g}_a{cm if cm is not None else 'off'}"
            methods[nm] = core_handoff_method(nm, GateParams(stop_frac=sf, cos_min=cm))
    for cf in (0.5, 0.65, 0.8):
        for sf in (0.05, 0.1, 0.2, 0.31, 0.5, 0.65, 0.8):
            for cm in (0.5, 0.7, 0.85, 0.95, None):
                for lt in (1, 2):
                    nm = f"ho_c{cf:g}_s{sf:g}_a{cm if cm is not None else 'off'}_l{lt}"
                    methods[nm] = handoff_method(nm, GateParams(climb_frac=cf, stop_frac=sf, cos_min=cm, latch=lt))
                    methods[nm + "_sella"] = handoff_method(nm + "_sella", GateParams(
                        climb_frac=cf, stop_frac=sf, cos_min=cm, latch=lt), refiner="sella")
