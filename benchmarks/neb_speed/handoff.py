"""team42/handoff on team42/core's portable NEB (mepd/pathminimizers/neb_core.py, its recommended FIRE 2.0 +
rigid-motion-free tangent + DyNEB + climbing during the run): a gated early stop that hands the climbing
image to a single-ended TS refiner (mepd.find_ts at `mepd ts` defaults, qcopt), with a fall-back to the band
(handoff_gate.py holds the rule, as pure functions). The gate runs through neb_core.run's hooks only
(evaluate, progress, stop): neb_core is not edited.

At each band step the gate either does nothing or computes one axtb Hessian at the climbing image (the mode
check; counted at the evaluate boundary as `mode_check`; when the gate passes, the refiner's own starting
Hessian at that geometry is the cached one) and stops the band.
`fallback`: when the refiner fails, the TS is not first order, or its verified ends are R+R / P+P / two new
minima, the stopped band continues (gate off) to neb_core's own convergence and its TS image is refined
again. A TS joining one end to a new minimum is not a fall-back: it is an intermediate for the splitter
(handoff_gate.after_refine).

(The arm's neb.py variant, its Sella refiner and its threshold grids lost to this one on the dev split and
are not kept; their results stay in data/runs/explorer-team/team42/handoff/.)
"""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from handoff_gate import GateParams, GateState, gate_step, mode_check
from methods import Band, Method, _initial_chain, _plain, _run_inputs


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


def core_handoff_method(name: str, gate: GateParams, nimages: int | None = None, **core_settings) -> Method:
    """The gate on neb_core (team42/core), its recommended NEB by default: FIRE 2.0, rigid-motion-free
    tangent, DyNEB freezing, climbing image during the run. The gate's own climb rule is off (neb_core
    climbs); its forces use the same rigid-motion-free tangent. F0: the climbing-candidate force is
    relative to the largest perpendicular force of the start path, as on neb.py. `nimages`: images of the
    geodesic start, ends included (None: GIInputs' default, 10)."""
    core_settings = {"optimizer": "fire", "rigid_tangent": True, "freeze": "dyneb", "climb": "during", **core_settings}
    gate = replace(gate, climb_frac=0.0, rigid_tangent=True)

    def _settings_obj():
        from mepd.pathminimizers.neb_core import NEBSettings

        return NEBSettings(**core_settings)

    def _ri(seed):
        ri = _run_inputs("NEB", seed)
        if nimages is not None:
            ri.gi_inputs.nimages = int(nimages)
        return ri

    def settings(seed):
        ri = _ri(seed)
        return {"kind": "neb_core+handoff", "neb_core": asdict(_settings_obj()), "gate": asdict(gate),
                "gate_force": "max atomic |g_perp| (rigid-motion-free tangent), Eh/bohr",
                "mode_estimate": "axtb analytic Hessian at the climbing image (rigid-body projected)",
                "initial_path": "mepd geodesic, GIInputs defaults", "gi_inputs": _plain(ri.gi_inputs),
                "refiner": {"program": "qcopt", "keywords": "TSInputs().find_ts_keywords (mepd ts defaults)"},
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

        ri = _ri(seed)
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

    return Method(name=name, run_band=run_band, settings=settings, fallback=fallback)


def register(methods: dict) -> None:
    """core_handoff: the arm's recommended gate (GateParams defaults) on neb_core's recommended NEB."""
    methods["core_handoff"] = core_handoff_method("core_handoff", GateParams())
    methods["core_handoff_n9"] = core_handoff_method("core_handoff_n9", GateParams(), nimages=9)   # team42/start
