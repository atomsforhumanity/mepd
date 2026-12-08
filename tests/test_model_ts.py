"""MODEL-TS: a generative model's TS guess in place of FSM-TS's string, with FSM-TS's checks after it."""
import pytest

import mepd
from mepd.generative import Answer, Response

HCN = "3\n0 1\nH 0 0 -1.064\nC 0 0 0\nN 0 0 1.156\n"
HNC = "3\n0 1\nH 0 0 2.16\nC 0 0 0\nN 0 0 1.17\n"
GOOD = "3\n0 1\nH 1.1 0 0.55\nC 0 0 0\nN 0 0 1.19\n"


def good(request, folder, **_):
    (folder / "g.xyz").write_text(GOOD)
    return Response({"name": "good"}, [Answer("ts_guess", "g.xyz")])


def minimum_then_good(request, folder, **_):
    (folder / "a.xyz").write_text(HCN)     # a minimum: its "TS" has no imaginary mode
    (folder / "b.xyz").write_text(GOOD)
    return Response({"name": "two"}, [Answer("ts_guess", "a.xyz", 0.9), Answer("ts_guess", "b.xyz", 0.1)])


def broken(request, folder, **_):
    raise RuntimeError("no weights")


def _run(tmp_path, model, **extra):
    from mepd.inputs import RunInputs
    from mepd.msmep import MSMEP

    (tmp_path / "a.xyz").write_text(HCN)
    (tmp_path / "b.xyz").write_text(HNC)
    try:
        ri = RunInputs(engine_name="gxtb", path_min_method="MODEL-TS",
                       path_min_inputs={"model": f"{__name__}:{model}", **extra})
        a, b = mepd.load(tmp_path / "a.xyz"), mepd.load(tmp_path / "b.xyz")
        mepd.energies(a, ri.engine)
    except Exception as exc:
        pytest.skip(f"g-xTB not usable here: {exc}")
    chain = mepd.interpolate(a, b, nimages=5)
    chain.parameters = ri.chain_inputs
    return MSMEP(inputs=ri)._construct_path_minimizer(initial_chain=chain)


def test_names_and_defaults():
    from mepd.inputs import RunInputs, _normalized_path_method
    from mepd.msmep import PATH_METHODS

    assert _normalized_path_method("model_ts") == "MODEL-TS" and "MODEL-TS" in PATH_METHODS
    p = RunInputs(path_min_method="MODEL-TS").path_min_inputs
    assert p.model is None and p.n_guesses == 1 and p.fallback == "FSM-TS" and p.ts_fmax == 0.001


def test_a_good_guess_makes_the_step(tmp_path):
    m = _run(tmp_path, "good")
    r = m.optimize_chain()
    assert r.is_elem_step and m.path_method_used == "MODEL-TS" and m.ts_node is not None
    assert m.pseudo_irc["verdict"] == "elementary" and m.model_run["used"] == 0
    barrier = (m.ts_node.energy - m.chain_trajectory[-1][0].energy) * 627.509
    assert 45 < barrier < 57 and len(m.chain_trajectory[-1]) == 3


def test_the_next_guess_is_tried_when_one_gives_no_ts(tmp_path, monkeypatch):
    m = _run(tmp_path, "minimum_then_good", n_guesses=2)
    real, calls = type(m.engine).compute_transition_state, []

    def first_fails(self, *a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("did not converge")
        return real(self, *a, **k)

    monkeypatch.setattr(type(m.engine), "compute_transition_state", first_fails)
    assert m.optimize_chain().is_elem_step
    assert m.path_method_used == "MODEL-TS" and m.model_run == {**m.model_run, "answers": 2, "used": 1}


def test_a_model_that_fails_falls_back_to_fsm_ts(tmp_path):
    m = _run(tmp_path, "broken")
    assert m.optimize_chain().is_elem_step
    assert m.path_method_used == "FSM-TS" and "no weights" in m.fallback_reason and m.ts_node is not None
