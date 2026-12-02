"""mepd.pathminimizers.neb_core: the portable NEB's pure functions and loop."""
import numpy as np
import pytest

from mepd.pathminimizers import neb_core as nc


def _model(p):
    """A 2D double well with a curved valley (saddle at (0, 0.5), E = 0.05), z harmonic; one 'atom'."""
    x, y, z = p[0]
    u = y - 0.5 * (1 - x * x)
    e = 0.05 * ((x * x - 1) ** 2 + 2 * u * u) + 0.1 * z * z
    g = np.array([[0.05 * (4 * x * (x * x - 1) + 4 * u * x), 0.05 * 4 * u, 0.2 * z]])
    return e, g


def _evaluate(calls):
    def ev(X_list, ids):
        calls.append(list(ids))
        out = [_model(x) for x in X_list]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])
    return ev


def _band(n=9):
    return np.array([[[-1 + 2 * t, 0.0, 0.0]] for t in np.linspace(0, 1, n)])


def _molecular_band(seed=0, n=6, natoms=5):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(natoms, 3)) * 1.5, rng.normal(size=(natoms, 3)) * 1.5
    X = np.array([a + t * (b - a) + 0.05 * rng.normal(size=a.shape) for t in np.linspace(0, 1, n)])
    E = np.array([0.0, 0.01, 0.03, 0.05, 0.02, -0.01])[:n]
    G = rng.normal(size=X.shape) * 0.02
    return X, E, G


def _mepd_chain(X, E, G, climb=None):
    from mepd.chain import Chain
    from mepd.fakeoutputs import FakeQCIOOutput, FakeQCIOResults
    from mepd.inputs import ChainInputs
    from mepd.nodes.node import StructureNode
    from mepd.nodes.nodehelpers import update_node_cache
    from qcdata import Structure

    syms = ["C", "H", "O", "N", "H"][: X.shape[1]]
    nodes = []
    for i, (x, e, g) in enumerate(zip(X, E, G)):
        nd = StructureNode(structure=Structure(symbols=syms, geometry=x), has_molecular_graph=True)
        update_node_cache([nd], [FakeQCIOOutput.model_validate({"results": FakeQCIOResults.model_validate(
            {"energy": float(e), "gradient": g})})])
        nd.do_climb = i == climb
        nodes.append(nd)
    return Chain.model_validate({"nodes": nodes, "parameters": ChainInputs()}), syms


@pytest.mark.parametrize("climb", [None, 3])
def test_forces_match_mepd_chainhelpers(climb):
    import mepd.chainhelpers as ch
    from mepd.helper_functions import get_mass

    X, E, G = _molecular_band()
    chain, syms = _mepd_chain(X, E, G, climb=climb)
    masses = np.array([get_mass(s) for s in syms])
    f = nc.neb_forces(X, E, G, 0.1, 0.09, climb=climb, masses=masses, rigid_tangent=True)   # develop 9eda03d
    np.testing.assert_allclose(f.gneb, np.asarray(ch.compute_NEB_gradient(chain)), atol=1e-12)
    np.testing.assert_allclose(f.gperp, np.asarray(ch.get_g_perps(chain)), atol=1e-12)
    np.testing.assert_allclose(f.gspring[1:-1], np.asarray(chain.springgradients), atol=1e-12)


def test_metrics_match_mepd_convergence():
    from mepd.convergence_helpers import _check_rms_grad_converged

    X, E, G = _molecular_band()
    chain, _ = _mepd_chain(X, E, G)
    m = nc.band_metrics(E, G, nc.neb_forces(X, E, G, 0.1, 0.09, rigid_tangent=True))   # develop 9eda03d
    _, rms = _check_rms_grad_converged(chain.gradients, 1.0)
    assert m["max_rms_grad"] == pytest.approx(max(rms))
    assert m["mean_rms_grad"] == pytest.approx(sum(rms) / len(chain))
    assert m["ts_spring"] == pytest.approx(chain.ts_triplet_gspring_infnorm)
    assert m["barrier"] == pytest.approx(chain.get_eA_chain())


def test_projection_removes_rigid_motion():
    rng = np.random.default_rng(1)
    X, F, m = rng.normal(size=(6, 3)), rng.normal(size=(6, 3)), rng.uniform(1, 16, 6)
    P = nc.project_rigid(X, F, m)
    np.testing.assert_allclose(P.sum(axis=0), 0, atol=1e-12)
    s = X - np.average(X, axis=0, weights=m)
    # no angular velocity left: I^-1 (sum s x P) = 0
    np.testing.assert_allclose(np.sum(np.cross(s, P), axis=0), 0, atol=1e-10)


def test_tangent_follows_uphill_neighbour():
    X = _band(5)
    E = np.array([0.0, 0.1, 0.2, 0.1, 0.0])
    T = nc.tangents(X, E)
    np.testing.assert_allclose(T[1], [[1, 0, 0]])
    assert np.all(T[[0, -1]] == 0)
    np.testing.assert_allclose(np.linalg.norm(T[1:-1].reshape(3, -1), axis=1), 1)


def test_step_caps():
    dX = np.zeros((3, 2, 3))
    dX[1, 0] = [0.3, 0.4, 0.0]           # 0.5 bohr atom move
    dX[2, 1] = [0.1, 0.0, 0.0]
    c = nc.cap_per_image(dX, 0.2)
    assert np.linalg.norm(c[1], axis=1).max() == pytest.approx(0.2)
    np.testing.assert_allclose(c[1, 0] / np.linalg.norm(c[1, 0]), [0.6, 0.8, 0])     # direction kept
    np.testing.assert_allclose(c[2], dX[2])                                           # under the cap: unchanged
    r = nc.cap_rms_per_image(dX * 10, 1.0)
    assert np.linalg.norm(r[1]) == pytest.approx(np.sqrt(6))


def test_interior_minima():
    assert nc.interior_minima([0, 5, 2, 6, 1]) == [2]
    assert nc.interior_minima([0, 5, 6, 1]) == []
    assert nc.interior_minima([3, 1, 2, 0]) == [1]        # higher image on both sides (the end counts)


def test_freezing_rules():
    X = _band(9)
    E = np.array([0, 1, 2, 3, 4, 3, 2, 1, 0], float) * 0.01
    G = np.zeros_like(X)
    f = nc.neb_forces(X, E, G, 0.1, 0.0)                  # evenly spaced, uniform k, zero gradient: no force
    s = nc.NEBSettings(freeze="dyneb", dyneb_fmax=1e-3)
    mask = nc.frozen_mask(E, G, f, s)
    assert mask[[0, -1]].all() and not mask[4]            # ends always, the highest never
    assert mask[[1, 2, 6, 7]].all() and not mask[[3, 5]].any()    # DyNEB keeps the TS triplet live
    assert not nc.frozen_mask(E, G, f, s, climb=7)[7]     # nor the climbing image
    E2 = np.array([0, 1, 3, 1, 0.5, 1, 4, 1, 0], float) * 0.01   # a minimum at 4 between maxima
    m2 = nc.frozen_mask(E2, G, nc.neb_forces(X, E2, G, 0.1, 0.0), s)
    assert not m2[[3, 4, 5]].any() and m2[[1, 2]].all()   # a region the splitter may cut stays live
    assert not nc.frozen_mask(E, G, f, nc.NEBSettings(freeze="none"))[1:-1].any()


def test_dyneb_threshold_loosens_away_from_the_top():
    X = _band(9)
    E = np.array([0, 1, 2, 3, 4, 3, 2, 1, 0], float) * 0.01
    G = np.zeros_like(X)
    G[:, 0, 1] = 0.004                                    # the same perpendicular gradient on every image
    f = nc.neb_forces(X, E, G, 0.1, 0.0)
    mask = nc.frozen_mask(E, G, f, nc.NEBSettings(freeze="dyneb", dyneb_fmax=0.002, dyneb_scale=0.5))
    # threshold 0.002 * (1 + 0.5 d): frozen from d = 2 on
    assert list(mask) == [True, True, True, False, False, False, True, True, True]


@pytest.mark.parametrize("opt", ["cg", "fire"])
@pytest.mark.parametrize("climb", ["after", "during"])
@pytest.mark.parametrize("freeze", ["fraction", "dyneb"])
def test_run_finds_the_saddle(opt, climb, freeze):
    calls = []
    X0 = _band()
    res = nc.run(X0, list(range(9)), _evaluate(calls), nc.NEBSettings(optimizer=opt, climb=climb, freeze=freeze, max_step=0.1))
    ts = res.X[res.ts_index][0]
    assert res.reason in ("converged", "ts_region")
    assert abs(ts[0]) < 0.05 and abs(ts[1] - 0.5) < 0.05
    assert res.E[res.ts_index] == pytest.approx(0.05, abs=1e-4)
    assert sum(len(c) for c in calls) == sum(res.evaluations.values())
    np.testing.assert_array_equal(res.X[0], X0[0])
    np.testing.assert_array_equal(res.X[-1], X0[-1])


def test_ids_are_identities_through_climb_insertion():
    calls = []
    ids = ["r", 11, 12, 13, 14, 15, 16, 17, "p"]
    res = nc.run(_band(), ids, _evaluate(calls), nc.NEBSettings(climb="after"),
                 known={"r": _model(_band()[0]), "p": _model(_band()[-1])})
    assert calls[0] == ids[1:-1]                          # the ends were known: not recomputed
    assert all("r" not in c and "p" not in c for c in calls)
    assert len(res.ids) == 10 and res.climb_id == 18 and res.climb_id not in ids
    assert [i for i in res.ids if i != 18] == ids          # the others keep their ids and order
    assert all(c == [18] for c in calls[-res.evaluations["climb"]:])   # only the climbing image moves


def test_step_is_pure():
    X = _band()
    E, G = zip(*[_model(x) for x in X])
    E, G = np.array(E), np.array(G)
    st = nc.init_state(range(9), nc.NEBSettings(optimizer="fire"))
    X1, st1, _ = nc.step(st, X, E, G)
    X1b, st1b, _ = nc.step(st, X, E, G)
    np.testing.assert_array_equal(X1, X1b)
    assert st.nstep == 0 and st.opt == {} and st1.nstep == 1
    assert X is not X1 and np.array_equal(X, _band())


def test_stop_and_progress():
    events = []
    res = nc.run(_band(), range(9), _evaluate([]), nc.NEBSettings(), stop=lambda: len(events) >= 3,
                 progress=events.append)
    assert res.reason == "stopped" and len(events) == 3
    assert all(len(e["energies"]) == 9 for e in events)


def test_minimum_stop_for_the_splitter():
    def two_wells(X_list, ids):        # three minima along x: -1, 0 (shallow), +1
        E, G = [], []
        for p in X_list:
            x, y, z = p[0]
            E.append(0.05 * (x * x * (x * x - 1) ** 2 + 0.2 * x * x) + 0.1 * (y * y + z * z))
            G.append([[0.05 * (2 * x * (x * x - 1) ** 2 + 4 * x ** 3 * (x * x - 1) + 0.4 * x), 0.2 * y, 0.2 * z]])
        return np.array(E), np.array(G)
    res = nc.run(_band(11), range(11), two_wells, nc.NEBSettings(minimum_stop_steps=5, climb="after"))
    assert res.reason == "minimum" and res.climb_id is None
    assert nc.interior_minima(res.E) == [5]


def test_failed_evaluation_retreats_then_raises():
    calls = []
    ev = _evaluate(calls)
    n_fail = {"left": 2}

    def flaky(X_list, ids):
        if len(calls) == 3 and n_fail["left"]:
            n_fail["left"] -= 1
            raise RuntimeError("SCF")
        return ev(X_list, ids)
    res = nc.run(_band(), range(9), flaky, nc.NEBSettings(optimizer="fire"), retry_on=(RuntimeError,))
    assert res.evaluations["retreats"] == 2 and res.reason in ("converged", "ts_region")

    def broken(X_list, ids):
        if calls:
            raise RuntimeError("SCF")
        return ev(X_list, ids)
    calls.clear()
    with pytest.raises(RuntimeError):
        nc.run(_band(), range(9), broken, nc.NEBSettings(), retry_on=(RuntimeError,), max_retries=3)
    with pytest.raises(RuntimeError):                      # not retried unless asked
        nc.run(_band(), range(9), broken, nc.NEBSettings())


def test_plateau():
    flat = [(0.03, 0.01, 0.02, 0.02, 0.02)] * 4
    assert nc.plateaued(flat, 3, 0.01) and not nc.plateaued(flat, 4, 0.01) and not nc.plateaued(flat, 0, 0.01)
    better = flat[:3] + [(0.03, 0.01, 0.019, 0.02, 0.02)]     # one metric 5 % better: still moving
    assert not nc.plateaued(better, 3, 0.01)


def test_rigid_tangent_parts_carry_no_rigid_motion():
    X, E, G = _molecular_band()
    f = nc.neb_forces(X, E, G, 0.1, 0.09, rigid_tangent=True)
    ones = np.ones(X.shape[1])
    for i in range(1, len(X) - 1):
        np.testing.assert_allclose(np.linalg.norm(f.tangent[i]), 1)
        np.testing.assert_allclose(nc.project_rigid(X[i], f.tangent[i], ones), f.tangent[i], atol=1e-12)
        np.testing.assert_allclose(nc.project_rigid(X[i], f.gspring[i], ones), f.gspring[i], atol=1e-12)
