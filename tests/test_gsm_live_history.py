"""GSM keeps its live strings by display mode (gsm.LIVE_HISTORY_EVERY): with a live viewer attached (mepd web,
MEPD_DRIVE_CHAIN_DIR) every 10th plus the latest, without one only the latest; the result is the same either way."""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("axtb")
pytestmark = pytest.mark.skipif(shutil.which("gsm") is None and not os.getenv("GSM_EXECUTABLE"),
                                reason="no molecularGSM binary")

import mepd  # noqa: E402
from mepd.chain import Chain  # noqa: E402
from mepd.inputs import ChainInputs, GIInputs, RunInputs  # noqa: E402
from mepd.interpolation import initial_chain  # noqa: E402
from mepd.pathminimizers import gsm as gsm_mod  # noqa: E402

DATA = Path(__file__).parent / "data" / "irc_step"


def _run(monkeypatch, viewer_dir, history=None):
    if viewer_dir is None:
        monkeypatch.delenv("MEPD_DRIVE_CHAIN_DIR", raising=False)
        monkeypatch.delenv("MEPD_DRIVE_CHAIN_JSON", raising=False)
    else:
        monkeypatch.setenv("MEPD_DRIVE_CHAIN_DIR", str(viewer_dir))
    built = []
    real = gsm_mod.GSM._build_live_chain

    def counted(self, *a, **k):
        c = real(self, *a, **k)
        if c is not None:
            built.append(c)
        return c

    monkeypatch.setattr(gsm_mod.GSM, "_build_live_chain", counted)
    pmi = {"nnodes": 9, "node_threads": 1, "max_opt_iters": 80, "early_stop_on_minima": False, "do_elem_step_checks": False}
    if history:
        pmi["history"] = history
    ri = RunInputs(path_min_method="GSM", path_min_inputs=pmi)
    a, b = (mepd.load(DATA / f"two_step_{e}.xyz", charge=0, multiplicity=1) for e in ("start", "end"))
    seed = Chain.model_validate({"nodes": [a, b], "parameters": ChainInputs()})
    g = gsm_mod.GSM(initial_chain=initial_chain(seed, ChainInputs(), GIInputs(nimages=9)), engine=ri.engine,
                    parameters=ri.path_min_inputs, gi_inputs=GIInputs(nimages=9))
    g.optimize_chain()
    return g, built


def test_ends_without_a_viewer_keeps_only_the_latest_live_string(monkeypatch):
    g, built = _run(monkeypatch, None, history="ends")
    assert len(built) >= 2
    assert len(g.chain_trajectory) == 3                       # the initial path, the latest live string, the final
    assert g.chain_trajectory[1] is built[-1]


@pytest.mark.parametrize("history, viewer", [("thinned", False), ("ends", True), (None, False)])
def test_thinned_keeps_every_kth_live_string_and_the_latest(monkeypatch, tmp_path, history, viewer):
    """The default and a viewer give the thinned history (a viewer even with history = "ends")."""
    monkeypatch.setattr(gsm_mod, "LIVE_HISTORY_EVERY", 3)    # a small k, so a short run is thinned
    g, built = _run(monkeypatch, tmp_path if viewer else None, history=history)
    k = gsm_mod.LIVE_HISTORY_EVERY
    assert len(built) > k                                     # enough live strings to thin
    kept = [built[i] for i in range(0, len(built), k)]
    if built[-1] is not kept[-1]:
        kept.append(built[-1])
    live = g.chain_trajectory[1:-1]
    assert len(live) == len(kept) and all(x is y for x, y in zip(live, kept))


def test_the_result_does_not_depend_on_the_history_kept(monkeypatch, tmp_path):
    g0, _ = _run(monkeypatch, None, history="ends")
    g1, _ = _run(monkeypatch, tmp_path, history="thinned")
    assert np.array_equal(g0.optimized.coordinates, g1.optimized.coordinates)
    assert np.array_equal(g0.optimized.energies, g1.optimized.energies)


def test_an_unknown_history_mode_is_refused(monkeypatch):
    with pytest.raises(ValueError):
        _run(monkeypatch, None, history="all")
