"""Gradient equivalents of one Hessian, per benchmark molecule: median wall time of one axtb analytic
Hessian over median wall time of one gradient, both at the benchmark level, 1 thread, at the reactant
and the product (fresh geometries: small random displacements, Hessian cache cleared). The score adds
hessians x ratio to the gradient count (score.py); finite-difference Hessians are already gradients.

    python calibrate.py [--grads 30] [--hessians 5] [--out set/hess_ratio.json]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import LEVEL, load_end, load_set, make_engine, numerics_epoch  # noqa: E402


def measure(rid: str, n_grad: int, n_hess: int, rng) -> dict:
    from mepd.engines import axtb_backend

    eng = make_engine()
    tg, th = [], []
    for which in ("reactant", "product"):
        node = load_end(rid, which)
        x0 = np.asarray(node.coords)
        eng._compute_node(node)                       # warm the thread's calculator
        for _ in range(n_grad):
            n = node.update_coords(x0 + rng.normal(scale=1e-3, size=x0.shape))
            t0 = time.perf_counter()
            eng._compute_node(n)
            tg.append(time.perf_counter() - t0)
        for _ in range(n_hess):
            axtb_backend._HESSIANS.clear()
            n = node.update_coords(x0 + rng.normal(scale=1e-3, size=x0.shape))
            t0 = time.perf_counter()
            eng.compute_hessian(n)
            th.append(time.perf_counter() - t0)
    g, h = float(np.median(tg)), float(np.median(th))
    return {"grad_s": g, "hess_s": h, "ratio": h / g, "n_grad": len(tg), "n_hess": len(th)}


def main():
    import mepd

    ap = argparse.ArgumentParser()
    ap.add_argument("--grads", type=int, default=30)
    ap.add_argument("--hessians", type=int, default=5)
    ap.add_argument("--out", default=str(HERE / "set" / "hess_ratio.json"))
    a = ap.parse_args()
    mepd.set_threads(1)
    rng = np.random.default_rng(0)
    rows = {}
    for r in load_set():
        rows[r["id"]] = {"natoms": r["natoms"], **measure(r["id"], a.grads, a.hessians, rng)}
        print(r["id"], rows[r["id"]])
    doc = {"what": __doc__.strip().splitlines()[0:4], "host": platform.node(), "cpu": platform.processor(),
           "level": LEVEL, "epoch": numerics_epoch(), "ratios": rows}
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
