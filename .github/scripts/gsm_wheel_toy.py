"""A short end-to-end check of an installed mepd-gsm wheel that needs only numpy: one SE-GSM (SSM) run of the
44-atom input in rust/gsm/tests/data/ssm_toy on the toy pair potential of rust/gsm/tests/ssm_toy.rs (downhill
mode: Morse wells at covalent-radius sums for bonded and ADD pairs, a soft exponential wall elsewhere), the
engine a Python callable as in mepd.

    python gsm_wheel_toy.py rust/gsm/tests/data/ssm_toy
"""
import sys
import time
from pathlib import Path

import numpy as np

import mepd_gsm

RCOV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66}

data = Path(sys.argv[1])
files = {k: (data / f).read_text() for k, f in
         [("inpfileq", "inpfileq"), ("scratch/initial0000.xyz", "initial0000.xyz"), ("scratch/ISOMERS0000", "ISOMERS0000")]}
lines = files["scratch/initial0000.xyz"].splitlines()
n = int(lines[0])
sym = [ln.split()[0] for ln in lines[2:2 + n]]
x0 = np.array([[float(v) for v in ln.split()[1:4]] for ln in lines[2:2 + n]])
r = np.array([RCOV.get(s, 0.8) for s in sym])
re = r[:, None] + r[None, :]
bonded = np.linalg.norm(x0[:, None] - x0[None], axis=-1) < 1.3 * re
np.fill_diagonal(bonded, False)
for ln in files["scratch/ISOMERS0000"].splitlines():
    t = ln.split()
    if len(t) == 3 and t[0] == "ADD":
        a, b = int(t[1]) - 1, int(t[2]) - 1
        bonded[a, b] = bonded[b, a] = True
iu = np.triu_indices(n, 1)


def energy_grad(x):
    d = x[:, None] - x[None]
    dist = np.linalg.norm(d, axis=-1)
    i, j = iu
    rr, r0, bo = dist[i, j], re[i, j], bonded[i, j]
    ex_m = np.exp(-1.8 * (rr - r0))
    ex_w = np.exp(-3.0 * (rr - r0))
    v = np.where(bo, 0.15 * (1 - ex_m) ** 2 - 0.15, 0.02 * ex_w)
    dv = np.where(bo, 2 * 0.15 * 1.8 * ex_m * (1 - ex_m), -3.0 * 0.02 * ex_w)
    g = np.zeros_like(x)
    f = (dv / rr)[:, None] * d[i, j]
    np.add.at(g, i, f)
    np.add.at(g, j, -f)
    return v.sum(), g


def engine(ids, coords):
    coords = np.asarray(coords)
    out = [energy_grad(c.reshape(n, 3)) for c in coords]
    return np.array([e for e, _ in out]), np.array([g.ravel() for _, g in out])


t0 = time.time()
out = mepd_gsm.run(files, engine)
print(f"mepd_gsm {mepd_gsm.__version__}: code {out['code']} ({out['why']}), {out['n_requests']} gradients in "
      f"{out['n_batches']} batches, {time.time() - t0:.1f} s")
assert not out["internal_error"], out["why"]
for needle in ("growing iter:", "SSM run, growth phase over", "opt_iter:"):
    assert needle in out["log"], f"the log lacks {needle!r}"
assert "stringfile.xyz0000" in out["files"], sorted(out["files"])
