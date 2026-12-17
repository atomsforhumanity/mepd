"""Per-call cost of one g-xTB gradient / Hessian: the g-xTB program (what mepd runs off Linux x86_64) vs axtb 0.3."""
import os, sys, time, subprocess, tempfile
from pathlib import Path
import numpy as np

X = sys.argv[1]
xyz = ("14\n\nC -2.79 0.53 -0.12\nC -1.62 -0.08 0.05\nC -0.35 0.66 0.21\nO 0.77 -0.18 0.38\nC 1.95 0.43 0.43\n"
       "C 3.09 -0.22 0.62\nH -3.71 -0.04 -0.23\nH -2.83 1.61 -0.15\nH -1.60 -1.17 0.06\nH -0.19 1.31 -0.66\n"
       "H -0.40 1.32 1.09\nH 1.90 1.51 0.31\nH 4.02 0.31 0.65\nH 3.13 -1.30 0.74\n")
env = dict(os.environ, OMP_NUM_THREADS="1")

def prog(flags, n):
    t = time.perf_counter()
    for _ in range(n):
        with tempfile.TemporaryDirectory(prefix="gxtb-") as tmp:
            Path(tmp, "s.xyz").write_text(xyz)
            r = subprocess.run([X, "s.xyz", "--silent", "--chrg", "0", *flags, "--gxtb"], cwd=tmp, env=env,
                               capture_output=True, text=True)
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return (time.perf_counter() - t) / n

print(f"program gradient      {1e3 * prog(['--grad'], 40):8.1f} ms")
print(f"program grad+molden   {1e3 * prog(['--grad', '--molden'], 40):8.1f} ms")
print(f"program hessian       {1e3 * prog(['--hess'], 3):8.1f} ms")
# the bare process: xtb --version
t = time.perf_counter()
for _ in range(40):
    subprocess.run([X, "--version"], env=env, capture_output=True)
print(f"program --version     {1e3 * (time.perf_counter() - t) / 40:8.1f} ms")
try:
    import axtb
    from qcdata import ProgramInput, Structure
    lines = xyz.splitlines()[2:]
    sym = [l.split()[0] for l in lines]
    geo = np.array([[float(v) for v in l.split()[1:]] for l in lines]) / 0.529177210903
    s = Structure(symbols=sym, geometry=geo)
    for calctype, n in (("gradient", 40), ("hessian", 3)):
        inp = ProgramInput(program="axtb", calctype=calctype, structure=s, model={"method": "gxtb-v2.0.1"},
                           keywords={"threads": 1})
        axtb.compute(inp)
        t = time.perf_counter()
        for _ in range(n):
            out = axtb.compute(inp)
        print(f"axtb {axtb.__version__ if hasattr(axtb, '__version__') else ''} {calctype:9s} {1e3 * (time.perf_counter() - t) / n:8.1f} ms  E={out.results.energy:.8f}")
except Exception as e:
    print("axtb failed:", repr(e))
