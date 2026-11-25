# The DFT environment (`/opt/dft/venv` in the image)

linus 0.1.2 (AFH's in-process DFT) with qcopt 0.3.0, qccompute 0.23.0 and qcdata 0.24.0 on Python 3.12,
every package at the version `uv.lock` pins. It sits beside mepd's own venv, which keeps the qc* versions
of before the port (qcdata 0.23): no released linus runs with those (every afh-linus needs
qcdata >= 0.24; it fails with `ImportError: cannot import name 'ErrorInfo' from 'qcdata'`). Use it for DFT
steps on structures mepd made, such as the channels paper's single points, re-optimizations and IRCs.
Remove it when mepd itself takes the new qc* stack.

- **In the image:** `$MEPD_DFT_PYTHON` (`/opt/dft/venv/bin/python`). It is not on `PATH`; `python` is
  mepd's. The image's self-check prints its versions and one water gradient (`dft-env`).
- **In a checkout:** `uv sync --locked --project deploy/dft-env` (a `.venv` here), then
  `uv run --project deploy/dft-env python my_script.py`.

## Transition states and IRCs

qcopt runs linus as its subprograms, each task as a linus session (every step starts from the last
step's orbitals); linus's docs/usage.md, section 4:

```python
import qcopt
from qcdata import ProgramInput, Structure

# Settings that otherwise follow the machine, pinned (see below); the rest as linus resolves them.
common = {"jk": {"kind": "df", "df_storage": "f64", "df_long_range": "stored"}, "backend": "cpu",
          "threads": 8, "memory_gib": 16}
lin = {"program": "linus", "model": {"method": "wb97x-d3bj", "basis": "def2-tzvp"}}
grad = {**lin, "calctype": "gradient", "keywords": {**common, "grid": "orca:2"}}   # ORCA's DefGrid2
hess = {**lin, "calctype": "hessian", "keywords": common}    # linus's second-derivative defaults
sub = [grad, hess]                                           # analytic Hessians
ts = qcopt.compute(ProgramInput(program="qcopt", calctype="transition_state", structure=Structure.open("guess.xyz"),
                                keywords={"freq": {"check": True}}, subprograms=sub))
last = ts.results.frames[-1]
freqs = ts.results.extras["frequencies"]["wavenumbers"]   # freq.check at the final structure, cm^-1
irc = qcopt.compute(ProgramInput(program="qcopt", calctype="irc", structure=last.structure, given=last.results,
                                 keywords={"ends": {"minimize": True}}, subprograms=sub))
```

qcopt's IRC does not check the frequencies of its ends: compute their Hessians and classify them
(mepd's `classify_irc_end` in `mepd/irc_ends.py` needs no engine).

## The same numbers on every machine

linus gives the same bits at any thread count and on Intel and AMD CPUs (Zen 5, Sapphire Rapids,
AVX2-only CPUs), for one wheel on one glibc build (linus's docs/usage.md, Reproducibility). So:

- run results that are compared across machines in the image (one glibc); a host's glibc can round
  `erf`, `erfc` and `cbrt` differently, which moves range-separated functionals such as ωB97X-D3BJ;
- pin the settings that otherwise follow the machine: `memory_gib`, `jk.df_storage`,
  `jk.df_long_range` (range-separated hybrids) and `backend`; in Python keywords a group's settings
  are nested (`{"jk": {"kind": "df", "df_storage": "f64"}}`; a dotted key such as `"jk.aux"` is refused).
  Thread count changes no bit.

`auto` grids and auxiliary bases depend on the calctype, not the machine: energies and gradients take
pyscf:3 and def2-universal-jkfit, Hessians linus's second-derivative defaults (grid linus:3, CPKS
kernel linus:1, cc-pVTZ-jkfit). `grid: "orca:2"` on the gradients matches ORCA's DefGrid2; setting a
grid on the Hessians too replaces those defaults (its `grid.kernel` follows).

linus has no Hessians with `jk: "rij_snk"` (ORCA's RIJCOSX); use `df` for anything that needs one.

## Changing a version

Edit `pyproject.toml`, run `uv lock --project deploy/dft-env`, and say so in mepd's CHANGELOG: a new
version is a new binary, and its results are not comparable bit for bit with the old one's.
