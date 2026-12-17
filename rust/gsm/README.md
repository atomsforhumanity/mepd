# mepd-gsm

The growing string method of [molecularGSM](https://github.com/ZimmermanGroup/molecularGSM) (double-ended GSM and
single-ended SE-GSM/SSM) ported to Rust, for [mepd](https://pypi.org/project/mepd/). The energy and gradient engine
is a Python callable, called in-process with all nodes of one string iteration at once; no `gsm` binary is needed.

In mepd, install it and choose it in a profile:

```
pip install mepd mepd-gsm
```

```toml
path_min_method = "SE-GSM"   # or "GSM"

[path_min_inputs]
gsm_backend = "rust"
```

Direct use:

```python
from mepd_gsm import run
out = run(files, engine)
```

`files` maps molecularGSM's input file names (`inpfileq`, `scratch/initial0000.xyz`, ...) to their text.
`engine(ids, coords)` gets the node ids and a (B, 3N) array of geometries in Angstrom and returns energies (B,) in
Hartree and gradients (B, 3N) in Hartree/Angstrom, or None to end the run. `out["files"]` holds what molecularGSM
would have written (`stringfile.xyz0000`, ...).

One wheel per platform (abi3) serves Python 3.10 and later. Source: `rust/gsm` in
[atomsforhumanity/mepd](https://github.com/atomsforhumanity/mepd). MIT license.
