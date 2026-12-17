"""molecularGSM's growing string method (DE-GSM and SE-GSM/SSM) in Rust, driven in-process.

    from mepd_gsm import run
    out = run(files, engine)      # files: {"inpfileq": ..., "scratch/initial0000.xyz": ..., ...}

`engine(ids, coords)`: GSM node ids and a (B, 3N) array of geometries in Angstrom; returns (energies (B,) in
Hartree, gradients (B, 3N) in Hartree/Angstrom), or None to end the run. The nodes of one string iteration come in
one call. `out`: {"code", "why", "files", "log", "n_requests", "n_batches", "stopped", "internal_error"}; "files"
holds what molecularGSM would have written (stringfile.xyz0000, scratch/stringfile.xyz0000g, ...).
"""
from ._gsm import __version__, run

__all__ = ["run", "__version__"]
