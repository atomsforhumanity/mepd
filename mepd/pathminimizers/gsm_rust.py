"""molecularGSM's string method in Rust (the `mepd_gsm` package), in place of the `gsm` binary.

[path_min_inputs] gsm_backend = "rust" (GSM and SE-GSM; default "molecularGSM", the binary). The Rust port runs
in this process: no engine server, no `./grad.py`, no files per gradient. It takes the same inputs (inpfileq,
scratch/initial0000.xyz, scratch/ISOMERS0000, restart.xyz0000) and writes the same outputs and log, which are
then put in the run's work folder as molecularGSM would have left it (gsm.out, stringfile.xyz0000,
scratch/stringfile.xyz0000g..., requests.log, grad_calls.count, live_string.xyz0000), so that GSM and SEGSM read
a Rust run exactly as they read a binary run. The nodes of one string iteration come to the engine in one call
(`engine.compute_gradients(nodes)`), which a mepd engine can run in parallel.

The run goes on in a worker thread; the caller's thread polls `RustRun` for the live string, timeouts and stops,
as it polls the binary.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from mepd.errors import ElectronicStructureError

KCAL_PER_HARTREE = 627.5        # molecularGSM's, as in mepd.pathminimizers.gsm
STOP_CODE = -1000
ENGINE_ERROR_CODE = -1001
INTERNAL_ERROR_CODE = -2


class GSMRustInternalError(RuntimeError):
    """The Rust port failed in a way molecularGSM would not (a bug in the port). Never caught by GSM's
    RESTART -> from-scratch fallback or SE-GSM's double-ended fallback, so it cannot hide behind them."""


def available() -> bool:
    try:
        import mepd_gsm  # noqa: F401
    except ImportError:
        return False
    return True


def backend(parameters) -> str:
    """"rust" or "molecularGSM" from [path_min_inputs] gsm_backend."""
    b = str(getattr(parameters, "gsm_backend", None) or "molecularGSM")
    if b.lower() == "rust":
        return "rust"
    if b.lower() in ("molecular_gsm", "moleculargsm", "c++", "cpp", "binary"):
        return "molecularGSM"
    raise ValueError(f'path_min_inputs.gsm_backend must be "molecularGSM" or "rust", not {b!r}')


def _import():
    try:
        import mepd_gsm
    except ImportError as exc:
        raise ElectronicStructureError(msg=(
            'gsm_backend = "rust" needs the mepd-gsm package (the Rust GSM): pip install mepd-gsm, or build it '
            "from rust/gsm with maturin.")) from exc
    return mepd_gsm


def files_from_workdir(workdir: Path) -> dict:
    """The input files molecularGSM would read from `workdir` (as mepd writes them)."""
    files = {}
    for name in ("inpfileq", "restart.xyz0000", "scratch/initial0000.xyz", "scratch/ISOMERS0000"):
        fp = Path(workdir) / name
        if fp.exists():
            files[name] = fp.read_text()
    return files


class RustRun:
    """One Rust GSM run in a worker thread. `engine`: a mepd Engine; `template`: a node with the system's atoms
    (geometries become `template.update_coords`); `e_ref`: the energy (Hartree) live strings are drawn against."""

    def __init__(self, engine, template, e_ref: float, files: dict, stop_at_top: bool = False):
        from qcref.constants import ANGSTROM_TO_BOHR

        self.engine, self.template, self.e_ref = engine, template, float(e_ref)
        self.files, self.stop_at_top = files, stop_at_top
        self._a2b = float(ANGSTROM_TO_BOHR)
        self._lock = threading.Lock()
        self._stop = None              # why the caller asked the run to end
        self.known: dict = {}          # GSM node id -> (coords Angstrom, energy Hartree, gradient Hartree/Bohr)
        self.requests: list = []       # every request in order: {"n", "node", "E", "xyz"} as the engine server logged
        self.version = 0               # bumped with every batch: the live string changed
        self.n_calls = 0
        self.n_failed = 0              # points the engine could not compute
        self.batches: list = []        # (size, seconds) of each engine call
        self.out: Optional[dict] = None
        self.error: Optional[BaseException] = None
        self.wall_s = None
        self._thread = threading.Thread(target=self._main, daemon=True, name="mepd-gsm-rust")

    def start(self) -> "RustRun":
        self._t0 = time.time()
        self._thread.start()
        return self

    def stop(self, why: str) -> None:
        """End the run at its next engine call (molecularGSM's NaN exit, without the NaN)."""
        if self._stop is None:
            self._stop = why

    def done(self) -> bool:
        return not self._thread.is_alive()

    def join(self, timeout: Optional[float] = None) -> None:
        self._thread.join(timeout)

    def _main(self) -> None:
        mepd_gsm = _import()
        try:
            self.out = mepd_gsm.run(self.files, self._engine, stop_at_top=self.stop_at_top)
        except BaseException as exc:  # noqa: BLE001   (re-raised in the caller's thread by result())
            self.error = exc
        self.wall_s = time.time() - self._t0

    def _engine(self, ids, coords):
        if self._stop is not None:
            return None
        coords = np.asarray(coords, dtype=float)
        nodes = [self.template.update_coords(c.reshape(-1, 3) * self._a2b) for c in coords]
        t0 = time.time()
        try:
            grads = np.asarray(self.engine.compute_gradients(nodes), dtype=float).reshape(len(nodes), -1)
            enes = np.asarray(self.engine.compute_energies(nodes), dtype=float).reshape(-1)
        except ElectronicStructureError:
            enes, grads = self._one_by_one(nodes, coords.shape[1])
        with self._lock:
            self.batches.append((len(nodes), time.time() - t0))
            for node_id, c, e, g in zip(ids, coords, enes, grads):
                if np.isnan(e):           # the engine could not compute it: GSM keeps the node's last result
                    self.n_failed += 1
                    continue
                self.n_calls += 1
                xyz = c.reshape(-1, 3).tolist()
                self.requests.append({"n": self.n_calls, "node": int(node_id), "E": float(e), "xyz": xyz})
                self.known[int(node_id)] = (xyz, float(e), g)
            self.version += 1
        return enes, grads * self._a2b          # Hartree/Bohr -> Hartree/Angstrom

    def _one_by_one(self, nodes, width: int):
        """A batch the engine failed on, node by node: a node it cannot compute gets a NaN energy (the binary's
        engine server writes no GRAD file for it, and molecularGSM keeps reading the node's last one)."""
        enes = np.full(len(nodes), np.nan)
        grads = np.zeros((len(nodes), width))
        for k, node in enumerate(nodes):
            try:
                grads[k] = np.asarray(self.engine.compute_gradients([node])[0], dtype=float).reshape(-1)
                enes[k] = float(self.engine.compute_energies([node])[0])
            except ElectronicStructureError:
                pass
        return enes, grads

    def live_blocks(self) -> list:
        """The string as the engine has seen it: every node id's latest geometry, in id order, as
        [(energy above e_ref in kcal/mol, coords Angstrom)] (the engine server's live_string.xyz0000)."""
        with self._lock:
            return [((e - self.e_ref) * KCAL_PER_HARTREE, xyz) for _, (xyz, e, _) in sorted(self.known.items())]

    def live_grads(self) -> list:
        with self._lock:
            return [[round(float(v), 8) for v in g.reshape(-1)] for _, (_, _, g) in sorted(self.known.items())]

    def result(self) -> dict:
        """The run's output dict (mepd_gsm.run's); raises what the run raised, and GSMRustInternalError on a
        port bug."""
        if self.error is not None:
            raise self.error
        out = self.out or {}
        if out.get("internal_error"):
            raise GSMRustInternalError(f"the Rust GSM failed: {out.get('why')}")
        return out

    def exit_code(self):
        """The run's end as the binary's exit code would read: 0, molecularGSM's exit(1) as 1, and its NaN
        exit (mepd's stop, an engine NaN) as 255."""
        out = self.result()
        code = int(out.get("code", 0))
        if code in (STOP_CODE, -1):
            return 255
        if code == ENGINE_ERROR_CODE:
            raise ElectronicStructureError(msg=f"engine error in the Rust GSM: {out.get('why')}")
        return code & 0xFF

    def write_workdir(self, workdir: Path) -> None:
        """Leave `workdir` as a molecularGSM run would: its output files, gsm.out, the engine server's logs, and
        stop_now when mepd ended the run."""
        out = self.out or {}
        workdir = Path(workdir)
        for name, text in (out.get("files") or {}).items():
            if name in self.files and self.files[name] == text:
                continue
            fp = workdir / name
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(text)
        (workdir / "gsm.out").write_text(out.get("log") or "")
        (workdir / "grad_calls.count").write_text("1\n" * self.n_calls)
        with open(workdir / "requests.log", "w") as fh:
            for r in self.requests:
                fh.write(json.dumps(r) + "\n")
        blocks = self.live_blocks()
        if blocks:
            lines = []
            n = len(self.template.symbols)
            for v, xyz in blocks:
                lines += [f" {n}", f" {v:.10f}"] + [f"  {s} {x:.10f} {y:.10f} {z:.10f}"
                                                   for s, (x, y, z) in zip(self.template.symbols, xyz)]
            (workdir / "live_string.xyz0000").write_text("\n".join(lines) + "\n")
            (workdir / "live_string.xyz0000.grad").write_text(json.dumps(self.live_grads()))
        stopped = out.get("stopped")
        if stopped == "top" or (stopped and self._stop):
            (workdir / "stop_now").write_text("top" if stopped == "top" else str(self._stop))
