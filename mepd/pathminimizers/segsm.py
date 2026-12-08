"""Single-ended growing string (SE-GSM) through molecularGSM's SSM mode, driven by bond changes.

    s = SEGSM(initial_chain=Chain([start, start]), engine=eng, drive={"add": [(i, j)], "break": [(k, l)]},
              parameters=SimpleNamespace(nnodes=30, executable=".../gsm"))
    s.optimize_chain()       # s.optimized: the string (start first, energies on its nodes); s.record: how it ended

The binary, the engine server and the gradient helper are those of mepd's double-ended GSM
(mepd/pathminimizers/gsm.py; a molecularGSM built with -DGSM_ENABLE_ASE=1). The input differs: one structure in
scratch/initial0000.xyz, `SM_TYPE SSM`, and scratch/ISOMERS0000 with one line per driving coordinate, `ADD i j` for
a bond to form and `BREAK i j` for a bond to break (atoms from 1 in the file, from 0 here). molecularGSM joins all
lines into one growth direction, adds nodes along it from the start, stops growing once the string is past its
first barrier, optimizes the string with its TS node, minimizes the last node, and writes stringfile.xyz0000. No
end structure is used: `initial_chain`'s last node is ignored.

molecularGSM does not look for intermediates in this mode ("NOT SET UP FOR SSM" in GSM/gstring.cpp): continuing
from an intermediate is the caller's job (mepd/segsm_discover.py).

Opt-in: only `mepd segsm` (mepd/segsm_discover.py) uses it.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from mepd.pathminimizers.gsm import GSM, _inpfileq_text

MAX_DRIVE = 10      # molecularGSM's ISOMERS reader holds 10 lines of each kind (maxab); an 11th writes past the array

# What an SSM run can end with, read from its output. "string": a final string was written.
_NO_STRING = (("Max'd out nodes", "ran out of nodes while growing"),
              ("didn't find any isomers", "no driving coordinate read"))


GROWTH_FRAMES = 60


def _growth(log: Path) -> list:
    """Snapshots of the string as it grew: after each gradient request, every node's latest energy (Hartree), node
    order; thinned to GROWTH_FRAMES (the last kept)."""
    import json

    snaps, latest = [], {}
    try:
        lines = log.read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            r = json.loads(line)
            latest[int(r["node"])] = float(r["E"])
        except (ValueError, KeyError, TypeError):
            continue
        keys = sorted(latest)
        snaps.append({"energies": [latest[k] for k in keys], "tip": keys.index(int(r["node"]))})
    if len(snaps) > GROWTH_FRAMES:
        step = len(snaps) / GROWTH_FRAMES
        snaps = [snaps[int(i * step)] for i in range(GROWTH_FRAMES - 1)] + [snaps[-1]]
    return snaps


class SSMFailed(RuntimeError):
    """The run wrote no usable string. `record` says how it ended."""

    def __init__(self, reason: str, record: dict):
        super().__init__(reason)
        self.record = record


def isomers_text(drive: dict) -> str:
    """The ISOMERS file for `drive` ({"add": [(i, j)], "break": [(i, j)]}, atoms from 0)."""
    add = sorted({tuple(sorted((int(i), int(j)))) for i, j in drive.get("add") or []})
    brk = sorted({tuple(sorted((int(i), int(j)))) for i, j in drive.get("break") or []})
    if not add and not brk:
        raise ValueError("SE-GSM needs at least one driving coordinate")
    if len(add) > MAX_DRIVE or len(brk) > MAX_DRIVE:
        raise ValueError(f"molecularGSM reads at most {MAX_DRIVE} ADD and {MAX_DRIVE} BREAK lines "
                         f"({len(add)} ADD, {len(brk)} BREAK asked)")
    lines = ["NEW"] + [f"BREAK {i + 1} {j + 1}" for i, j in brk] + [f"ADD {i + 1} {j + 1}" for i, j in add]
    return "\n".join(lines) + "\n"


@dataclass
class SEGSM(GSM):
    """molecularGSM in single-ended (SSM) mode. `drive`: the bond changes to drive, atom pairs from 0.
    `parameters`: GSM's own (nnodes: the most nodes the string may get, 30 here as molecularGSM's guide advises;
    max_opt_iters, executable, ...) plus `timeout_s` (3600), `workdir_root` (where the run folder is made; it must
    allow executing programs) and `keep_workdirs`."""

    drive: dict = None
    # Called with the string so far, [(energy above the start in kcal/mol, [[x, y, z] in Angstrom per atom]), ...] in
    # node order, whenever the engine server reports a new one while molecularGSM runs (a live view,
    # mepd.segsm_discover.LiveWalk). Display only.
    on_live: object = None
    # After the run: how the string grew, rebuilt from the engine server's request log (every gradient request with
    # its node and energy): up to GROWTH_FRAMES snapshots [{"energies": [Hartree per node so far], "tip": node index
    # of that request (0 = the start)}]. Display only; set in `record["growth"]` when asked for.
    keep_growth: bool = False

    def _run_binary(self, workdir: Path, env: dict, start, e_start: float, timeout_s: float):
        """Run molecularGSM in `workdir`; its exit code, or "timeout". With `on_live`, polls the engine server's
        live string (live_string.xyz0000) and hands each new one over."""
        live_path = workdir / "live_string.xyz0000"
        last = None
        with open(workdir / "gsm.out", "w") as fh:
            proc = subprocess.Popen(self._dies_with_parent([self._resolve_executable(), "0", "1"]), cwd=workdir,
                                    env=env, stdout=fh, stderr=subprocess.STDOUT)
            t0 = time.time()
            while True:
                try:
                    code = proc.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if time.time() - t0 > timeout_s:
                    proc.kill()
                    proc.wait()
                    return "timeout"
                if self.on_live is None:
                    continue
                try:
                    mtime = live_path.stat().st_mtime
                except OSError:
                    continue
                if mtime == last:
                    continue
                last = mtime
                try:
                    blocks = self._parse_string_blocks(live_path.read_text(), len(start.structure.symbols))
                    if blocks:
                        self.on_live(blocks)
                except Exception:  # noqa: BLE001   (a live view must never stop the string)
                    pass
        return int(code)

    def optimize_chain(self):
        p = self.parameters
        start = self.initial_chain.nodes[0]
        t0 = time.time()
        e_start = float(self.engine.compute_energies([start])[0])
        self.grad_calls_made += 1
        root = getattr(p, "workdir_root", None)
        if root:
            Path(root).mkdir(parents=True, exist_ok=True)
        workdir = Path(tempfile.mkdtemp(prefix="segsm-", dir=root))
        rec = {"drive": {"add": [list(map(int, x)) for x in self.drive.get("add") or []],
                         "break": [list(map(int, x)) for x in self.drive.get("break") or []]},
               "exit": None, "stop": None, "converged": None, "grad_calls": 0, "n_nodes": None, "problem": None}
        self.record = rec
        server = None
        try:
            if os.statvfs(workdir).f_flag & getattr(os, "ST_NOEXEC", 0):
                raise SSMFailed(f"{workdir} is mounted noexec: molecularGSM cannot run its gradient helper", rec)
            self._write_inputs(workdir, start, start, e_start)
            (workdir / "scratch" / "initial0000.xyz").write_text(start.structure.to_xyz())     # one structure: SSM
            (workdir / "scratch" / "ISOMERS0000").write_text(isomers_text(self.drive))
            text = _inpfileq_text(p)
            if text.count("SM_TYPE                 GSM") != 1:
                raise SSMFailed("inpfileq has no SM_TYPE line to switch to SSM", rec)
            (workdir / "inpfileq").write_text(text.replace("SM_TYPE                 GSM", "SM_TYPE                 SSM"))
            counter = workdir / "grad_calls.count"
            counter.write_text("")
            server = self._start_engine_server(workdir)
            env = os.environ.copy()
            env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
            env["OMP_NUM_THREADS"] = str(int(getattr(p, "node_threads", None) or 1))
            rec["exit"] = self._run_binary(workdir, env, start, e_start, float(getattr(p, "timeout_s", 3600)))
            out = (workdir / "gsm.out").read_text(errors="replace")
            n_calls = counter.read_text().count("\n") if counter.exists() else 0
            self.grad_calls_made += n_calls
            outcome = self._gsm_outcome(out, seeded=False, early_stopped=False, n_calls=n_calls)
            self.gsm_attempts.append(outcome)
            rec.update(grad_calls=int(n_calls), stop=outcome.get("stop"), converged=bool(outcome.get("converged")),
                       opt_iters=outcome.get("opt_iters"), wall_s=round(time.time() - t0, 1))
            for marker, problem in _NO_STRING:
                if marker in out:
                    rec["problem"] = problem
            sf = workdir / "stringfile.xyz0000"
            if rec["exit"] == "timeout":
                rec["problem"] = "timeout"
            elif rec["problem"] is None and (rec["exit"] != 0 or not sf.exists()):
                rec["problem"] = f"exit {rec['exit']}, " + ("no string file" if not sf.exists() else "string file left")
            if rec["problem"] is None and n_calls == 0:
                rec["problem"] = "no gradient call reached the engine"
            if rec["problem"] is None and re.search(r"\bnan\b", sf.read_text(), flags=re.IGNORECASE):
                rec["problem"] = "NaN in the string"
            if rec["problem"] is not None:
                raise SSMFailed(rec["problem"], rec)
            if self.keep_growth:
                rec["growth"] = _growth(workdir / "requests.log")
            chain = self._parse_stringfile(workdir, start, e_start, self.initial_chain.parameters)
            rec["n_nodes"] = len(chain)
            if len(chain) < 3:
                rec["problem"] = "the string has no node between its ends"
                raise SSMFailed(rec["problem"], rec)
            self.optimized = chain
            self.chain_trajectory = [chain]
            self.search_converged = bool(rec["converged"])
            return None
        finally:
            self._stop_engine_server(server, workdir)
            rec.setdefault("wall_s", round(time.time() - t0, 1))
            if getattr(p, "keep_workdirs", False):
                rec["workdir"] = str(workdir)
            else:
                shutil.rmtree(workdir, ignore_errors=True)
