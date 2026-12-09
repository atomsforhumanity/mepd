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
from types import SimpleNamespace
from typing import Optional

import numpy as np

from mepd.pathminimizers.gsm import GSM, _inpfileq_text
from mepd.pathminimizers.pathminimizer import PathMinimizer

MAX_DRIVE = 10      # molecularGSM's ISOMERS reader holds 10 lines of each kind (maxab); an 11th writes past the array

# What an SSM run can end with, read from its output. "string": a final string was written.
_NO_STRING = (("Max'd out nodes", "ran out of nodes while growing"),
              ("didn't find any isomers", "no driving coordinate read"))


GROWTH_FRAMES = 60


def arc_lengths(frames: list) -> list:
    """Cumulative path length (Angstrom) at each node of a string: the summed Cartesian distances between
    consecutive nodes, each pair superposed first (Kabsch) so that a rigid turn adds nothing. `frames`: flat xyz
    per node in Angstrom. Display only (mepd web's SE-GSM view draws the energy against it)."""
    import numpy as np

    out, s, prev = [], 0.0, None
    for f in frames:
        x = np.asarray(f, float).reshape(-1, 3)
        if prev is not None and len(prev) == len(x):
            p, q = prev - prev.mean(0), x - x.mean(0)
            u, _, vt = np.linalg.svd(p.T @ q)
            d = np.sign(np.linalg.det(vt.T @ u.T))
            r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
            s += float(np.linalg.norm(p @ r.T - q))
        out.append(round(s, 3))
        prev = x
    return out


def _growth(log: Path) -> list:
    """Snapshots of the string as it grew: after each gradient request, every node's latest energy (Hartree), node
    order, and the path length at each of those nodes (`arc`, Angstrom, from their latest requested geometries);
    thinned to GROWTH_FRAMES (the last kept)."""
    import json

    reqs = []
    try:
        lines = log.read_text().splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            r = json.loads(line)
            reqs.append((int(r["node"]), float(r["E"]), r.get("xyz")))
        except (ValueError, KeyError, TypeError):
            continue
    keep = range(len(reqs))
    if len(reqs) > GROWTH_FRAMES:
        step = len(reqs) / GROWTH_FRAMES
        keep = [int(i * step) for i in range(GROWTH_FRAMES - 1)] + [len(reqs) - 1]
    keep = set(keep)
    snaps, latest, xyz = [], {}, {}
    for n, (node, e, coords) in enumerate(reqs):
        latest[node] = e
        if coords:
            xyz[node] = [c for row in coords for c in row]
        if n not in keep:
            continue
        keys = sorted(latest)
        snap = {"energies": [latest[k] for k in keys], "tip": keys.index(node)}
        if all(k in xyz for k in keys):
            try:
                snap["arc"] = arc_lengths([xyz[k] for k in keys])
            except Exception:  # noqa: BLE001   (display only)
                pass
        snaps.append(snap)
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
        """One string. Up to SINGLE_RUN_MAX nodes it is one molecularGSM run, as it always was; more, it is grown in
        windows (`_windowed`). One run cannot use more: molecularGSM stops growing after 150 iterations whatever
        NNODES says, and allocates every node up front (about 0.2 MB per node at 17 atoms, more for bigger molecules;
        nnodes = 10000004 took about 11 GB a process)."""
        total = int(getattr(self.parameters, "nnodes", 9) or 9)
        if total <= int(getattr(self.parameters, "single_run_max", None) or SINGLE_RUN_MAX):
            out = self._run(self.initial_chain.nodes[0], self.parameters)
            self.record = out["rec"]
            chain = out["chain"]
            self.optimized = chain
            self.chain_trajectory = [chain]
            self.search_converged = bool(self.record["converged"])
            return None
        return self._windowed(total)

    def _run(self, start, p, window: bool = False) -> dict:
        """One molecularGSM run from `start` with parameters `p`: {"status": "done", "chain", "rec"}, or raises
        SSMFailed. With `window`, a run that filled its nodes ("cannot add node", "Max'd out nodes") gives
        {"status": "full", "chain": the grown string}, and one molecularGSM called dissociative {"status": "diss"}:
        the caller grows on from their tip."""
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
        out = ""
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
            if rec["problem"] is not None and window and ("cannot add node" in out or "Max'd out nodes" in out):
                grown = self._grown_string(workdir, start, e_start)
                if grown is not None and len(grown) >= 2:
                    if self.keep_growth:
                        rec["growth"] = _growth(workdir / "requests.log")
                    # Past the top: molecularGSM's last word on growth was "over the hill". After "flatland!" (no
                    # peak found on the profile) it went back to growing uphill, so the string is not past a top.
                    rec.update(n_nodes=len(grown), window_end="full",
                               over_the_hill=out.rfind("over the hill") > out.rfind("flatland!"))
                    return {"status": "full", "chain": grown, "rec": rec}
            if rec["problem"] is not None:
                raise SSMFailed(rec["problem"], rec)
            if self.keep_growth:
                rec["growth"] = _growth(workdir / "requests.log")
            chain = self._parse_stringfile(workdir, start, e_start, self.initial_chain.parameters)
            rec["n_nodes"] = len(chain)
            if len(chain) < 3 and not window:
                rec["problem"] = "the string has no node between its ends"
                raise SSMFailed(rec["problem"], rec)
            status = "diss" if window and rec["stop"] == "diss growth" else "done"
            return {"status": status, "chain": chain, "rec": rec}
        finally:
            self._stop_engine_server(server, workdir)
            rec.setdefault("wall_s", round(time.time() - t0, 1))
            if getattr(p, "keep_workdirs", False):
                rec["workdir"] = str(workdir)
            else:
                shutil.rmtree(workdir, ignore_errors=True)


    def _window(self) -> int:
        """Nodes per molecularGSM run of a longer string: [path_min_inputs] window_nodes, else WINDOW_NODES."""
        return max(3, int(getattr(self.parameters, "window_nodes", None) or WINDOW_NODES))

    def _grown_string(self, workdir: Path, start, e_start: float):
        """The string as grown so far, from molecularGSM's own growth file (scratch/stringfile.xyz0000g<k>, the
        newest k; written after every growth iteration, energies in kcal/mol above the run's start), or None."""
        from qcref.constants import ANGSTROM_TO_BOHR

        from mepd.chain import Chain
        from mepd.pathminimizers.gsm import _KCAL_PER_HARTREE

        files = sorted((workdir / "scratch").glob("stringfile.xyz0000g*"),
                       key=lambda f: int(re.sub(r"\D", "", f.name.split("g")[-1]) or 0))
        if not files:
            return None
        blocks = self._parse_string_blocks(files[-1].read_text(), len(start.structure.symbols))
        nodes = []
        for v_kcal, coords in blocks:
            node = start.update_coords(np.asarray(coords, dtype=float) * ANGSTROM_TO_BOHR)
            node._cached_energy = e_start + v_kcal / _KCAL_PER_HARTREE
            nodes.append(node)
        return Chain.model_validate({"nodes": nodes, "parameters": self.initial_chain.parameters}) if nodes else None

    def _windowed(self, total: int):
        """A string of up to `total` nodes grown in molecularGSM runs of at most WINDOW_NODES each. Each run starts
        from the tip of the last one, with the same bond changes and the energy allowance left (product_limit
        minus the climb so far); a run that filled its nodes or called the profile dissociative is grown on. The
        string ends when a run ends any other way (past its barrier, flat, out of iterations), when `total` nodes
        are used, or when a run adds nothing. Memory stays bounded: one run's nodes in molecularGSM, and in mepd
        at most KEEP_NODES of the string (`_thin`)."""
        from types import SimpleNamespace

        from mepd.chain import Chain

        p = self.parameters
        start = self.initial_chain.nodes[0]
        limit = float(getattr(p, "product_limit", 100.0) or 100.0)
        e0 = None
        kept: list = []        # the string so far (thinned), and each kept node's path length from the start (Angstrom)
        arcs: list = []
        windows, growth = [], []
        used, grad, stop, converged, n_windows = 1, 0, None, False, 0
        node = start
        live = self.on_live
        rec = {"drive": {"add": [list(map(int, x)) for x in self.drive.get("add") or []],
                         "break": [list(map(int, x)) for x in self.drive.get("break") or []]},
               "exit": None, "stop": None, "converged": None, "grad_calls": 0, "n_nodes": None, "problem": None,
               "windowed": True, "window_nodes": self._window(), "nnodes_total": total}
        t0 = time.time()
        try:
            while True:
                n_window = min(self._window(), total - used + 1)
                if n_window < 3:
                    stop = "node limit"
                    break
                climb = 0.0 if not kept else (float(kept[-1].energy) - e0) * KCAL
                room = limit - climb
                if room <= 1.0:
                    rec.update(problem=f"the string climbed {climb:.1f} kcal/mol, past product_limit {limit:g}",
                               windows=windows, n_windows=n_windows, grad_calls=grad, n_nodes=used,
                               stop="product limit")
                    self.record = rec
                    raise SSMFailed(rec["problem"], rec)
                wp = SimpleNamespace(**{**vars(p), "nnodes": n_window, "product_limit": room})
                if live is not None:
                    self.on_live = _shifted_live(live, kept, e0)
                for attempt in range(RETRIES_PAST_TOP + 1):
                    try:
                        out = self._run(node, wp, window=True)
                    except SSMFailed as exc:
                        w = exc.record
                        exc.record = {**rec, "windows": windows + [_window_rec(w)], "n_windows": n_windows + 1,
                                      "grad_calls": grad + int(w.get("grad_calls") or 0),
                                      "problem": w.get("problem"), "exit": w.get("exit"), "stop": w.get("stop"),
                                      "n_nodes": used}
                        if used > 1:     # an earlier window grew: say how far the whole string got
                            exc.record["problem"] = (f"{w.get('problem')} in window {n_windows + 1}, after "
                                                     f"{used} nodes")
                        self.record = exc.record
                        raise SSMFailed(exc.record["problem"], exc.record) from exc
                    r = out["rec"]
                    grad += int(r.get("grad_calls") or 0)
                    n_windows += 1
                    windows.append(_window_rec(r, out["status"]))
                    del windows[:-KEEP_WINDOWS]                  # a string of a million nodes has 20,000 windows
                    del self.gsm_attempts[:-1]
                    # Past its barrier but out of room for the node after it: molecularGSM's growth file stops at
                    # the top, and growing on from the top over-stretches the driven bonds (no target for a BREAK).
                    # The window is run again from its own start with room for the way down.
                    if not (out["status"] == "full" and r.get("over_the_hill")) or wp.nnodes >= total - used + 1:
                        break
                    wp = SimpleNamespace(**{**vars(wp), "nnodes": min(wp.nnodes + ROOM_PAST_TOP, total - used + 1)})
                nodes = list(out["chain"].nodes)
                if e0 is None:
                    e0 = float(nodes[0].energy)
                    kept, arcs = [nodes[0]], [0.0]
                n_before = len(kept)
                new = nodes[1:]
                _extend(kept, arcs, new)
                if r.get("growth"):
                    growth.extend(_shift_growth(r["growth"], kept[:n_before], arcs[:n_before]))
                    if len(growth) > 2 * GROWTH_FRAMES:
                        growth = _thin_list(growth, GROWTH_FRAMES)
                used += len(new)
                kept, arcs = _thin(kept, arcs, KEEP_NODES, tail=len(new),
                                   drop_kcal=float(getattr(p, "split_drop_kcal", 0.5) or 0.5))
                if out["status"] == "done":
                    stop, converged = r.get("stop"), bool(r.get("converged"))
                    rec["exit"] = r.get("exit")
                    break
                if len(new) < 2:
                    stop = "no progress" if out["status"] == "full" else "diss growth"
                    break
                # Past the top between two windows: molecularGSM says "over the hill" only inside one run, so a
                # window that starts at the top and falls from there keeps driving (a broken bond pulled ever further
                # apart, until molecularGSM fails). The whole string so far decides: well below its highest node, it
                # has crossed its barrier and stops growing.
                e = [float(n.energy) for n in kept]
                top = max(range(len(e)), key=e.__getitem__)
                if 0 < top < len(e) - 1 and (e[top] - e[-1]) * KCAL >= TOP_DROP_KCAL:
                    stop = "past the top"
                    break
                rise = (float(nodes[-1].energy) - float(nodes[0].energy)) * KCAL
                if out["status"] == "diss" and rise < FLAT_KCAL:
                    stop = "diss growth"           # a plateau (fragments drifting apart): growing on would not end
                    break
                node = kept[-1]
        finally:
            self.on_live = live
        rec.update(stop=stop, converged=converged, grad_calls=grad, n_nodes=used, n_kept=len(kept), windows=windows,
                   n_windows=n_windows,
                   wall_s=round(time.time() - t0, 1), arc=[round(a, 3) for a in arcs])
        if growth and self.keep_growth:
            rec["growth"] = _thin_list(growth, GROWTH_FRAMES)
        self.record = rec
        if len(kept) < 3:
            rec["problem"] = "the string has no node between its ends"
            raise SSMFailed(rec["problem"], rec)
        chain = Chain.model_validate({"nodes": kept, "parameters": self.initial_chain.parameters})
        self.optimized = chain
        self.chain_trajectory = [chain]
        self.search_converged = converged
        return None


KCAL = 627.509474
SINGLE_RUN_MAX = 150   # up to this many nodes a string is one molecularGSM run (its growth stops after 150 iterations)
WINDOW_NODES = 50      # nodes per molecularGSM run of a longer string (memory per run; growth stops after 150 iterations)
KEEP_NODES = 240       # nodes of a longer string kept in mepd: the ends, the peak and its neighbours, the rest by length
FLAT_KCAL = 0.5        # a window molecularGSM called dissociative that rose less than this: the string ends there
TOP_DROP_KCAL = 5.0    # a string whose tip is this far below its highest node has crossed its barrier
ROOM_PAST_TOP = 5      # nodes added to a window that crossed its barrier with no room left, when it is run again
RETRIES_PAST_TOP = 3
KEEP_WINDOWS = 50      # windows whose own record is kept (the newest); the count of all is n_windows


def _fewer(nodes: list, k: int) -> list:
    """`k` of `nodes` evenly by index: both ends, and the highest node when energies are known."""
    if len(nodes) <= k:
        return nodes
    pick = {round(i * (len(nodes) - 1) / (k - 1)) for i in range(k)}
    e = [getattr(x, "_cached_energy", None) for x in nodes]
    if all(v is not None for v in e):
        top = max(range(len(e)), key=lambda i: float(e[i]))
        if top not in pick:
            pick.discard(min(pick - {0, len(nodes) - 1}, key=lambda i: abs(i - top)))
            pick.add(top)
    return [nodes[i] for i in sorted(pick)]


def _window_rec(r: dict, status: Optional[str] = None) -> dict:
    return {"status": status, "nodes": r.get("n_nodes"), "stop": r.get("stop"), "exit": r.get("exit"),
            "grad_calls": r.get("grad_calls"), "over_the_hill": r.get("over_the_hill"), "problem": r.get("problem")}


def _extend(kept: list, arcs: list, new: list) -> None:
    """Append `new` nodes to the string `kept`, and to `arcs` each one's path length from the string's start
    (Angstrom, summed over the unthinned nodes, consecutive nodes superposed)."""
    b = 0.529177210903
    prev = kept[-1] if kept else None
    for n in new:
        s = arcs[-1] if arcs else 0.0
        if prev is not None:
            p = np.asarray(prev.coords, float).reshape(-1, 3) * b
            q = np.asarray(n.coords, float).reshape(-1, 3) * b
            p, q = p - p.mean(0), q - q.mean(0)
            u, _, vt = np.linalg.svd(p.T @ q)
            d = np.sign(np.linalg.det(vt.T @ u.T))
            r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
            s += float(np.linalg.norm(p @ r.T - q))
        arcs.append(s)
        kept.append(n)
        prev = n


def _thin(nodes: list, arcs: list, budget: int, tail: int = 0, drop_kcal: float = 0.5) -> tuple:
    """At most `budget` of `nodes` (and their `arcs`): both ends, the highest node and two either side of it, the
    last `tail` nodes (the newest window, judged again once the string has grown past it), the minima a split could
    start at (below a higher node before and after by `drop_kcal`, as `first_interior_minimum` asks; the first and
    the deepest, up to a quarter of the budget), and the rest spread evenly by path length."""
    n = len(nodes)
    if n <= budget:
        return nodes, arcs
    e = [float(x.energy) * KCAL for x in nodes]
    top = max(range(n), key=e.__getitem__)
    must = {0, n - 1} | {i for i in range(top - 2, top + 3) if 0 <= i < n}
    must |= set(range(max(1, n - min(tail, budget // 2)), n))
    before, after = [e[0]] * n, [e[-1]] * n
    for i in range(1, n):
        before[i] = max(before[i - 1], e[i - 1])
    for i in range(n - 2, -1, -1):
        after[i] = max(after[i + 1], e[i + 1])
    lows = [(min(before[i], after[i]) - e[i], i) for i in range(1, n - 1)
            if i not in must and e[i] <= e[i - 1] and e[i] <= e[i + 1]
            and before[i] - e[i] >= drop_kcal and after[i] - e[i] >= drop_kcal]
    room = max(0, min(budget // 4, budget - len(must)))
    if lows and room:
        must.add(min(i for _, i in lows))                  # the one a split would take
        must |= {i for _, i in sorted(lows, reverse=True)[:room - 1]}
    room = max(0, budget - len(must))
    if room:
        span = arcs[-1] - arcs[0] or 1.0
        j = 0
        for k in range(1, room + 1):
            target = arcs[0] + span * k / (room + 1)
            while j < n - 1 and arcs[j] < target:
                j += 1
            must.add(j)
    keep = sorted(must)
    return [nodes[i] for i in keep], [arcs[i] for i in keep]


def _thin_list(items: list, budget: int) -> list:
    if len(items) <= budget:
        return items
    step = len(items) / budget
    return [items[int(i * step)] for i in range(budget - 1)] + [items[-1]]


def _shifted_live(live, kept: list, e0):
    """The live callback for a window: the string so far (thinned) in front of the window's own nodes, energies
    above the string's start."""
    b = 0.529177210903
    if not kept or e0 is None:
        return live
    prefix = [((float(n.energy) - e0) * KCAL, (np.asarray(n.coords, float).reshape(-1, 3) * b).tolist()) for n in kept]
    offset = prefix[-1][0]

    def call(blocks):
        live(prefix + [(offset + v, c) for v, c in blocks[1:]])
    return call


def _shift_growth(snaps: list, before: list, before_arcs: list) -> list:
    """A window's growth snapshots with the string before it (thinned) in front: energies (Hartree) and arcs."""
    pe = [float(n.energy) for n in before]
    pa = list(before_arcs)
    out = []
    for g in snaps:
        e = list(g.get("energies") or [])
        snap = {"energies": pe + e[1:] if pe else e, "tip": (len(pe) - 1 if pe else 0) + int(g.get("tip") or 0)}
        if g.get("arc") is not None and pa:
            snap["arc"] = pa + [pa[-1] + a for a in g["arc"][1:]]
        elif g.get("arc") is not None:
            snap["arc"] = g["arc"]
        out.append(snap)
    return out


# ---------------------------------------------------------------------------------------------------------------
# SE-GSM as a path method (path_min_method = "SE-GSM"): split first, inside MSMEP's recursion.

# Strings already grown, keyed by their two ends' coordinates: MSMEP searches the first piece of a split again,
# and that piece is the string that made the split (start -> split point). Per process.
_DONE: dict = {}
_DONE_MAX = 64        # strings kept for reuse; the oldest go first (a piece MSMEP never searches would stay forever)


def _key(a, b) -> tuple:
    """A pair by its two ends' energies (Hartree, 1e-7): MSMEP may hand the same minima over rotated (aligned
    for the interpolation), so coordinates do not identify them."""
    return (len(a.structure.symbols), round(float(a._cached_energy), 7), round(float(b._cached_energy), 7))


def _onto(nodes, ref):
    """`nodes` moved rigidly so that the first lies on `ref` (Kabsch): a stored string in a new frame."""
    import numpy as np

    p = np.asarray(nodes[0].coords, float)
    q = np.asarray(ref.coords, float)
    pc, qc = p.mean(0), q.mean(0)
    h = (p - pc).T @ (q - qc)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    out = []
    for n in nodes:
        x = (np.asarray(n.coords, float) - pc) @ r.T + qc
        m = n.update_coords(x)
        m._cached_energy = getattr(n, "_cached_energy", None)
        out.append(m)
    return out


_WALKS: dict = {}     # live view: one walk per path search being reported (mepd.progress's live stream)
_WALKS_MAX = 16       # walks kept; the oldest stream's is dropped (it stopped reporting long ago)


def _walk(start):
    """The live walk of the path search this process reports now (None without a live viewer). Every SE-GSM piece
    of that search adds its strings to it, in the order MSMEP searches them."""
    from mepd import progress
    from mepd.segsm_discover import LiveWalk

    if not progress.live_viewer_attached():
        return None
    name = str(getattr(progress, "_live_stream", None) or "main")
    w = _WALKS.get(name)
    if w is None:
        e0 = getattr(start, "_cached_energy", None)
        while len(_WALKS) >= _WALKS_MAX:
            _WALKS.pop(next(iter(_WALKS)))
        w = _WALKS[name] = LiveWalk(f"segsm_{name}", tag=name, direction="forward", mechanism=0,
                                    symbols=list(start.structure.symbols), e_ref=e0, start_label="start",
                                    target_label="end")
    return w


@dataclass
class SEGSMPath(PathMinimizer):
    """`path_min_method = "SE-GSM"`: one single-ended string from the pair's start along the bond changes to its end
    (BREAK/ADD from the two ends' bond graphs in their given atom order; with `remap`, the fewest-edit atom mapping
    from the start to the end is chosen first). Where the string stops, its first intermediate minimum of another molecule, else its last node, is
    minimized: if that is the end's molecule the path is one elementary step; else MSMEP splits there
    (`split_points`) and searches (start, split point) and (split point, end) in turn, the first from the string it
    already has. Without any bond change (conformers) the pair is searched with double-ended GSM.

    [path_min_inputs]: GSM's own settings (nnodes 30 here, max_opt_iters, executable ...) plus `remap` (False: the
    bond changes between the pair as given, in their atom order; True: the fewest-edit mapping chosen first),
    `split_drop_kcal` (0.5), `max_returns` (2): strings driven again when one comes back to the start's molecule."""

    initial_chain: object
    engine: object
    parameters: object
    gi_inputs: object = None
    optimizer: object = None      # for the step check's NEB fallback (FSM-TS's)

    search_converged = None

    def __post_init__(self):
        self.optimized = None
        self.chain_trajectory = []
        self.grad_calls_made = 0
        self.geom_grad_calls_made = 0
        self.split_points = None
        self.segsm_record = {}

    def _chain(self, nodes):
        from mepd.chain import Chain

        return Chain.model_validate({"nodes": list(nodes), "parameters": self.initial_chain.parameters})

    def _energy(self, node):
        if getattr(node, "_cached_energy", None) is None:
            node._cached_energy = float(self.engine.compute_energies([node])[0])
            self.grad_calls_made += 1
        return node._cached_energy

    def optimize_chain(self):
        from types import SimpleNamespace

        from mepd.compare import same_molecule
        from mepd.compute import minimize
        from mepd.elementarystep import ElemStepResults
        from mepd.segsm_discover import bonds, drive_toward, first_interior_minimum, mechanisms, renumbered

        p = self.parameters
        start, end = self.initial_chain[0], self.initial_chain[-1]
        for n in (start, end):
            self._energy(n)
        done = _DONE.pop(_key(start, end), None)
        if done is not None:            # the first piece of a split this method made: its string, one step
            chain = self._chain([start, *_onto(done, start)[1:-1], end])
            self.optimized, self.chain_trajectory, self.search_converged = chain, [chain], True
            self.segsm_record = {"reused": True}
            return ElemStepResults(is_elem_step=True, is_concave=None, splitting_criterion=None,
                                   minimization_results=None, number_grad_calls=0)

        target = end
        if bool(getattr(p, "remap", False)):
            try:
                from mepd.atom_mapping import _EditCount
                from mepd.inputs import RunInputs

                ri = RunInputs(path_min_method="FSM-TS")
                ri.atom_mapping_inputs.explore_mechanisms = int(getattr(p, "explore_mechanisms", 5))
                found = mechanisms(start.structure, end.structure, ri)
                ident = _EditCount(start.structure, end.structure).cost(tuple(range(len(start.structure.symbols))))
                if found and found[0]["edits"] < ident:
                    from mepd.nodes.node import StructureNode

                    target = StructureNode(structure=renumbered(found[0]["map"], start.structure, end.structure))
                    self.segsm_record["remap"] = {"edits": found[0]["edits"], "identity_edits": int(ident)}
            except Exception as exc:  # noqa: BLE001   (a failed remap drives the pair as given)
                self.segsm_record["remap"] = {"problem": f"{type(exc).__name__}: {exc}"[:200]}
        drive = drive_toward(bonds(start.structure), bonds(target.structure))
        if not drive["break"] and not drive["add"]:
            return self._double_ended()

        ssm = {k: v for k, v in vars(p).items()} if hasattr(p, "__dict__") else dict(p)
        ssm.setdefault("nnodes", 30)
        walk = _walk(start)
        node, returns = start, 0
        while True:
            drive_now = drive_toward(bonds(node.structure), bonds(target.structure))
            s = SEGSM(initial_chain=self._chain([node, node]), engine=self.engine, parameters=SimpleNamespace(**ssm),
                      drive=drive_now)
            if walk is not None:
                self._energy(node)
                walk.begin(len(walk.data["strings"]), drive_now, node, "returned" if returns else "piece")
                s.on_live, s.keep_growth = walk.grow, True
            try:
                s.optimize_chain()
            except SSMFailed as exc:
                self.grad_calls_made += int(exc.record.get("grad_calls") or 0)
                self.segsm_record["failed"] = str(exc)
                if walk is not None:
                    walk.failed(f"no string ({exc}): double-ended GSM")
                return self._double_ended()
            self.grad_calls_made += s.grad_calls_made
            string = list(s.optimized.nodes)
            e = [float(n.energy) for n in string]
            if walk is not None:
                walk.string_done(e, string, s.record.get("stop"), s.record.pop("growth", None), arc=s.record.get("arc"))
            k = first_interior_minimum(e, float(getattr(p, "split_drop_kcal", 0.5)))
            y, cut = None, len(string) - 1
            if k is not None:
                mid = minimize(string[k], self.engine, check_frequencies=False)
                if not same_molecule(mid, node):
                    y, cut = mid, k
            if y is None:
                y = minimize(string[-1], self.engine, check_frequencies=False)
            self._energy(y)
            if walk is not None:
                lab = "A" if same_molecule(y, node) else "B" if same_molecule(y, end) else "new"
                smi = ""
                try:
                    from mepd.web.chem import perceive_smiles

                    smi = perceive_smiles(y.structure) or ""
                except Exception:  # noqa: BLE001
                    pass
                walk.split(lab, cut, y._cached_energy, {"A": "returned", "B": "reached the end"}.get(lab, "split"), smi)
            if same_molecule(y, node) and returns < int(getattr(p, "max_returns", 2)):
                node, returns = y, returns + 1        # came back: drive again from where it stopped
                continue
            break
        path = [start, *string[1:cut], y] if node is start else [start, *string[:cut], y]
        if same_molecule(y, end) or same_molecule(y, start):
            # One string from the start to the end's molecule (or back to the start's after the retries). A string
            # driven along several bond changes at once can pass one barrier that is not one step (the Dakin's
            # concerted string): with do_elem_step_checks, FSM-TS's check decides (TS from the highest image,
            # pseudo-IRC both ways: one step, a split at the new minima, or its GSM/NEB fallback).
            chain = self._chain([*path[:-1], end])
            self.optimized, self.chain_trajectory, self.search_converged = chain, [chain], bool(s.search_converged)
            self.segsm_record["outcome"] = "end" if same_molecule(y, end) else "returned"
            if bool(getattr(p, "do_elem_step_checks", True)) and len(chain) > 2:
                return self._step_check(chain, walk)
            return ElemStepResults(is_elem_step=True, is_concave=None, splitting_criterion=None,
                                   minimization_results=None, number_grad_calls=0)
        seen = [n for pair in (getattr(self.initial_chain, "_split_ancestors", None) or []) for n in pair]
        if any(same_molecule(y, n) for n in seen):
            # The string stopped at a molecule this branch has already split at: no progress single-ended. The
            # pair is searched double-ended instead (a loop of splits otherwise, until MSMEP's cycle guard).
            self.segsm_record["outcome"] = "repeats a species of this branch"
            if walk is not None:
                walk.failed("split point already on this branch: double-ended GSM")
            return self._double_ended()
        while len(_DONE) >= _DONE_MAX:
            _DONE.pop(next(iter(_DONE)))
        _DONE[_key(start, y)] = path                 # MSMEP searches (start, y) next: this string
        chain = self._chain([*path, end])
        self.optimized, self.chain_trajectory, self.search_converged = chain, [chain], bool(s.search_converged)
        self.split_points = [y]
        self.segsm_record["outcome"] = "split"
        return ElemStepResults(is_elem_step=False, is_concave=None, splitting_criterion="minima",
                               minimization_results=[y], number_grad_calls=0)

    def _step_check(self, chain, walk=None):
        """FSM-TS's TS + pseudo-IRC check on this string (mepd.pathminimizers.fsm_ts.FSMTS._ts_and_pseudo_irc)."""
        from mepd.pathminimizers.fsm_ts import FSMTS, fsm_ts_defaults

        params = SimpleNamespace(**{**fsm_ts_defaults(), **{k: v for k, v in vars(self.parameters).items()
                                                            if k in fsm_ts_defaults() or k.startswith("hessian")}})
        if getattr(self.initial_chain, "_split_ancestors", None):
            chain._split_ancestors = list(self.initial_chain._split_ancestors)
        check = FSMTS(initial_chain=chain, engine=self.engine, optimizer=self.optimizer, parameters=params,
                      gi_inputs=self.gi_inputs)
        check.chain_trajectory = [chain]
        check.optimized = chain
        res = check._ts_and_pseudo_irc(chain)
        self.grad_calls_made += check.grad_calls_made
        self.chain_trajectory = list(check.chain_trajectory) or [chain]
        self.optimized = check.optimized or chain
        self.ts_node, self.pseudo_irc = check.ts_node, check.pseudo_irc
        self.segsm_record["step_check"] = {"verdict": (check.pseudo_irc or {}).get("verdict"),
                                           "fallback": check.fallback_reason}
        if walk is not None and walk.data["strings"]:
            v = (check.pseudo_irc or {}).get("verdict")
            walk.data["strings"][-1]["check"] = v or ("fallback: " + str(check.fallback_reason or "?"))
        return res

    def _double_ended(self):
        from mepd.pathminimizers.gsm import GSM

        # The double-ended search gets SE-GSM's node count while that is one run's worth (as it always did); past
        # SINGLE_RUN_MAX, nnodes is a long string's total (molecularGSM allocates every node up front) and the
        # search gets one window's worth. Seeded from this piece's path (GSM's default), its node count is the
        # piece's, and a piece of a windowed string can hold up to KEEP_NODES: an even sample of it then.
        n = int(getattr(self.parameters, "nnodes", 9) or 9)
        long_string = n > int(getattr(self.parameters, "single_run_max", None) or SINGLE_RUN_MAX)
        cap = max(3, int(getattr(self.parameters, "window_nodes", None) or WINDOW_NODES)) if long_string else n
        params = SimpleNamespace(**{**vars(self.parameters), "nnodes": cap})
        seed = self.initial_chain
        if long_string and len(seed.nodes) > cap:
            seed = self._chain(_fewer(list(seed.nodes), cap))
            self.segsm_record["double_ended_seed"] = {"nodes": len(self.initial_chain.nodes), "kept": cap}
        g = GSM(initial_chain=seed, engine=self.engine, parameters=params, gi_inputs=self.gi_inputs)
        res = g.optimize_chain()
        self.grad_calls_made += getattr(g, "grad_calls_made", 0)
        self.optimized, self.chain_trajectory = g.optimized, g.chain_trajectory
        self.search_converged = getattr(g, "search_converged", None)
        self.segsm_record["double_ended"] = True
        return res

