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
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

from mepd.pathminimizers import gsm_rust
from mepd.pathminimizers.gsm import GSM, _inpfileq_text
from mepd.pathminimizers.pathminimizer import PathMinimizer

MAX_DRIVE = 10      # molecularGSM's ISOMERS reader holds 10 lines of each kind (maxab); an 11th writes past the array

# What an SSM run can end with, read from its output. "string": a final string was written.
_NO_STRING = (("Max'd out nodes", "ran out of nodes while growing"),
              ("didn't find any isomers", "no driving coordinate read"),
              ("Last node high energy", "the grown string's last node is above product_limit"))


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


def isomers_text(drive: dict, max_drive: Optional[int] = MAX_DRIVE) -> str:
    """The ISOMERS file for `drive` ({"add": [(i, j)], "break": [(i, j)]}, atoms from 0). `max_drive`: the most
    lines of each kind (molecularGSM's binary; None for the Rust GSM, which has no limit)."""
    add = sorted({tuple(sorted((int(i), int(j)))) for i, j in drive.get("add") or []})
    brk = sorted({tuple(sorted((int(i), int(j)))) for i, j in drive.get("break") or []})
    if not add and not brk:
        raise ValueError("SE-GSM needs at least one driving coordinate")
    if max_drive is not None and (len(add) > max_drive or len(brk) > max_drive):
        raise ValueError(f"molecularGSM reads at most {max_drive} ADD and {max_drive} BREAK lines "
                         f"({len(add)} ADD, {len(brk)} BREAK asked)")
    lines = ["NEW"] + [f"BREAK {i + 1} {j + 1}" for i, j in brk] + [f"ADD {i + 1} {j + 1}" for i, j in add]
    return "\n".join(lines) + "\n"


class _NoDescent(RuntimeError):
    """The TS + IRC descent of a string did not give a step from its start (the reason is the message)."""


class _OffPath(Exception):
    """The TS from a string's top, followed down both ways, joins two other minima: a step of its own, not from the
    string's start. `path`: from one minimized IRC end to the other through the TS, `ts`: the TS's index in it."""

    def __init__(self, path: list, ts: int, info: dict):
        super().__init__("the TS's IRC joins two other minima")
        self.path, self.ts, self.info = path, ts, info


def _frames(nodes) -> list:
    """Each node's coordinates in Angstrom, n x 3."""
    from qcref.constants import BOHR_TO_ANGSTROM

    return [np.asarray(n.coords, float).reshape(-1, 3) * float(BOHR_TO_ANGSTROM) for n in nodes]


def _mw_steps(nodes) -> list:
    """Mass-weighted distance (Angstrom amu^1/2, the unit of Sella's IRC step `dx`) between consecutive nodes, each
    pair superposed first."""
    from ase.data import atomic_masses, atomic_numbers

    from mepd.rigid_alignment import kabsch_align

    if len(nodes) < 2:
        return []
    m = np.array([atomic_masses[atomic_numbers[str(x)]] for x in nodes[0].structure.symbols])[:, None]
    f = _frames(nodes)
    return [float(np.sqrt(np.sum(m * (kabsch_align(b, a) - a) ** 2))) for a, b in zip(f, f[1:])]


class _TopWatch:
    """molecularGSM's output, read as it is written. `feed(text)` turns True once a growth phase ended over the top:
    a growing iteration said "over the hill" or "constraint gradient positive", the string was then "done growing",
    and "growth phase over" followed. By then molecularGSM has added its last node(s); it writes the grown string
    (scratch/stringfile.xyz0000g) before it asks for another gradient. "flatland!" (no peak after all) undoes it."""

    HILL = ("over the hill", "constraint gradient positive")

    def __init__(self):
        self.rest = ""
        self.hill = self.ended_past = self.past_top = False

    def feed(self, text: str) -> bool:
        if not text:
            return self.past_top
        *lines, self.rest = (self.rest + text).split("\n")
        for line in lines:
            if "growing iter:" in line:
                self.hill = False
            elif any(h in line for h in self.HILL):
                self.hill = True
            elif "SSM string done growing" in line:
                self.ended_past = self.hill
            elif "flatland!" in line:
                self.ended_past = False
            elif "growth phase over" in line and self.ended_past:
                self.past_top = True
        return self.past_top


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

    def _run_binary(self, workdir: Path, env: dict, start, e_start: float, timeout_s: float,
                    stop_at_top: bool = False):
        """Run molecularGSM in `workdir`; its exit code, or "timeout". With `on_live`, polls the engine server's
        live string (live_string.xyz0000) and hands each new one over. With `stop_at_top`, the run is ended once
        its growth is over the top (`_TopWatch`), before molecularGSM optimizes the string: `stop_now` is written
        and the engine server answers NaN from then on, so molecularGSM exits by itself (no signal: some nodes
        block signals between processes in a pod). A timeout that cannot kill the process ends it the same way."""
        import shutil as _shutil

        live_path = workdir / "live_string.xyz0000"
        stop_path = workdir / "stop_now"
        last = None
        cmd = [self._resolve_executable(), "0", "1"]
        if stop_at_top and _shutil.which("stdbuf"):
            cmd = [_shutil.which("stdbuf"), "-oL"] + cmd       # line by line, so the top is seen at once
        watch = _TopWatch() if stop_at_top else None
        with open(workdir / "gsm.out", "w") as fh, open(workdir / "gsm.out", "r", errors="replace") as tail:
            proc = subprocess.Popen(self._dies_with_parent(cmd), cwd=workdir, env=env, stdout=fh,
                                    stderr=subprocess.STDOUT)
            t0 = time.time()
            while True:
                try:
                    code = proc.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if watch is not None and not stop_path.exists() and watch.feed(tail.read()):
                    stop_path.write_text("top")
                if time.time() - t0 > timeout_s:
                    try:
                        proc.kill()
                    except OSError:
                        stop_path.write_text("timeout")
                    try:
                        proc.wait(timeout=600)
                    except subprocess.TimeoutExpired:
                        pass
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

    def _run_rust(self, workdir: Path, start, e_start: float, timeout_s: float, stop_at_top: bool = False):
        """`_run_binary` with the Rust GSM (gsm_backend = "rust", mepd.pathminimizers.gsm_rust): the same exit
        code, or "timeout", and the same files left in `workdir`. The stop at the top is the Rust run's own (the
        same watch on the same lines); `on_live` gets the live string as the binary's engine server gives it."""
        from mepd.pathminimizers import gsm_rust

        run = gsm_rust.RustRun(self.engine, start, e_start, gsm_rust.files_from_workdir(workdir),
                               stop_at_top=stop_at_top).start()
        t0, seen, timed_out = time.time(), -1, False
        try:
            while not run.done():
                run.join(0.2)
                if time.time() - t0 > timeout_s and not timed_out:
                    run.stop("timeout")
                    timed_out = True
                if self.on_live is not None and run.version != seen:
                    seen = run.version
                    try:
                        blocks = run.live_blocks()
                        if blocks:
                            self.on_live(blocks)
                    except Exception:  # noqa: BLE001   (a live view must never stop the string)
                        pass
        except BaseException:
            run.stop("interrupted")
            run.join()
            raise
        code = run.exit_code()
        self.rust_stats = {"wall_s": run.wall_s, "batches": len(run.batches), "requests": run.n_calls}
        run.write_workdir(workdir)
        return "timeout" if timed_out else code

    def optimize_chain(self):
        """One string. Up to SINGLE_RUN_MAX nodes it is one molecularGSM run, as it always was; more, it is grown in
        windows (`_windowed`). One run cannot use more: molecularGSM stops growing after 150 iterations whatever
        NNODES says, and allocates every node up front (about 0.2 MB per node at 17 atoms, more for bigger molecules;
        nnodes = 10000004 took about 11 GB a process)."""
        total = int(getattr(self.parameters, "nnodes", 9) or 9)
        if str(getattr(self.parameters, "growth", None) or "molecularGSM").lower() == "geodesic":
            out = self._grow_geodesic(self.initial_chain.nodes[0])
            if self._irc():
                out = self._descended(out, None)
            self.record = out["rec"]
            self.optimized = out["chain"]
            self.chain_trajectory = [out["chain"]]
            self.search_converged = bool(self.record["converged"])
            return None
        if total <= int(getattr(self.parameters, "single_run_max", None) or SINGLE_RUN_MAX):
            start = self.initial_chain.nodes[0]
            out = self._run(start, self.parameters, **({"stop_at_top": True} if self._irc() else {}))
            if self._irc():
                out = self._descended(out, lambda: self._run(start, self.parameters))
            self.record = out["rec"]
            chain = out["chain"]
            self.optimized = chain
            self.chain_trajectory = [chain]
            self.search_converged = bool(self.record["converged"])
            return None
        return self._windowed(total)

    def _irc(self) -> bool:
        """[path_min_inputs] descent = "irc" (the default): past the top, the string goes down by the TS's IRC,
        not by molecularGSM's optimization of its nodes ("gsm")."""
        return str(getattr(self.parameters, "descent", None) or "irc").lower() == "irc"

    def _descended(self, out: dict, rerun, dx: Optional[float] = None) -> dict:
        """`out` ({"status", "chain", "rec"}) with the way down from its top replaced by the TS's IRC (`_descend`).
        A string stopped at the top whose TS does not lead back to its start is grown again by `rerun()` with
        molecularGSM's own optimization, and that string's TS is tried; failing that too, it is kept as
        molecularGSM left it. `rerun` None (a windowed string whose top is past its first window): no rerun, the
        string is kept as grown. rec["descent"] says what happened."""
        tries = []
        for attempt in range(2):
            try:
                nodes, info = self._descend(list(out["chain"].nodes), dx, at_top=out["status"] == "top")
            except _OffPath as off:
                # a real step (TS, IRC both ways, ends minimized), only not from this string's start: kept, and
                # the pair split around it (SEGSMPath), instead of growing the string again
                from mepd.progress import print_persistent

                print_persistent(f"SE-GSM: the TS from the {'grown' if out['status'] == 'top' else 'molecularGSM'} "
                                 f"string's top ({off.info.get('ts_kcal')} kcal/mol) joins two other minima: kept as "
                                 "a step, and the pair is split around it.")
                self.off_path = (off.path, off.ts)
                out["rec"]["descent"] = {**off.info, "tries": tries}
                return out
            except _NoDescent as exc:
                tries.append({"from": "grown string" if out["status"] == "top" else "molecularGSM's string",
                              "problem": str(exc)})
                from mepd.progress import print_persistent

                after = ("grown again with molecularGSM's own optimization"
                         if out["status"] == "top" and not attempt and rerun is not None else "kept as it is")
                print_persistent(f"SE-GSM: no way down from the {tries[-1]['from']}'s top ({exc}); the string is "
                                 f"{after}.")
                if out["status"] != "top" or attempt or rerun is None:
                    if rerun is None and out["status"] == "top" and not attempt:
                        tries[-1]["rerun"] = ("none: the top is past the string's first window, and a window's own "
                                              "first node is on the climb, not a minimum")
                    out["rec"]["descent"] = {"problem": tries[-1]["problem"], "tries": tries}
                    return out
                grads = int(out["rec"].get("grad_calls") or 0)
                out = rerun()
                out["rec"]["grad_calls"] = int(out["rec"].get("grad_calls") or 0) + grads
                continue
            from mepd.chain import Chain

            info["tries"] = tries
            rec = {**out["rec"], "descent": info, "stop": "TS + IRC", "converged": True,
                   "arc": arc_lengths([f.reshape(-1).tolist() for f in _frames(nodes)])}
            rec["n_kept" if rec.get("windowed") else "n_nodes"] = len(nodes)
            chain = Chain.model_validate({"nodes": nodes, "parameters": self.initial_chain.parameters})
            return {"status": "done", "chain": chain, "rec": rec}
        return out

    def _descend(self, nodes: list, dx: Optional[float] = None, at_top: bool = True) -> tuple:
        """The way down from the string's highest node by IRC: (nodes, info), or raises _NoDescent.

        The TS is optimized from the highest node (mepd.find_ts: one imaginary mode) and followed down both ways
        (mepd.irc), with steps as long as the climb's (`dx`: Sella's mass-weighted step; default the median of the
        climb's own steps), at most Sella's own 0.1; each IRC end is then minimized (mepd.minimize) and the
        minimizer's frames are kept as the rest of the way down. The branch whose end is the start's molecule is the
        way back; the other is the way down. The new string is that path from end to end, every node computed at the
        engine's level: with the start in the place of the way back's end when that is the start's own conformer,
        else after the start in one jump (a conformer change on the way up, not searched: `back` says which,
        `conformer_jump_A` how far, info["jumps"] where; geodesic nodes there rose to 23 kcal/mol on the Claisen,
        far above a real conformer barrier). The climb is not kept: the TS optimization
        can leave the top far below it (the Claisen: grown top 57.2 kcal/mol, chair TS 32.8), and nothing above
        the TS belongs in the string."""
        from mepd.compare import same_molecule
        from mepd.compute import find_ts, irc, minimize
        from mepd.conformer_changes import same_conformer
        from mepd.errors import ConvergenceError

        t0 = time.time()
        p = self.parameters
        start = nodes[0]
        e = [float(n.energy) for n in nodes]
        if len(nodes) < 3:
            raise _NoDescent("the string has no node past its start")
        top = max(range(1, len(e)), key=e.__getitem__)
        if not at_top and top == len(e) - 1:
            raise _NoDescent("the string rises to its last node: no top to go down from")
        if dx is None:
            steps = _mw_steps(nodes[:top + 1])
            dx = float(np.median(steps)) if steps else None
        if not dx or not np.isfinite(dx) or dx <= 0:
            dx = 0.1                                     # Sella's own
        # never coarser than Sella's own step: at ssm_dqmax 0.8 the climb's step is 2.3 (mass-weighted), and an IRC
        # that long can jump into another basin
        dx = min(dx, 0.1)
        cutoff = float(getattr(p, "conformer_rmsd_cutoff", None) or 0.1)
        info = {"top_node": int(top), "top_kcal": round((e[top] - e[0]) * KCAL, 2), "dx": round(dx, 4)}
        try:
            ts = find_ts(nodes[top], self.engine)
        except ConvergenceError as exc:
            raise _NoDescent(f"no TS from the highest node: {exc}"[:300]) from exc
        sella = callable(getattr(self.engine, "compute_irc_chain", None))
        info.update(_top_vs_ts(nodes[top], ts, self.engine))

        def follow(step: float) -> list:
            kw = {"dx": step, "maxiter": max(3000, int(round(3000 * 0.1 / step)))} if sella else {}
            try:
                nodes = list(irc(ts, self.engine, minimize_ends=False, **kw).irc_path.nodes)
            except ConvergenceError as exc:
                raise _NoDescent(f"IRC from the TS failed: {exc}"[:300]) from exc
            todo = [n for n in nodes if getattr(n, "_cached_energy", None) is None]
            if todo:
                for n, en in zip(todo, self.engine.compute_energies(todo)):
                    n._cached_energy = float(en)
            return nodes

        def stalled(nodes: list) -> bool:     # a side that ends less than IRC_STALL_KCAL below the TS
            en = [float(n.energy) for n in nodes]
            return (max(en) - max(en[0], en[-1])) * KCAL < IRC_STALL_KCAL

        raw = follow(dx)
        if sella and dx < 0.1 and stalled(raw):
            # Sella stops a side when the force after a step is below fmax, so a tiny step (the climb's, at a small
            # ssm_dqmax) can end it next to the TS: on a Claisen 1,3-shift TS, dx 0.005 gave 5 nodes over 0.01
            # Angstrom, dx 0.01 to 0.1 went 6.1 to 6.3 Angstrom down both sides. Sella's own step then.
            raw, info["dx"], info["dx_first"] = follow(0.1), 0.1, info["dx"]
        # Each end minimized as mepd.irc does, keeping the minimizer's way down: an IRC can stop far short of its
        # minimum (Sella stopped one side of a Claisen 1,3-shift TS at the TS itself, 91 kcal/mol above its
        # minimum), and the string then dropped all of it in one step. These are computed structures, not a drawing.
        ways = []
        for side, end in (("first", raw[0]), ("last", raw[-1])):
            way: list = []
            try:
                minimize(end, self.engine, path=way)
            except ConvergenceError as exc:
                raise _NoDescent(f"IRC done, but its {side} end could not be minimized: {exc}"[:300]) from exc
            ways.append(way)
        missing = [n for w in ways for n in w if getattr(n, "_cached_energy", None) is None]
        if missing:
            for n, en in zip(missing, self.engine.compute_energies(missing)):
                n._cached_energy = float(en)

        def starts_at(way, end) -> bool:      # the optimizer's first frame is the IRC's end itself
            return bool(way) and np.allclose(np.asarray(way[0].coords), np.asarray(end.coords), atol=1e-6)

        inner = raw[int(starts_at(ways[0], raw[0])):len(raw) - int(starts_at(ways[1], raw[-1]))]
        path = [*ways[0][::-1], *inner, *ways[1]]
        its = max(range(len(path)), key=lambda i: float(path[i].energy))
        first, last = path[0], path[-1]
        back_first, back_last = same_molecule(first, start), same_molecule(last, start)
        if not back_first and not back_last:
            if bool(getattr(p, "keep_off_path_steps", True)) and not same_molecule(first, last):
                info.update(ts_kcal=round((float(path[its].energy) - e[0]) * KCAL, 2), off_path=True)
                raise _OffPath(path, its, info)
            raise _NoDescent("the TS's IRC does not lead back to the string's start")
        if back_first and back_last:
            from mepd.conformer_changes import indexwise_rmsd

            back_first = indexwise_rmsd(first, start) <= indexwise_rmsd(last, start)
        if not back_first:
            path, its = path[::-1], len(path) - 1 - its
        back, down = path[0], path[-1]
        # index by index (not snap-RMSD, which forgives swapped equivalent atoms): the start then takes the place of
        # the way back's end without a jump in the string
        from mepd.conformer_changes import indexwise_rmsd

        same_start = indexwise_rmsd(back, start) < cutoff
        if same_molecule(down, back) and (same_conformer(down, back, cutoff) or
                                          (same_start and same_conformer(down, start, cutoff))):
            raise _NoDescent("the TS's IRC leads to the same conformer on both sides")
        e_ts = float(path[its].energy)
        if same_molecule(down, start) and (e[top] - e_ts) * KCAL > TOP_DROP_KCAL:
            # A conformer change whose TS lies far below the string's top is not the string's barrier: the TS
            # optimization slid away from a top the raw grown string had not relaxed (the Claisen from one
            # conformer: top 55.7 kcal/mol, TS 2.3, then a cascade of conformer splits). A conformer bump the string
            # really climbed has its TS near the top (5.5 and 1.2 from another conformer).
            raise _NoDescent(f"the TS from the top ({(e[top] - e[0]) * KCAL:.1f} kcal/mol) is a conformer change "
                             f"{(e_ts - e[0]) * KCAL:.1f} kcal/mol high: not the string's barrier")
        info.update(ts_kcal=round((e_ts - e[0]) * KCAL, 2), irc_nodes=len(raw), minimizer_frames=[len(w) for w in ways],
                    back="the start" if same_start else "another conformer of the start",
                    down=("another conformer of the start" if same_molecule(down, start) else "another molecule"),
                    down_kcal=round((float(down.energy) - e[0]) * KCAL, 2))
        if same_start:
            new, jumps = [start, *path[1:]], []
        else:
            new, jumps = [start, *path], [0]        # the conformer change on the way up: a jump, not searched
            info["conformer_jump_A"] = round(float(arc_lengths([f.reshape(-1).tolist() for f in _frames([start, back])])[1]), 2)
        if len(new) > KEEP_NODES:
            arcs = arc_lengths([f.reshape(-1).tolist() for f in _frames(new)])
            full = new
            new, _ = _thin(new, arcs, KEEP_NODES, drop_kcal=float(getattr(p, "split_drop_kcal", 0.5) or 0.5))
            jumps = _jumps_after_thinning(full, new, jumps)
        ts_at = next((i for i, n in enumerate(new) if n is path[its]), None)
        info["ts_node"] = int(ts_at if ts_at is not None else max(range(len(new)), key=lambda i: float(new[i].energy)))
        if jumps:
            info["jumps"] = jumps        # node i to i + 1 is not a computed path: a view draws it as a gap
        info["wall_s"] = round(time.time() - t0, 1)
        self.ts_node, self.irc_ends = ts, (back, down)       # find_ts's TS: its frequencies on it
        return new, info

    def _grow_geodesic(self, start) -> dict:
        """The string grown with geodesic node placement (`growth = "geodesic"`, an experiment): each new node is put
        `dr` along the geodesic interpolation from the string's tip to the pair's end (`self.target`), then relaxed
        perpendicular to that geodesic (the freezing string's node step, mepd.pathminimizers.fneb), until the string
        is over its top (its newest node `split_drop_kcal` below the highest) or reaches the end. `dr` is the
        start-to-end geodesic length / (`geodesic_nodes` + 1), 15 by default. The same {"status", "chain", "rec"}
        as `_run`: "top" over the top, "done" at the end."""
        from mepd import chainhelpers as ch
        from mepd.chain import Chain
        from mepd.inputs import RunInputs
        from mepd.pathminimizers.fneb import FreezingNEB

        t0 = time.time()
        p = self.parameters
        target = self.target
        ri = RunInputs(path_min_method="FNEB")
        gi = self.gi_inputs or ri.gi_inputs
        optimizer = getattr(self, "optimizer", None) or ri.optimizer
        params = ri.path_min_inputs
        helper = FreezingNEB(initial_chain=Chain.model_validate({"nodes": [start, target],
                                                                  "parameters": self.initial_chain.parameters}),
                             engine=self.engine, parameters=params, optimizer=optimizer, gi_inputs=gi)
        geo = dict(nimages=gi.nimages, nudge=gi.nudge, friction=gi.friction, align=gi.align,
                   random_seed=gi.random_seed, return_smoother=True)
        _, smoother = ch.run_geodesic([start, target], **geo)
        n = int(getattr(p, "geodesic_nodes", None) or 15)
        dr = float(smoother.length) / (n + 1)
        drop = float(getattr(p, "split_drop_kcal", 0.5) or 0.5) / KCAL
        e_start = self._energy_of(start)
        nodes = [start]
        rec = {"drive": {"add": [list(map(int, x)) for x in self.drive.get("add") or []],
                         "break": [list(map(int, x)) for x in self.drive.get("break") or []]},
               "exit": "geodesic growth", "stop": None, "converged": False, "grad_calls": 0, "n_nodes": None,
               "problem": None, "growth": "geodesic", "dr_bohr": round(dr, 4)}
        self.record = rec
        status = None
        for _ in range(3 * (n + 1)):
            tip = nodes[-1]
            _, sm = ch.run_geodesic([tip, target], **geo)
            if float(sm.length) <= 1.5 * dr:
                nodes.append(target)
                status, rec["stop"] = "done", "reached the end"
                break
            grown, tangents, idx, _ = helper.grow_nodes(
                Chain.model_validate({"nodes": [tip, target], "parameters": self.initial_chain.parameters}),
                dr=dr, indices=(0, 1))
            raw = Chain.model_validate({"nodes": [tip, grown[idx[0]], target],
                                        "parameters": self.initial_chain.parameters})
            raw = helper._min_node(raw, tangents[0], 1)
            new = raw[1]
            self._energy_of(new)
            nodes.append(new)
            if self.on_live is not None:
                try:
                    self.on_live([((float(x.energy) - e_start) * KCAL,
                                   (np.asarray(x.coords) * 0.529177210903).tolist()) for x in nodes])
                except Exception:  # noqa: BLE001   (display only)
                    pass
            e = [float(x.energy) for x in nodes]
            top = max(range(len(e)), key=e.__getitem__)
            if 0 < top < len(e) - 1 and e[top] - e[-1] > drop:
                status, rec["stop"] = "top", "over the top"
                break
        else:
            status, rec["stop"] = "done", "node limit"
        self.grad_calls_made += helper.grad_calls_made
        rec.update(grad_calls=int(helper.grad_calls_made), n_nodes=len(nodes), wall_s=round(time.time() - t0, 1),
                   converged=status == "done" and rec["stop"] == "reached the end")
        return {"status": status, "chain": Chain.model_validate({"nodes": nodes,
                                                                 "parameters": self.initial_chain.parameters}),
                "rec": rec}

    def _energy_of(self, node) -> float:
        if getattr(node, "_cached_energy", None) is None:
            node._cached_energy = float(self.engine.compute_energies([node])[0])
            self.grad_calls_made += 1
        return float(node._cached_energy)

    def _run(self, start, p, window: bool = False, stop_at_top: bool = False) -> dict:
        """One molecularGSM run from `start` with parameters `p`: {"status": "done", "chain", "rec"}, or raises
        SSMFailed. With `window`, a run that filled its nodes ("cannot add node", "Max'd out nodes") gives
        {"status": "full", "chain": the grown string}, and one molecularGSM called dissociative {"status": "diss"}:
        the caller grows on from their tip. With `stop_at_top`, a run whose growth went over the top is ended there
        and gives {"status": "top", "chain": the grown string} (the caller finds the TS and goes down by IRC)."""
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
        rust = gsm_rust.backend(p) == "rust"
        try:
            if not rust and os.statvfs(workdir).f_flag & getattr(os, "ST_NOEXEC", 0):
                raise SSMFailed(f"{workdir} is mounted noexec: molecularGSM cannot run its gradient helper", rec)
            self._write_inputs(workdir, start, start, e_start)
            (workdir / "scratch" / "initial0000.xyz").write_text(start.structure.to_xyz())     # one structure: SSM
            (workdir / "scratch" / "ISOMERS0000").write_text(isomers_text(self.drive, None if rust else MAX_DRIVE))
            text = _inpfileq_text(p)
            if text.count("SM_TYPE                 GSM") != 1:
                raise SSMFailed("inpfileq has no SM_TYPE line to switch to SSM", rec)
            (workdir / "inpfileq").write_text(text.replace("SM_TYPE                 GSM", "SM_TYPE                 SSM"))
            counter = workdir / "grad_calls.count"
            counter.write_text("")
            if rust:
                rec["exit"] = self._run_rust(workdir, start, e_start, float(getattr(p, "timeout_s", 3600)),
                                             stop_at_top=stop_at_top)
            else:
                server = self._start_engine_server(workdir)
                env = os.environ.copy()
                env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
                env["OMP_NUM_THREADS"] = str(int(getattr(p, "node_threads", None) or 1))
                rec["exit"] = self._run_binary(workdir, env, start, e_start, float(getattr(p, "timeout_s", 3600)),
                                               stop_at_top=stop_at_top)
            out = (workdir / "gsm.out").read_text(errors="replace")
            stopped = (workdir / "stop_now").read_text().strip() if (workdir / "stop_now").exists() else None
            n_calls = counter.read_text().count("\n") if counter.exists() else 0
            self.grad_calls_made += n_calls
            outcome = self._gsm_outcome(out, seeded=False, early_stopped=False, n_calls=n_calls)
            self.gsm_attempts.append(outcome)
            rec.update(grad_calls=int(n_calls), stop=outcome.get("stop"), converged=bool(outcome.get("converged")),
                       opt_iters=outcome.get("opt_iters"), wall_s=round(time.time() - t0, 1))
            # Over the top, molecularGSM may end the run itself, before mepd can: when the growth phase ends with
            # its last node above PRODUCT_LIMIT it writes the grown string (stringfile.xyz0000) and exits 1 ("Last
            # node high energy ... -exit early-") right after "growth phase over", with no gradient call between.
            # With stop_at_top that string is the grown string mepd would have stopped at the top.
            ended_past_top = (stop_at_top and stopped is None and rec["exit"] == 1
                              and "Last node high energy" in out and _TopWatch().feed(out + "\n")
                              and (workdir / "stringfile.xyz0000").exists())
            if (stopped == "top" or ended_past_top) and rec["exit"] != "timeout":
                # ended by mepd once over the top (its NaN exit is ours): the grown string, nodes past the top in it
                grown = (self._parse_stringfile(workdir, start, e_start, self.initial_chain.parameters)
                         if ended_past_top else self._grown_string(workdir, start, e_start, final=True))
                if grown is not None and len(grown) >= 3:
                    if self.keep_growth:
                        rec["growth"] = _growth(workdir / "requests.log")
                    rec.update(n_nodes=len(grown), stop="over the top", converged=False, window_end="top",
                               exit="stopped at the top" if stopped == "top"
                               else "ended past the top: last node above product_limit")
                    return {"status": "top", "chain": grown, "rec": rec}
                rec["problem"] = "stopped at the top, but its grown string is missing"
                raise SSMFailed(rec["problem"], rec)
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

    def _grown_string(self, workdir: Path, start, e_start: float, final: bool = False):
        """The string as grown so far, from molecularGSM's own growth file (scratch/stringfile.xyz0000g<k>, the
        newest k; written after every growth iteration, energies in kcal/mol above the run's start), or None. With
        `final`, the grown string molecularGSM writes when a growth phase ends (stringfile.xyz0000g, its last
        node(s) past the top included) when there is one."""
        from qcref.constants import ANGSTROM_TO_BOHR

        from mepd.chain import Chain
        from mepd.pathminimizers.gsm import _KCAL_PER_HARTREE

        files = sorted((workdir / "scratch").glob("stringfile.xyz0000g*"),
                       key=lambda f: int(re.sub(r"\D", "", f.name.split("g")[-1]) or 0))
        if final and (workdir / "scratch" / "stringfile.xyz0000g").exists():
            files = [workdir / "scratch" / "stringfile.xyz0000g"]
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
        dx_med: list = []      # each window's median climb step (mass-weighted), for the IRC's step
        last = None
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
                        out = self._run(node, wp, window=True, **({"stop_at_top": True} if self._irc() else {}))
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
                last = (list(kept), list(arcs), node, wp)       # this window's start: a rerun of it starts here
                climb_steps = _mw_steps(nodes[:max(range(len(nodes)), key=lambda i: float(nodes[i].energy)) + 1])
                if climb_steps:
                    dx_med.append(float(np.median(climb_steps)))
                    del dx_med[:-KEEP_WINDOWS]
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
                if out["status"] in ("done", "top"):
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
        if self._irc() and stop in ("over the top", "past the top"):
            def rerun():
                # the last window again, molecularGSM optimizing it as it would without the stop. Only from the
                # string's own start: molecularGSM holds a run's first node as its reactant, and a later window's first
                # node is a node on the climb (not a minimum), so the string's nodes next to it slid back down from it
                # (the Dakin, 2026-12-15: a window started 38 kcal/mol up, two imaginary modes, fell 35 within 3 nodes).
                before, before_arcs, w_start, w_p = last
                o = self._run(w_start, w_p, window=True)
                nodes = [*before, *list(o["chain"].nodes)[1:]]
                return {"status": o["status"], "chain": Chain.model_validate(
                    {"nodes": nodes, "parameters": self.initial_chain.parameters}),
                        "rec": {**rec, "grad_calls": int(rec.get("grad_calls") or 0) + int(o["rec"].get("grad_calls") or 0),
                                "stop": o["rec"].get("stop"), "converged": bool(o["rec"].get("converged"))}}

            out = self._descended({"status": "top" if stop == "over the top" else "done", "chain": chain, "rec": rec},
                                  rerun if last is not None and last[2] is start else None,
                                  dx=float(np.median(dx_med)) if dx_med else None)
            self.record = rec = out["rec"]
            chain, converged = out["chain"], bool(rec.get("converged"))
        self.optimized = chain
        self.chain_trajectory = [chain]
        self.search_converged = converged
        return None


KCAL = 627.509474


def _top_vs_ts(top, ts, engine) -> dict:
    """How near the grown string's highest node was to a first-order saddle: the RMSD between it and the TS optimized
    from it (Angstrom, after a rigid fit), and the largest atomic force on it (eV/Angstrom; the TS optimization
    stops below 0.001 eV/Angstrom, so a top near a saddle has a small one). Diagnostics only: {} on any failure."""
    from mepd.rigid_alignment import kabsch_align

    out: dict = {}
    try:
        a, b = np.asarray(top.coords, float).reshape(-1, 3), np.asarray(ts.coords, float).reshape(-1, 3)
        out["top_ts_rmsd_A"] = round(float(np.sqrt(((kabsch_align(a, b) - b) ** 2).sum(1).mean())) * 0.529177210903, 3)
        g = getattr(top, "_cached_gradient", None)
        if g is None:
            g = engine.compute_gradients([top])[0]
        f = np.linalg.norm(np.asarray(g, float).reshape(-1, 3), axis=1) * 27.211386245988 / 0.529177210903
        out["top_fmax_eV_A"] = round(float(f.max()), 4)
    except Exception:
        pass
    return out
SINGLE_RUN_MAX = 150   # up to this many nodes a string is one molecularGSM run (its growth stops after 150 iterations)
WINDOW_NODES = 50      # nodes per molecularGSM run of a longer string (memory per run; growth stops after 150 iterations)
IRC_STALL_KCAL = 1.0  # an IRC side that ends less than this below its TS has stopped short: taken again at dx 0.1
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


def _jumps_after_thinning(full: list, kept: list, jumps: list) -> list:
    """`jumps` (node i to i + 1 of `full` is a jump) as indices into `kept`, a thinned `full` (same node objects):
    a jump stays a jump in the stretch of `kept` that spans it."""
    at = {id(n): i for i, n in enumerate(full)}
    pos = [at[id(n)] for n in kept]
    out = []
    for j in jumps:
        k = next((k for k in range(len(pos) - 1) if pos[k] <= j < pos[k + 1]), None)
        if k is not None and k not in out:
            out.append(k)
    return out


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


def is_piece(a, b) -> bool:
    """(a, b) is a piece SE-GSM split off and kept the string for: MSMEP searches it even when its two ends are one
    molecule (a split at another conformer of the start)."""
    try:
        return _key(a, b) in _DONE
    except (TypeError, ValueError, AttributeError):
        return False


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
_WALKS_LOCK = threading.Lock()
_WALKS_MAX = 16       # walks kept; the oldest stream's is dropped (it stopped reporting long ago)


def _walk(start):
    """The live walk of the path search this process reports now (None without a live viewer). Every SE-GSM piece
    of that search adds its strings to it, in the order MSMEP searches them."""
    from mepd import progress
    from mepd.segsm_discover import LiveWalk

    if not progress.live_viewer_attached():
        return None
    name = str(getattr(progress, "_live_stream", None) or "main")
    with _WALKS_LOCK:                       # MSMEP's branch threads share one walk per pair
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
        from mepd.conformer_changes import same_conformer
        from mepd.elementarystep import ElemStepResults
        from mepd.segsm_discover import bonds, drive_toward, first_interior_minimum, mechanisms, renumbered

        p = self.parameters
        cutoff = float(getattr(p, "conformer_rmsd_cutoff", None) or 0.1)
        conformer = False
        start, end = self.initial_chain[0], self.initial_chain[-1]
        for n in (start, end):
            self._energy(n)
        done = _DONE.pop(_key(start, end), None)
        if done is not None:            # the first piece of a split this method made: its string, one step
            chain = self._chain([start, *_onto(done["path"], start)[1:-1], end])
            self.optimized, self.chain_trajectory, self.search_converged = chain, [chain], True
            self.segsm_record = {"reused": True}
            if done.get("ts") is not None:     # its TS, optimized and followed down both ways: not again
                self.ts_node = done["ts"]
                self.pseudo_irc = {"verdict": "elementary", "by": "SE-GSM: TS from the string's top, IRC both ways"}
                self.segsm_record["step_check"] = {"verdict": "elementary", "by": "IRC"}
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
        entry = None                  # this string's entry in the walk (branches run in threads, one walk per pair)
        node, returns = start, 0
        while True:
            drive_now = drive_toward(bonds(node.structure), bonds(target.structure))
            s = SEGSM(initial_chain=self._chain([node, node]), engine=self.engine, parameters=SimpleNamespace(**ssm),
                      drive=drive_now, gi_inputs=self.gi_inputs)
            s.target, s.optimizer = target, self.optimizer     # growth = "geodesic": toward the end
            if walk is not None:
                self._energy(node)
                entry = walk.begin(None, drive_now, node, "returned" if returns else "piece")
                s.on_live, s.keep_growth = (lambda blocks, _w=walk, _e=entry: _w.grow(blocks, _e)), True
            try:
                s.optimize_chain()
            except SSMFailed as exc:
                self.grad_calls_made += int(exc.record.get("grad_calls") or 0)
                self.segsm_record["failed"] = str(exc)
                if walk is not None:
                    walk.failed(f"no string ({exc}): double-ended GSM", entry)
                return self._double_ended()
            except Exception as exc:  # noqa: BLE001   (the caller handles it; the live view must still see it end)
                if walk is not None:
                    walk.failed(f"stopped: {type(exc).__name__}: {exc}"[:200], entry)
                raise
            self.grad_calls_made += s.grad_calls_made
            if getattr(s, "off_path", None) is not None:
                return self._split_around(s, node, start, end, walk, entry)
            string = list(s.optimized.nodes)
            e = [float(n.energy) for n in string]
            descent = dict(s.record.get("descent") or {})
            irc_ok = "ts_kcal" in descent        # the string goes down by its TS's IRC to a minimized end
            if descent:
                self.segsm_record.setdefault("descents", []).append(
                    {k: descent.get(k) for k in ("ts_kcal", "top_kcal", "top_ts_rmsd_A", "top_fmax_eV_A", "back", "down",
                                                       "problem")})
            if walk is not None:
                walk.string_done(e, string, s.record.get("stop"), s.record.pop("growth", None), arc=s.record.get("arc"),
                                 jumps=descent.get("jumps"), entry=entry)
            k = first_interior_minimum(e, float(getattr(p, "split_drop_kcal", 0.5)))
            y, cut = None, len(string) - 1
            if k is not None:
                mid = minimize(string[k], self.engine, check_frequencies=False)
                if not same_molecule(mid, node):
                    y, cut = mid, k
            if y is None:
                y = string[-1] if irc_ok else minimize(string[-1], self.engine, check_frequencies=False)
            self._energy(y)
            # Down by IRC to another conformer of the start's molecule: a step of its own (a conformer change), split
            # there like a new molecule. molecularGSM's string would have carried on along the bond changes.
            conformer = (irc_ok and cut == len(string) - 1 and same_molecule(y, node)
                         and not same_conformer(y, node, cutoff))
            if walk is not None:
                lab = "A" if same_molecule(y, node) else "B" if same_molecule(y, end) else "new"
                smi = ""
                try:
                    from mepd.web.chem import perceive_smiles

                    smi = perceive_smiles(y.structure) or ""
                except Exception:  # noqa: BLE001
                    pass
                walk.split(lab, cut, y._cached_energy, "another conformer" if conformer else
                           {"A": "returned", "B": "reached the end"}.get(lab, "split"), smi, entry=entry)
            if conformer:
                break
            if same_molecule(y, node) and returns < int(getattr(p, "max_returns", 2)):
                node, returns = y, returns + 1        # came back: drive again from where it stopped
                continue
            break
        path = [start, *string[1:cut], y] if node is start else [start, *string[:cut], y]
        if same_molecule(y, end) or (same_molecule(y, start) and not conformer):
            # One string from the start to the end's molecule (or back to the start's after the retries). A string
            # driven along several bond changes at once can pass one barrier that is not one step (the Dakin's
            # concerted string): with do_elem_step_checks, FSM-TS's check decides (TS from the highest image,
            # pseudo-IRC both ways: one step, a split at the new minima, or its GSM/NEB fallback).
            # The IRC's own conformer of the end's molecule gives way to the pair's end conformer in one jump, as
            # before: geodesic nodes between two such conformers passed 142-309 kcal/mol above them (the Claisen).
            chain = self._chain([*path[:-1], end])
            self.optimized, self.chain_trajectory, self.search_converged = chain, [chain], bool(s.search_converged)
            self.segsm_record["outcome"] = "end" if same_molecule(y, end) else "returned"
            if irc_ok and same_molecule(y, end) and getattr(s, "ts_node", None) is not None:
                # its own TS, IRC-checked from the start's molecule down to the end's: no second check
                self.ts_node = s.ts_node
                self.pseudo_irc = {"verdict": "elementary", "by": "SE-GSM: TS from the string's top, IRC both ways"}
                self.segsm_record["step_check"] = {"verdict": "elementary", "by": "IRC"}
                if walk is not None:
                    walk.note(entry, check="elementary (IRC)")
                return ElemStepResults(is_elem_step=True, is_concave=None, splitting_criterion=None,
                                       minimization_results=None, number_grad_calls=0)
            if bool(getattr(p, "do_elem_step_checks", True)) and len(chain) > 2:
                return self._step_check(chain, walk, entry)
            return ElemStepResults(is_elem_step=True, is_concave=None, splitting_criterion=None,
                                   minimization_results=None, number_grad_calls=0)
        seen = [n for pair in (getattr(self.initial_chain, "_split_ancestors", None) or []) for n in pair]
        if conformer and any(same_conformer(y, n, cutoff) for n in [start, *seen]):
            self.segsm_record["outcome"] = "repeats a conformer of this branch"
            if walk is not None:
                walk.failed("conformer already on this branch: double-ended GSM", entry)
            return self._double_ended()
        if not conformer and any(same_molecule(y, n) for n in seen):
            # The string stopped at a molecule this branch has already split at: no progress single-ended. The
            # pair is searched double-ended instead (a loop of splits otherwise, until MSMEP's cycle guard).
            self.segsm_record["outcome"] = "repeats a species of this branch"
            if walk is not None:
                walk.failed("split point already on this branch: double-ended GSM", entry)
            return self._double_ended()
        while len(_DONE) >= _DONE_MAX:
            _DONE.pop(next(iter(_DONE)))
        # MSMEP searches (start, y) next: this string, and when it went down by IRC to y, its TS (IRC-checked)
        carried = s.ts_node if irc_ok and cut == len(string) - 1 and getattr(s, "ts_node", None) is not None else None
        _DONE[_key(start, y)] = {"path": path, "ts": carried}
        chain = self._chain([*path, end])
        self.optimized, self.chain_trajectory, self.search_converged = chain, [chain], bool(s.search_converged)
        self.split_points = [y]
        self.segsm_record["outcome"] = "split at another conformer" if conformer else "split"
        return ElemStepResults(is_elem_step=False, is_concave=None, splitting_criterion="minima",
                               minimization_results=[y], number_grad_calls=0)

    def _split_around(self, s, node, start, end, walk=None, entry=None):
        """The string's TS + IRC joined two other minima (A, B): the pair is split at both, (start, A), (A, B),
        (B, end), and (A, B) is that step, kept with its TS for MSMEP's search of that piece (no search again). The
        step's ends are matched to the pair's by distance (index-wise RMSD after superposition), nearest to nearest:
        the way round with the smaller sum. A B of the end's molecule is the end."""
        from mepd.compare import same_molecule
        from mepd.conformer_changes import indexwise_rmsd
        from mepd.elementarystep import ElemStepResults

        path, its = s.off_path
        if (indexwise_rmsd(path[-1], node) + indexwise_rmsd(path[0], end)
                < indexwise_rmsd(path[0], node) + indexwise_rmsd(path[-1], end)):
            path, its = path[::-1], len(path) - 1 - its
        a, b = path[0], path[-1]
        for x in (a, b):
            self._energy(x)
        to_end = same_molecule(b, end)
        while len(_DONE) >= _DONE_MAX:
            _DONE.pop(next(iter(_DONE)))
        _DONE[_key(a, end if to_end else b)] = {"path": path, "ts": path[its]}
        chain = self._chain([start, *path, end])
        self.optimized, self.chain_trajectory, self.search_converged = chain, [chain], bool(s.search_converged)
        self.split_points = [a] if to_end else [a, b]
        self.segsm_record["outcome"] = "split around a step off the string"
        if walk is not None:
            walk.note(entry, check="the top's TS joins two other minima: split around that step")
        return ElemStepResults(is_elem_step=False, is_concave=None, splitting_criterion="minima",
                               minimization_results=list(self.split_points), number_grad_calls=0)

    def _step_check(self, chain, walk=None, entry=None):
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
        if walk is not None:
            v = (check.pseudo_irc or {}).get("verdict")
            walk.note(entry, check=v or ("fallback: " + str(check.fallback_reason or "?")))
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

