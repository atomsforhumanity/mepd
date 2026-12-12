"""Interactive reactor (Explore › select species › Interactive reactor): a
live MD the user steers -- drag an atom and it is pulled toward the
pointer, scroll to grow or shrink the wall, set the temperature.

The MD runs in its own process (one per sandbox): Langevin dynamics
(BAOAB) on GFN2-xTB from axtb (in-process, the wavefunction carried from
step to step), inside the nanoreactor's soft
logfermi wall, which a piston can swing between the user's radius and a
squeezed one (the nanoreactor's cycle: wide, a short ramp in, narrow). Pulls are harmonic springs from an atom to a target point,
their force capped so a fast drag cannot blow the system up. The page
sends commands; the process streams frames back (~25 per second). A
sandbox nobody has looked at for a while stops by itself.

Each holds a CPU while it runs. In the public demo `limits` keeps that
bounded: a few at once server-wide (a new one is refused, never someone
else's stopped), one per visitor, and each for a limited time.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

from mepd.discovery.langevin import capped

BOHR = 0.529177210903            # Angstrom
KCAL = 627.509474                # kcal/mol per Hartree
IDLE_STOP_S = 900.0              # nobody has looked at it for this long: stop (15 min)
TRAJ_FS = 2.0                    # the event trajectory: one frame this often (as the nanoreactor's dump)
EVENT_EVERY_S = 1.5              # look for reaction events this often
EVENT_WINDOW = 15000             # ...in at most this many frames (30 ps); earlier settled events are kept
FRAME_EVERY_S = 0.04             # stream a frame at most this often
# The piston's cycle, as the nanoreactor's (ReactorSettings): 1 ps, wide 75% of it, 0.7 x the radius narrow.
PISTON = {"period_ps": 1.0, "compress": 0.7, "duty": 0.75}
PISTON_RAMP_FS = 100.0           # the wall closes over this long (no shock)


def piston_radius(t_fs: float, wide: float, piston: Optional[dict]) -> float:
    """The wall radius at time `t_fs` of a piston cycle (none: `wide`): wide for
    `duty` of the period, then a ramp in to `compress` x wide, held to the cycle's end."""
    if not piston:
        return wide
    period = piston["period_ps"] * 1000.0
    phase = (t_fs - piston["t0"]) % period
    t_wide = piston["duty"] * period
    narrow = wide * piston["compress"]
    if phase < t_wide:
        return wide
    ramp = min(PISTON_RAMP_FS, period - t_wide)
    if phase < t_wide + ramp:
        return wide + (narrow - wide) * (phase - t_wide) / ramp
    return narrow


def piston_settings(cmd: dict, old: Optional[dict]) -> Optional[dict]:
    """A `piston` command's cycle (None: off). Values that cannot describe a
    cycle (a period <= 0, a squeeze outside (0, 1], a wide share outside (0, 1))
    keep the previous ones; anything else is taken as given."""
    if not cmd.get("value", True):
        return None
    out = {**PISTON, **{k: v for k, v in (old or {}).items() if k in PISTON}}
    for key, ok in (("period_ps", lambda v: v > 0), ("compress", lambda v: 0 < v <= 1), ("duty", lambda v: 0 < v < 1)):
        try:
            v = float(cmd[key]) if cmd.get(key) is not None else None
        except (TypeError, ValueError):
            v = None
        if v is not None and math.isfinite(v) and ok(v):
            out[key] = v
    return out

_Z = {"H": 1, "He": 2, "Li": 3, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Na": 11, "Mg": 12, "Si": 14, "P": 15,
      "S": 16, "Cl": 17, "K": 19, "Br": 35, "I": 53}


def _piston_view(piston: Optional[dict]) -> Optional[dict]:
    return {k: piston[k] for k in PISTON} if piston else None


def _run(symbols, coords_A, charge, multiplicity, radius_A, temperature, cmd_q, out_q, traj_q, parent_pid,
         method="gfn2", threads=1, uma_auto=False):
    """The MD process: steps until told to stop, applying commands between steps.
    Exits with the server too (`parent_pid`): only the server's reader thread
    stops an idle reactor, so an orphan would step on forever. `method`: "gfn2"
    (axtb on `threads` threads) or "uma" (on the GPU; without a usable one it
    says so and runs GFN2-xTB instead)."""
    import os

    from mepd.web.procs import die_with_parent

    die_with_parent(parent_pid)

    from mepd.discovery.langevin import LangevinMD

    n = len(symbols)
    state = {"radius": float(radius_A), "r_now": float(radius_A), "piston": None, "pulls": {}, "paused": False}

    # Collide is the unbiased network generator's own move (reactor_generator.
    # collision_pair + langevin.pull_pairs), timed in simulated fs like it:
    # two molecules picked at random are pushed together as wholes (a capped
    # force along one atom of each, spread over each molecule by mass), or two
    # atoms of one molecule pulled toward their midpoint. `auto` repeats it
    # (exponential gaps), as the generator does.
    from mepd.discovery.langevin import pull_pairs
    from mepd.discovery.reactor_generator import OPTIONS as GEN, collision_pair

    collide_k = float(GEN["k"]) / KCAL * BOHR * BOHR
    col = {"pair": None, "until": 0.0, "auto": False, "next": 0.0}
    masses = [None]

    def drags(x):
        g = np.zeros_like(x)
        for atom, (target, k) in state["pulls"].items():
            g[atom] += capped(k * (x[atom] - target))
        if col["pair"] is not None:
            g += pull_pairs(x, [col["pair"]], collide_k, masses[0])
        return g

    def send_early(kind, **payload):
        try:
            out_q.put_nowait({"kind": kind, **payload})
        except queue.Full:
            pass

    md = None
    if method == "uma":
        try:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("no GPU torch can use")
            model = uma_model()
            if model is None:
                raise RuntimeError("no UMA model on this machine (its weights are gated on Hugging Face)")
            # The weights this machine has, offline: the image bakes in its own UMA version (MEPD_FAIRCHEM_MODELS),
            # not always the MD's (langevin.UMA_MODEL), and a download from the gated repository fails (401).
            load_uma_offline(model)
            md = LangevinMD(symbols, np.asarray(coords_A, dtype=float) / BOHR, charge, multiplicity,
                            temperature=temperature, wall=float(radius_A), bias=drags, method="uma")
            md.forces(md.pos, biased=False)   # loads the model now: a failure falls back here, not mid-relax
            # Chosen by "auto": only while it is faster than GFN2-xTB here (a GPU shared with a busy job is not).
            slow = uma_too_slow(md, n) if uma_auto else None
            if slow:
                md = None
                method = "gfn2"
                threads = md_threads(n)
                send_early("method", method="gfn2", note=f"{slow}: GFN2-xTB instead")
        except Exception as exc:      # UMA on the CPU is slower than GFN2-xTB: fall back, and say why
            method = "gfn2"
            send_early("method", method="gfn2", note=f"UMA could not run here ({type(exc).__name__}: {exc}); "
                                                     "GFN2-xTB instead")
    if md is None:
        md = LangevinMD(symbols, np.asarray(coords_A, dtype=float) / BOHR, charge, multiplicity,
                        temperature=temperature, wall=float(radius_A), bias=drags)
        if threads > 1:
            # LangevinMD gives axtb one thread (its `_calc_args`, read when its calculators are first made, so
            # set before the first step). mepd/discovery is the explorer team's; a `threads=` argument there
            # would be the clean way (asked for).
            md._calc_args[1]["threads"] = int(threads)
    masses[0] = md.masses

    def start_collision(t_now):
        col["pair"] = collision_pair(symbols, md.pos * BOHR, md.rng, int(GEN["intra_hops"]))
        col["until"] = t_now + float(GEN["pull_fs"])

    def send(kind, **payload):
        try:
            out_q.put_nowait({"kind": kind, **payload})
        except queue.Full:
            pass

    # Take the strain out of the packing before any dynamics (else it turns into heat): one step at a time,
    # each shown, so a big box is on screen at once and settles there instead of after minutes of nothing.
    def relaxing(k):
        send("frame", pos=np.round(md.pos * BOHR, 3).tolist(), t_fs=0.0, radius=state["radius"],
             wall_now=round(state["r_now"], 2), piston=_piston_view(state["piston"]), T=md.T, e_rel=0.0,
             paused=False, rate=0.0, pulls={}, collide=_col_view(col), relaxing=[k, RELAX_STEPS])

    try:
        relaxing(0)
        shown = t_relax = time.time()
        for k in range(RELAX_STEPS):
            md.relax(1)
            done = k + 1 == RELAX_STEPS or (k + 1 >= RELAX_MIN_STEPS and time.time() - t_relax > RELAX_MAX_S)
            if time.time() - shown > 0.2 or done:
                relaxing(k + 1)
                shown = time.time()
            if done:
                break
        md.start()
    except Exception as exc:
        send("error", message=f"{METHOD_LABELS.get(method, method)} failed on the packed reactor: "
                              f"{type(exc).__name__}: {exc}")
        return
    e0 = md.energy
    t_fs, steps, last_frame = 0.0, 0, 0.0
    traj, next_traj = [], 0.0          # evenly spaced frames for event detection (sent losslessly)
    started = time.time()
    while True:
        if os.getppid() != parent_pid:   # the server is gone (no prctl off Linux)
            return
        while True:                      # commands, between steps
            try:
                cmd = cmd_q.get_nowait()
            except queue.Empty:
                break
            op = cmd.get("op")
            if op == "stop":
                return
            if op == "pull":
                k = float(cmd.get("k", 20.0)) / KCAL * BOHR * BOHR      # kcal/mol/A^2 -> Eh/bohr^2
                state["pulls"][int(cmd["atom"])] = (np.asarray(cmd["target"], dtype=float) / BOHR, k)
            elif op == "release":
                state["pulls"].pop(int(cmd["atom"]), None)
            elif op == "release_all":
                state["pulls"].clear()
                col["pair"], col["auto"] = None, False
            elif op == "collide":
                if col["pair"] is None:
                    start_collision(t_fs)
            elif op == "auto_collide":
                col["auto"] = bool(cmd.get("value", True))
                col["next"] = t_fs
            elif op == "radius":
                state["radius"] = float(min(max(cmd["value"], 3.0), 60.0))
            elif op == "temperature":
                md.T = float(min(max(cmd["value"], 0.0), 5000.0))
            elif op == "pause":
                state["paused"] = bool(cmd.get("value", True))
            elif op == "piston":
                was = state["piston"]
                state["piston"] = piston_settings(cmd, was)
                if state["piston"]:   # a new cycle starts now, wide; a change of settings keeps its phase
                    state["piston"]["t0"] = was["t0"] if was else t_fs
        if col["pair"] is not None and t_fs >= col["until"]:
            col["pair"] = None
            col["next"] = t_fs + float(md.rng.exponential(GEN["gap_fs"]))
        elif col["auto"] and col["pair"] is None and t_fs >= col["next"] and not state["paused"]:
            start_collision(t_fs)
            if col["pair"] is None:
                col["auto"] = False      # nothing to push: one atom alone
        state["r_now"] = md.wall = piston_radius(t_fs, state["radius"], state["piston"])
        pos = md.pos
        if state["paused"]:
            time.sleep(0.03)
            if time.time() - last_frame > 0.2:
                last_frame = time.time()
                send("frame", pos=np.round(pos * BOHR, 3).tolist(), t_fs=t_fs, radius=state["radius"],
                     wall_now=round(state["r_now"], 2), piston=_piston_view(state["piston"]),
                     T=md.T, e_rel=(md.energy - e0) * KCAL, paused=True, rate=0.0,
                     pulls={a: (t * BOHR).tolist() for a, (t, _) in state["pulls"].items()}, collide=_col_view(col))
            continue
        try:
            if not md.step():           # an SCF that failed: stepped back, cooled down; go on
                continue
        except Exception as exc:
            send("error", message=f"the dynamics keeps failing: {type(exc).__name__}: {exc}")
            return
        pos = md.pos
        t_fs += md.dt
        steps += 1
        if t_fs >= next_traj - 1e-9:
            traj.append(np.round(pos * BOHR, 3).tolist())
            next_traj += TRAJ_FS
        now = time.time()
        if now - last_frame >= FRAME_EVERY_S:
            last_frame = now
            if traj:
                traj_q.put(traj)
                traj = []
            ekin = 0.5 * float((md.masses[:, None] * md.vel * md.vel).sum()) * 1.066551
            send("frame", pos=np.round(pos * BOHR, 3).tolist(), t_fs=round(t_fs, 1), radius=state["radius"],
                 wall_now=round(state["r_now"], 2), piston=_piston_view(state["piston"]),
                 T=md.T, T_inst=round(2 * ekin / (3 * n * 3.166811563e-6), 0),
                 e_rel=round((md.energy - e0) * KCAL, 1), paused=False, rate=round(t_fs / max(now - started, 1e-6), 1),
                 pulls={a: (t * BOHR).tolist() for a, (t, _) in state["pulls"].items()}, collide=_col_view(col))


def _col_view(col: dict) -> Optional[dict]:
    """What the page draws of a collision: the two atoms setting its direction
    and, between molecules, the two molecules being pushed."""
    p = col.get("pair")
    if p is None:
        return {"auto": col.get("auto", False)} if col.get("auto") else None
    out = {"i": int(p[0]), "j": int(p[1]), "auto": col.get("auto", False)}
    if len(p) == 4:
        out["a"], out["b"] = [int(x) for x in p[2]], [int(x) for x in p[3]]
    return out


class Sandbox:
    """One interactive reactor: its MD process, and the latest frame it sent."""

    def __init__(self, sid: str, symbols, coords_A, charge: int, multiplicity: int, radius: float,
                 temperature: float, names: str = "", owner: str = "", sources: Optional[list] = None,
                 idle_s: float = IDLE_STOP_S, max_s: Optional[float] = None, method: str = "gfn2",
                 threads: int = 1, uma_auto: bool = False):
        ctx = mp.get_context("spawn")
        self.method, self.threads, self.method_note = method, int(threads), None
        self.id, self.symbols, self.charge, self.multiplicity, self.names = sid, list(symbols), int(charge), \
            int(multiplicity), names
        self.cmd_q, self.out_q, self.traj_q = ctx.Queue(), ctx.Queue(maxsize=8), ctx.Queue()
        self.proc = ctx.Process(target=_run, args=(self.symbols, np.asarray(coords_A).tolist(), charge, multiplicity,
                                                   radius, temperature, self.cmd_q, self.out_q, self.traj_q,
                                                   os.getpid()),
                                kwargs={"method": method, "threads": int(threads), "uma_auto": bool(uma_auto)},
                                daemon=True)
        _STARTER.submit(self.proc.start).result()
        self.latest: Optional[dict] = None
        self.seq = 0
        self.error: Optional[str] = None
        self.seen = time.time()
        self.cond = threading.Condition()
        self.radius = radius
        self.owner = owner                 # the workspace it was started from (listed there)
        self.sources = list(sources or [])  # the structures it was started from
        self.started = time.time()
        self.idle_s, self.max_s = float(idle_s), max_s   # stop when unwatched this long / after this long
        self.temperature = float(temperature)
        self.traj: list = []               # evenly spaced frames (TRAJ_FS apart), Angstrom
        self.events: list = []             # reaction events, as the nanoreactor's live view lists them
        self.events_rev = 0
        self._settled_before: list = []    # events earlier than the analysis window, kept as they were
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._analyze, daemon=True).start()

    def _read(self) -> None:
        while self.proc.is_alive() or not self.out_q.empty():
            while True:
                try:
                    self.traj.extend(self.traj_q.get_nowait())
                except queue.Empty:
                    break
            try:
                msg = self.out_q.get(timeout=0.5)
            except queue.Empty:
                now = time.time()
                if now - self.seen > self.idle_s or (self.max_s and now - self.started > self.max_s):
                    self.stop()
                continue
            with self.cond:
                if msg["kind"] == "error":
                    self.error = msg["message"]
                elif msg["kind"] == "method":
                    self.method, self.method_note = msg["method"], msg.get("note")
                else:
                    self.seq += 1
                    self.latest = {**msg, "seq": self.seq}
                self.cond.notify_all()
        with self.cond:
            self.cond.notify_all()

    def _analyze(self) -> None:
        """Reaction events in the trajectory so far, by the nanoreactor's own
        detection (events_in_frames), every EVENT_EVERY_S."""
        from mepd.discovery.nanoreactor import DetectSettings, events_in_frames

        done = 0
        while self.proc.is_alive():
            time.sleep(EVENT_EVERY_S)
            n = len(self.traj)
            if n == done or n < 2:
                continue
            done = n
            start = max(0, n - EVENT_WINDOW)
            frames = np.asarray(self.traj[start:n], dtype=float)
            try:
                res = events_in_frames(self.symbols, frames, total_charge=self.charge, detect=DetectSettings(),
                                       dt_fs=TRAJ_FS)
            except Exception:
                continue
            shift = start * TRAJ_FS
            current = []
            for ev in res["events"]:
                ev = dict(ev)
                for key in ("start_fs", "end_fs"):
                    if ev.get(key) is not None:
                        ev[key] = round(ev[key] + shift, 1)
                for key in ("reactant_frame", "product_frame"):
                    if ev.get(key) is not None:
                        ev[key] += start
                current.append(ev)
            if start > 0:     # the window moved on: what it left behind stays as it was last seen
                kept = {}
                for e in self._settled_before + self.events:
                    if e.get("start_fs", 0) < shift and not e.get("tentative"):
                        kept.setdefault((e.get("start_fs"), e.get("label")), e)
                self._settled_before = list(kept.values())
                current = [e for e in current if (e.get("start_fs"), e.get("label")) not in kept]
            events = self._settled_before + current
            if events != self.events:
                self.events = events
                self.events_rev += 1

    def save(self, folder) -> tuple:
        """Stop the dynamics and write its trajectory (every frame,
        TRAJ_FS apart) and its first frame (with charge and spin) into
        `folder`, for a nanoreactor job to analyze. Returns the two paths."""
        from pathlib import Path

        self.stop()
        while True:                        # what was still on its way
            try:
                self.traj.extend(self.traj_q.get(timeout=0.2))
            except queue.Empty:
                break
        if len(self.traj) < 10:
            raise RuntimeError("there is no trajectory to analyze yet")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        def frame(xyz, comment):
            return f"{len(self.symbols)}\n{comment}\n" + "".join(
                f"{s} {x:.4f} {y:.4f} {z:.4f}\n" for s, (x, y, z) in zip(self.symbols, xyz))
        traj = folder / "trajectory.xyz"
        with traj.open("w") as fh:
            for k, xyz in enumerate(self.traj):
                fh.write(frame(xyz, f"t={k * TRAJ_FS:.1f} fs"))
        start = folder / "first_frame.xyz"
        start.write_text(frame(self.traj[0], f"qcdata_charge={self.charge} qcdata_multiplicity={self.multiplicity}"))
        return traj, start

    def events_view(self) -> dict:
        self.seen = time.time()
        return {"events": self.events, "rev": self.events_rev, "n_frames": len(self.traj), "frame_fs": TRAJ_FS}

    def frame(self, since: int = 0, wait: float = 0.5) -> dict:
        """The newest frame after `since` (waits up to `wait` s for one)."""
        self.seen = time.time()
        with self.cond:
            if self.seq <= since and self.error is None and self.proc.is_alive():
                self.cond.wait(timeout=wait)
            out = dict(self.latest or {"seq": 0})
        out.update(alive=self.proc.is_alive(), error=self.error, events_rev=self.events_rev, method=self.method,
                   method_note=self.method_note)
        return out

    def command(self, cmd: dict) -> None:
        self.seen = time.time()
        if not self.proc.is_alive():
            raise RuntimeError(self.error or "this interactive reactor has stopped")
        self.cmd_q.put(cmd)

    def stop(self) -> None:
        try:
            self.cmd_q.put({"op": "stop"})
        except Exception:
            pass
        self.proc.join(timeout=2)
        if self.proc.is_alive():
            self.proc.kill()

    def describe(self) -> dict:
        return {"id": self.id, "symbols": self.symbols, "charge": self.charge, "multiplicity": self.multiplicity,
                "names": self.names, "alive": self.proc.is_alive(), "temperature": self.temperature,
                "started": self.started, "method": self.method, "threads": self.threads,
                "method_note": self.method_note, "sources": self.sources}


_SANDBOXES: dict[str, Sandbox] = {}
_LOCK = threading.Lock()
MAX_SANDBOXES = 2
# Every reactor is started from this one thread, which lives as long as the server. The reactor's
# die-with-the-server signal (procs.die_with_parent, PR_SET_PDEATHSIG) follows the thread that started it, and
# the server starts reactors from request threads that anyio retires after 10 idle seconds: a reactor started
# from one was killed then (SIGTERM, no message), a few seconds into its run (2026-11-27).
_STARTER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reactor-start")
RELAX_STEPS = 60          # steepest-descent steps on the packing before the MD (LangevinMD.relax)...
RELAX_MIN_STEPS = 10      # ...at least these, then no more once RELAX_MAX_S have passed: a big box under GFN2-xTB
RELAX_MAX_S = 15.0        # took 2 min (240 atoms) to 18 min (480); 10 steps heat the first 100 fs about as 60 do
UMA_FROM_ATOMS = 100      # "auto": UMA on the GPU from this size (faster than GFN2-xTB from ~50; ~10 s to load)
# GFN2-xTB (axtb) threads by size, where more of them help. Measured 2026-11-28 (laptop E-cores, seconds per MD step
# at 1/4/8 threads): 60 atoms 0.03/0.03/0.02; 120: 0.18/0.11/0.10; 240: 1.40/0.67/0.55; 360: 4.85/2.10/1.59;
# 480: 11.4/4.35/3.19. Below 100 atoms threads gain nothing.
THREAD_STEPS = ((200, 8), (100, 4))    # (from this many atoms, these threads), largest first
SPEEDUP = {120: {4: 1.64, 8: 1.80}, 240: {4: 2.09, 8: 2.55}, 360: {4: 2.31, 8: 3.05}, 480: {4: 2.62, 8: 3.57}}


def md_threads(natoms: int) -> int:
    """axtb threads for a GFN2-xTB (or g-xTB) MD of `natoms`: more as the box grows, where they pay."""
    for n0, t in THREAD_STEPS:
        if natoms >= n0:
            return t
    return 1
MAX_UMA_AT_ONCE = 3      # UMA reactors sharing the GPU (2.8 GB each at 120 atoms, 5.3 at 480); more run GFN2-xTB
METHOD_LABELS = {"gfn2": "GFN2-xTB", "uma": "UMA"}


def has_gpu() -> bool:
    """Whether this machine shows an NVIDIA GPU (without importing torch; the reactor checks CUDA itself)."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return False
    return os.path.exists("/dev/nvidiactl") or os.path.exists("/dev/nvidia0")


def _choose(natoms: int, requested: str) -> tuple[str, int, Optional[str]]:
    """Under _LOCK: pick_method, but "auto" leaves UMA to the first MAX_UMA_AT_ONCE reactors on the GPU."""
    how, threads = pick_method(natoms, requested)
    if how == "uma" and requested == "auto":
        busy = sum(1 for b in _SANDBOXES.values() if b.method == "uma" and b.proc.is_alive())
        if busy >= MAX_UMA_AT_ONCE:
            how = "gfn2"
            threads = md_threads(natoms)
            return how, threads, f"GFN2-xTB: {busy} reactors already use the GPU (UMA)"
    return how, threads, None


GFN2_STEP_S_120 = 0.17      # GFN2-xTB per MD step at 120 atoms, one thread (laptop, 2026-11-27); grows ~N^3
UMA_GPU_SLOTS = 2           # launched runs (mepd reactor-run) on UMA at once on this machine's GPU


def gfn2_step_estimate(natoms: int, threads: int = 1) -> float:
    """Seconds per GFN2-xTB MD step at this size (axtb; ~N^3 from 0.17 s at 120 atoms on one thread), sped up by
    `threads` as measured (SPEEDUP, interpolated between the sizes measured; none below 120 atoms)."""
    t = GFN2_STEP_S_120 * (natoms / 120.0) ** 3
    if threads > 1 and natoms > 100:
        sizes = sorted(SPEEDUP)
        n = min(max(natoms, sizes[0]), sizes[-1])
        lo = max(s for s in sizes if s <= n)
        hi = min(s for s in sizes if s >= n)
        k = min(SPEEDUP[lo], key=lambda x: abs(x - threads))
        f = SPEEDUP[lo][k] if hi == lo else SPEEDUP[lo][k] + (SPEEDUP[hi][k] - SPEEDUP[lo][k]) * (n - lo) / (hi - lo)
        t /= f
    return t


def uma_step_seconds(md, n: int = 3) -> float:
    """The median of `n` UMA force calls of `md` (its model already loaded): what a step costs right now. A GPU
    another job is using makes it many times slower (mepd.afh.org, 2026-11-28: 1.5 s at 120 atoms, 0.024 alone)."""
    times = []
    for _ in range(n):
        t0 = time.time()
        md.forces(md.pos, biased=False)
        times.append(time.time() - t0)
    return sorted(times)[len(times) // 2]


UMA_ALONE_S = 0.1           # UMA per step alone on a GPU: 0.024 s at 120 atoms, 0.089 at 480 (laptop RTX 5090)


def uma_too_slow(md, natoms: int) -> Optional[str]:
    """None when UMA steps faster than GFN2-xTB would at this size; else why not, for the note: a small box
    (GFN2-xTB is faster there anyway) or a GPU that another job is using (UMA far slower than alone)."""
    uma = uma_step_seconds(md)
    gfn2 = gfn2_step_estimate(natoms, md_threads(natoms))
    if uma <= gfn2:
        return None
    busy = " (the GPU seems busy with another job)" if uma > UMA_ALONE_S else ""
    return f"UMA took {uma:.3f} s per step{busy}, GFN2-xTB about {gfn2:.3f} at {natoms} atoms"


def gpu_slot(slots: int = UMA_GPU_SLOTS):
    """One of `slots` UMA places on this machine's GPU (a lock file held until the process ends), or None when
    all are taken. Shared by every launched run on this machine (the folder is the machine's temp)."""
    import fcntl
    import tempfile

    d = os.path.join(os.environ.get("MEPD_GPU_SLOTS_DIR") or tempfile.gettempdir(), "mepd-uma-gpu-slots")
    os.makedirs(d, exist_ok=True)
    for k in range(int(slots)):
        fh = open(os.path.join(d, f"slot_{k}"), "w")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fh
        except OSError:
            fh.close()
    return None


def load_uma_offline(model: str) -> None:
    """Make LangevinMD's UMA the model this machine has, read from its cache with Hugging Face offline (the
    repository is gated: a download fails)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    if "huggingface_hub.constants" in sys.modules:
        sys.modules["huggingface_hub.constants"].HF_HUB_OFFLINE = True
    from mepd.discovery import langevin as _langevin

    _langevin.UMA_MODEL = model


def uma_model() -> Optional[str]:
    """A UMA model whose weights this machine has (fairchem's cache), so the reactor never downloads one (the
    repository is gated): the MD's own (langevin.UMA_MODEL) if it is there, else the image's (MEPD_FAIRCHEM_MODELS),
    else any. None: no UMA here."""
    import glob

    cache = os.environ.get("FAIRCHEM_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "fairchem"))
    have = {os.path.basename(fp)[:-3] for fp in
            glob.glob(os.path.join(cache, "models--facebook--UMA", "snapshots", "*", "checkpoints", "uma-*.pt"))}
    if not have:
        return None
    try:
        from mepd.discovery.langevin import UMA_MODEL as wanted
    except Exception:
        wanted = None
    for name in [wanted, *os.environ.get("MEPD_FAIRCHEM_MODELS", "").split()]:
        if name in have:
            return name
    return sorted(have)[0]


def pick_method(natoms: int, requested: str = "auto") -> tuple[str, int]:
    """(method, axtb threads) for a reactor of `natoms`: "gfn2" or "uma" as asked; "auto" is UMA from
    UMA_FROM_ATOMS on a GPU with a UMA model here, else GFN2-xTB, on md_threads threads."""
    method = requested if requested in METHOD_LABELS else (
        "uma" if natoms >= UMA_FROM_ATOMS and has_gpu() and uma_model() else "gfn2")
    return method, (md_threads(natoms) if method == "gfn2" else 1)
MAX_ATOMS = 240          # the largest box Steer by hand keeps ~1 fs/s (2 MD steps a second) on GFN2-xTB with
                         # md_threads (0.55 s per step at 240 atoms on 8 threads); Jan 2026-11-28: the threads
                         # should set the size (was 500 on 2026-11-27, 120 before). UMA is faster on a free GPU,
                         # but the server's is shared, so GFN2-xTB's speed sets the cap.


def _make_room(owner: str, limits: Optional[dict]) -> dict:
    """Under _LOCK: stop what a new sandbox of `owner` replaces, and return
    the Sandbox timing arguments. Without `limits` the oldest sandboxes go
    beyond MAX_SANDBOXES; with them (the demo: {"total", "per_owner",
    "idle_s", "max_s"}) only the owner's own oldest go, and a full server
    refuses (RuntimeError)."""
    for sid, box in list(_SANDBOXES.items()):
        if not box.proc.is_alive():
            _SANDBOXES.pop(sid)
    if not limits:
        while len(_SANDBOXES) >= MAX_SANDBOXES:
            _SANDBOXES.pop(next(iter(_SANDBOXES))).stop()
        return {}
    mine = [sid for sid, box in _SANDBOXES.items() if box.owner == owner]
    while mine and len(mine) >= int(limits.get("per_owner", 1)):
        _SANDBOXES.pop(mine.pop(0)).stop()
    if len(_SANDBOXES) >= int(limits.get("total", MAX_SANDBOXES)):
        raise RuntimeError("every interactive reactor of the demo is in use: try again in a few minutes")
    return {"idle_s": float(limits.get("idle_s", IDLE_STOP_S)), "max_s": limits.get("max_s")}


def start(sid: str, structures: list, *, temperature: float = 800.0, radius: Optional[float] = None,
          names: str = "", owner: str = "", sources: Optional[list] = None, limits: Optional[dict] = None,
          seed: Optional[int] = None, multiplicity: Optional[int] = None, method: str = "auto") -> Sandbox:
    """A new sandbox from one structure per molecule (repeated for copies),
    packed like the nanoreactor's (a different packing each time unless
    `seed` is given). Room is made by _make_room. Its spin is `multiplicity`,
    else the molecules' own (chem.box_multiplicity: two triplet O2 make a quintet)."""
    from mepd.discovery.nanoreactor import pack_reactor
    from mepd.web.chem import box_multiplicity

    symbols, coords, radius, _ = pack_reactor(structures, radius,
                                              seed=int(time.time()) % 1000 if seed is None else int(seed))
    missing = sorted({x for x in symbols if x not in _Z})
    if missing:
        raise ValueError(f"the interactive reactor does not know {', '.join(missing)}")
    charge = sum(int(s.charge) for s in structures)
    electrons = sum(_Z[x] for x in symbols) - charge
    mult = box_multiplicity(electrons, [int(s.multiplicity) for s in structures], multiplicity)
    with _LOCK:
        timing = _make_room(owner, limits)
        how, threads, note = _choose(len(symbols), method)
        box = Sandbox(sid, symbols, coords, charge, mult, float(radius) * 1.15, temperature, names, owner, sources,
                      **timing, method=how, threads=threads, uma_auto=method == "auto")
        box.method_note = note
        _SANDBOXES[sid] = box
    return box


def start_from(sid: str, structure, *, temperature: float = 800.0, radius: Optional[float] = None,
               names: str = "", owner: str = "", sources: Optional[list] = None,
               limits: Optional[dict] = None, method: str = "auto") -> Sandbox:
    """A new sandbox starting from one geometry as it is (a complex's
    arrangement), centred; the wall a little beyond its farthest atom."""
    symbols = list(structure.symbols)
    missing = sorted({x for x in symbols if x not in _Z})
    if missing:
        raise ValueError(f"the interactive reactor does not know {', '.join(missing)}")
    xyz = np.asarray(structure.geometry, dtype=float).reshape(-1, 3) * BOHR
    xyz = xyz - xyz.mean(axis=0)
    radius = float(radius or (np.linalg.norm(xyz, axis=1).max() + 2.0))
    with _LOCK:
        timing = _make_room(owner, limits)
        how, threads, note = _choose(len(symbols), method)
        box = Sandbox(sid, symbols, xyz, int(structure.charge), int(structure.multiplicity), radius, temperature, names,
                      owner, sources, **timing, method=how, threads=threads, uma_auto=method == "auto")
        box.method_note = note
        _SANDBOXES[sid] = box
    return box


def add_to(sid: str, box: "Sandbox", pos_A, structures: list, *, names: str = "", owner: str = "",
           sources: Optional[list] = None, limits: Optional[dict] = None, method: str = "auto") -> Sandbox:
    """A new sandbox that goes on from `box`'s frame `pos_A` with more molecules in it: each one set just outside
    the atoms already there, in a random direction. `box` is stopped. Same temperature; the wall grows to hold all."""
    from mepd.web.chem import box_multiplicity

    xyz = np.asarray(pos_A, dtype=float).reshape(-1, 3)
    symbols, charge, mults = list(box.symbols), int(box.charge), [int(box.multiplicity)]
    rng = np.random.default_rng()
    for s in structures:
        m = np.asarray(s.geometry, dtype=float).reshape(-1, 3) * BOHR
        m = m - m.mean(axis=0)
        centre = xyz.mean(axis=0)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        reach = np.linalg.norm(xyz - centre, axis=1).max() + np.linalg.norm(m, axis=1).max() + 2.5
        xyz = np.vstack([xyz, m + centre + d * reach])
        symbols += list(s.symbols)
        charge += int(s.charge)
        mults.append(int(s.multiplicity))
    missing = sorted({x for x in symbols if x not in _Z})
    if missing:
        raise ValueError(f"the interactive reactor does not know {', '.join(missing)}")
    mult = box_multiplicity(sum(_Z[x] for x in symbols) - charge, mults, None)
    xyz = xyz - xyz.mean(axis=0)
    radius = max(float(box.radius), float(np.linalg.norm(xyz, axis=1).max()) + 2.0)
    with _LOCK:
        old = _SANDBOXES.pop(box.id, None)
        if old is not None:
            old.stop()
        timing = _make_room(owner, limits)
        how, threads, note = _choose(len(symbols), method)
        new = Sandbox(sid, symbols, xyz, charge, mult, radius, box.temperature, names, owner, sources, **timing,
                      method=how, threads=threads, uma_auto=method == "auto")
        new.method_note = note
        _SANDBOXES[sid] = new
    return new


def running(owner: str) -> list[dict]:
    """The sandboxes started from this workspace that still run, newest first."""
    with _LOCK:
        boxes = [b for b in _SANDBOXES.values() if b.owner == owner and b.proc.is_alive()]
    return [b.describe() for b in sorted(boxes, key=lambda b: -b.started)]


def get(sid: str) -> Sandbox:
    box = _SANDBOXES.get(sid)
    if box is None:
        raise KeyError(sid)
    return box


def forget(sid: str) -> None:
    """Drop a sandbox from the registry (its process already stopped)."""
    with _LOCK:
        _SANDBOXES.pop(sid, None)


def stop(sid: str) -> None:
    with _LOCK:
        box = _SANDBOXES.pop(sid, None)
    if box is not None:
        box.stop()
