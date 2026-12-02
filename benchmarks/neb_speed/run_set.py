"""Run method configurations over the set: one process per run, each pinned to one core (1 thread per
path, many paths at once, as the explorer and channels run them). Finished runs (result.json) are skipped.

    python run_set.py OUT --methods neb_cg fsm_ts ... [--reactions ID ...] [--split dev|heldout|all]
                      [--seeds 0 1 2] [--part single|multi|all] [--cores 16-23] [--timeout 3600] [--list]

--list prints the task lines (reaction method seed) instead of running them (for a cluster task list).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import load_set  # noqa: E402


def cores_of(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def tasks(methods, reactions, split, seeds, part="single"):
    rs = [r for r in load_set() if (split == "all" or r["split"] == split) and (not reactions or r["id"] in reactions)
          and (part == "all" or r["part"] == part)]
    # largest molecules first: the long runs start early
    rs.sort(key=lambda r: -r["natoms"])
    return [(r["id"], m, s) for r in rs for m in methods for s in seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--reactions", nargs="*")
    ap.add_argument("--split", default="all", choices=["dev", "heldout", "all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--part", default="single", choices=["single", "multi", "all"], help="single-step set, multi-step set")
    ap.add_argument("--cores", default=None, help="e.g. 16-23 (default: all this process may use)")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    todo = tasks(a.methods, a.reactions, a.split, a.seeds, a.part)
    if a.list:
        for t in todo:
            print(*t)
        return
    out = Path(a.out).resolve()
    todo = [t for t in todo if not (out / t[1] / t[0] / f"s{t[2]}" / "result.json").exists()]
    free = cores_of(a.cores) if a.cores else sorted(os.sched_getaffinity(0))
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "PYTHONPATH": os.pathsep.join([str(HERE.parents[1]), str(HERE), os.environ.get("PYTHONPATH", "")])}
    running = {}
    t_start = time.time()
    n_done = 0
    while todo or running:
        while todo and free:
            rid, m, s = todo.pop(0)
            core = free.pop(0)
            d = out / m / rid / f"s{s}"
            d.mkdir(parents=True, exist_ok=True)
            log = open(d / "run.log", "w")
            p = subprocess.Popen(["taskset", "-c", str(core), sys.executable, str(HERE / "run_one.py"), rid, m, str(s), str(d),
                                  "--timeout", str(a.timeout)], stdout=log, stderr=subprocess.STDOUT, env=env)
            running[p] = (core, log, (rid, m, s))
        time.sleep(0.5)
        for p in [p for p in running if p.poll() is not None]:
            core, log, t = running.pop(p)
            log.close()
            free.append(core)
            n_done += 1
            tail = (out / t[1] / t[0] / f"s{t[2]}" / "run.log").read_text().strip().splitlines()[-1:] or [""]
            print(f"[{n_done} done, {len(todo)} left, {time.time() - t_start:.0f}s] rc={p.returncode} {tail[0][-200:]}", flush=True)


if __name__ == "__main__":
    main()
