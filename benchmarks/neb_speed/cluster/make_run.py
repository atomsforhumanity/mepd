"""Build an AFH cluster run directory for the NEB speed benchmark.

    python cluster/make_run.py RUN_DIR --methods ... [--split all] [--seeds 0 1 2] [--reactions ...]
                               [--image IMAGE] [--parallelism 8] [--description "..."]

The run dir gets: run.yaml, tasks.jsonl (one task per reaction x method x seed), code/ (a snapshot of
this worktree's mepd/ and benchmarks/neb_speed/, with CODE_VERSION.json: commit and `git diff HEAD`),
and recorded.py + manifest.py (provenance recorded while each task runs). Each task runs
run_one.py on 1 core, as the local runs do.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from run_set import tasks  # noqa: E402

RECORDER = Path("/home/user/astera/data/runs/explorer-team/bin")
IMAGE = "192.168.8.6:5000/mepd-orca-uma-axtb:2026-11-09-main"

TASK = r"""set -euo pipefail
read -r RID METHOD SEED < <(python3 -c 'import json,os; t=json.load(open(os.environ["TASK_JSON"])); print(t["reaction"], t["method"], t["seed"])')
export PYTHONPATH="$RUN_DIR/code:$RUN_DIR/code/benchmarks/neb_speed"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT_DIR/run"
rc=0
/opt/venv/bin/python "$RUN_DIR/recorded.py" "$OUT_DIR/run" --binary gsm -- \
  /opt/venv/bin/python "$RUN_DIR/code/benchmarks/neb_speed/run_one.py" "$RID" "$METHOD" "$SEED" "$OUT_DIR/run" \
  --timeout __TIMEOUT__ || rc=$?
cp "$OUT_DIR/run/result.json" "$OUT_DIR/result.json" 2>/dev/null || true
gzip -q "$OUT_DIR/run/records.jsonl" "$OUT_DIR/run/spill.jsonl" 2>/dev/null || true
exit $rc
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--reactions", nargs="*")
    ap.add_argument("--split", default="all")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--part", default="single", choices=["single", "multi", "all"])
    ap.add_argument("--timeout", type=int, default=3000, help="run_one's wall limit per run, s")
    ap.add_argument("--image", default=IMAGE)
    ap.add_argument("--parallelism", type=int, default=8)
    ap.add_argument("--cpus-per-pod", type=int, default=32)
    ap.add_argument("--memory-per-pod", default="48Gi")
    ap.add_argument("--description", default="team42 NEB speed benchmark: baselines on g-xTB (axtb), 1 core per run")
    a = ap.parse_args()
    run = Path(a.run_dir).expanduser().resolve()
    run.mkdir(parents=True, exist_ok=True)
    code = run / "code"
    if code.exists():
        shutil.rmtree(code)
    shutil.copytree(REPO / "mepd", code / "mepd", ignore=shutil.ignore_patterns("__pycache__", "web"))
    shutil.copytree(HERE, code / "benchmarks" / "neb_speed", ignore=shutil.ignore_patterns("__pycache__", "tests"))
    git = lambda *x: subprocess.run(["git", *x], cwd=REPO, capture_output=True, text=True).stdout
    (code / "CODE_VERSION.json").write_text(json.dumps({"commit": git("rev-parse", "HEAD").strip(),
                                                        "mepd_diff": git("diff", "HEAD", "--", "mepd"),
                                                        "mepd_tree": git("rev-parse", "HEAD:mepd").strip(),
                                                        "benchmark_diff": git("diff", "HEAD", "--", "benchmarks/neb_speed"),
                                                        "status": git("status", "--porcelain")}) + "\n")
    for f in ("recorded.py", "manifest.py"):
        shutil.copy(RECORDER / f, run / f)
    (run / "task.sh").write_text(TASK.replace("__TIMEOUT__", str(a.timeout)))
    lines = [json.dumps({"id": f"{m}.{rid}.s{s}".replace("_", "-"), "reaction": rid, "method": m, "seed": s})
             for rid, m, s in tasks(a.methods, a.reactions, a.split, a.seeds, a.part)]
    (run / "tasks.jsonl").write_text("\n".join(lines) + "\n")
    (run / "run.yaml").write_text(
        f"description: {json.dumps(a.description)}\n"
        f"image: {a.image}\n"
        "command: bash $RUN_DIR/task.sh\n"
        "threads_per_task: 1\n"
        f"cpus_per_pod: {a.cpus_per_pod}\n"
        f"memory_per_pod: {a.memory_per_pod}\n"
        f"parallelism: {a.parallelism}\n"
        f"task_timeout: {a.timeout + 300}\n"
        "max_attempts: 1\n"
        "env: {OMP_NUM_THREADS: 1, MKL_NUM_THREADS: 1, OPENBLAS_NUM_THREADS: 1}\n")
    print(f"{run}: {len(lines)} tasks")


if __name__ == "__main__":
    main()
