"""Runs one web job: `python -m mepd.web.job_runner <exit file> <mepd argv...>`.

It runs `mepd <argv>` as its child and writes the child's exit code to
`<exit file>` when it ends, then exits with that code. The web server
launches every job through it (in the job's own process group), so a
server that restarts while a job runs can pick the job back up
(jobs.JobManager.load) and still learn how it ended: the job is no longer
the new server's child, so only this file can tell it.

SIGTERM/SIGINT reach the whole process group (cancel, run-time limit);
the runner ignores them itself, so that it outlives its child and records
how it ended. When the child ends by itself, the runner ends whatever the
job left running in the group (end_stragglers).
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time


def _group_members(pgid: int) -> list[int]:
    """Live processes of process group `pgid` other than this one (Linux: /proc; elsewhere none)."""
    me, out = os.getpid(), []
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for name in names:
        if not name.isdigit() or int(name) == me:
            continue
        try:
            with open(f"/proc/{name}/stat") as fh:
                state, _ppid, pgrp = fh.read().rsplit(")", 1)[1].split()[:3]
        except (OSError, ValueError):
            continue
        if int(pgrp) == pgid and state != "Z":
            out.append(int(name))
    return out


def end_stragglers(grace: float = 3.0) -> None:
    """End what the job left running in its process group. A run that stops on its own (Stop &
    analyze, a time budget) can exit while processes it started still compute: an expansion
    stopped during a nanoreactor batch left its 10 MD processes at a full core each for minutes.
    Cancel signals the whole group already; this does the same when the job ends by itself:
    SIGTERM, then SIGKILL (Linux) for any still there after `grace` seconds. Only as the group's
    leader (the web starts the runner in its own session), so a runner started from a terminal
    never signals the terminal's group."""
    pgid = os.getpgrp()
    if pgid != os.getpid():
        return
    signal.signal(signal.SIGTERM, signal.SIG_IGN)   # the runner itself stays to record the exit code
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + grace
    while (left := _group_members(pgid)) and time.monotonic() < deadline:
        time.sleep(0.1)
    for pid in left:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def main(argv: list[str]) -> int:
    exit_file, args = argv[0], argv[1:]
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, "-m", "mepd.cli", *args],
                             preexec_fn=lambda: [signal.signal(s, signal.SIG_DFL) for s in (signal.SIGTERM, signal.SIGINT)])
    code = child.wait()
    end_stragglers()
    tmp = f"{exit_file}.tmp"
    with open(tmp, "w") as fh:
        fh.write(str(code))
    os.replace(tmp, exit_file)
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
