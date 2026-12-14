"""Ctrl-C stops a run that has fork pools running (mepd.cli_common).

It used to hang: leaving `with ProcessPoolExecutor` waited for the workers,
which took the next queued item after the interrupt (every remaining item then
ran first) or waited forever on the pool's queue lock. With RDKit 2026.03 it
did nothing at all: RDKit left its own SIGINT handler installed, so Ctrl-C only
set RDKit's flag and the run carried on to its end.

Each test runs a script in its own session and sends SIGINT as a terminal
does, to the whole process group, or to the parent only. Every item is a 30 s
`sleep` subprocess, standing in for an engine's program: the run must exit
within seconds and leave none of them running.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                reason="process groups read from /proc; workers die with their parent on Linux only")

SCRIPT = """
import subprocess, sys
from pathlib import Path

import mepd.cli_common as cc
from rdkit import Chem
from rdkit.Chem import AllChem

MOL = Chem.AddHs(Chem.MolFromSmiles("C=CCOC=C"))

def rdkit():   # RDKit 2026.03 leaves its SIGINT handler installed after this
    AllChem.EmbedMolecule(Chem.Mol(MOL), randomSeed=7)

def work(x):
    rdkit()
    subprocess.run(["sleep", "30"])
    return x

rdkit()
print("ready", flush=True)
how = sys.argv[1]
if how == "map":
    cc._fork_map(work, list(range(8)), 2)
else:   # pair searches that run pools of their own, as conformer and path steps do
    follow_up = cc.PairFollowUp(tasks=lambda d: [], run=lambda t: None)
    cc._fork_pairs_with_follow_up(lambda pair: cc._fork_map(work, list(range(6)), 2),
                                  [(i, i + 1) for i in range(4)], Path("."), 2, follow_up)
"""


def _group(pgid: int) -> list[int]:
    """The live (not zombie) processes in process group `pgid`."""
    out = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as fh:
                fields = fh.read().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[2]) == pgid and fields[0] != "Z":
            out.append(int(entry))
    return out


@pytest.mark.parametrize("how", ["map", "pairs"])
@pytest.mark.parametrize("to", ["group", "parent"])
def test_ctrl_c_stops_the_pools_at_once_and_leaves_no_programs(tmp_path, how, to):
    script = tmp_path / "run.py"
    script.write_text(textwrap.dedent(SCRIPT))
    proc = subprocess.Popen([sys.executable, str(script), how], cwd=tmp_path, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    try:
        assert proc.stdout.readline().strip() == "ready"
        time.sleep(2.0)   # every worker inside an item
        (os.killpg if to == "group" else os.kill)(proc.pid, signal.SIGINT)
        t0 = time.monotonic()
        proc.wait(timeout=20)
        assert time.monotonic() - t0 < 10
        assert proc.returncode != 0
        deadline = time.monotonic() + 3
        while _group(proc.pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert _group(proc.pid) == []   # no worker, no `sleep`
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.stdout.close()


def test_rearm_sigint_makes_ctrl_c_raise_after_rdkit():
    script = textwrap.dedent("""
        import os, signal, time
        import mepd.cli_common as cc
        from rdkit import Chem
        from rdkit.Chem import AllChem

        AllChem.EmbedMolecule(Chem.AddHs(Chem.MolFromSmiles("CCO")), randomSeed=7)
        cc._rearm_sigint()
        try:
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(1)
            print("swallowed")
        except KeyboardInterrupt:
            print("KeyboardInterrupt")
    """)
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120,
                          preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    assert proc.stdout.strip() == "KeyboardInterrupt", proc.stderr
