"""The web's job runner ends what a finished job left running in its process group."""

import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the SIGKILL sweep reads /proc")

# Started in its own session, as the web starts the runner: two leftover processes, one of
# which ignores SIGTERM (it gets SIGKILL after the grace period).
LEADER = """
import subprocess, sys
from mepd.web.job_runner import end_stragglers
kids = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"]),
        subprocess.Popen([sys.executable, "-c",
                          "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)"])]
import time; time.sleep(1.0)   # both running (the second has set its handler)
end_stragglers(grace=1.0)
print(*(k.wait(timeout=10) for k in kids))
"""

# Not a group leader (a runner started from a terminal): nothing is signalled.
NOT_LEADER = """
import subprocess, sys
inner = '''
import subprocess, sys
from mepd.web.job_runner import end_stragglers
kid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
end_stragglers(grace=0.5)
print("alive" if kid.poll() is None else "killed")
kid.kill()
'''
print(subprocess.run([sys.executable, "-c", inner], capture_output=True, text=True, timeout=60).stdout, end="")
"""


def _run_in_new_session(script: str) -> str:
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
                         start_new_session=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_leftover_processes_are_ended():
    assert _run_in_new_session(LEADER) == "-15 -9"


def test_a_runner_that_is_not_its_groups_leader_signals_nothing():
    assert _run_in_new_session(NOT_LEADER) == "alive"
