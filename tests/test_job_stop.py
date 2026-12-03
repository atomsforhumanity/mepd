"""Stopping a calculation (JobManager._kill, the cancel route): on mepd.afh.org, Stop on a CREST conformer job answered
HTTP 500 (2026-12-03), while the same code stops it locally. Whatever the cause, Stop must still stop the run, and an
unexpected error must say what it was instead of a bare 500."""
import signal
import subprocess
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient

from mepd.web import jobs as jobs_mod
from mepd.web.app import create_app
from mepd.web.jobs import JobManager


def test_a_run_whose_group_cannot_be_signalled_is_stopped_process_by_process(monkeypatch):
    # a run with a child under it, as a job's runner has the mepd process and CREST under it
    run = subprocess.Popen(["sh", "-c", "sleep 30 & wait"], start_new_session=True)
    try:
        time.sleep(0.3)
        kids = jobs_mod._descendants(run.pid)
        assert kids, "the run's child should be found under it"

        def refuse(pgid, sig):
            raise PermissionError(1, "Operation not permitted")

        monkeypatch.setattr(jobs_mod.os, "killpg", refuse)
        fake = SimpleNamespace(pid=run.pid, returncode=None)
        JobManager._kill(SimpleNamespace(_procs={"j_x": fake}), "j_x", signal.SIGTERM)
        assert run.wait(timeout=5) is not None
        time.sleep(0.2)
        assert not [k for k in kids if _alive(k)], "its child must be stopped too"
    finally:
        if run.poll() is None:
            run.kill()


def _alive(pid: int) -> bool:
    try:
        stat = open(f"/proc/{pid}/stat").read()
    except OSError:
        return False
    return stat[stat.rindex(")") + 2] != "Z"


def test_stop_says_what_went_wrong_instead_of_a_bare_500(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    (ws / "profiles").mkdir(parents=True)
    (ws / "profiles" / "default.toml").write_text('engine_name = "gxtb"\n')

    def boom(self, jid):
        raise RuntimeError("boom")

    monkeypatch.setattr(JobManager, "cancel", boom)
    monkeypatch.setattr(JobManager, "stop_and_analyze", boom)
    with TestClient(create_app(ws)) as c:
        for route in ("cancel", "stop-analyze"):
            r = c.post(f"/api/jobs/j_nope/{route}")
            assert r.status_code == 400 and "RuntimeError: boom" in r.json()["detail"]
