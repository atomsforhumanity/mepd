"""Run one generative model on a request: in mepd's process (a function) or outside it (a command)."""
from __future__ import annotations

import importlib
import json
import subprocess
import time
from pathlib import Path

from mepd.generative.bundle import TASKS, Request, Response, read_response, write_request, write_response
from mepd.generative.models import Model, get_model


def _function(spec):
    if callable(spec):
        return spec
    mod, _, name = str(spec).partition(":")
    return getattr(importlib.import_module(mod), name)


def run(model: str | Model, request: Request, output: str | Path, *, engine=None, options: dict | None = None,
        timeout_s: float | None = None) -> Response:
    """Send `request` to `model`; returns its answers (files under `<output>/response/`).

    Writes `<output>/request/` (what the model was given), `<output>/response/` and `<output>/run.json` (model,
    license, references, wall time). Answers of another kind than the task's are an error, as is a missing file.
    Raises ValueError when the model cannot take the request, RuntimeError when it fails.
    """
    m = get_model(model) if isinstance(model, str) else model
    problem = request.problem() or m.problem(request)
    if problem:
        raise ValueError(f"Model '{m.name}' cannot take this request: {problem}.")
    output = Path(output)
    req_dir, resp_dir = write_request(request, output / "request"), output / "response"
    resp_dir.mkdir(parents=True, exist_ok=True)
    opts = {**m.options, **(options or {})}
    t0 = time.time()
    if m.command:
        argv = [a.replace("{request}", str(req_dir.resolve())).replace("{response}", str(resp_dir.resolve()))
                for a in m.command]
        (resp_dir / "options.json").write_text(json.dumps(opts))
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Model '{m.name}' did not run: {type(exc).__name__}: {exc}") from exc
        (output / "model.log").write_text(proc.stdout + proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"Model '{m.name}' exited {proc.returncode}; see {output / 'model.log'}.")
        response = read_response(resp_dir)
    else:
        fn = _function(m.function)
        kw = dict(opts)
        if m.needs_engine:
            kw["engine"] = engine
        try:
            response = fn(request, resp_dir, **kw)
        except Exception as exc:
            raise RuntimeError(f"Model '{m.name}' failed: {type(exc).__name__}: {exc}") from exc
        if not isinstance(response, Response):
            raise RuntimeError(f"Model '{m.name}' returned {type(response).__name__}, not a Response.")
        write_response(response, resp_dir)
    want = TASKS[request.task][1]
    for a in response.answers:
        if a.kind != want:
            raise RuntimeError(f"Model '{m.name}' answered task '{request.task}' with a {a.kind} (expected {want}).")
        if a.file and not (resp_dir / a.file).resolve().is_relative_to(resp_dir.resolve()):
            raise RuntimeError(f"Model '{m.name}' named a file outside its response folder: {a.file}")
        if a.file and not (resp_dir / a.file).exists():
            raise RuntimeError(f"Model '{m.name}' named a file it did not write: {a.file}")
    response.folder = resp_dir
    (output / "run.json").write_text(json.dumps({
        "model": m.name, "label": m.label, "source": m.source, "license": m.license,
        "references": list(m.references), "task": request.task, "n_asked": request.n,
        "n_answers": len(response.answers), "wall_s": round(time.time() - t0, 2), "options": opts}, indent=1))
    return response
