"""Generative models in mepd: the context a model gets, how a model is declared and run, and the check of its answers.

A request is a folder (`request.json` plus one xyz file per structure): the pieces the user selected, the task, and
what to optimize. A model reads the folder and writes `response.json` plus its answer files next to it. An answer
stays a proposal until mepd's own calculation confirms it (for a TS guess: TS optimization, one imaginary mode, IRC,
ends on the pair). See docs/generative-models.md.

    req = mepd.generative.pair_request(reactant, product)           # task "ts"
    resp = mepd.generative.run("geodesic", req, "out", engine=eng)  # or a model file / pkg.mod:func
    rows = mepd.generative.check_ts(req, resp, eng)

Off by default: nothing in mepd calls this unless asked (`mepd generate ...`).
"""
from mepd.generative.bundle import (SCHEMA, TASKS, Answer, Piece, Request, Response, channels_request, pair_request, read_request,
                                    read_response, write_request, write_response)
from mepd.generative.check import check_ts, score_table
from mepd.generative.models import MODELS, Model, get_model, load_model_file, models_for
from mepd.generative.run import run

__all__ = ["SCHEMA", "TASKS", "Piece", "Request", "Answer", "Response", "pair_request", "channels_request", "read_request",
           "write_request", "read_response", "write_response", "Model", "MODELS", "get_model", "load_model_file",
           "models_for", "run", "check_ts", "score_table"]
