"""mepd.generative: the request folder, model declarations, the command runner and the TS check."""
import json
import sys

import pytest

import mepd
from mepd.generative import (Answer, Response, get_model, load_model_file, pair_request, read_request, read_response,
                             run, score_table, write_request)

HCN = "3\n0 1\nH 0 0 -1.064\nC 0 0 0\nN 0 0 1.156\n"
HNC = "3\n0 1\nH 0 0 2.16\nC 0 0 0\nN 0 0 1.17\n"
SCRIPT = '''
import json, sys
from pathlib import Path
req, resp = Path(sys.argv[1]), Path(sys.argv[2])
doc = json.loads((req / "request.json").read_text())
answers = []
for k in range(doc["n"]):
    (resp / f"g{k}.xyz").write_text("3\\n0 1\\nH 1.1 0 0.55\\nC 0 0 0\\nN 0 0 1.19\\n")
    answers.append({"kind": KIND, "file": f"g{k}.xyz", "score": 0.5})
(resp / "response.json").write_text(json.dumps(
    {"schema": "mepd.generate/1", "model": {"name": "fake"}, "seed": doc["seed"], "answers": answers}))
'''


@pytest.fixture
def pair(tmp_path):
    (tmp_path / "a.xyz").write_text(HCN)
    (tmp_path / "b.xyz").write_text(HNC)
    return mepd.load(tmp_path / "a.xyz"), mepd.load(tmp_path / "b.xyz")


def _model(tmp_path, kind="ts_guess", **extra):
    (tmp_path / "infer.py").write_text(SCRIPT.replace("KIND", repr(kind)))
    lines = ['name = "fake"', 'tasks = ["ts"]',
             f'command = ["{sys.executable}", "{tmp_path / "infer.py"}", "{{request}}", "{{response}}"]']
    lines += [f"{k} = {json.dumps(v)}" for k, v in extra.items()]
    (tmp_path / "fake.toml").write_text("\n".join(lines) + "\n")
    return load_model_file(tmp_path / "fake.toml")


def test_request_folder_round_trip(pair, tmp_path):
    req = pair_request(*pair, n=4, seed=7)
    folder = write_request(req, tmp_path / "req")
    doc = json.loads((folder / "request.json").read_text())
    assert doc["schema"] == "mepd.generate/1" and doc["task"] == "ts" and doc["n"] == 4
    assert [p["kind"] for p in doc["pieces"]] == ["structure", "structure", "pair"]
    back = read_request(folder)
    assert back.seed == 7 and list(back.piece("end").node.structure.symbols) == ["H", "C", "N"]
    assert back.piece("pair").data == {"start": "start", "end": "end", "mapped": True}


def test_pair_needs_one_atom_order(pair, tmp_path):
    (tmp_path / "c.xyz").write_text("3\n0 1\nC 0 0 0\nH 0 0 -1.064\nN 0 0 1.156\n")
    with pytest.raises(ValueError, match="same order"):
        pair_request(pair[0], mepd.load(tmp_path / "c.xyz"))


def test_model_says_why_it_cannot_answer(pair, tmp_path):
    req = pair_request(*pair, mapped=False)
    assert _model(tmp_path, reads=["xyz", "atom-map"]).problem(req) == "needs an atom-mapped pair"
    assert _model(tmp_path, max_atoms=2).problem(req) == "takes up to 2 atoms (3 here)"
    assert _model(tmp_path).problem(req) is None
    req.task = "products"
    assert "not 'products'" in _model(tmp_path).problem(req)


def test_command_model_runs_outside_and_is_recorded(pair, tmp_path):
    resp = run(_model(tmp_path, license="MIT", references=["A paper"]), pair_request(*pair, n=2), tmp_path / "out")
    assert [a.file for a in resp.answers] == ["g0.xyz", "g1.xyz"] and resp.answers[0].score == 0.5
    rec = json.loads((tmp_path / "out" / "run.json").read_text())
    assert rec["model"] == "fake" and rec["license"] == "MIT" and rec["references"] == ["A paper"]
    assert (tmp_path / "out" / "request" / "start.xyz").exists()
    assert len(read_response(tmp_path / "out" / "response").answers) == 2


def test_answer_of_the_wrong_kind_is_refused(pair, tmp_path):
    with pytest.raises(RuntimeError, match="expected ts_guess"):
        run(_model(tmp_path, kind="product"), pair_request(*pair), tmp_path / "out")


def test_import_path_model(pair, tmp_path, monkeypatch):
    (tmp_path / "mymodel.py").write_text(
        "from mepd.generative import Answer, Response\n"
        "def gen(request, folder, **options):\n"
        "    (folder / 'g.xyz').write_text('3\\n0 1\\nH 1.1 0 0.55\\nC 0 0 0\\nN 0 0 1.19\\n')\n"
        "    return Response({'name': 'mine'}, [Answer('ts_guess', 'g.xyz')])\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert get_model("mymodel:gen").source == "import path"
    assert len(run("mymodel:gen", pair_request(*pair), tmp_path / "out").answers) == 1


def test_unknown_model():
    with pytest.raises(KeyError, match="No generative model"):
        get_model("nope")


def test_score_table_counts():
    rows = [{"status": "pass", "barrier_kcal": 30.0, "wall_s": 1}, {"status": "pass", "barrier_kcal": 25.0, "wall_s": 1},
            {"status": "other_ends", "barrier_kcal": 10.0, "wall_s": 1}]
    s = score_table(rows)
    assert s["pass"] == 2 and s["lowest_barrier_kcal"] == 25.0 and s["by_status"] == {"other_ends": 1, "pass": 2}


def test_geodesic_baseline_passes_the_check_on_hcn(pair, tmp_path):
    try:
        eng = mepd.engine("gxtb")
        mepd.energies(pair[0], eng)
    except Exception as exc:
        pytest.skip(f"g-xTB not usable here: {exc}")
    from mepd.generative import check_ts

    req = pair_request(*pair)
    resp = run("geodesic", req, tmp_path / "out", engine=eng)
    (resp.folder / "bad.xyz").write_text("2\n0 1\nH 0 0 0\nH 0 0 0.74\n")
    resp.answers.append(Answer("ts_guess", "bad.xyz"))
    rows = check_ts(req, resp, eng, tmp_path / "out")
    assert [r["status"] for r in rows] == ["pass", "bad_answer"]
    assert 45 < rows[0]["barrier_kcal"] < 57 and rows[0]["imaginary_cm"] < -500
    assert (tmp_path / "out" / "checked" / "ts_0.xyz").exists()
    assert json.loads((tmp_path / "out" / "check.json").read_text())["score"]["pass"] == 1


def test_a_guess_that_leads_elsewhere_does_not_pass(pair, tmp_path):
    try:
        eng = mepd.engine("gxtb")
        mepd.energies(pair[0], eng)
    except Exception as exc:
        pytest.skip(f"g-xTB not usable here: {exc}")
    from mepd.generative import check_ts

    resp = run("geodesic", pair_request(*pair), tmp_path / "out", engine=eng)   # the HCN -> HNC TS
    rows = check_ts(pair_request(pair[1], pair[1]), resp, eng)                   # asked for HNC -> HNC
    assert rows[0]["status"] == "other_ends" and "differs" in rows[0]["problem"]


def test_a_response_made_by_hand_gets_the_same_guards(pair, tmp_path):
    folder = tmp_path / "resp"
    folder.mkdir()
    doc = {"schema": "mepd.generate/1", "model": {}, "answers": [{"kind": "ts_guess", "file": "../a.xyz"}]}
    (folder / "response.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="outside the response folder"):
        read_response(folder)
    from mepd.generative import check_ts

    with pytest.raises(ValueError, match="takes ts_guess"):
        check_ts(pair_request(*pair), Response({}, [Answer("product", "")]), None)


def test_request_from_a_channels_run(pair, tmp_path):
    try:
        eng = mepd.engine("gxtb")
        mepd.energies(list(pair), eng)
    except Exception as exc:
        pytest.skip(f"g-xTB not usable here: {exc}")
    from mepd.chain import Chain
    from mepd.generative import channels_request
    from mepd.inputs import ChainInputs

    ts = mepd.find_ts(run("geodesic", pair_request(*pair), tmp_path / "g", engine=eng).answers and mepd.load(
        tmp_path / "g" / "response" / "ts_0.xyz"), eng)
    mepd.energies(ts, eng)
    path = mepd.irc(ts, eng).path
    mepd.energies(path.nodes, eng)
    out = tmp_path / "chan"
    for name, nodes in (("conformers/start", [pair[0]]), ("conformers/end", [pair[1]]),
                        ("channels/channel_0/ts", [ts]), ("channels/channel_0/irc", path.nodes)):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        Chain.model_validate({"nodes": nodes, "parameters": ChainInputs()}).write_to_disk(out / f"{name}.xyz")
    req = channels_request(out)
    assert req.task == "molecule" and req.objective["kind"] == "lower_barrier" and req.objective["step"] == "r0s0"
    assert 45 < req.objective["baseline_kcal"] < 57
    step = req.piece("r0s0")
    assert step.data["ends"] == ["r0s0_end_a", "r0s0_end_b"] and req.piece("r0s0_ts").data["smiles"] is None
    folder = write_request(req, tmp_path / "req")
    assert (folder / "r0s0_irc.xyz").exists() and (folder / "r0s0_ts.xyz").exists()
    back = read_request(folder)
    assert back.piece("r0s0_path").data["n_frames"] == len(path.nodes) and back.objective == req.objective
