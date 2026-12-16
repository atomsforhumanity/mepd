"""CREST msreact as a network-expansion generator, and the web's network
exploration methods."""
import tempfile
from pathlib import Path
import shutil

import pytest
from qcdata import Structure

from mepd.discovery.generators import get_generator
from mepd.web.operations import OPERATIONS

ETHANOL = ("9\n\nC -0.047 0.667 0.000\nC -1.264 -0.230 0.000\nO 1.119 -0.154 0.000\nH -0.047 1.310 0.884\n"
           "H -0.047 1.310 -0.884\nH -2.180 0.367 0.000\nH -1.237 -0.866 0.884\nH -1.237 -0.866 -0.884\n"
           "H 1.910 0.388 0.000\n")


def test_msreact_is_a_structure_generator_that_needs_crest_and_xtb(monkeypatch):
    gen = get_generator("crest-msreact")
    assert gen.kind == "structures" and set(gen.programs) == {"crest", "xtb"} and gen.references
    monkeypatch.setattr(shutil, "which", lambda prog: None)
    assert not gen.available()
    with pytest.raises(RuntimeError, match="crest, xtb"):
        gen.check()
    with pytest.raises(ValueError, match="options are"):
        gen.propose(None, max_products=5, options={"colour": "red"})


@pytest.mark.skipif(not (shutil.which("crest") and shutil.which("xtb")), reason="needs crest and xtb")
def test_msreact_fragments_keep_the_atoms_in_order(tmp_path):
    seed = Structure.from_xyz(ETHANOL)
    products = get_generator("crest-msreact").propose(seed, max_products=4, options={"mode": "fragments"})
    assert 1 <= len(products) <= 4
    assert all(list(p.symbols) == list(seed.symbols) and p.charge == 0 for p in products)


def test_the_network_card_is_one_expansion_in_stages_and_msreact_builds_its_command():
    methods = [(op, m) for op in OPERATIONS.values() if (op.family or {}).get("key") == "network" for m in op.methods]
    ordered = sorted(methods, key=lambda x: x[1]["rank"])
    labels = [m["label"] for _, m in ordered if not m.get("group") and not m.get("qmmm_only")]
    # One network expansion (its stages chosen in its form), beside the other ways to explore.
    assert labels == ["Network expansion", "Nanoreactor", "Hessian sampling", "Reacting mixture", "Basin hopping"]
    op = OPERATIONS["graph-enumeration"]
    props = op.describe()["schema"]["properties"]
    assert {k: v["stage"] for k, v in props.items() if v.get("cards")} == {
        "generator": "Grow", "connect_strategy": "Connect", "steer": "Steer", "schedule": "Run"}
    assert set(props["generator"]["cards"]) == {"bond-rules", "crest-msreact", "md", "collide", "reactor", "nanoreactor"}
    # one Nanoreactor card; the older MD cards are kept (hidden) so older jobs still open
    assert [k for k, c in props["generator"]["cards"].items() if not c.get("hidden")] == ["bond-rules", "crest-msreact", "md"]
    # Retrosynthesis has its own card, with its methods.
    assert not [op for op, _ in ordered if op.key == "retrosynthesis"]
    retro = OPERATIONS["retrosynthesis"]
    assert retro.family["key"] == "retrosynthesis"
    assert [m["label"] for m in retro.methods] == ["Templates", "ReactionT5", "Local LLM", "AiZynthFinder"]
    assert (OPERATIONS["nanoreactor"].family or {}).get("key") == "network"   # its own operation, on the same card
    p = op.parse_params({"generator": "crest-msreact", "msreact_mode": "isomers", "msreact_nshifts": 2})

    class Ctx:
        job_dir = Path(tempfile.mkdtemp(prefix="mepd-test-job-"))   # a job's inputs (e.g. the steering profile)
        output_dir = "/out"

        def snapshot_structure(self, sid, name):
            return f"/in/{name}.xyz"

        def common_flags(self):
            return ["--charge", "0"]

        structures = ["s_1"]

    argv = op.build(Ctx(), p)
    i = argv.index("--generator")
    assert argv[i + 1] == "crest-msreact" and "mode=isomers" in argv and "nshifts=2" in argv
    assert "--n-break" not in argv and argv[-2:] == ["--output", "/out"]
    # The default (the Nanoreactor) is named too, as is bond enumeration: never the CLI's 'auto'.
    argv = op.build(Ctx(), op.parse_params({}))
    assert argv[argv.index("--generator") + 1] == "nanoreactor"
    argv = op.build(Ctx(), op.parse_params({"generator": "bond-rules"}))
    assert argv[argv.index("--generator") + 1] == "bond-rules"


def test_every_stage_combination_builds_real_flags_and_impossible_ones_settle():
    from mepd.web.operations import _cli_options

    op = OPERATIONS["graph-enumeration"]

    class Ctx:
        job_dir = Path(tempfile.mkdtemp(prefix="mepd-test-job-"))   # a job's inputs (e.g. the steering profile)
        output_dir = "/out"
        structures = ["s_1"]

        def snapshot_structure(self, sid, name):
            return f"/in/{name}.xyz"

        def common_flags(self):
            return []

    known = _cli_options(("discovery", "expand"))
    for gen in ("bond-rules", "crest-msreact", "collide", "reactor"):
        for steer in ("access", "flux", "window"):
            for conn in ("fast", "path", "none"):
                for sched in ("async", "rounds"):
                    p = op.parse_params({"generator": gen, "steer": steer, "connect_strategy": conn, "schedule": sched})
                    # what can't run together has moved to what can
                    assert p.connect_strategy != "fast" or p.steer == "access"
                    assert p.connect_strategy != "none" or p.steer == "window"
                    assert p.schedule != "async" or (p.steer == "access" and p.connect_strategy == "fast")
                    argv = op.build(Ctx(), p)
                    assert not [w for w in argv if w.startswith("--") and w not in known], argv
                    assert argv[argv.index("--generator") + 1] == gen
                    if p.steer == "access":
                        assert argv[argv.index("--connect-mode") + 1] == ("fast" if p.connect_strategy == "fast" else "full")
                        assert argv[argv.index("--schedule") + 1] == p.schedule
                    assert ("--connect" in argv) == (p.steer == "window" and p.connect_strategy == "path")


def test_ts_and_channels_are_one_card():
    """A TS from these endpoints, a sampled reaction-channels search and a
    GSES search are the methods of one "Transition state" card (Single-ended GSM is an operation of its own there)."""
    ts, ch = OPERATIONS["ts"], OPERATIONS["channels"]
    assert ts.family == ch.family and ts.family["title"] == "Transition state"
    assert [m["label"] for m in ts.methods + ch.methods] == ["These endpoints", "Sample conformers and mappings",
                                                              "GSES"]


def test_follow_up_expansions_pass_earlier_runs_as_known_once_the_cli_has_it(tmp_path, monkeypatch):
    """Earlier expansions at the same level are handed over as `--known <folder>` (the explorer reuses their
    species, verified steps, steering points and Hessians); nothing while the CLI has no --known."""
    import mepd.web.operations as ops

    op = OPERATIONS["graph-enumeration"]
    done = tmp_path / "j1" / "output"
    done.mkdir(parents=True)
    (done / "summary.json").write_text("{}")
    other = tmp_path / "j2" / "output"
    other.mkdir(parents=True)
    (other / "summary.json").write_text("{}")

    class Ctx:
        job_dir = Path(tempfile.mkdtemp(prefix="mepd-test-job-"))   # a job's inputs (e.g. the steering profile)
        output_dir = str(tmp_path / "new" / "output")
        structures = ["s_1"]
        jobs = {"j1": {"op": "graph-enumeration", "status": "done", "created": 1, "output_dir": str(done), "level": {"key": "k1"}},
                "j2": {"op": "graph-enumeration", "status": "done", "created": 2, "output_dir": str(other), "level": {"key": "k2"}},
                "j3": {"op": "graph-enumeration", "status": "running", "created": 3, "output_dir": str(done), "level": {"key": "k1"}}}

        def snapshot_structure(self, sid, name):
            return f"/in/{name}.xyz"

        def common_flags(self):
            return []

        def level(self):
            return {"key": "k1"}

    p = op.parse_params({})
    argv = op.build(Ctx(), p)
    assert [argv[i + 1] for i, w in enumerate(argv) if w == "--known"] == [str(done)]   # same level, finished
    assert "--known" not in op.build(Ctx(), op.parse_params({"reuse_known": False}))
    real = ops._cli_options
    monkeypatch.setattr(ops, "_cli_options", lambda path: (real(path) or frozenset()) - {"--known"})
    assert "--known" not in op.build(Ctx(), p)              # an older CLI: no such option
