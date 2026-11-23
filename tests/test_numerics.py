"""mepd.numerics: per-method numerics epochs (Jan's decision 3)."""
from __future__ import annotations

import os
import shutil
import stat

import pytest

import mepd.numerics as N

CLEAN = {"commit": "a" * 40, "dirty": False}
DIRTY = {"commit": "b" * 40, "dirty": True, "diff_sha256": "c" * 64}


def test_a_method_brings_the_methods_it_uses():
    used = N.methods_of("fsm_ts")
    for m in ("fsm_ts", "fneb", "ts_search", "minimize", "frequencies", "energies", "gsm", "neb", "interpolation"):
        assert m in used
    assert "msmep" not in used
    assert N.methods_of("frequencies") == ["frequencies"]


def test_unknown_methods_are_refused():
    with pytest.raises(KeyError, match="no numerics epoch"):
        N.numerics_epoch("no_such_method", code=CLEAN)


def test_a_clean_checkout_is_named_by_epochs_not_commits(monkeypatch):
    a = N.numerics_epoch("ts_search", code=CLEAN)
    b = N.numerics_epoch("ts_search", code={"commit": "d" * 40, "dirty": False})
    assert a == b                                   # another commit, same numbers: reusable
    assert "ts_search=" in a and "energies=" in a and "qcopt=" in a and "axtb=" in a
    assert "+" not in a


def test_a_bump_or_a_dirty_checkout_changes_it(monkeypatch):
    before = N.numerics_epoch("neb", code=CLEAN)
    monkeypatch.setitem(N.EPOCHS, "energies", N.EPOCHS["energies"] + 1)
    assert N.numerics_epoch("neb", code=CLEAN) != before       # a dependency's bump reaches its users
    dirty = N.numerics_epoch("neb", code=DIRTY)
    assert dirty.endswith("+" + "b" * 12 + ".dirty." + "c" * 8)


def test_gsm_build_is_the_binary_hash(tmp_path, monkeypatch):
    exe = tmp_path / "gsm"
    exe.write_bytes(b"#!/bin/sh\necho gsm v1\n")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    v1 = N.gsm_build(str(exe))
    assert len(v1) == 12
    exe.write_bytes(b"#!/bin/sh\necho gsm v2\n")
    assert N.gsm_build(str(exe)) != v1
    assert N.gsm_build(str(tmp_path / "missing")) == "none"
    monkeypatch.setenv("GSM_EXECUTABLE", str(exe))
    assert f"gsm.build={N.gsm_build()}" in N.numerics_epoch("gsm", code=CLEAN)
    assert "gsm.build" not in N.numerics_epoch("ts_search", code=CLEAN)


def test_every_dependency_has_an_epoch():
    for m, deps in N.DEPENDS.items():
        assert m in N.EPOCHS
        for d in deps:
            assert d in N.EPOCHS


@pytest.mark.skipif(shutil.which("git") is None, reason="needs the git program (not in the image)")
def test_an_untracked_module_makes_the_checkout_dirty(tmp_path):
    """git diff ignores new files: a new uncommitted module in mepd/ must still count as uncommitted edits."""
    import hashlib
    import subprocess

    from mepd.provenance import _checkout_state

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True,
                       env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                            "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_COUNT": "0"})

    (tmp_path / "mepd").mkdir()
    (tmp_path / "mepd" / "a.py").write_text("x = 1\n")
    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    assert _checkout_state(tmp_path)["dirty"] is False
    (tmp_path / "mepd" / "new_method.py").write_text("y = 2\n")
    state = _checkout_state(tmp_path)
    assert state["dirty"] is True and state["untracked"] == ["mepd/new_method.py"]
    assert N.dirty_suffix(state).startswith("+" + state["commit"][:12] + ".dirty.")
    (tmp_path / "mepd" / "new_method.py").unlink()
    (tmp_path / "mepd" / "a.py").write_text("x = 2\n")             # a tracked edit hashes as before: the diff alone
    state = _checkout_state(tmp_path)
    diff = subprocess.run(["git", "diff", "HEAD", "--", "mepd"], cwd=tmp_path, capture_output=True, text=True).stdout
    assert state["dirty"] is True and state["diff_sha256"] == hashlib.sha256(diff.strip().encode()).hexdigest()


def test_mlpgi_has_an_epoch_and_names_its_potential(tmp_path):
    used = N.methods_of("mlpgi")
    assert used == ["energies", "frequencies", "interpolation", "minimize", "mlpgi"]
    on_engine = N.numerics_epoch("mlpgi", code=CLEAN)
    assert "mlpgi=1" in on_engine and "ase=" in on_engine and "mlp=" not in on_engine
    assert "mlpgi" not in N.numerics_epoch("msmep", code=CLEAN)          # the ledger names the path method itself
    on_mlp = N.numerics_epoch("mlpgi", mlp_model="aimnet2-2025", code=CLEAN)
    assert on_mlp.startswith(on_engine + ",mlp=aimnet2-2025,mlp.package=aimnet==")
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"weights v1")
    v1 = N.numerics_epoch("mlpgi", mlp_model="mace-off", mlp_checkpoint=str(ckpt), code=CLEAN)
    ckpt.write_bytes(b"weights v2")
    assert N.numerics_epoch("mlpgi", mlp_model="mace-off", mlp_checkpoint=str(ckpt), code=CLEAN) != v1
    assert "mlp.package=none" in N.numerics_epoch("mlpgi", mlp_model="no-such-model", code=CLEAN)
    assert "mlp=" not in N.numerics_epoch("neb", mlp_model="aimnet2-2025", code=CLEAN)


def test_cpu_pins_name_the_string_only_when_set(monkeypatch):
    for name in N.CPU_PINS:
        monkeypatch.delenv(name, raising=False)
    plain = N.numerics_epoch("gsm", code=CLEAN)
    assert "env." not in plain                      # unset: the strings of before, so their stores stay valid
    monkeypatch.setenv("OPENBLAS_CORETYPE", "Haswell")
    monkeypatch.setenv("NPY_DISABLE_CPU_FEATURES", "X86_V4,AVX512_ICL,AVX512_SPR")
    monkeypatch.setenv("MKL_CBWR", "COMPATIBLE")   # the image's pin: GSM bit-identical on AMD and Intel
    pinned = N.numerics_epoch("gsm", code=CLEAN)
    assert pinned == plain + (",env.OPENBLAS_CORETYPE=Haswell"
                              ",env.NPY_DISABLE_CPU_FEATURES=AVX512_ICL/AVX512_SPR/X86_V4,env.MKL_CBWR=COMPATIBLE")
    assert "+" not in pinned                        # still a clean checkout's string
    monkeypatch.setenv("NPY_DISABLE_CPU_FEATURES", " AVX512_SPR X86_V4, AVX512_ICL ")
    assert N.numerics_epoch("gsm", code=CLEAN) == pinned     # the same features, written another way
    monkeypatch.setenv("OPENBLAS_CORETYPE", "SkylakeX")
    assert N.numerics_epoch("gsm", code=CLEAN) != pinned     # another pin, other bits: not reused
    assert N.numerics_epoch("gsm", code=DIRTY).endswith(N.dirty_suffix(DIRTY))


def test_cpu_pins_of_an_environment():
    assert N.cpu_pins({}) == []
    assert N.cpu_pins({"MKL_CBWR": "COMPATIBLE", "OPENBLAS_CORETYPE": " "}) == ["env.MKL_CBWR=COMPATIBLE"]


def test_channels_has_its_own_epoch_over_everything_it_runs():
    """`mepd channels`: its searches, TS optimizations, IRCs, conformer minimizations and mapping; a path search
    does not depend on how channels sorts its results."""
    used = N.methods_of("channels")
    assert {"channels", "msmep", "fsm_ts", "ts_search", "irc", "minimize", "frequencies", "interpolation",
            "energies"} <= set(used)
    assert "channels" not in N.methods_of("msmep")
    assert f"channels={N.EPOCHS['channels']}" in N.numerics_epoch("channels", code=CLEAN)
