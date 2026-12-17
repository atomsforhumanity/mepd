"""[path_min_inputs] gsm_backend = "rust": the Rust port of molecularGSM (package mepd_gsm) in place of the binary.
The end-to-end runs need mepd_gsm installed (built from rust/gsm) and are skipped without it."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from mepd.pathminimizers import gsm_rust
from mepd.pathminimizers.segsm import MAX_DRIVE, isomers_text


def test_backend_defaults_to_the_binary_and_reads_rust():
    assert gsm_rust.backend(SimpleNamespace()) == "molecularGSM"
    assert gsm_rust.backend(SimpleNamespace(gsm_backend=None)) == "molecularGSM"
    assert gsm_rust.backend(SimpleNamespace(gsm_backend="molecularGSM")) == "molecularGSM"
    assert gsm_rust.backend(SimpleNamespace(gsm_backend="Rust")) == "rust"
    with pytest.raises(ValueError):
        gsm_rust.backend(SimpleNamespace(gsm_backend="fortran"))


def test_default_profiles_keep_molecularGSM():
    from mepd import inputs

    src = open(inputs.__file__).read()
    assert '"gsm_backend": "molecularGSM"' in src


def test_rust_isomers_file_has_no_drive_limit():
    pairs = [(0, k) for k in range(1, MAX_DRIVE + 3)]
    with pytest.raises(ValueError):
        isomers_text({"add": pairs})
    text = isomers_text({"add": pairs, "break": pairs}, max_drive=None)
    assert text.count("ADD") == MAX_DRIVE + 2 and text.count("BREAK") == MAX_DRIVE + 2


def test_files_from_workdir_reads_what_molecularGSM_reads(tmp_path):
    (tmp_path / "scratch").mkdir()
    (tmp_path / "inpfileq").write_text("# FSM/GSM/SSM inpfileq\n")
    (tmp_path / "scratch" / "initial0000.xyz").write_text("1\n\nH 0 0 0\n")
    (tmp_path / "unrelated.txt").write_text("x")
    files = gsm_rust.files_from_workdir(tmp_path)
    assert set(files) == {"inpfileq", "scratch/initial0000.xyz"}


@pytest.mark.skipif(not gsm_rust.available(), reason="mepd_gsm (rust/gsm) is not installed")
@pytest.mark.parametrize("method", ["GSM", "SE-GSM"])
def test_channels_run_through_rust_without_the_binary(tmp_path, method):
    """HCN -> HNC with `mepd channels`, the gsm binary hidden: one channel through the Rust GSM."""
    profile = tmp_path / "p.toml"
    profile.write_text(f'path_min_method = "{method}"\n\n[path_min_inputs]\ngsm_backend = "rust"\n')
    env = dict(os.environ, GSM_EXECUTABLE=str(tmp_path / "no-gsm-here"))
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-c", "from mepd.cli import app; app()", "channels", "C#N", "[C-]#[NH+]", "--n-conformers", "1",
                        "-i", str(profile), "-o", str(out)], env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["channels"], summary
