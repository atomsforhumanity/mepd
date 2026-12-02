"""The paper's species test never turns the machine's errors into a verdict. RXN_0000095003 was filed "undecided"
when /tmp filled up during the strict screen (OSError [Errno 122] Disk quota exceeded inside the convention's class,
which cls_of read as "U"). A chemistry failure still gives "U"; an OSError propagates."""
import errno

import pytest

pytest.importorskip("rdkit")

from mepd import species_paper  # noqa: E402


def test_a_full_disk_is_not_a_class(monkeypatch):
    def full(*args, **kwargs):
        raise OSError(errno.EDQUOT, "Disk quota exceeded")

    monkeypatch.setattr(species_paper, "classify", full)
    with pytest.raises(OSError):
        species_paper.cls_of(None, None, "")


def test_a_chemistry_failure_is_still_undecided(monkeypatch):
    def fails(*args, **kwargs):
        raise ValueError("cannot assign bond orders")

    monkeypatch.setattr(species_paper, "classify", fails)
    assert species_paper.cls_of(None, None, "") == "U"


def test_perception_failure_inside_classify(monkeypatch):
    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(species_paper, "perceive", full)
    with pytest.raises(OSError):
        species_paper.classify(None, None, "")

    def fails(*args, **kwargs):
        raise RuntimeError("sanitization failed")

    monkeypatch.setattr(species_paper, "perceive", fails)
    out = species_paper.classify(None, None, "")
    assert out["cls"] == "U" and out["note"].startswith("perception failed")
