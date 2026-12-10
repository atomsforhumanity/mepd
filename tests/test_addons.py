"""A feature whose add-on is not installed says which add-on to install, in one line."""
import pytest

from mepd import cli
from mepd.addons import pip_install, ADDONS, addon_for_module, missing_addon


def _missing(name):
    return ModuleNotFoundError(f"No module named '{name}'", name=name)


@pytest.mark.parametrize("module, addon", [
    ("torch", "ml"), ("torch.nn", "ml"), ("fairchem.core", "ml"), ("transformers", "ml"),
    ("openmm", "qmmm"), ("openmm.app", "qmmm"), ("vina", "qmmm"), ("pdbfixer", "qmmm"),
    ("IPython", "viz"), ("numpy", None), ("orb_models", None), (None, None),
])
def test_addon_for_module(module, addon):
    assert addon_for_module(module) == addon


def test_missing_module_names_the_addon_and_the_command():
    line = missing_addon(_missing("openmm"))
    assert line is not None and "qmmm add-on" in line and pip_install("qmmm") in line


def test_install_commands_use_the_git_form_until_mepd_is_on_pypi(monkeypatch):
    import mepd.addons as addons

    monkeypatch.setattr(addons, "ON_PYPI", False)
    assert addons.pip_install("ml") == 'pip install "mepd[ml] @ git+https://github.com/atomsforhumanity/mepd.git"'
    monkeypatch.setattr(addons, "ON_PYPI", True)
    assert addons.pip_install("ml") == 'pip install "mepd[ml]"' and addons.pip_install() == 'pip install "mepd"'


def test_hint_raised_from_the_missing_module_is_followed():
    # engines/mlip.py and engines/qmmm.py re-raise with their own hint, `from` the original.
    try:
        try:
            raise _missing("torch")
        except ImportError as exc:
            raise ImportError("MLIP model 'uma-s-1' needs a package that is not installed") from exc
    except ImportError as exc:
        line = missing_addon(exc)
    assert line is not None and 'mepd[ml]' in line


def test_other_import_errors_are_left_alone():
    assert missing_addon(_missing("orb_models")) is None      # Orb lives in its own environment
    assert missing_addon(ImportError("cannot import name 'x' from 'mepd.foo'")) is None


def test_every_addon_is_an_extra():
    import tomllib
    from pathlib import Path

    extras = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert set(ADDONS) <= set(extras)


def test_cli_prints_one_line_and_exits_2(monkeypatch, capsys):
    @cli.app.command("_addon_probe", hidden=True)
    def _probe():
        raise _missing("vina")

    try:
        with pytest.raises(SystemExit) as stop:
            cli.app(args=["_addon_probe"])
    finally:
        cli.app.registered_commands = [c for c in cli.app.registered_commands if c.name != "_addon_probe"]
    assert stop.value.code == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and err[0].startswith("Error: This needs the qmmm add-on")


def test_protein_workflow_check_names_the_qmmm_addon(monkeypatch):
    import importlib.util

    from mepd import qmmm_protein

    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None)
    with pytest.raises(ImportError) as err:
        qmmm_protein._need("pdbfixer")
    assert "mepd[qmmm]" in missing_addon(err.value)


def test_reactiont5_without_its_packages_names_the_ml_addon(monkeypatch):
    import importlib.util

    from mepd.retro import proposers

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name in ("transformers", "torch") else real(name, *a, **k))
    with pytest.raises(ModuleNotFoundError) as err:
        proposers.make("reactiont5")
    assert "mepd[ml]" in missing_addon(err.value)


@pytest.mark.parametrize("engine, kwds, package", [
    ("mlip", {"model": "aimnet2"}, "aimnet"),
    ("mlip", {"model": "ani-2x"}, "torchani"),
    ("mlip", {"model": "uma-s-1p2p1"}, "fairchem"),
    ("fairchem", {}, "fairchem"),
])
def test_ml_engines_without_the_addon_stop_before_any_calculation(monkeypatch, engine, kwds, package):
    import importlib.util
    import sys

    from mepd.addons import require_engine_addon

    real = importlib.util.find_spec
    monkeypatch.delitem(sys.modules, package, raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == package else real(name, *a, **k))
    with pytest.raises(ModuleNotFoundError) as err:
        require_engine_addon(engine, kwds)
    assert "mepd[ml]" in missing_addon(err.value)


def test_ml_engines_with_the_addon_or_outside_it_pass():
    from mepd.addons import require_engine_addon

    require_engine_addon("mlip", {"model": "aimnet2"})          # installed in this environment
    require_engine_addon("mlip", {"model": "orb-v3-direct-omol"})   # its own environment, not the add-on
    require_engine_addon("gxtb", {})
