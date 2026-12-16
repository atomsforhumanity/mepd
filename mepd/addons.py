"""Add-ons: the optional parts a plain `pip install mepd` leaves out.

The default install runs `mepd channels`, the quickstarts and the g-xTB/GFN2-xTB
levels. A feature that needs an add-on imports its packages only when it runs,
so a missing add-on surfaces as an ImportError there; `missing_addon` turns it
into the one line that says what to install.
"""
from __future__ import annotations

from typing import Optional

# name -> (what it adds, top-level modules it provides)
ADDONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "web": ("the browser app, mepd web (FastAPI)",
            ("fastapi", "starlette", "uvicorn", "multipart", "python_multipart", "markdown")),
    "retro": ("template retrosynthesis, mepd retro (rdchiral, ONNX Runtime)", ("rdchiral", "onnxruntime")),
    "sella": ("Sella, for TS searches and IRCs through ASE (with JAX, about 300 MB)", ("sella", "jax", "jaxlib")),
    "ml": ("machine-learned potentials and ReactionT5 retrosynthesis (PyTorch, about 3 GB)",
           ("torch", "fairchem", "aimnet", "torchani", "e3nn", "torchtnt", "transformers", "tokenizers")),
    "qmmm": ("QM/MM with OpenMM, protein docking and protein preparation",
             ("openmm", "vina", "pdbfixer")),
    "viz": ("plots and 3D views in notebooks", ("IPython", "py3Dmol")),
}


def addon_for_module(module: Optional[str]) -> Optional[str]:
    """The add-on that provides `module` (a dotted name), or None."""
    root = (module or "").split(".")[0]
    for name, (_, modules) in ADDONS.items():
        if root in modules:
            return name
    return None


def installed(module: str) -> bool:
    """Whether `module` can be imported, without importing it (one already imported counts)."""
    import importlib.util
    import sys

    if module in sys.modules:
        return True
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return True     # importable enough to have been looked at: let the import itself decide


# Model families the `ml` add-on installs, and the module each one imports.
_ML_FAMILY_PACKAGES = {"aimnet2": "aimnet", "ani": "torchani", "fairchem": "fairchem"}


def require_engine_addon(engine_name: str, kwds: Optional[dict] = None) -> None:
    """Before an engine is made: raise ModuleNotFoundError naming the module when the
    engine needs the `ml` add-on and it is missing, so a command stops before any
    calculation with the add-on message, instead of failing per structure or per search."""
    kwds = dict(kwds or {})
    package = None
    if engine_name == "fairchem":
        package = "fairchem"
    elif engine_name == "mlip" and kwds.get("calculator") is None:
        from mepd.engines.mlip import MODELS     # a table; imports no model package

        spec = MODELS.get(kwds.get("model")) if kwds.get("model") else None
        package = _ML_FAMILY_PACKAGES.get(kwds.get("family") or (spec.family if spec else None))
    if package and not installed(package):
        raise ModuleNotFoundError(f"{engine_name} engine ({kwds.get('model') or package}) needs {package}: "
                                  f"{install_hint('ml')}", name=package)


# Until mepd is on PyPI a by-name `pip install mepd` would fetch whatever holds the name there, so
# every install command mepd prints comes from pip_install(). Set True in the release that publishes.
ON_PYPI = True
GIT_URL = "git+https://github.com/atomsforhumanity/mepd.git"


def pip_install(addon: Optional[str] = None) -> str:
    """The pip command that installs mepd (with `addon`)."""
    target = f"mepd[{addon}]" if addon else "mepd"
    return f'pip install "{target}"' if ON_PYPI else f'pip install "{target} @ {GIT_URL}"'


def install_hint(addon: str) -> str:
    return f"{pip_install(addon)}  (in a clone of the repository: uv sync)"


def missing_addon(exc: BaseException) -> Optional[str]:
    """One line naming the add-on and how to install it, when `exc` (or what it was
    raised from) is a missing module an add-on provides; None otherwise."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ModuleNotFoundError):
            addon = addon_for_module(exc.name)
            if addon:
                return f"This needs the {addon} add-on, {ADDONS[addon][0]}: {install_hint(addon)}"
        exc = exc.__cause__ or exc.__context__
    return None
