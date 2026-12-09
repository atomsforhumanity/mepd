"""Add-ons: the optional parts a plain `pip install mepd` leaves out.

The default install runs the quickstarts, `mepd web` and the g-xTB/GFN2-xTB
levels. A feature that needs an add-on imports its packages only when it runs,
so a missing add-on surfaces as an ImportError there; `missing_addon` turns it
into the one line that says what to install.
"""
from __future__ import annotations

from typing import Optional

# name -> (what it adds, top-level modules it provides)
ADDONS: dict[str, tuple[str, tuple[str, ...]]] = {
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


def install_hint(addon: str) -> str:
    return f'pip install "mepd[{addon}]"  (in a clone of the repository: uv sync)'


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
