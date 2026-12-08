"""Generative models mepd can call: the built-in ones, and the user's (one .toml file per model).

A model file (in `$XDG_CONFIG_HOME/mepd/generators/`, or given by path):

    name = "my-ts-model"
    label = "My TS model"
    summary = "TS guesses from a mapped pair"
    tasks = ["ts"]
    reads = ["xyz"]                       # "xyz", "smiles"; add "atom-map" when the pair's order must be a mapping
    command = ["/path/to/env/bin/python", "/path/to/infer.py", "{request}", "{response}"]
    license = "MIT"
    references = ["Author et al., Journal 2025, doi:..."]
    gpu = false
    max_atoms = 100

`command` runs outside mepd's environment, in the model's own. It reads the request folder and writes
response.json and its answer files into the response folder (mepd.generative.bundle has both formats). Instead of
`command`, `function = "pkg.mod:func"` names a function `func(request, folder, **options) -> Response` that runs
inside mepd's environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from mepd.generative.bundle import TASKS, Request


@dataclass(frozen=True)
class Model:
    name: str
    label: str = ""
    summary: str = ""
    tasks: tuple[str, ...] = ()
    reads: tuple[str, ...] = ("xyz",)
    command: tuple[str, ...] = ()
    function: str | Callable | None = None
    license: str = ""
    references: tuple[str, ...] = ()
    install: str = ""
    gpu: bool = False
    max_atoms: int | None = None
    max_n: int | None = None
    needs_engine: bool = False          # an in-process model that computes energies with mepd's engine
    options: dict = field(default_factory=dict)
    source: str = "built-in"

    def problem(self, request: Request) -> str | None:
        """Why this model cannot answer `request` (None when it can)."""
        if request.task not in self.tasks:
            return f"answers {', '.join(self.tasks) or 'no task'}, not '{request.task}'"
        missing = [k for k in TASKS[request.task][0] if k not in request.kinds()]
        if missing:
            return f"needs a {' and a '.join(missing)} piece"
        if "atom-map" in self.reads and any(not p.data.get("mapped") for p in request.of_kind("pair")):
            return "needs an atom-mapped pair"
        if "smiles" in self.reads and "xyz" not in self.reads and any(
                not p.data.get("smiles") for p in request.of_kind("structure")):
            return "reads SMILES, and one structure has none"
        if self.max_atoms is not None:
            big = max((p.data.get("n_atoms") or 0 for p in request.of_kind("structure")), default=0)
            if big > self.max_atoms:
                return f"takes up to {self.max_atoms} atoms ({big} here)"
        return None


def _geodesic_ts(request: Request, folder: Path, *, engine=None, nimages: int = 15, **_) -> "Response":  # noqa: F821
    """mepd's own guess, the baseline a model is compared with: the highest frame of a geodesic interpolation
    between the pair (Zhu, Thompson and Martinez, 2019). One answer, whatever `n`."""
    from mepd.compute import energies, interpolate
    from mepd.generative.bundle import Answer, Response
    from mepd.structures import write_xyz

    pair = request.of_kind("pair")[0]
    start, end = request.piece(pair.data["start"]).node, request.piece(pair.data["end"]).node
    chain = interpolate(start, end, nimages=nimages)
    if engine is None:
        raise ValueError("The geodesic baseline needs an engine to find its highest frame.")
    e = energies(chain.nodes, engine)
    i = int(e.argmax())
    write_xyz(Path(folder) / "ts_0.xyz", chain.nodes[i])
    return Response({"name": "geodesic", "version": "mepd"},
                    [Answer("ts_guess", "ts_0.xyz", None, {"frame": i, "nimages": nimages})], request.seed)


MODELS: dict[str, Model] = {
    "geodesic": Model(
        name="geodesic", label="Geodesic baseline", tasks=("ts",), function=_geodesic_ts, needs_engine=True,
        summary="mepd's own TS guess: the highest frame of a geodesic interpolation between the pair.",
        license="mepd", max_n=1,
        references=("Zhu, Thompson and Martinez, J. Chem. Phys. 2019, 150, 164103, doi:10.1063/1.5090303",)),
}


def model_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "mepd" / "generators"


def load_model_file(path: str | Path) -> Model:
    import tomllib

    path = Path(path)
    d = tomllib.loads(path.read_text())
    if not d.get("name"):
        raise ValueError(f"{path}: a model file needs a name")
    if bool(d.get("command")) == bool(d.get("function")):
        raise ValueError(f"{path}: give either command or function")
    unknown = [t for t in d.get("tasks") or [] if t not in TASKS]
    if unknown or not d.get("tasks"):
        raise ValueError(f"{path}: tasks must be among {', '.join(TASKS)} (got {d.get('tasks')})")
    return Model(name=str(d["name"]), label=str(d.get("label") or d["name"]), summary=str(d.get("summary") or ""),
                 tasks=tuple(d["tasks"]), reads=tuple(d.get("reads") or ("xyz",)),
                 command=tuple(str(x) for x in d.get("command") or ()), function=d.get("function"),
                 license=str(d.get("license") or ""), references=tuple(d.get("references") or ()),
                 install=str(d.get("install") or ""), gpu=bool(d.get("gpu", False)), max_atoms=d.get("max_atoms"),
                 max_n=d.get("max_n"), options=dict(d.get("options") or {}), source=str(path))


def all_models() -> dict[str, Model]:
    """Built-in models and the user's model files (a file that cannot be read is skipped)."""
    out = dict(MODELS)
    d = model_dir()
    for fp in sorted(d.glob("*.toml")) if d.is_dir() else []:
        try:
            m = load_model_file(fp)
        except Exception:
            continue
        out.setdefault(m.name, m)
    return out


def get_model(name: str) -> Model:
    """A model by name, by model-file path, or as `pkg.mod:func` (taken as answering every task)."""
    known = all_models()
    if name in known:
        return known[name]
    if name.endswith(".toml") and Path(name).exists():
        return load_model_file(name)
    if ":" in name and not Path(name).exists():
        return Model(name=name, label=name, tasks=tuple(TASKS), function=name, source="import path")
    raise KeyError(f"No generative model '{name}' (known: {', '.join(known)}; or a model .toml, or pkg.mod:func).")


def models_for(request: Request) -> list[tuple[Model, str | None]]:
    """Every known model with why it cannot answer `request` (None when it can)."""
    return [(m, m.problem(request)) for m in all_models().values()]
