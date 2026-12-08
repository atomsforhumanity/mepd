"""The request and response folders exchanged with a generative model (schema `mepd.generate/1`).

request.json
    schema, task, pieces[], objective, constraints, n, seed, level
    piece: {id, kind, role, ...}; kinds:
      structure  file (xyz, Angstrom), charge, multiplicity, smiles (None when not perceived), energy_kcal
      pair       start, end (structure ids, one atom order), mapped (bool)
      ts         structure (id), ends [ids of its IRC ends], barrier_kcal, route, route_kind, connects
      path       file (multi-frame xyz), n_frames, energies_kcal[], highest (frame index), step (ts piece id)
      network    species [ids], steps [{reactants, products, ts, barrier_kcal}], conditions {}
      atoms      of (piece id), indices[]
response.json
    schema, model {name, version}, seed, answers[]
    answer: {kind, file, score, info}; kinds: ts_guess, path, product, conformer, molecule
Energies are kcal/mol above the request's zero (`level.zero`), the lowest reactant given.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "mepd.generate/1"

# task -> (piece kinds a request must hold, answer kind a model returns)
TASKS: dict[str, tuple[tuple[str, ...], str]] = {
    "ts": (("pair",), "ts_guess"),
    "path": (("pair",), "path"),
    "products": (("structure",), "product"),
    "conformers": (("structure",), "conformer"),
    "molecule": (("ts",), "molecule"),
    "network-target": (("network",), "molecule"),
}
ANSWER_KINDS = ("ts_guess", "path", "product", "conformer", "molecule")


@dataclass
class Piece:
    id: str
    kind: str
    role: str = ""
    data: dict = field(default_factory=dict)   # the kind's own fields (module docstring)
    node: Any = None                           # structure pieces: the StructureNode (not written to json)

    def to_json(self) -> dict:
        return {"id": self.id, "kind": self.kind, "role": self.role, **self.data}


@dataclass
class Request:
    task: str
    pieces: list[Piece]
    objective: dict = field(default_factory=dict)
    constraints: dict = field(default_factory=dict)
    n: int = 1
    seed: int = 0
    level: dict = field(default_factory=dict)
    folder: Path | None = None

    def piece(self, pid: str) -> Piece:
        for p in self.pieces:
            if p.id == pid:
                return p
        raise KeyError(f"no piece '{pid}' in the request")

    def of_kind(self, kind: str) -> list[Piece]:
        return [p for p in self.pieces if p.kind == kind]

    def kinds(self) -> set[str]:
        return {p.kind for p in self.pieces}

    def problem(self) -> str | None:
        """Why this request cannot be sent (None when it can)."""
        if self.task not in TASKS:
            return f"unknown task '{self.task}' (known: {', '.join(TASKS)})"
        missing = [k for k in TASKS[self.task][0] if k not in self.kinds()]
        return f"task '{self.task}' needs a {' and a '.join(missing)} piece" if missing else None


@dataclass
class Answer:
    kind: str
    file: str = ""
    score: float | None = None
    info: dict = field(default_factory=dict)


@dataclass
class Response:
    model: dict
    answers: list[Answer]
    seed: int = 0
    folder: Path | None = None


def _smiles(node) -> str | None:
    """The whole structure's SMILES by the perception mepd's results use (None when it fails; never a guess)."""
    try:
        from mepd.web.chem import perceive_smiles

        return perceive_smiles(node.structure)
    except Exception:
        return None


def structure_piece(pid: str, node, role: str, energy_kcal: float | None = None) -> Piece:
    s = node.structure
    return Piece(pid, "structure", role, {"file": f"{pid}.xyz", "charge": int(s.charge),
                                          "multiplicity": int(s.multiplicity), "n_atoms": len(s.symbols),
                                          "smiles": None if role == "ts" else _smiles(node),   # a TS has no bond perception
                                          "energy_kcal": energy_kcal}, node=node)


def pair_request(start, end, *, task: str = "ts", n: int = 1, seed: int = 0, mapped: bool = True,
                 level: dict | None = None) -> Request:
    """A request about a reactant/product pair in one atom order (`mapped` False: the order is not a mapping)."""
    if list(start.structure.symbols) != list(end.structure.symbols):
        raise ValueError("The pair must list the same atoms in the same order (map them first).")
    pieces = [structure_piece("start", start, "reactant"), structure_piece("end", end, "product"),
              Piece("pair", "pair", "", {"start": "start", "end": "end", "mapped": bool(mapped)})]
    return Request(task=task, pieces=pieces, n=int(n), seed=int(seed), level=dict(level or {}))


def _energy(node) -> float | None:
    try:
        return float(node.energy)
    except Exception:
        return None


def channels_request(folder: str | Path, *, task: str = "molecule", routes: str = "lowest",
                     objective: dict | None = None, n: int = 1, seed: int = 0) -> Request:
    """A request about what a channel search found (`mepd channels` output folder).

    `routes`: "lowest" (the route whose highest TS is lowest) or "all" (every route from start to end). Pieces: the
    lowest start and end conformers and their pair; per step a `ts` piece (its TS, its two IRC ends, its barrier)
    and a `path` piece (the IRC's frames and energies). Energies are kcal/mol above the lowest start conformer
    (`level.zero`). The default objective asks to lower the barrier of the route's highest step.
    """
    from mepd.channel_search import read_channels
    from mepd.units import HARTREE_TO_KCAL

    res = read_channels(folder)
    chosen = res.routes if routes == "all" else [r for r in [res.lowest()] if r is not None]
    if routes not in ("all", "lowest"):
        raise ValueError(f"routes must be 'lowest' or 'all', not {routes!r}")
    if not chosen:
        raise ValueError(f"{folder}: the channel search found no route from start to end.")
    low = lambda pool: min(pool, key=lambda x: _energy(x) if _energy(x) is not None else float("inf"))  # noqa: E731
    if not res.start_conformers or not res.end_conformers:
        raise ValueError(f"{folder}: no conformers/start.xyz and end.xyz to take the ends from.")
    start, end = low(res.start_conformers), low(res.end_conformers)
    zero = _energy(start)
    rel = lambda nd: (None if zero is None or _energy(nd) is None  # noqa: E731
                      else round((_energy(nd) - zero) * HARTREE_TO_KCAL, 2))
    pieces = [structure_piece("start", start, "reactant", rel(start)), structure_piece("end", end, "product", rel(end)),
              Piece("pair", "pair", "", {"start": "start", "end": "end",
                                         "mapped": list(start.structure.symbols) == list(end.structure.symbols)})]
    highest = None
    for i, route in enumerate(chosen):
        for j, step in enumerate(route.steps):
            sid = f"r{i}s{j}"
            ts = structure_piece(f"{sid}_ts", step.ts, "ts", rel(step.ts))
            pieces.append(ts)
            ends = []
            if step.irc is not None:
                for side, nd in zip("ab", step.irc.ends):
                    pieces.append(structure_piece(f"{sid}_end_{side}", nd, "intermediate", rel(nd)))
                    ends.append(f"{sid}_end_{side}")
                frames = step.irc.nodes
                e = [rel(x) for x in frames]
                path_file = f"{sid}_irc.xyz"
                known = [x for x in e if x is not None]
                pieces.append(Piece(f"{sid}_path", "path", "irc", {
                    "file": path_file, "n_frames": len(frames), "energies_kcal": e,
                    "highest": e.index(max(known)) if known else None, "step": sid}, node=frames))
            pieces.append(Piece(sid, "ts", "", {"structure": f"{sid}_ts", "ends": ends, "barrier_kcal": rel(step.ts),
                                                "route": i, "route_kind": route.kind, "connects": step.connects}))
            if i == 0 and rel(step.ts) is not None and (highest is None or rel(step.ts) > highest[1]):
                highest = (sid, rel(step.ts))
    if objective is None and highest is not None:
        objective = {"kind": "lower_barrier", "step": highest[0], "baseline_kcal": highest[1]}
    return Request(task=task, pieces=pieces, objective=dict(objective or {}), n=int(n), seed=int(seed),
                   level={"zero": "lowest start conformer", "source": str(folder),
                          "method": (res.stats or {}).get("engine") or None})


def write_request(request: Request, folder: str | Path) -> Path:
    """Write the request folder; returns it."""
    from mepd.structures import write_xyz

    problem = request.problem()
    if problem:
        raise ValueError(problem)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for p in request.of_kind("structure"):
        write_xyz(folder / p.data["file"], p.node)
    for p in request.of_kind("path"):
        if p.node is not None:
            write_xyz(folder / p.data["file"], p.node)
    doc = {"schema": SCHEMA, "task": request.task, "pieces": [p.to_json() for p in request.pieces],
           "objective": request.objective, "constraints": request.constraints, "n": request.n, "seed": request.seed,
           "level": request.level}
    (folder / "request.json").write_text(json.dumps(doc, indent=1))
    request.folder = folder
    return folder


def read_request(folder: str | Path) -> Request:
    from mepd.structures import load

    folder = Path(folder)
    doc = json.loads((folder / "request.json").read_text())
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{folder}: schema {doc.get('schema')!r}, this mepd reads {SCHEMA}")
    pieces = []
    for d in doc["pieces"]:
        d = dict(d)
        p = Piece(d.pop("id"), d.pop("kind"), d.pop("role", ""), d)
        if p.kind == "structure":
            p.node = load(folder / p.data["file"], charge=p.data.get("charge"),
                          multiplicity=p.data.get("multiplicity"))
        pieces.append(p)
    return Request(doc["task"], pieces, doc.get("objective") or {}, doc.get("constraints") or {},
                   int(doc.get("n", 1)), int(doc.get("seed", 0)), doc.get("level") or {}, folder)


def write_response(response: Response, folder: str | Path) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    doc = {"schema": SCHEMA, "model": response.model, "seed": response.seed,
           "answers": [asdict(a) for a in response.answers]}
    (folder / "response.json").write_text(json.dumps(doc, indent=1))
    response.folder = folder
    return folder


def read_response(folder: str | Path) -> Response:
    folder = Path(folder)
    fp = folder / "response.json"
    if not fp.exists():
        raise FileNotFoundError(f"The model wrote no response.json in {folder}.")
    doc = json.loads(fp.read_text())
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{fp}: schema {doc.get('schema')!r}, this mepd reads {SCHEMA}")
    answers = []
    for a in doc.get("answers") or []:
        if a.get("kind") not in ANSWER_KINDS:
            raise ValueError(f"{fp}: answer kind {a.get('kind')!r} (known: {', '.join(ANSWER_KINDS)})")
        f = a.get("file") or ""
        if f and not (folder / f).resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"{fp}: an answer names a file outside the response folder: {f}")
        if f and not (folder / f).exists():
            raise ValueError(f"{fp}: an answer names a file that is not there: {f}")
        answers.append(Answer(a["kind"], f, a.get("score"), a.get("info") or {}))
    return Response(doc.get("model") or {}, answers, int(doc.get("seed", 0)), folder)
