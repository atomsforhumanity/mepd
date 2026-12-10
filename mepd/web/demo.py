"""Public demo mode (`mepd web DEMO_ROOT --demo`).

Anyone with the shared password can use the server, so everything that
would hand them the machine is switched off or capped here, server-side:

* no filesystem paths from the browser (no "open existing output", no
  opening sessions by path) -- visitors only ever touch their own workspace
  under DEMO_ROOT/visitors/<visitor>/;
* compute profiles are the admin's (DEMO_ROOT/profiles/*.toml), copied into
  each visitor workspace and read-only: a profile can name executables and
  read files, so visitors cannot write or validate one;
* size/quantity caps (atoms, structures, sessions, jobs) and caps on the
  expensive knobs of each operation, a run-time limit per job, the
  interactive reactors' time, and a profile's parallelism and memory -- all
  only while `limit_compute` is on (off since 2026-11-10: the demo's use did
  not justify capping its compute);
* a concurrency limit across all visitors (global_slot_free): work queues,
  it is never refused.

Run it inside the container described in deploy/demo/ for a second wall.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Mapping, Optional

from mepd.web.workspace import WorkspaceError


@dataclass
class DemoPolicy:
    # Off: none of the compute limits below apply (sizes, counts, operation caps, run times, reactor time,
    # profile parallelism and memory). What may run at all and the blocks on paths, programs, URLs and
    # credentials always apply. Flip to True to restore every limit.
    limit_compute: bool = False
    max_atoms: int = 40
    max_structures: int = 60
    max_sessions: int = 5
    max_active_jobs: int = 2           # queued + running, per visitor
    max_jobs: int = 60                 # kept in a workspace, per visitor session
    max_upload_bytes: int = 1_000_000
    max_smiles_length: int = 300
    job_timeout_s: float = 30 * 60
    # A VRI search computes a Hessian at many IRC points: typically 10-25
    # minutes with 3 workers, up to ~40 with the demo's 2.
    op_timeout_s: dict = field(default_factory=lambda: {"vri": 75 * 60, "vri-check": 45 * 60})
    global_concurrency: int = 4        # running jobs across all visitors
    # op -> field -> max allowed value (inclusive). Booleans listed here are
    # forced off (False is the only allowed value).
    caps: dict = field(default_factory=lambda: {
        "channels": {"workers": 2, "pairs_per_mechanism": 3, "n_conformers": 15, "n_embed": 100,
                     "max_pairs": 30, "crest_timeout": 900},
        "ts": {"parallel_workers": 2, "network_max_followups": 5},
        "hessian-sample": {"max_candidates": 60, "maxiter": 500},
        "hessian-global": {"max_rounds": 5, "max_candidates": 40, "maxiter": 500},
        "network-splits": {"max_pairs": 10},
        "vri": {"workers": 2, "trajectories": 50},
        "vri-check": {"workers": 2, "trajectories": 50},
        "vri-surface": {"workers": 2, "grid": 13},
        "graph-enumeration": {"rounds": 3, "max_products": 30, "n_break": 2, "n_form": 2, "max_pairs": 10,
                              "workers": 2, "maxiter": 500},
        "nanoreactor": {"time_ps": 10.0, "max_connect": 5, "workers": 2, "instances": 3},
        "network-mixture": {"workers": 4, "seed_workers": 2, "copies": 2, "generations": 2, "seed_minutes": 15.0},
        "nanoreactor-more": {"more_ps": 10.0},
        "orbitals": {"frames": 41, "threads": 2, "window": 8},
        # conformers: not capped. A TS's (--ts) is CREST plus one TS optimization per kept
        # conformer, at most max_atoms atoms, so job_timeout_s bounds it.
        # (a complex's atoms are capped by max_atoms, like any structure: /api/complexes)
        "complex": {"keep": 3},
        # SE-GSM: strings run in molecularGSM, one core each; a demo-sized pair with one conformer per end
        # takes minutes, job_timeout_s bounds the rest.
        "segsm": {"workers": 2, "n_conformers": 2},
        # A 6 A shell around a demo-sized molecule: a few hundred solvent atoms.
        "qmmm-build": {"shell": 6.0, "active_radius": 6.0},
        "qmmm-reaction": {"shell": 6.0, "active_radius": 6.0},
        # A few seconds of one CPU at these values.
        "retrosynthesis": {"iterations": 100, "time_limit": 60, "max_depth": 6, "routes": 5, "width": 10,
                           "workers": 2},
    })
    # op -> field -> the only values allowed (text and choice fields). A
    # method (family card) fixing a value outside them is shown unavailable.
    allowed_values: dict = field(default_factory=lambda: {
        # Only the interactive reactor's Stop & analyze reads a trajectory (it
        # submits directly); a visitor's own nanoreactor job runs its MD.
        "nanoreactor": {"trajectory": ("",), "trajectory_start": ("",)},
        "retrosynthesis": {
            # local-llm calls a URL the visitor picks; the others say themselves
            # when their models are not set up here (the image has them all).
            "method": ("templates", "reactiont5", "aizynthfinder"),
            "stock_file": ("",),                 # a file path on the server
            "llm_url": ("http://localhost:11434/v1",),
        },
    })
    # Interactive reactors (mepd.web.sandbox): each holds a CPU while it runs.
    sandbox: dict = field(default_factory=lambda: {"total": 2, "per_owner": 1, "idle_s": 180.0,
                                                   "max_s": 15 * 60.0})
    # QM/MM systems (mepd.web.qmmm.check_limits): the QM region is capped
    # like any structure (max_atoms), the whole system by max_atoms here.
    qmmm: dict = field(default_factory=lambda: {"max_atoms": 800, "max_active_radius": 6.0})
    # Operations visitors may run at all.
    allowed_ops: tuple = ("ts", "channels", "tsopt", "hessian-sample", "hessian-global", "optimize",
                          "network-splits", "vri", "vri-check", "vri-surface", "graph-enumeration", "nanoreactor",
                          "solvent", "complex", "retrosynthesis", "nanoreactor-more", "qmmm-build", "qmmm-reaction",
                          "qmmm-embed", "qmmm-inspect", "conformers", "substituents", "mechanochem",
                          "design-optimize", "design-tsopt", "channels-more", "qmmm-protein-sites",
                          "qmmm-protein-build", "variant-fast", "variant-reopt",
                          # a few optimizations of one reaction's ends (its own small subsystem)
                          "reaction-retry",
                          # ML TS guesses: only the server's installed model files can be named (the form's
                          # choice), never an import path; a demo with no models offers the geodesic baseline
                          "generate-ts",
                          # capped below: few workers, small combinations, two generations
                          "network-mixture",
                          # DFT single points along one path (linus, in process): capped below
                          "orbitals",
                          # single-ended GSM discovery (molecularGSM, the image's): capped below
                          "segsm")

    # Tables of numbers that MEPD_DEMO_<FIELD> may change, as JSON merged into
    # the defaults. (What may run at all -- ops, engines, allowed values,
    # forbidden keys -- is not settable from outside.)
    _ENV_TABLES = ("caps", "op_timeout_s", "profile_caps", "sandbox", "qmmm")

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> "DemoPolicy":
        """The defaults, overridden by MEPD_DEMO_<FIELD>:
          a number, e.g. MEPD_DEMO_GLOBAL_CONCURRENCY=64 (64 jobs at once);
          a table, as JSON merged into it, e.g.
            MEPD_DEMO_CAPS='{"channels": {"workers": 8}}'.
        Raises ValueError for anything else: a value that is not a positive
        number, a name the table does not have (a typo would otherwise be
        ignored), or a field that cannot be set from outside."""
        import json

        environ = os.environ if environ is None else environ
        policy = cls()

        def number(where, raw, kind):
            if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
                raise ValueError(f"{where}={raw!r} is not a number")
            try:
                value = kind(raw)
            except ValueError:
                raise ValueError(f"{where}={raw!r} is not {'an integer' if kind is int else 'a number'}") from None
            if value <= 0:
                raise ValueError(f"{where}={raw!r} must be positive")
            return value

        def merged(where, default: dict, given) -> dict:
            if not isinstance(given, dict):
                raise ValueError(f"{where} must be a JSON object")
            out = dict(default)
            for key, value in given.items():
                if key not in default:
                    raise ValueError(f"{where}: unknown {key!r} (known: {', '.join(map(str, default))})")
                if isinstance(default[key], dict):
                    out[key] = merged(f"{where}.{key}", default[key], value)
                else:
                    out[key] = number(f"{where}.{key}", value, type(default[key]))
            return out

        for f in fields(cls):
            name = f"MEPD_DEMO_{f.name.upper()}"
            if name not in environ:
                continue
            current = getattr(policy, f.name)
            if f.name in cls._ENV_TABLES:
                try:
                    given = json.loads(environ[name])
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{name} is not valid JSON ({exc})") from None
                setattr(policy, f.name, merged(name, current, given))
            elif type(current) in (int, float):
                setattr(policy, f.name, number(name, environ[name], type(current)))
            else:
                raise ValueError(f"{name}: {f.name} cannot be set from the environment")
        return policy

    def qmmm_limits(self) -> Optional[dict]:
        return {"max_qm": self.max_atoms, **self.qmmm} if self.limit_compute else None

    def atom_limit(self) -> Optional[int]:
        """Atoms per structure (None: no limit)."""
        return self.max_atoms if self.limit_compute else None

    def runtimes(self) -> tuple:
        """(seconds per job, per-operation overrides) for JobManager; (None, None): no limit."""
        return (self.job_timeout_s, self.op_timeout_s) if self.limit_compute else (None, None)

    def sandbox_limits(self) -> dict:
        """Interactive reactors: how many at once in all (always), and per visitor and for how long
        (only while compute is limited; an unwatched one still stops after idle_s, to free its CPU)."""
        if self.limit_compute:
            return self.sandbox
        total = int(self.sandbox.get("total", 2))
        return {"total": total, "per_owner": total, "idle_s": self.sandbox.get("idle_s", 180.0)}

    def public(self) -> dict:
        """What the UI shows (and uses to hide admin-only controls)."""
        d = asdict(self)
        d["allowed_ops"] = list(self.allowed_ops)
        return d

    def adapt_operation(self, desc: dict) -> dict:
        """An operation description as the demo serves it: not-allowed ops
        disabled, and capped fields defaulting to (and limited at) their cap,
        so a form submitted as-is never trips a limit."""
        desc = {**desc}
        if desc["key"] not in self.allowed_ops:
            desc.update(available=False, unavailable_reason="Not available in the demo.")
            return desc
        caps = self.caps.get(desc["key"], {}) if self.limit_compute else {}
        if caps and desc.get("schema"):
            schema = {**desc["schema"], "properties": {k: dict(v) for k, v in desc["schema"]["properties"].items()}}
            for name, cap in caps.items():
                prop = schema["properties"].get(name)
                if prop is None or isinstance(cap, bool):
                    continue
                prop["maximum"] = cap
                if isinstance(prop.get("default"), (int, float)) and prop["default"] > cap:
                    prop["default"] = cap
                prop["description"] = (prop.get("description") or "") + f" (demo limit: {cap})"
            desc["schema"] = schema
        allowed = self.allowed_values.get(desc["key"], {})
        if allowed and desc.get("schema"):
            schema = {**desc["schema"], "properties": {k: dict(v) for k, v in desc["schema"]["properties"].items()}}
            for name, values in allowed.items():
                prop = schema["properties"].get(name)
                if prop is None:
                    continue
                if prop.get("enum"):
                    prop["enum"] = [v for v in prop["enum"] if v in values]
                if prop.get("default") not in values:
                    prop["default"] = values[0]
            desc["schema"] = schema
        if allowed and desc.get("methods"):
            desc["methods"] = [m if all(m.get("fixed", {}).get(k, v[0]) in v for k, v in allowed.items())
                               else {**m, "available": False, "reason": "not available in the demo"}
                               for m in desc["methods"]]
        return desc

    # ------------------------------------------------------------ checks
    def check_op(self, op_key: str, params: Optional[dict]) -> None:
        if op_key not in self.allowed_ops:
            raise WorkspaceError(f"'{op_key}' is not available in the demo")
        for name, cap in (self.caps.get(op_key, {}) if self.limit_compute else {}).items():
            value = (params or {}).get(name)
            if value is None:
                continue
            if isinstance(cap, bool):
                if value and not cap:
                    raise WorkspaceError(f"{name} is disabled in the demo")
            elif isinstance(value, (int, float)) and value > cap:
                raise WorkspaceError(f"{name} = {value} is above the demo limit of {cap}")
        allowed = self.allowed_values.get(op_key, {})
        if allowed:   # unset fields run at their default: check that too
            from mepd.web.operations import OPERATIONS

            model = OPERATIONS[op_key].params_model if op_key in OPERATIONS else None
            defaults = {k: f.default for k, f in model.model_fields.items()} if model else {}
        for name, values in allowed.items():
            value = (params or {}).get(name, defaults.get(name))
            if value is not None and value not in values:
                raise WorkspaceError(f"{name} = {value!r} is not available in the demo")

    def check_capacity(self, jobs: list[dict]) -> None:
        if not self.limit_compute:
            return
        active = sum(1 for j in jobs if j["status"] in ("queued", "running"))
        if active >= self.max_active_jobs:
            raise WorkspaceError(f"the demo runs at most {self.max_active_jobs} of your calculations at a time; "
                                 "wait for one to finish or cancel it")
        if len(jobs) >= self.max_jobs:
            raise WorkspaceError(f"this demo session holds at most {self.max_jobs} calculations; delete some "
                                 "or start a new session")

    def check_structures(self, existing: int, new_atom_counts: list[int]) -> None:
        if not self.limit_compute:
            return
        if existing + len(new_atom_counts) > self.max_structures:
            raise WorkspaceError(f"the demo allows at most {self.max_structures} structures per session")
        big = [n for n in new_atom_counts if n > self.max_atoms]
        if big:
            raise WorkspaceError(f"the demo is limited to {self.max_atoms} atoms per structure (got {max(big)})")

    # ------------------------------------------------------------ visitors' own profiles
    max_profiles: int = 10              # a visitor's own, besides the built-in ones
    profile_engines: tuple = ("gxtb", "xtb", "mlip", "fairchem", "psi4")
    # Never in a visitor's profile: programs, import paths, model files and
    # other files on the server, credentials, debugging dumps.
    profile_forbidden_keys: tuple = (
        "executable", "checkpoint", "calculator", "calculator_kwds", "family", "model_path", "mlp_checkpoint",
        "file", "input_files", "prmtop", "pdb", "tcin", "debug_dump_dir", "debug_dump_inputs", "chemcloud_queue",
        "hf_token", "model_cache_dir", "model_repo", "keep_workdirs", "collect_files", "qmmm",
        "python",                       # psi4_engine_kwds.python: the interpreter it launches
        "command", "workdir")           # terachem_engine_kwds: the program it runs, where
    # Parallelism and size: no more than a visitor's share of the machine.
    # Psi4 asks for its memory as text ("4 GB"); one job must not take the machine.
    psi4_max_memory_gb: float = 16.0
    profile_caps: dict = field(default_factory=lambda: {
        "n_parallel": 2, "n_threads": 2, "node_threads": 2, "threads": 2, "workers": 2, "batch_size": 16,
        "nimages": 30, "nnodes": 30, "adaptive_max_images": 40, "min_images": 30})

    def check_profile(self, text: str) -> None:
        """A visitor's profile may use only the demo's engines and named
        models, no file or program on the server, and capped parallelism."""
        import tomllib

        from mepd.engines.mlip import MODELS, weights_available
        from mepd.inputs import DEFAULT_PATH_METHOD, _normalized_path_method
        from mepd.web.profile_form import FAIRCHEM_DEFAULTS, _mlip_missing

        def usable(model: str) -> bool:
            return model in MODELS and _mlip_missing(model) is None and weights_available(model)

        try:
            data = tomllib.loads(text or "")
        except tomllib.TOMLDecodeError as exc:
            raise WorkspaceError(f"not valid TOML: {exc}") from None

        def walk(node, where=""):
            if isinstance(node, dict):
                for key, value in node.items():
                    here = f"{where}.{key}" if where else key
                    if key in self.profile_forbidden_keys:
                        raise WorkspaceError(f"{here} is not available in the demo")
                    cap = self.profile_caps.get(key) if self.limit_compute else None
                    if cap is not None and isinstance(value, (int, float)) and not isinstance(value, bool) \
                            and (value > cap or value <= 0):
                        raise WorkspaceError(f"{here} = {value} is outside the demo's limit (1 to {cap})")
                    walk(value, here)
            elif isinstance(node, list):
                for value in node:
                    walk(value, where)
            elif isinstance(node, str) and ("/" in node or "\\" in node or node.startswith("~")):
                raise WorkspaceError(f"{where}: paths on the server are not available in the demo")

        walk(data)
        engine = str(data.get("engine_name") or "gxtb").lower()
        if engine not in self.profile_engines:
            raise WorkspaceError(f"engine {engine!r} is not available in the demo "
                                 f"(use {', '.join(self.profile_engines)})")
        if engine == "psi4":
            memory = str((data.get("psi4_engine_kwds") or {}).get("memory") or "4 GB")
            m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(mb|mib|gb|gib|tb|tib)\s*", memory.lower())
            if m is None:
                raise WorkspaceError(f"psi4_engine_kwds.memory = {memory!r}: give it as e.g. \"4 GB\"")
            gb = float(m.group(1)) * {"mb": 1e-3, "mib": 1e-3, "gb": 1, "gib": 1, "tb": 1e3, "tib": 1e3}[m.group(2)]
            if self.limit_compute and gb > self.psi4_max_memory_gb:
                raise WorkspaceError(f"psi4_engine_kwds.memory = {memory!r} is above the demo's limit "
                                     f"({self.psi4_max_memory_gb:g} GB)")
        if _normalized_path_method(data.get("path_min_method") or DEFAULT_PATH_METHOD) == "NEB-DLF":
            raise WorkspaceError("DL-FIND NEB (TeraChem) is not available in the demo")
        models = [((data.get("mlip_engine_kwds") or {}).get("model"), "mlip_engine_kwds.model")] if engine == "mlip" else []
        if engine == "fairchem":   # the same models by FAIR-Chem's own engine; blank = its default
            models.append(((data.get("fairchem_engine_kwds") or {}).get("model") or FAIRCHEM_DEFAULTS["model"],
                           "fairchem_engine_kwds.model"))
        models.append(((data.get("path_min_inputs") or {}).get("mlp_model"), "path_min_inputs.mlp_model"))
        for name, where in models:
            if engine == "mlip" and where.startswith("mlip") and not name:
                raise WorkspaceError("pick a model (mlip_engine_kwds.model)")
            # Only models that run here: installed (Orb and MACE can't share an env
            # with fairchem), and, if gated (UMA, eSEN), with their weights already
            # here (e.g. baked into the image) -- then they run like any other.
            if name and not usable(name):
                usable_names = ", ".join(n for n in MODELS if usable(n))
                raise WorkspaceError(f"{where} = {name!r}: the demo runs only these models: {usable_names}")

    def check_text(self, text: str) -> None:
        if len(text.encode()) > self.max_upload_bytes:
            raise WorkspaceError("input too large for the demo")
        if not text.lstrip()[:1].isdigit():  # SMILES lines, not xyz
            for line in text.splitlines():
                smi = line.strip().partition(" ")[0]
                if len(smi) > self.max_smiles_length:
                    raise WorkspaceError(f"SMILES longer than {self.max_smiles_length} characters")
