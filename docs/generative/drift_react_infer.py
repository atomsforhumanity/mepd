"""mepd adapter for Drift-React (Schlama and Schwaller, arXiv:2605.22990; github.com/schwallergroup/drift-react, MIT).

    python drift_react_infer.py <request folder> <response folder>

Reads the pair of a mepd.generate/1 request, runs the generator once (EMA weights, linear-interpolation prior) and
writes its pathway (path.xyz, 10 frames) and one ts_guess per interior frame (info.frame; no score: the model does
not say which frame is the TS). Env: DRIFT_REACT_REPO, DRIFT_REACT_CKPT, DRIFT_REACT_CONFIG, DRIFT_REACT_DEVICE.
"""
import importlib
import importlib.abc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("DRIFT_REACT_REPO", "/home/user/astera/data/models/drift-react"))
W = Path(os.environ.get("DRIFT_REACT_WEIGHTS", "/home/user/astera/data/models/drift-react-weights"))
CKPT = Path(os.environ.get("DRIFT_REACT_CKPT", W / "checkpoints/t1x/last.ckpt"))
CONFIG = Path(os.environ.get("DRIFT_REACT_CONFIG", W / "configs/t1x.yaml"))
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16, "Cl": 17, "Br": 35}


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """The repo's scripts import `drift_ts`; the package it ships is `drift_react`."""

    def find_spec(self, name, path, target=None):
        if name == "drift_ts" or name.startswith("drift_ts."):
            return importlib.util.spec_from_loader(name, self)

    def create_module(self, spec):
        return importlib.import_module("drift_react" + spec.name[len("drift_ts"):])

    def exec_module(self, module):
        pass


def read_xyz(fp):
    L = Path(fp).read_text().splitlines()
    n = int(L[0])
    rows = [l.split() for l in L[2:2 + n]]
    return L[1], [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])


def kabsch(mobile, target):
    mc, tc = mobile.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((mobile - mc).T @ (target - tc))
    d = np.sign(np.linalg.det(u @ vt))
    return (mobile - mc) @ (u @ np.diag([1, 1, d]) @ vt) + tc


def main(req, resp):
    doc = json.loads((req / "request.json").read_text())
    st = {p["id"]: p for p in doc["pieces"] if p["kind"] == "structure"}
    pair = next(p for p in doc["pieces"] if p["kind"] == "pair")
    comment, sym, r = read_xyz(req / st[pair["start"]]["file"])
    _, sym_p, p = read_xyz(req / st[pair["end"]]["file"])
    bad = sorted({s for s in sym if s not in Z})
    if sym != sym_p or bad:
        sys.exit(f"Drift-React: needs one atom order and elements among {', '.join(Z)}"
                 + (f" (got {', '.join(bad)})" if bad else ""))
    p = kabsch(p, r)

    sys.path.insert(0, str(REPO / "src"))
    sys.meta_path.insert(0, _Alias())
    spec = importlib.util.spec_from_file_location("_drift_train", REPO / "scripts" / "train.py")
    train = importlib.util.module_from_spec(spec)
    sys.modules["_drift_train"] = train
    spec.loader.exec_module(train)
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(str(CONFIG))
    gen = train.build_generator(cfg)
    state = torch.load(str(CKPT), map_location="cpu", weights_only=False)["state_dict"]
    ema = {k[len("ema_generator.module."):]: v for k, v in state.items() if k.startswith("ema_generator.module.")}
    missing, unexpected = gen.load_state_dict(ema, strict=False)
    if missing:
        sys.exit(f"Drift-React: checkpoint lacks {len(missing)} weights (e.g. {missing[:3]})")
    dev = os.environ.get("DRIFT_REACT_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    gen = gen.to(dev).eval()
    elements = [int(z) for z in cfg.model.elements]
    one_hot = torch.zeros(len(sym), len(elements))
    for i, s in enumerate(sym):
        one_hot[i, elements.index(Z[s])] = 1.0
    opts = json.loads((resp / "options.json").read_text()) if (resp / "options.json").exists() else {}
    F = int(opts.get("frames") or cfg.model.n_frames)   # the checkpoint was trained at cfg.model.n_frames

    class Batch:
        atom_one_hot = one_hot.to(dev)
        num_graphs = 1
        num_nodes = len(sym)

    dt = torch.get_default_dtype()
    R = torch.tensor(r, dtype=dt, device=dev)[None]
    P = torch.tensor(p, dtype=dt, device=dev)[None]
    zs = torch.tensor([Z[s] for s in sym], device=dev)[None]
    with torch.no_grad():
        e = gen.prior.sample(R, P, F, atomic_numbers=zs)
        t0 = time.time()
        x = gen(Batch, e=e)[0].cpu().numpy()          # [F, N, 3]
        first_s = time.time() - t0                    # includes CUDA start-up
        t0 = time.time()
        gen(Batch, e=e)[0].cpu()                      # the same pass again: the model's own time
        dt_s = time.time() - t0

    def block(c):
        return f"{len(sym)}\n{comment}\n" + "\n".join(f"{s} {a:.6f} {b:.6f} {d:.6f}" for s, (a, b, d) in zip(sym, c)) + "\n"

    (resp / "path.xyz").write_text("".join(block(c) for c in x))
    order = sorted(range(1, F - 1), key=lambda k: abs(k - (F - 1) / 2))   # middle frames first
    answers = []
    for k in order[: max(1, int(doc.get("n", 1)))] if doc.get("n", 1) < F - 2 else order:
        (resp / f"frame_{k}.xyz").write_text(block(x[k]))
        answers.append({"kind": "ts_guess", "file": f"frame_{k}.xyz", "score": None,
                        "info": {"frame": k, "n_frames": F, "trained_frames": int(cfg.model.n_frames), "path": "path.xyz"}})
    (resp / "response.json").write_text(json.dumps({
        "schema": "mepd.generate/1", "seed": doc.get("seed", 0), "answers": answers,
        "model": {"name": "drift-react", "version": "70ae870", "checkpoint": CKPT.name, "device": dev,
                  "forward_s": round(dt_s, 4), "first_forward_s": round(first_s, 2)}}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
