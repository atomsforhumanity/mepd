"""mepd adapter for ReCurveflow (Baek, Gim and Kang, 2026; github.com/dmis-lab/ReCurveflow, MIT).

    python recurveflow_infer.py <request folder> <response folder>

Reads the pair of a mepd.generate/1 request. The model integrates a velocity field from the reactant towards the
product (Euler, `steps` steps) and reads the TS at t = 0.5. Answer 0 is the paper's prediction: the mean of the
forward and the backward midpoints, after the repo's clash repair. If the request asks for more than one answer,
the others are frames of the forward trajectory (path.xyz), nearest t = 0.5 first; the model is deterministic, so
there is no second sample. Structures are centred and the product is rotated onto the reactant, as in the repo's
reference_path.py. Options (options.json): steps (default: the checkpoint's 50), frames (how many trajectory
frames to offer, evenly spaced; default all). Env: RECURVEFLOW_REPO, RECURVEFLOW_CKPT, RECURVEFLOW_DEVICE.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("RECURVEFLOW_REPO", "/home/user/astera/data/models/ReCurveflow"))
CKPT = Path(os.environ.get("RECURVEFLOW_CKPT", REPO / "checkpoint" / "recurveflow-native-s0.ckpt"))
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}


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
        sys.exit("ReCurveflow: needs one atom order and elements among H, C, N, O, F" + (f" (got {', '.join(bad)})" if bad else ""))
    opts = json.loads((resp / "options.json").read_text()) if (resp / "options.json").exists() else {}
    centre = r.mean(0)
    r0, p0 = r - centre, kabsch(p, r) - centre

    sys.path.insert(0, str(REPO))
    from recurveflow.clash_repair import clash_repair
    from recurveflow.dataset.transition1x import ATOM_MAPPING
    from recurveflow.lightning_module import ReCurveflow
    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    model = ReCurveflow(**ck["hyper_parameters"])
    missing, _ = model.load_state_dict(ck["state_dict"], strict=False)
    if missing:
        sys.exit(f"ReCurveflow: checkpoint lacks {len(missing)} weights (e.g. {missing[:3]})")
    dev = os.environ.get("RECURVEFLOW_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()
    steps = int(opts.get("steps") or model.hparams.solver_steps)
    z = np.array([Z[s] for s in sym])
    one_hot = torch.nn.functional.one_hot(torch.tensor([ATOM_MAPPING[int(v)] for v in z]), num_classes=len(ATOM_MAPPING)).to(dev)
    bi = torch.zeros(len(sym), dtype=torch.long, device=dev)
    R, P = (torch.tensor(a, dtype=torch.float32, device=dev) for a in (r0, p0))

    def go():
        with torch.no_grad():
            f = model.sample(r_pos=R, p_pos=P, one_hot=one_hot, batch_index=bi, num_graphs=1, n_steps=steps, return_trajectory=True)
            b = model.sample(r_pos=P, p_pos=R, one_hot=one_hot, batch_index=bi, num_graphs=1, n_steps=steps)
        return f, b

    t0 = time.time(); f, b = go(); first_s = time.time() - t0
    t0 = time.time(); go(); run_s = time.time() - t0
    ts = 0.5 * (f["x_ts"] + b["x_ts"]).cpu().numpy()
    if bool(model.hparams.clash_repair):
        ts = clash_repair(ts, z)
    traj = f["trajectory"].cpu().numpy()                      # [steps + 1, N, 3], R first
    end_rmsd = float(np.sqrt(((traj[-1] - p0) ** 2).sum(1).mean()))

    def block(c):
        return f"{len(sym)}\n{comment}\n" + "\n".join(f"{s} {a:.6f} {b_:.6f} {d:.6f}" for s, (a, b_, d) in zip(sym, c + centre)) + "\n"

    (resp / "path.xyz").write_text("".join(block(c) for c in traj))
    (resp / "ts.xyz").write_text(block(ts))
    answers = [{"kind": "ts_guess", "file": "ts.xyz", "score": None,
                "info": {"what": "midpoint, forward and backward mean, clash repair", "path": "path.xyz"}}]
    n = max(1, int(doc.get("n") or 1))
    if n > 1:
        F = int(opts.get("frames") or steps - 1)
        ks = sorted({int(round(k)) for k in np.linspace(1, steps - 1, min(F, steps - 1))}, key=lambda k: abs(k - steps / 2))
        for k in ks[: n - 1]:
            (resp / f"frame_{k}.xyz").write_text(block(traj[k]))
            answers.append({"kind": "ts_guess", "file": f"frame_{k}.xyz", "score": None,
                            "info": {"frame": k, "t": round(k / steps, 3), "path": "path.xyz"}})
    (resp / "response.json").write_text(json.dumps({
        "schema": "mepd.generate/1", "seed": doc.get("seed", 0), "answers": answers,
        "model": {"name": "recurveflow", "version": "e793f22", "checkpoint": CKPT.name, "device": dev, "steps": steps,
                  "evaluations": 2 * steps, "run_s": round(run_s, 3), "first_run_s": round(first_s, 2),
                  "path_end_to_product_rmsd": round(end_rmsd, 3)}}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
