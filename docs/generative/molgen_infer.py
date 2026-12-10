"""mepd adapter for MolGEN's TS generator (Tuo, Chen and Li, Nat. Commun. 2026, arXiv:2507.10530;
github.com/tuoping/MolGEN, MIT).

    python molgen_infer.py <request folder> <response folder>

Reads the pair of a mepd.generate/1 request and writes `n` TS guesses, one per noise sample (the model starts each
from Gaussian noise, so samples differ). Inputs are prepared as in the repo's scripts/Transition1x/prep_data.ipynb:
each structure centred, one-hot H/C/N/O, fragments from ASE natural cutoffs x 1.5. The product is also rotated onto
the reactant (Kabsch). Options (options.json): steps (ODE steps, default 50 as in the repo's inference script),
sampler ("dopri5", the checkpoint's, or "euler"). Env: MOLGEN_REPO, MOLGEN_CKPT, MOLGEN_DEVICE.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("MOLGEN_REPO", "/home/user/astera/data/models/MolGEN"))
CKPT = Path(os.environ.get("MOLGEN_CKPT",
                           "/home/user/astera/data/models/MolGEN-weights/Transition1x+RGD1/TS-generator.ckpt"))
ELEMENTS = ["H", "C", "N", "O"]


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


def fragments(sym, pos):
    from ase import Atoms
    from ase.neighborlist import natural_cutoffs, neighbor_list
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    at = Atoms(symbols=sym, positions=pos)
    i, j, d = neighbor_list("ijd", at, natural_cutoffs(at, mult=1.5))
    keep = d >= 0.4
    n = len(sym)
    _, lab = connected_components(coo_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=(n, n)), directed=False)
    order = {}
    return np.array([order.setdefault(int(l), len(order)) for l in lab])   # numbered by first atom, as the repo does


def main(req, resp):
    doc = json.loads((req / "request.json").read_text())
    st = {p["id"]: p for p in doc["pieces"] if p["kind"] == "structure"}
    pair = next(p for p in doc["pieces"] if p["kind"] == "pair")
    comment, sym, r = read_xyz(req / st[pair["start"]]["file"])
    _, sym_p, p = read_xyz(req / st[pair["end"]]["file"])
    bad = sorted({s for s in sym if s not in ELEMENTS})
    if sym != sym_p or bad:
        sys.exit("MolGEN: needs one atom order and elements among H, C, N, O" + (f" (got {', '.join(bad)})" if bad else ""))
    opts = json.loads((resp / "options.json").read_text()) if (resp / "options.json").exists() else {}
    centre = r.mean(0)
    r0 = r - centre
    p0 = kabsch(p, r) - centre
    L = len(sym)

    sys.path.insert(0, str(REPO))
    from mdgen.equivariant_wrapper import EquivariantMDGenWrapper
    ck = torch.load(str(CKPT), map_location="cpu", weights_only=False)
    hp = ck["hyper_parameters"]
    hp["args"].guided = False
    hp["args"].inference_steps = int(opts.get("steps") or 50)
    if opts.get("sampler"):
        hp["args"].sampling_method = str(opts["sampler"])
    dev = os.environ.get("MOLGEN_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    model = EquivariantMDGenWrapper(**hp)
    model.load_state_dict(ck["state_dict"], strict=False)
    model.eval().to(dev)

    z = torch.zeros(L, 5)
    for i, s in enumerate(sym):
        z[i, ELEMENTS.index(s)] = 1.0
    fr, fp_ = torch.tensor(fragments(sym, r0)), torch.tensor(fragments(sym, p0))
    R, P = torch.tensor(r0, dtype=torch.float32), torch.tensor(p0, dtype=torch.float32)
    mask = torch.zeros(3, L)            # 1 = generated (the TS frame), 0 = held at the given structure (R and P)
    mask[1] = 1.0
    item = {"species": torch.stack([z, z, z]), "x": torch.stack([R, torch.zeros_like(R), P]),
            "fragments_idx": torch.stack([fr, torch.zeros_like(fr), fp_]),
            "num_atoms": torch.tensor([L, L, L]), "cell": torch.stack([torch.eye(3) * 200] * 3),
            "mask": mask, "v_mask": mask[..., None].expand(-1, -1, 3).clone(),
            "inpainting_mask": mask.clone(), "inpainting_v_mask": mask[..., None].expand(-1, -1, 3).clone()}
    batch = {k: v[None].to(dev) for k, v in item.items()}

    def block(c):
        return f"{L}\n{comment}\n" + "\n".join(f"{s} {a:.6f} {b:.6f} {d:.6f}" for s, (a, b, d) in zip(sym, c)) + "\n"

    seed = int(doc.get("seed") or 0)
    answers, times = [], []
    for k in range(max(1, int(doc.get("n") or 1))):
        torch.manual_seed(seed + k)
        t0 = time.time()
        with torch.no_grad():
            pos, _ = model.inference(batch)
        times.append(time.time() - t0)
        x = pos[0].cpu().numpy()                                   # [3, L, 3]: R, TS, P
        if not (np.allclose(x[0], r0, atol=1e-4) and np.allclose(x[2], p0, atol=1e-4)):
            sys.exit("MolGEN: the model moved the reactant or the product; the batch is not set up as it expects")
        (resp / f"ts_{k}.xyz").write_text(block(x[1] + centre))
        answers.append({"kind": "ts_guess", "file": f"ts_{k}.xyz", "score": None,
                        "info": {"sample": k, "seed": seed + k, "evaluations": int(getattr(model, "integration_step", 0)) or None}})
    (resp / "response.json").write_text(json.dumps({
        "schema": "mepd.generate/1", "seed": seed, "answers": answers,
        "model": {"name": "molgen", "version": "1f88ca3", "checkpoint": f"{CKPT.parent.name}/{CKPT.name}", "device": dev,
                  "sampler": hp["args"].sampling_method, "steps": hp["args"].inference_steps,
                  "first_sample_s": round(times[0], 2), "sample_s": round(float(np.median(times[1:] or times)), 3)}},
        indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
