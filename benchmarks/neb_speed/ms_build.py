"""Build the constructive part of the multi-step set: two-step chains from Zimmerman 2013's families.

Rule (fixed 2026-11-17 before any multi-step run):
- A family = the Zimmerman cases (<= 30 atoms) whose reactant frames are identical (same geometry, same
  atom order): X -> P_k for each member k.
- X and every P_k are minimized at the level (mepd.minimize, as prepare.py); a member is valid when X and P_k
  keep their labelled bonds, P_k differs from X (common.signature), and the case's own source TS frame,
  re-converged at the level (mepd.find_ts) and followed by its IRC, joins X and P_k. That last check only
  selects which chains exist at the level (a guaranteed intermediate X and two elementary steps); the source
  TSs are never a reference and never an input to a scored run.
- A chain is P_a -> X -> P_b for two valid members a < b with different product signatures. In each family the
  chain with the smallest sha256("team42-ms:" + a + ">" + b) is taken; families in sha256("team42-msfam:" +
  family) order; the first 10 families that have one are kept.
- The chain's ends are P_a (reactant) and P_b (product); X is recorded as the known intermediate
  (diagnostic: for "intermediates found" against the dataset mechanism, never as a reference).

    python ms_build.py [--workers 4]      # writes set_ms/zmc_*/ and set_ms/chains_log.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import bonds, end_label, make_engine, signature  # noqa: E402
from prepare import _frames  # noqa: E402

SRC = HERE / "sources" / "zimmerman"
OUT = HERE / "set_ms"
N_FAMILIES = 10


def _node(xyz: str):
    from mepd.nodes.node import StructureNode
    from qcdata import Structure

    return StructureNode(structure=Structure.from_xyz(xyz, charge=0, multiplicity=1))


def families() -> dict:
    fam = defaultdict(list)
    for fp in sorted(SRC.glob("case_*.trj")):
        fr = _frames(fp)
        key = hashlib.sha256(fr[0].encode()).hexdigest()[:10]
        fam[key].append(fp.stem)
    return {min(v): sorted(v) for v in fam.values() if len(v) >= 2}


def check_member(args) -> dict:
    """Minimize X and P_k; re-converge the source TS; IRC; label its ends against X and P_k."""
    import mepd

    family, case = args
    mepd.set_threads(1)
    t0 = time.time()
    out = {"family": family, "case": case, "valid": False}
    try:
        eng = make_engine()
        fr = _frames(SRC / f"{case}.trj")
        x0, ts0, p0 = (_node(f) for f in fr)
        x, p = mepd.minimize(x0, eng, fmax=0.001), mepd.minimize(p0, eng, fmax=0.001)
        mepd.energies([x, p], eng)
        out.update(e_x=float(x.energy), e_p=float(p.energy))
        if bonds(x) != bonds(x0) or bonds(p) != bonds(p0):
            out["reason"] = "an end changed bonds on minimization"
        elif signature(x) == signature(p):
            out["reason"] = "product has the reactant's signature"
        else:
            ts = mepd.find_ts(ts0, eng)
            try:
                ends = list(mepd.irc(ts, eng).ends)
            except mepd.ConvergenceError:
                from mepd.discovery.vri import push_along_mode

                mode = mepd.frequencies(ts, eng).modes[0]
                ends = [mepd.minimize(n, eng) for n in push_along_mode(ts, mode, 0.3)]
            labels = sorted(end_label(e, x, p) for e in ends)
            out["irc_ends"] = labels
            out["valid"] = labels == ["P", "R"]
            if not out["valid"]:
                out["reason"] = f"source TS joins {labels}"
            out["ts_kcal_from_x"] = (float(mepd.energies([ts], eng)[0]) - float(x.energy)) * 627.509474
        if out["valid"] or "reason" in out:
            d = OUT / "_members" / case
            d.mkdir(parents=True, exist_ok=True)
            mepd.write_xyz(d / "x.xyz", [x])
            mepd.write_xyz(d / "p.xyz", [p])
            out["sig_p"] = repr(signature(p))
    except Exception as exc:
        out["reason"] = f"{type(exc).__name__}: {exc}"[:300]
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    fams = families()
    todo = [(f, c) for f, cs in fams.items() for c in cs]
    with ProcessPoolExecutor(a.workers) as pool:
        logs = list(pool.map(check_member, todo))
    by = defaultdict(list)
    for lg in logs:
        by[lg["family"]].append(lg)
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()
    chains = []
    for fam in sorted(by, key=lambda f: h("team42-msfam:" + f)):
        valid = [m for m in by[fam] if m["valid"]]
        pairs = [(m, n) for i, m in enumerate(valid) for n in valid[i + 1:] if m["sig_p"] != n["sig_p"]]
        if not pairs:
            continue
        m, n = min(pairs, key=lambda mn: h(f"team42-ms:{mn[0]['case']}>{mn[1]['case']}"))
        chains.append({"family": fam, "a": m["case"], "b": n["case"]})
        if len(chains) == N_FAMILIES:
            break
    import shutil

    for c in chains:
        rid = f"zmc_{c['a'][5:]}_{c['b'][5:]}"
        d = OUT / rid
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(OUT / "_members" / c["a"] / "p.xyz", d / "reactant.xyz")
        shutil.copy(OUT / "_members" / c["b"] / "p.xyz", d / "product.xyz")
        shutil.copy(OUT / "_members" / c["a"] / "x.xyz", d / "intermediate_dataset.xyz")
        c["id"] = rid
    (OUT / "chains_log.json").write_text(json.dumps({"rule": __doc__.strip().splitlines()[2:17], "members": logs,
                                                     "families": fams, "chains": chains}, indent=1) + "\n")
    for lg in logs:
        print(lg["family"], lg["case"], lg["valid"], lg.get("reason", ""), lg["wall_s"])
    print("chains:", [c["id"] for c in chains])


if __name__ == "__main__":
    main()
