"""Relabel finished multi-step routes (run_one.run_route results) with the current species identity
(common.same_species / end_label, after the identity rule changed) into copies: OUT/<root name>/<run path>/
gets the relabelled result.json and the run's step{k}_ends.xyz; the originals are not touched. Per step: its
IRC ends against its own two minima (irc_ends_{k}.xyz), its ends against R / P; per route: the chain joins,
whether it runs R -> P, route_verified, rate_limiting_kcal. Previous values are kept as <key>_prev when changed.

    python relabel_ms.py OUT ROOT [ROOT ...]
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import end_label, load_end, reaction, same_species  # noqa: E402


def relabel(r: dict, d: Path, ends_cache: dict) -> dict:
    import mepd

    rid = r["reaction"]
    meta = reaction(rid)
    if rid not in ends_cache:
        ends_cache[rid] = (load_end(rid, "reactant"), load_end(rid, "product"))
    R, P = ends_cache[rid]
    read = lambda f: mepd.read_frames(f, charge=meta["charge"], multiplicity=meta["multiplicity"])  # noqa: E731
    old = {k: r.get(k) for k in ("status", "route_verified", "chain_joins", "chain_connects", "rate_limiting_kcal")}
    minima = []
    for s in r.get("steps_route") or []:
        f = d / f"step{s['k']}_ends.xyz"
        if not f.exists():
            continue
        a, b = read(f)
        minima.append((a, b))
        s["start_is"], s["end_is"] = end_label(a, R, P), end_label(b, R, P)
        fi = d / f"irc_ends_{s['k']}.xyz"
        if fi.exists() and s.get("status") in ("verified", "not_connected"):
            labels = [end_label(e, a, b) for e in read(fi)]
            if labels != s.get("irc_ends"):
                s["irc_ends_prev"] = s.get("irc_ends")
            s["irc_ends"] = labels
            s["connects"] = sorted(labels) == ["P", "R"]
            s["status"] = "verified" if s["connects"] else "not_connected"
    steps = r.get("steps_route") or []
    if r.get("status") in ("verified", "not_verified"):
        joins = [same_species(a1, b0) for (_, a1), (b0, _) in zip(minima, minima[1:])]
        r["chain_joins"] = joins
        r["chain_connects"] = bool(minima) and end_label(minima[0][0], R, P) == "R" and \
            end_label(minima[-1][1], R, P) == "P" and all(joins) and len(minima) == len(steps)
        ok = [s.get("status") == "verified" for s in steps]
        r["route_verified"] = bool(ok) and all(ok) and r["chain_connects"]
        r["rate_limiting_kcal"] = max(s["barrier_kcal"] for s in steps) if r["route_verified"] else None
        r["status"] = "verified" if r["route_verified"] else "not_verified"
    for k, v in old.items():
        if r.get(k) != v:
            r[f"{k}_prev"] = v
    return r


def main(out: str, roots: list[str]) -> None:
    out = Path(out)
    cache: dict = {}
    n = changed = 0
    for root in map(Path, roots):
        for fp in sorted(root.rglob("result.json")):
            r = json.loads(fp.read_text())
            if r.get("part") != "multi":
                continue
            d = fp.parent
            if not any(d.glob("step*_ends.xyz")) and (d / "run" / "result.json").exists():
                continue                      # a cluster task's top-level copy: its run/ holds the files
            r = relabel(r, d, cache)
            dest = out / root.name / d.relative_to(root)
            dest.mkdir(parents=True, exist_ok=True)
            for f in d.glob("step*_ends.xyz"):
                shutil.copy2(f, dest / f.name)
            (dest / "result.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
            n += 1
            if "status_prev" in r or "rate_limiting_kcal_prev" in r:
                changed += 1
                print(r["reaction"], r["method"], f"s{r['seed']}", r.get("status_prev", r["status"]), "->", r["status"])
    print(f"{n} routes relabelled, {changed} changed")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
