"""team42/combine: multi-step tables on score_ms.py's rules (rule 1 species identity, pooled route references).

    python analyze_ms.py OUT_MD --roots R1 ... [--refs-extra X1 ...] --split dev|heldout --methods m1 ... --candidates c1 ...

Per method: score_ms.summarize's columns plus p90 band+splits+refine, the summed all-in cost of all routes
(total route cost), warm wall per route median / p90 of successes. Paired band+splits+refine ratio candidate /
other on routes (reaction, seed) both solve. Per-route class grid and failures.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--roots", nargs="+", required=True)
ap.add_argument("--refs-extra", nargs="*", default=[])
ap.add_argument("--split", required=True)
ap.add_argument("--methods", nargs="+", required=True)
ap.add_argument("--candidates", nargs="+", required=True)
ap.add_argument("--worktree", default="/home/user/astera/data/worktrees/team42-combine")
a = ap.parse_args()
sys.path.insert(0, str(Path(a.worktree) / "benchmarks" / "neb_speed"))
import score_ms as S  # noqa: E402

results = [r for r in S.load([Path(p) for p in a.roots]) if r["method"] in a.methods]
extra = S.load([Path(p) for p in a.refs_extra])
refs = S.references(results + extra)
chosen = [r for r in results if r["split"] == a.split]
ratios_file = S.HERE / "set" / "hess_ratio.json"
table = S.summarize(chosen, refs, ratios_file)
ratios = json.loads(ratios_file.read_text())["ratios"]


def q(xs, p):
    return float(np.percentile(xs, p)) if xs else float("nan")


cell = {}
for r in chosen:
    ratio = ratios.get(r["reaction"], {}).get("ratio") or S.ratio_for(r["natoms"], ratios)
    c = r["counts"]
    ver = c["by_phase"].get("verify", {"grad": 0, "hess": 0})
    ge = c["grad"] + c["hess"] * ratio
    cls, why = S.classify(r, refs)
    cell[(r["method"], r["reaction"], r["seed"])] = {"cls": cls, "why": why, "ge": ge, "mge": ge - (ver["grad"] + ver["hess"] * ratio),
                                                     "wall": r["wall_s"], "rl": r.get("rate_limiting_kcal"),
                                                     "n_steps": len(r.get("steps_route") or [])}
L = [f"# Multi-step routes, {a.split} split ({len({r['reaction'] for r in chosen})} reactions)", "",
     f"Results: {', '.join(a.roots)}; route references pooled with {len(a.refs_extra)} extra roots. Epochs: "
     f"{sorted({S.epoch_of(r) for r in chosen})}.", "",
     "| method | routes | success | partial | fail | solved any / every seed | band+splits+refine median | p90 | all-in median | p90 | total route cost (sum, all routes) | intermediates found / missed / extra | spurious splits | missed splits | warm wall s median | p90 | core-h |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
summary = {}
for m in a.methods:
    if m not in table:
        continue
    t = table[m]
    xs = [v for k, v in cell.items() if k[0] == m]
    ok = [v for v in xs if v["cls"] == "success"]
    t2 = {**{k: v for k, v in t.items() if k != "per_reaction"}, "mge90": q([v["mge"] for v in ok], 90),
          "total_ge": sum(v["ge"] for v in xs), "w50": q([v["wall"] for v in ok], 50), "w90": q([v["wall"] for v in ok], 90)}
    summary[m] = t2
    L.append(f"| {m} | {t['runs']} | {t['success']} | {t['partial']} | {t['fail']} | {t['reactions_any_seed']} / {t['reactions_all_seeds']} of {t['reactions']} | "
             f"{t['median_method_ge_success']:.0f} | {t2['mge90']:.0f} | {t['median_cost_ge_success']:.0f} | {t['p90_cost_ge_success']:.0f} | "
             f"{t2['total_ge']:.0f} | {t['intermediates_found']} / {t['intermediates_missed']} / {t['intermediates_extra']} | "
             f"{t['spurious_splits']} | {t['missed_splits']} | {t2['w50']:.1f} | {t2['w90']:.1f} | {t['core_hours']:.2f} |")
L += ["", "Paired routes (reaction, seed): band+splits+refine ratio candidate / other where both succeed.", "",
      "| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |", "|---|---|---|---|---|---|---|"]
paired = {}
for c in a.candidates:
    for o in a.methods:
        if o == c or c not in summary or o not in summary:
            continue
        keys = sorted({(k[1], k[2]) for k in cell if k[0] == c} & {(k[1], k[2]) for k in cell if k[0] == o})
        both, oc, oo = [], [], []
        for rx, s in keys:
            sc, so = cell[(c, rx, s)]["cls"] == "success", cell[(o, rx, s)]["cls"] == "success"
            if sc and so:
                both.append(cell[(c, rx, s)]["mge"] / cell[(o, rx, s)]["mge"])
            elif sc:
                oc.append(f"{rx} s{s}")
            elif so:
                oo.append(f"{rx} s{s}")
        gm = math.exp(np.mean(np.log(both))) if both else float("nan")
        paired[f"{c}|{o}"] = {"both": len(both), "geo": gm, "median": q(both, 50), "only_c": oc, "only_o": oo}
        L.append(f"| {c} | {o} | {len(both)} | {gm:.2f} | {q(both, 50):.2f} | {len(oc)} {'(' + ', '.join(oc) + ')' if oc else ''} | "
                 f"{len(oo)} {'(' + ', '.join(oo) + ')' if oo else ''} |")
L += ["", "Per route (seeds 0/1/2: S success, P partial, F fail); reference route: steps, rate-limiting barrier, method:", "",
      "| reaction | reference | " + " | ".join(a.methods) + " |", "|---|---|" + "---|" * len(a.methods)]
for rx in sorted({r["reaction"] for r in chosen}):
    rf = refs.get(rx)
    head = f"| {rx} | {rf['n_steps']} steps, {rf['rate_limiting_kcal']:.1f} ({rf['method']} s{rf['seed']}) | " if rf else f"| {rx} | none | "
    L.append(head + " | ".join("".join(cell[(m, rx, s)]["cls"][0].upper() if (m, rx, s) in cell else "." for s in (0, 1, 2))
                               for m in a.methods) + " |")
L += ["", "Not success, by method:", ""]
for m in a.methods:
    bad = sorted((k, v) for k, v in cell.items() if k[0] == m and v["cls"] != "success")
    if bad:
        L.append(f"- **{m}**: " + "; ".join(
            f"{k[1]} s{k[2]} {v['cls']} ({v['why'] if v['cls'] == 'fail' else '%.1f vs %.1f' % (v['rl'], refs[k[1]]['rate_limiting_kcal'])})"
            for k, v in bad))
L += ["", "Where the cost goes:", ""] + [f"- **{m}**: " + "; ".join(f"{k} {100 * v:.0f}%" for k, v in table[m]["where"].items())
                                        for m in a.methods if m in table]
Path(a.out).write_text("\n".join(L) + "\n")
Path(a.out).with_suffix(".json").write_text(json.dumps({"summary": summary, "paired": paired, "refs": refs,
                                                        "cells": {"|".join(map(str, k)): v for k, v in cell.items()}},
                                                       indent=1, default=str) + "\n")
print("\n".join(L))
