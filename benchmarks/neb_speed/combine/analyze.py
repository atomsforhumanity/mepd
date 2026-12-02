"""team42/combine: single-step tables on score.py's rules (classify, cost, pooled references).

    python analyze.py OUT_MD --roots R1 [R2 ...] [--refs-extra X1 ...] --split dev|heldout
                      --methods m1 m2 ... --candidates c1 c2 ... [--worktree W]

Per method: runs, success / partial / step / fail, reactions solved on any / every seed, band+refine grad-eq
(score.py's method_ge: all phases but the common verification) median / p90 of successes, all-in median / p90,
warm wall per path (1 core) median / p90 of successes, core-h (sum of warm walls).
Paired, for each candidate vs each other method: runs (reaction, seed) both solve, geometric-mean and median
ratio of band+refine cost (candidate / other), runs only the candidate solves, runs only the other solves.
Failures by reaction (class and reason per seed) for every method.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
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
import score as S  # noqa: E402

results = [r for r in S.load_results([Path(p) for p in a.roots]) if r["method"] in a.methods and r.get("part", "single") == "single"]
from methods import DIAGNOSTIC  # noqa: E402

extra = [r for r in S.load_results([Path(p) for p in a.refs_extra]) if r["method"] not in DIAGNOSTIC and r.get("part", "single") == "single"]
refs = S.references(results, extra)
ratios = json.loads((S.HERE / "set" / "hess_ratio.json").read_text())["ratios"]
spread = S.epoch_spread(list(results) + list(extra), lambda r: r.get("status") == "verified", lambda r: r["barrier_kcal"])
rows = []
for r in results:
    if r.get("split") != a.split:
        continue
    c = S.cost(r, ratios)
    rows.append({"reaction": r["reaction"], "method": r["method"], "seed": r["seed"], "class": S.classify(r, refs),
                 "reason": S.fail_reason(r), "barrier": r.get("barrier_kcal"), "ref": refs.get(r["reaction"], {}).get("barrier_kcal"),
                 "ref_by": refs.get(r["reaction"], {}).get("method"),
                 "method_ge": c["method_ge"], "cost_ge": c["cost_ge"], "grad": c["grad"], "hess": c["hess"],
                 "wall": r["wall_s"], "epoch": S.epoch_of(r), "ends": r.get("irc_ends")})


def q(xs, p):
    return float(np.percentile(xs, p)) if xs else float("nan")


by_m = defaultdict(list)
for x in rows:
    by_m[x["method"]].append(x)
L = [f"# Single-step, {a.split} split ({len({x['reaction'] for x in rows})} reactions)", "",
     f"Results: {', '.join(a.roots)}. References pooled over these and {len(a.refs_extra)} extra roots "
     f"(lowest verified TS per reaction, any method, any epoch). Epochs scored: "
     f"{sorted({x['epoch'] for x in rows})}. Epoch spread > 0.1 kcal/mol (same reaction, method, seed): {spread or 'none'}.", "",
     "| method | runs | success | partial | step | fail | solved any / every seed | band+refine median | p90 | all-in median | p90 | warm wall s median | p90 | core-h |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
summary = {}
for m in a.methods:
    rs = by_m.get(m, [])
    if not rs:
        continue
    ok = [x for x in rs if x["class"] == "success"]
    per = defaultdict(list)
    for x in rs:
        per[x["reaction"]].append(x["class"] == "success")
    t = {"runs": len(rs), **{k: sum(x["class"] == k for x in rs) for k in ("success", "partial", "step", "fail")},
         "any": sum(any(v) for v in per.values()), "every": sum(all(v) for v in per.values()), "nrx": len(per),
         "mge50": q([x["method_ge"] for x in ok], 50), "mge90": q([x["method_ge"] for x in ok], 90),
         "all50": q([x["cost_ge"] for x in ok], 50), "all90": q([x["cost_ge"] for x in ok], 90),
         "w50": q([x["wall"] for x in ok], 50), "w90": q([x["wall"] for x in ok], 90),
         "coreh": sum(x["wall"] for x in rs) / 3600}
    summary[m] = t
    L.append(f"| {m} | {t['runs']} | {t['success']} | {t['partial']} | {t['step']} | {t['fail']} | {t['any']} / {t['every']} of {t['nrx']} | "
             f"{t['mge50']:.0f} | {t['mge90']:.0f} | {t['all50']:.0f} | {t['all90']:.0f} | {t['w50']:.1f} | {t['w90']:.1f} | {t['coreh']:.2f} |")

cell = {(x["method"], x["reaction"], x["seed"]): x for x in rows}
paired = {}
for key, label in (("method_ge", "band+refine"), ("cost_ge", "all-in (incl. the common verification)")):
    L += ["", f"Paired (reaction, seed): {label} cost ratio candidate / other on runs both solve; runs only one solves.", "",
          "| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |", "|---|---|---|---|---|---|---|"]
    for c in a.candidates:
        for o in a.methods:
            if o == c or c not in summary or o not in summary:
                continue
            keys = {(k[1], k[2]) for k in cell if k[0] == c} & {(k[1], k[2]) for k in cell if k[0] == o}
            both, oc, oo = [], [], []
            for rx, s in sorted(keys):
                xc, xo = cell[(c, rx, s)], cell[(o, rx, s)]
                sc, so = xc["class"] == "success", xo["class"] == "success"
                if sc and so:
                    both.append(xc[key] / xo[key])
                elif sc:
                    oc.append(f"{rx} s{s}")
                elif so:
                    oo.append(f"{rx} s{s}")
            gm = math.exp(np.mean(np.log(both))) if both else float("nan")
            paired[f"{key}|{c}|{o}"] = {"both": len(both), "geo": gm, "median": q(both, 50), "only_c": oc, "only_o": oo}
            L.append(f"| {c} | {o} | {len(both)} | {gm:.2f} | {q(both, 50):.2f} | {len(oc)} {'(' + ', '.join(oc) + ')' if oc else ''} | "
                     f"{len(oo)} {'(' + ', '.join(oo) + ')' if oo else ''} |")

L += ["", "Per reaction (class per seed 0/1/2: S success, p partial, t step, F fail; reference barrier kcal/mol and its method):", "",
      "| reaction | ref | " + " | ".join(a.methods) + " |", "|---|---|" + "---|" * len(a.methods)]
abbr = {"success": "S", "partial": "p", "step": "t", "fail": "F"}
for rx in sorted({x["reaction"] for x in rows}):
    rf = refs.get(rx)
    cells = []
    for m in a.methods:
        cells.append("".join(abbr[cell[(m, rx, s)]["class"]] if (m, rx, s) in cell else "." for s in (0, 1, 2)))
    L.append(f"| {rx} | {rf['barrier_kcal']:.2f} ({rf['method']} s{rf['seed']}) | " if rf else f"| {rx} | none | ")
    L[-1] += " | ".join(cells) + " |"
L += ["", "Failures (not success), by method:", ""]
for m in a.methods:
    bad = [x for x in by_m.get(m, []) if x["class"] != "success"]
    if bad:
        L.append(f"- **{m}**: " + "; ".join(
            f"{x['reaction']} s{x['seed']} {x['class']} ({x['reason'] if x['class'] == 'fail' else ''}"
            f"{'%.2f vs %.2f' % (x['barrier'], x['ref']) if x['class'] == 'partial' else ''}"
            f"{'+'.join(sorted(x['ends'] or [])) if x['class'] == 'step' else ''})" for x in sorted(bad, key=lambda x: (x['reaction'], x['seed']))))
Path(a.out).write_text("\n".join(L) + "\n")
Path(a.out).with_suffix(".json").write_text(json.dumps({"summary": summary, "paired": paired, "rows": rows,
                                                        "refs": refs, "epoch_spread": spread}, indent=1, default=str) + "\n")
print("\n".join(L))
