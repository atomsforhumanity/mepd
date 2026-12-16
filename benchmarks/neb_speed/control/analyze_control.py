"""team42/control: split_fsm_irc (+ _nopirc) against split_ho_irc, fsm_ts_rec (multi-step) and fsm_ts, core_handoff,
split_ho_irc (single-step), on the team's scorers (score_ms.py rule 1 / score.py, pooled references).

    python analyze_control.py OUT_MD

Multi-step: score_ms.summarize per subset (dev, held-out, pooled; each also without the dev/held-out overlap
routes zmc_016_027, zmc_030_031), per-reaction better / worse / tied with a two-sided sign test, cost with and
without FSM-TS's own pseudo-IRC sites, total cost / successes; the same with strict species identity (rule 1
off: every IRC end and chain join relabelled with signature + compare_structures().same, as audit a5_rule1.py).
Single-step: score.py classes and cost, with and without each method's own connectivity checks, spurious splits.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import score as S1  # noqa: E402
import score_ms as S  # noqa: E402

T42 = Path("/home/user/astera/data/runs/explorer-team/team42")
CR = T42 / "combine" / "runs"
CTRL = T42 / "control" / "runs"
OVERLAP = {"zmc_016_027", "zmc_030_031"}
M_MULTI = ["split_fsm_irc", "split_fsm_irc_nopirc", "split_ho_irc", "fsm_ts_rec", "fneb_rec", "neb_cg_rec"]
M_SINGLE = ["split_fsm_irc", "split_fsm_irc_nopirc", "split_ho_irc", "fsm_ts", "core_handoff", "fneb", "neb_cg"]
CANDS = ["split_fsm_irc", "split_fsm_irc_nopirc"]
RATIOS_FILE = S.HERE / "set" / "hess_ratio.json"
RATIOS = json.loads(RATIOS_FILE.read_text())["ratios"]
# FSM-TS's own connectivity check (audit a2_paired.py's rule) and mepd's elementary-step check
PIRC = ("ts+pseudo_irc>min", "ts+pseudo_irc>modes", "elem_check")
SPLIT_IRC = ("split_irc",)          # the splitter's IRC (verification repeats it)


def extra_roots(lst):
    base = T42 / "combine"
    return [(base / ln.strip()).resolve() for ln in (base / lst).read_text().splitlines() if ln.strip()] + [T42 / "audit" / "runs1"]


def sign_p(w, l):
    n = w + l
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def q(xs, p):
    return float(np.percentile(xs, p)) if xs else float("nan")


def ratio_of(r):
    return RATIOS.get(r["reaction"], {}).get("ratio") or S.ratio_for(r["natoms"], RATIOS)


def ge_without(r, pats, drop_verify=True):
    """grad-eq of a run without the phases/sites matching `pats` (and without verify when drop_verify)."""
    ra = ratio_of(r)
    tot = 0.0
    for site, v in r["counts"]["by_site"].items():
        ph = site.split(":", 1)[0]
        if drop_verify and ph == "verify":
            continue
        if any(p in site for p in pats) and ph != "verify":
            continue
        tot += v["grad"] + v["hess"] * ra
    return tot


# ---------------------------------------------------------------- strict identity (rule 1 off)
_STRICT: dict = {}


def strict_route(r):
    """(route verified under strict identity, labels changed?) from the run's saved step ends / IRC ends."""
    key = r["_path"]
    if key in _STRICT:
        return _STRICT[key]
    import mepd
    from mepd.compare import compare_structures

    from common import load_end, reaction, same_species, signature

    def strict_same(a, b):
        return signature(a) == signature(b) and bool(compare_structures(a, b).same)

    def lab(n, A, B, f):
        return "R" if f(n, A) else "P" if f(n, B) else "other"

    d = Path(r["_path"])
    if not (d / "step0_ends.xyz").exists() and (d / "run" / "step0_ends.xyz").exists():
        d = d / "run"                   # relabelled copies (relabel_ms.py) keep the run's files under run/
    if r.get("route_verified") and not all((d / f"irc_ends_{s['k']}.xyz").exists() and (d / f"step{s['k']}_ends.xyz").exists()
                                           for s in r["steps_route"]):
        _STRICT[key] = (True, None)     # files not saved: not relabelled (kept as scored)
        return _STRICT[key]
    meta = reaction(r["reaction"])
    rd = lambda p: mepd.read_frames(p, charge=meta["charge"], multiplicity=meta["multiplicity"])
    changed = False
    if not r.get("route_verified"):
        _STRICT[key] = (False, False)
        return _STRICT[key]
    ok = True
    st = r["steps_route"]
    nodes = []
    for s in st:
        k = s["k"]
        A, B = rd(d / f"step{k}_ends.xyz")
        ends = rd(d / f"irc_ends_{k}.xyz")
        a = sorted(lab(e, A, B, same_species) for e in ends)
        b = sorted(lab(e, A, B, strict_same) for e in ends)
        changed |= a != b
        ok &= b == ["P", "R"]
        nodes.append((A, B))
    for (a0, a1), (b0, b1) in zip(nodes, nodes[1:]):
        j = strict_same(a1, b0)
        changed |= j != same_species(a1, b0)
        ok &= j
    R, P = load_end(r["reaction"], "reactant"), load_end(r["reaction"], "product")
    for n, ref in ((nodes[0][0], R), (nodes[-1][1], P)):
        sj = strict_same(n, ref)
        changed |= sj != same_species(n, ref)
        ok &= sj
    _STRICT[key] = (bool(ok), bool(changed))
    return _STRICT[key]


def strictify(rs):
    out = []
    for r in rs:
        ok, ch = strict_route(r)
        if r.get("route_verified") and not ok:
            r = {**r, "route_verified": False, "status": "not_verified",
                 "steps_route": [{**s, "status": "strict_identity"} if i == 0 else s
                                 for i, s in enumerate(r["steps_route"])], "_strict_flipped": True}
        out.append(r)
    return out


# ---------------------------------------------------------------- multi-step
def multi_tables(results, refs, L, title):
    tab = S.summarize(results, refs, RATIOS_FILE)
    rows = defaultdict(list)
    for r in results:
        cls, why = S.classify(r, refs)
        ge = r["counts"]["grad"] + r["counts"]["hess"] * ratio_of(r)
        rows[r["method"]].append({"r": r, "cls": cls, "why": why, "ge": ge, "mge": ge_without(r, ()),
                                  "mge_nopirc": ge_without(r, PIRC), "ge_nopirc": ge_without(r, PIRC, drop_verify=False)})
    L += [f"### {title}", "",
          "| method | routes | S / P / F | any / every seed | band+splits+refine med / p90 (S) | same w/o FSM-TS pseudo-IRC sites med / p90 | all-in med / p90 (S) | total all-in / successes | int. found / missed / extra | spurious / missed splits | warm wall s med / p90 (S) | core-h |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for m in M_MULTI:
        if m not in tab:
            continue
        t, xs = tab[m], rows[m]
        ok = [x for x in xs if x["cls"] == "success"]
        tot = sum(x["ge"] for x in xs)
        o = {"S": t["success"], "P": t["partial"], "F": t["fail"], "any": t["reactions_any_seed"], "every": t["reactions_all_seeds"],
             "n": t["reactions"], "mge50": q([x["mge"] for x in ok], 50), "mge90": q([x["mge"] for x in ok], 90),
             "np50": q([x["mge_nopirc"] for x in ok], 50), "np90": q([x["mge_nopirc"] for x in ok], 90),
             "all50": q([x["ge"] for x in ok], 50), "all90": q([x["ge"] for x in ok], 90),
             "tot_per_S": tot / t["success"] if t["success"] else float("nan"), "tot": tot,
             "w50": q([x["r"]["wall_s"] for x in ok], 50), "w90": q([x["r"]["wall_s"] for x in ok], 90),
             "coreh": sum(x["r"]["wall_s"] for x in xs) / 3600,
             "per_rxn": {rx: sum(1 for x in xs if x["r"]["reaction"] == rx and x["cls"] == "success")
                         for rx in {x["r"]["reaction"] for x in xs}},
             "found": t["intermediates_found"], "missed": t["intermediates_missed"], "extra": t["intermediates_extra"],
             "spur": t["spurious_splits"], "msplit": t["missed_splits"]}
        out[m] = o
        L.append(f"| {m} | {t['runs']} | {o['S']} / {o['P']} / {o['F']} | {o['any']} / {o['every']} of {o['n']} | "
                 f"{o['mge50']:.0f} / {o['mge90']:.0f} | {o['np50']:.0f} / {o['np90']:.0f} | {o['all50']:.0f} / {o['all90']:.0f} | "
                 f"{tot:.0f} / {o['S']} = {o['tot_per_S']:.0f} | {o['found']} / {o['missed']} / {o['extra']} | {o['spur']} / {o['msplit']} | "
                 f"{o['w50']:.1f} / {o['w90']:.1f} | {o['coreh']:.2f} |")
    L += ["", "Per reaction (successes of 3 seeds), better / worse / tied, two-sided sign test on reactions:", ""]
    for c in CANDS:
        for o in ("split_ho_irc", "fsm_ts_rec", "split_fsm_irc"):
            if c == o or c not in out or o not in out:
                continue
            rxs = sorted(out[c]["per_rxn"])
            w = [rx for rx in rxs if out[c]["per_rxn"][rx] > out[o]["per_rxn"].get(rx, 0)]
            lo = [rx for rx in rxs if out[c]["per_rxn"][rx] < out[o]["per_rxn"].get(rx, 0)]
            L.append(f"- {c} vs {o}: {len(w)} / {len(lo)} / {len(rxs) - len(w) - len(lo)} (p = {sign_p(len(w), len(lo)):.3f}); "
                     f"better: {', '.join(w) or '-'}; worse: {', '.join(lo) or '-'}")
    # paired cost on routes both solve
    L += ["", "Paired band+splits+refine (geo-mean ratio candidate / other on routes both solve; per-reaction median of those):", ""]
    cell = {(m, x["r"]["reaction"], x["r"]["seed"]): x for m in rows for x in rows[m]}
    for c in CANDS:
        for o in ("split_ho_irc", "fsm_ts_rec", "split_fsm_irc"):
            if c == o or c not in out or o not in out:
                continue
            both = [(k[1], cell[k]["mge"] / cell[(o, k[1], k[2])]["mge"], cell[k]["mge_nopirc"] / cell[(o, k[1], k[2])]["mge_nopirc"])
                    for k in cell if k[0] == c and cell[k]["cls"] == "success" and (o, k[1], k[2]) in cell
                    and cell[(o, k[1], k[2])]["cls"] == "success"]
            if not both:
                L.append(f"- {c} vs {o}: no shared successes")
                continue
            gm = math.exp(np.mean([math.log(b[1]) for b in both]))
            gn = math.exp(np.mean([math.log(b[2]) for b in both]))
            per = defaultdict(list)
            for rx, v, _ in both:
                per[rx].append(v)
            lower = sum(np.median(v) < 1 for v in per.values())
            L.append(f"- {c} vs {o}: {len(both)} routes on {len(per)} reactions; geo-mean {gm:.2f} (w/o FSM-TS pseudo-IRC sites "
                     f"{gn:.2f}); cheaper on {lower} / {len(per)} reactions")
    L.append("")
    return out, rows


def per_route_grid(rows, refs, rxs, L):
    L += ["Per route (seeds 0/1/2: S success, P partial, F fail):", "",
          "| reaction | ref (steps, rate-limiting, by) | " + " | ".join(M_MULTI) + " |", "|---|---|" + "---|" * len(M_MULTI)]
    cell = {(m, x["r"]["reaction"], x["r"]["seed"]): x for m in rows for x in rows[m]}
    for rx in rxs:
        rf = refs.get(rx)
        h = f"| {rx} | {rf['n_steps']}, {rf['rate_limiting_kcal']:.1f}, {rf['method']} s{rf['seed']} | " if rf else f"| {rx} | none | "
        L.append(h + " | ".join("".join(cell[(m, rx, s)]["cls"][0].upper() if (m, rx, s) in cell else "." for s in (0, 1, 2))
                                for m in M_MULTI) + " |")
    L += ["", "Not success (candidates):", ""]
    for m in CANDS:
        bad = sorted((x["r"]["reaction"], x["r"]["seed"], x) for x in rows.get(m, []) if x["cls"] != "success")
        L.append(f"- **{m}**: " + "; ".join(
            f"{rx} s{s} {x['cls']} ({x['why'] if x['cls'] == 'fail' else '%.1f vs %.1f' % (x['r']['rate_limiting_kcal'], refs[rx]['rate_limiting_kcal'])})"
            for rx, s, x in bad))
    L.append("")


def multi(L, strict=False):
    roots = [CTRL / "c_multi", CR / "dev_multi", CR / "dev_split", CR / "ho_multi"]
    results = [r for r in S.load(roots) if r["method"] in M_MULTI]
    extra = S.load(extra_roots("extra_multi.lst"))
    if strict:
        results = strictify(results)
        flipped = sorted({r["reaction"] for r in results if r.get("_strict_flipped")})
        extra = strictify([r for r in extra if r["reaction"] in flipped]) + [r for r in extra if r["reaction"] not in flipped]
        L += [f"Strict identity: routes no longer verified: " + (", ".join(f"{r['method']} {r['reaction']} s{r['seed']}"
              for r in results if r.get("_strict_flipped")) or "none") + "", ""]
    refs = S.references(results + extra)
    res = {}
    for name, keep in (("held-out", lambda r: r["split"] == "heldout"), ("dev", lambda r: r["split"] == "dev"),
                       ("pooled dev + held-out", lambda r: True),
                       ("held-out without zmc_016_027, zmc_030_031", lambda r: r["split"] == "heldout" and r["reaction"] not in OVERLAP),
                       ("pooled without zmc_016_027, zmc_030_031", lambda r: r["reaction"] not in OVERLAP)):
        sub = [r for r in results if keep(r)]
        res[name], rows = multi_tables(sub, refs, L, name + (" (strict identity)" if strict else ""))
        if name == "pooled dev + held-out" and not strict:
            per_route_grid(rows, refs, sorted({r["reaction"] for r in sub}), L)
    return res


# ---------------------------------------------------------------- single-step
def single(L):
    roots = [CTRL / "c_single", CR / "dev_single", CR / "dev_split", CR / "ho_single"]
    results = [r for r in S1.load_results(roots) if r["method"] in M_SINGLE and r.get("part", "single") == "single"]
    from methods import DIAGNOSTIC

    extra = [r for r in S1.load_results(extra_roots("extra_single.lst")) if r["method"] not in DIAGNOSTIC and r.get("part", "single") == "single"]
    refs = S1.references(results, extra)
    sites_removed = defaultdict(Counter)
    out = {}
    for split in ("dev", "heldout"):
        rs = [r for r in results if r["split"] == split]
        L += [f"### single-step {split} ({len({r['reaction'] for r in rs})} reactions)", "",
              "| method | runs | S / P / step / F | any / every seed | band+refine med / p90 (S) | all-in med / p90 (S) | all-in w/o own check med / p90 | all-in w/o own check and splitter IRC med / p90 | runs split (>1 step) | warm wall s med / p90 (S) | core-h |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in M_SINGLE:
            xs = [r for r in rs if r["method"] == m]
            if not xs:
                continue
            cl = [(r, S1.classify(r, refs)) for r in xs]
            ok = [r for r, c in cl if c == "success"]
            per = defaultdict(list)
            for r, c in cl:
                per[r["reaction"]].append(c == "success")
            for r in ok:
                for site in r["counts"]["by_site"]:
                    if site.split(":")[0] != "verify" and any(p in site for p in PIRC + SPLIT_IRC):
                        sites_removed[m][site] += 1
            mge = [ge_without(r, ()) for r in ok]
            allin = [ge_without(r, (), drop_verify=False) for r in ok]
            nochk = [ge_without(r, PIRC, drop_verify=False) for r in ok]
            nochk2 = [ge_without(r, PIRC + SPLIT_IRC, drop_verify=False) for r in ok]
            nsplit = [f"{r['reaction']} s{r['seed']}" for r in xs if (r.get("band") or {}).get("n_steps", 1) > 1]
            cnt = Counter(c for _, c in cl)
            out[(split, m)] = {"S": cnt["success"], "nsplit": nsplit, "per": {k: sum(v) for k, v in per.items()},
                               "mge": {(r["reaction"], r["seed"]): ge_without(r, ()) for r in ok},
                               "nochk": {(r["reaction"], r["seed"]): ge_without(r, PIRC, drop_verify=False) for r in ok}}
            L.append(f"| {m} | {len(xs)} | {cnt['success']} / {cnt['partial']} / {cnt['step']} / {cnt['fail']} | "
                     f"{sum(any(v) for v in per.values())} / {sum(all(v) for v in per.values())} of {len(per)} | "
                     f"{q(mge, 50):.0f} / {q(mge, 90):.0f} | {q(allin, 50):.0f} / {q(allin, 90):.0f} | {q(nochk, 50):.0f} / {q(nochk, 90):.0f} | "
                     f"{q(nochk2, 50):.0f} / {q(nochk2, 90):.0f} | {len(nsplit)} | "
                     f"{q([r['wall_s'] for r in ok], 50):.1f} / {q([r['wall_s'] for r in ok], 90):.1f} | {sum(r['wall_s'] for r in xs) / 3600:.2f} |")
        L += [""]
        for c in CANDS:
            for o in ("split_ho_irc", "fsm_ts", "core_handoff"):
                a, b = out.get((split, c)), out.get((split, o))
                if not a or not b:
                    continue
                w = sum(a["per"][rx] > b["per"].get(rx, 0) for rx in a["per"])
                lo = sum(a["per"][rx] < b["per"].get(rx, 0) for rx in a["per"])
                ks = sorted(set(a["mge"]) & set(b["mge"]))
                g1 = math.exp(np.mean([math.log(a["mge"][k] / b["mge"][k]) for k in ks])) if ks else float("nan")
                g2 = math.exp(np.mean([math.log(a["nochk"][k] / b["nochk"][k]) for k in ks])) if ks else float("nan")
                L.append(f"- {c} vs {o}: reactions better / worse / tied {w} / {lo} / {len(a['per']) - w - lo}; on {len(ks)} runs both "
                         f"solve, band+refine geo-mean {g1:.2f}, all-in without own checks {g2:.2f}")
            if (split, c) in out:
                L.append(f"- {c} runs that split into >1 step: {', '.join(out[(split, c)]['nsplit']) or 'none'}")
        bad = [(r["method"], r["reaction"], r["seed"], S1.classify(r, refs), S1.fail_reason(r), r.get("barrier_kcal"))
               for r in rs if r["method"] in CANDS and S1.classify(r, refs) != "success"]
        L += ["- not success (candidates): " + "; ".join(f"{m} {rx} s{s} {c} ({why}{'' if b is None or rx not in refs else ', %.2f vs ref %.2f' % (b, refs[rx]['barrier_kcal'])})"
                                                        for m, rx, s, c, why, b in sorted(bad)), ""]
    L += ["Sites removed as own connectivity checks (non-verify phases; count of successful runs holding each):", ""]
    for m, cn in sites_removed.items():
        L.append(f"- {m}: " + "; ".join(f"{k} ({v})" for k, v in sorted(cn.items())))
    L.append("")
    return out


def main():
    L = ["# team42/control: the IRC-driven splitter on FSM-TS", ""]
    L += ["## Multi-step (score_ms.py, rule 1, references pooled with every combine and audit run)", ""]
    res = multi(L)
    L += ["## Multi-step, strict species identity (rule 1 off), sensitivity", ""]
    res_strict = multi(L, strict=True)
    L += ["## Single-step (score.py, pooled references)", ""]
    single(L)
    L += ["## Attribution: share of split_ho_irc's success gain over fsm_ts_rec that the splitter gives FSM-TS", "",
          "| subset | identity | fsm_ts_rec S (reactions any) | split_fsm_irc | split_fsm_irc_nopirc | split_ho_irc | share (routes) fsm_irc / nopirc | share (reactions any seed) fsm_irc / nopirc |",
          "|---|---|---|---|---|---|---|---|"]
    for ident, rr in (("rule 1", res), ("strict", res_strict)):
        for name, t in rr.items():
            b, h = t["fsm_ts_rec"], t["split_ho_irc"]
            f1, f2 = t.get("split_fsm_irc"), t.get("split_fsm_irc_nopirc")
            sh = lambda f, k: (f[k] - b[k]) / (h[k] - b[k]) if f and h[k] != b[k] else float("nan")
            L.append(f"| {name} | {ident} | {b['S']} ({b['any']}) | {f1['S'] if f1 else '-'} ({f1['any'] if f1 else '-'}) | "
                     f"{f2['S'] if f2 else '-'} ({f2['any'] if f2 else '-'}) | {h['S']} ({h['any']}) | {sh(f1, 'S'):.2f} / {sh(f2, 'S'):.2f} | "
                     f"{sh(f1, 'any'):.2f} / {sh(f2, 'any'):.2f} |")
    out = Path(sys.argv[1])
    out.write_text("\n".join(L) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"multi": res, "multi_strict": res_strict}, indent=1, default=str) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
