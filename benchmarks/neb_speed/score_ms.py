"""Score multi-step routes (run_one.run_route results) against the reference routes.

A route is *verified* when every step it reports is a first-order TS whose IRC joins that step's own two
minima (so no reported step is itself still multi-step) and the steps chain from the reactant to the product
through shared minima. Its rate-limiting barrier is the highest step TS above the prepared reactant.
Per reaction and epoch the reference route is the verified route with the lowest rate-limiting barrier over
all methods and seeds read (dataset mechanisms are diagnostic only). A run is a
  success   verified, rate-limiting barrier within 0.5 kcal/mol of the reference route's;
  partial   verified, higher;
  fail      otherwise (first reason: band/tree error, a step not verified, the chain broken).
Also per run: steps and intermediates against the reference route (an intermediate is matched by its mapped
signature, conformers alike), missed intermediates, extra ones, spurious splits (an intermediate that is the
same species as a neighbouring minimum, common.same_species: a conformer or pseudorotamer split) and missed splits (a reported step whose TS leads
from one of its ends to a new minimum: it should have been split). Cost: every band, split, refinement and
verification, in gradient equivalents (Hessians at the molecule's measured ratio; multi-step molecules not in
hess_ratio.json use the ratio of the same atom count, interpolated).

    python score_ms.py RESULTS_DIR [...] [--split dev|heldout|all] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL_KCAL = 0.5

from score import EPOCH_FLAG_KCAL, _q, epoch_of, epoch_spread, ref_key, site_group  # noqa: E402


def load(roots) -> list[dict]:
    out = {}
    for root in roots:
        for fp in sorted(Path(root).rglob("result.json")):
            r = json.loads(fp.read_text())
            if r.get("part") != "multi":
                continue
            r["_path"] = str(fp.parent)
            out[(epoch_of(r), r["method"], r["reaction"], r["seed"])] = r
    return list(out.values())


def ratio_for(natoms: int, ratios: dict) -> float:
    pts = sorted({(v["natoms"], v["ratio"]) for v in ratios.values()})
    x = np.array([p[0] for p in pts], float)
    y = np.array([np.median([q[1] for q in pts if q[0] == n]) for n in x])
    return float(np.interp(natoms, x, y))


def intermediates(r: dict) -> list[str]:
    st = r.get("steps_route") or []
    return [s.get("end_sig") for s in st[:-1]]


def references(results: list[dict]) -> dict:
    refs = {}
    for r in results:
        if r.get("route_verified"):
            key = ref_key(r)
            if key not in refs or r["rate_limiting_kcal"] < refs[key]["rate_limiting_kcal"]:
                st = r["steps_route"]
                wells = [min(st[k]["barrier_kcal"], st[k + 1]["barrier_kcal"]) - st[k]["end_kcal"] for k in range(len(st) - 1)]
                refs[key] = {"rate_limiting_kcal": r["rate_limiting_kcal"], "method": r["method"], "seed": r["seed"],
                             "n_steps": len(st), "intermediates": intermediates(r), "path": r.get("_path"),
                             "barriers_kcal": [s["barrier_kcal"] for s in st], "epoch": epoch_of(r), "minima_kcal": [s["end_kcal"] for s in st[:-1]],
                             "shallowest_well_kcal": min(wells) if wells else None}
    return refs


def classify(r: dict, refs: dict) -> tuple[str, str]:
    if r.get("status") in ("failed", "timeout"):
        return "fail", (r.get("failure") or r["status"]).split(":")[0] + (":timeout" if r["status"] == "timeout" else "")
    if not r.get("route_verified"):
        bad = [s for s in r.get("steps_route", []) if s.get("status") != "verified"]
        if bad:
            s = bad[0]
            if s.get("status") == "not_connected":
                return "fail", "step_irc:" + "+".join(sorted(s.get("irc_ends") or []))
            return "fail", f"step_{s.get('status')}"
        return "fail", "chain_broken"
    ref = refs[ref_key(r)]
    return ("success" if r["rate_limiting_kcal"] <= ref["rate_limiting_kcal"] + TOL_KCAL else "partial"), "-"


_DATASET_I: dict = {}


def dataset_intermediate(rid: str):
    """The source mechanism's intermediate (zm chains), as a signature; diagnostic only."""
    if rid not in _DATASET_I:
        from common import MS_SET_DIR, signature

        fp = MS_SET_DIR / rid / "intermediate_dataset.xyz"
        if fp.exists():
            import mepd

            _DATASET_I[rid] = repr(signature(mepd.load(fp, charge=0, multiplicity=1)))
        else:
            _DATASET_I[rid] = None
    return _DATASET_I[rid]


def route_minima(r: dict):
    """The route's minima in order (first step's start, then every step's end) from the run's step{k}_ends.xyz,
    or None when a step has no saved ends."""
    import mepd

    from common import reaction

    meta = reaction(r["reaction"])
    st = r.get("steps_route") or []
    base = Path(r.get("_path", "."))
    nodes = []
    for s in st:
        f = next((d / f"step{s['k']}_ends.xyz" for d in (base, base / "run") if (d / f"step{s['k']}_ends.xyz").exists()), None)
        if f is None:
            return None
        a, b = mepd.read_frames(f, charge=meta["charge"], multiplicity=meta["multiplicity"])
        nodes += ([a] if not nodes else []) + [b]
    return nodes


def spurious_splits(r: dict) -> int:
    """Intermediates that are the same species as a neighbouring minimum (common.same_species: signature +
    stereo, 5-/6-coordinate stereo labels ignored): conformer splits. By signature when the ends were not saved."""
    st = r.get("steps_route") or []
    nodes = route_minima(r) if st else None
    if nodes is not None:
        from common import same_species

        return sum(1 for k in range(1, len(nodes) - 1)
                   if same_species(nodes[k], nodes[k - 1]) or same_species(nodes[k], nodes[k + 1]))
    sigs = [s.get("start_sig") for s in st[:1]] + [s.get("end_sig") for s in st]
    return sum(1 for k in range(1, len(sigs) - 1) if sigs[k] in (sigs[k - 1], sigs[k + 1]))


def route_metrics(r: dict, ref: dict | None) -> dict:
    st = r.get("steps_route") or []
    mine = [m for m in intermediates(r) if m]
    spurious = spurious_splits(r)
    missed_splits = sum(1 for s in st if s.get("status") == "not_connected"
                        and sorted(s.get("irc_ends") or []) in (["R", "other"], ["P", "other"]))
    out = {"n_steps": len(st), "spurious_splits": spurious, "missed_splits": missed_splits}
    di = dataset_intermediate(r["reaction"])
    out["dataset_intermediate_found"] = None if di is None else di in mine
    if ref is not None:
        refi = ref["intermediates"]
        out.update(ref_steps=ref["n_steps"], found=sum(1 for i in refi if i in mine),
                   missed=sum(1 for i in refi if i not in mine), extra=sum(1 for i in mine if i not in refi))
    return out


def summarize(results, refs, ratios_file) -> dict:
    ratios = json.loads(ratios_file.read_text())["ratios"]
    by = defaultdict(list)
    for r in results:
        by[r["method"]].append(r)
    table = {}
    for m, rs in sorted(by.items()):
        rows = []
        for r in rs:
            ratio = ratios.get(r["reaction"], {}).get("ratio") or ratio_for(r["natoms"], ratios)
            c = r["counts"]
            ge = c["grad"] + c["hess"] * ratio
            ver = c["by_phase"].get("verify", {"grad": 0, "hess": 0})
            cls, why = classify(r, refs)
            ref = refs.get(ref_key(r))
            rows.append({"r": r, "cls": cls, "why": why, "ge": ge, "method_ge": ge - (ver["grad"] + ver["hess"] * ratio),
                         "ratio": ratio, **route_metrics(r, ref)})
        ok = [x for x in rows if x["cls"] == "success"]
        per_rxn = defaultdict(list)
        for x in rows:
            per_rxn[x["r"]["reaction"]].append(x["cls"])
        where = Counter()
        tot = 0.0
        for x in rows:
            for site, v in x["r"]["counts"]["by_site"].items():
                w = v["grad"] + v["hess"] * x["ratio"]
                where[f"{site.split(':')[0]} / {site_group(site)}"] += w
                tot += w
        table[m] = {
            "runs": len(rows), "success": sum(x["cls"] == "success" for x in rows),
            "reactions": len(per_rxn), "reactions_all_seeds": sum(all(c == "success" for c in v) for v in per_rxn.values()),
            "reactions_any_seed": sum(any(c == "success" for c in v) for v in per_rxn.values()),
            "partial": sum(x["cls"] == "partial" for x in rows), "fail": sum(x["cls"] == "fail" for x in rows),
            "median_cost_ge_success": _q([x["ge"] for x in ok], 50), "p90_cost_ge_success": _q([x["ge"] for x in ok], 90),
            "median_method_ge_success": _q([x["method_ge"] for x in ok], 50),
            "median_path_searches": _q([x["r"].get("route_info", {}).get("path_searches", 0) for x in rows], 50),
            "intermediates_found": sum(x.get("found", 0) for x in rows), "intermediates_missed": sum(x.get("missed", 0) for x in rows),
            "intermediates_extra": sum(x.get("extra", 0) for x in rows),
            "spurious_splits": sum(x["spurious_splits"] for x in rows), "missed_splits": sum(x["missed_splits"] for x in rows),
            "median_wall_s_success": _q([x["r"]["wall_s"] for x in ok], 50),
            "median_cold_s": _q([x["r"]["cold_s"] for x in rows if x["r"].get("cold_s") is not None], 50),
            "core_hours": sum(x["r"]["wall_s"] for x in rows) / 3600.0,
            "fail_reasons": dict(Counter(x["why"] for x in rows if x["cls"] == "fail").most_common()),
            "where": {k: v / (tot or 1) for k, v in where.most_common(8)},
            "per_reaction": {x["r"]["reaction"]: {"class": x["cls"], "why": x["why"], "n_steps": x["n_steps"],
                                                  "ref_steps": x.get("ref_steps"), "found": x.get("found"),
                                                  "missed": x.get("missed"), "extra": x.get("extra"),
                                                  "rate_limiting_kcal": x["r"].get("rate_limiting_kcal"),
                                                  "dataset_intermediate_found": x["dataset_intermediate_found"],
                                                  "cost_ge": x["ge"]} for x in rows},
        }
    return table


def markdown(table, refs, title) -> str:
    L = [f"### {title}", "",
         "| method | runs | success | partial | fail | rxns solved (any seed / all seeds) | median cost (grad-eq) | p90 | median band+splits+refine | median path searches | intermediates found / missed / extra | spurious splits | missed splits | median wall s | core-h |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, t in table.items():
        L.append(f"| {m} | {t['runs']} | {t['success']} | {t['partial']} | {t['fail']} | "
                 f"{t['reactions_any_seed']} / {t['reactions_all_seeds']} of {t['reactions']} | {t['median_cost_ge_success']:.0f} | "
                 f"{t['p90_cost_ge_success']:.0f} | {t['median_method_ge_success']:.0f} | {t['median_path_searches']:.0f} | "
                 f"{t['intermediates_found']} / {t['intermediates_missed']} / {t['intermediates_extra']} | {t['spurious_splits']} | "
                 f"{t['missed_splits']} | {t['median_wall_s_success']:.1f} | {t['core_hours']:.2f} |")
    L += ["", "Reference routes:", ""]
    for k, v in sorted(refs.items()):
        L.append(f"- {k}: {v['n_steps']} steps, rate-limiting {v['rate_limiting_kcal']:.1f} kcal/mol "
                 f"({v['method']}), shallowest well {v['shallowest_well_kcal'] if v['shallowest_well_kcal'] is None else round(v['shallowest_well_kcal'], 1)}")
    L += ["", "Where the cost goes and why runs fail:", ""]
    for m, t in table.items():
        L.append(f"- **{m}**: " + "; ".join(f"{k} {100 * v:.0f}%" for k, v in t["where"].items()) + f". Fails: {t['fail_reasons'] or '-'}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--split", default="dev", choices=["dev", "heldout", "all"])
    ap.add_argument("--out")
    a = ap.parse_args()
    results = load([Path(p) for p in a.roots])
    refs = references(results)
    chosen = [r for r in results if a.split == "all" or r["split"] == a.split]
    table = summarize(chosen, refs, HERE / "set" / "hess_ratio.json")
    md = markdown(table, {k: v for k, v in refs.items() if any(k == r["reaction"] for r in chosen)},
                  f"Multi-step routes, {a.split} ({len({r['reaction'] for r in chosen})} reactions)")
    print(md)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        spread = epoch_spread(results, lambda r: r.get("route_verified"), lambda r: r["rate_limiting_kcal"])
        (out / "refs_ms.json").write_text(json.dumps({"pooled_over_epochs": True, "refs": refs,
                                                      f"epoch_spread_over_{EPOCH_FLAG_KCAL}_kcal": spread}, indent=1) + "\n")
        (out / f"summary_ms_{a.split}.json").write_text(json.dumps(table, indent=1, default=str) + "\n")
        (out / f"summary_ms_{a.split}.md").write_text(md)


if __name__ == "__main__":
    main()
