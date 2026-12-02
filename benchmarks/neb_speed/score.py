"""Score benchmark runs against the reference TSs (the union of every method's verified TSs).

A run's TS is *verified* when it has one imaginary mode below -10 cm^-1 and its IRC, ends minimized,
reaches the reaction's own reactant and product (labelled bonds and species, run_one.py). Per reaction
and numerics epoch, the reference barrier is the lowest verified barrier over all results read (every
method, every seed, plus refs_extra files). A run is a
  success   verified and within 0.5 kcal/mol of the reference;
  partial   verified but higher (another, higher saddle of the same reaction);
  step      a first-order TS whose IRC joins one end to a new minimum (a step of a stepwise route; counted
            apart: how a stepwise reaction is scored is not settled, see NOTES.md);
  fail      otherwise (the reason is kept: band, refine, not first order, IRC not connecting, timeout).
The reference moves when a lower TS is added; scoring always recomputes from all results, and refs.json
records the previous reference so a moved one shows.

Cost per run: gradients (counted at the evaluate boundary, every phase) + Hessians computed (cache hits
cost nothing) x that molecule's measured Hessian/gradient wall ratio (set/hess_ratio.json) = gradient
equivalents, the headline. Both columns are shown, and wall time on 1 core.

    python score.py RESULTS_DIR [RESULTS_DIR ...] [--split dev|heldout|all] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL_KCAL = 0.5


def load_results(roots: list[Path]) -> list[dict]:
    """Every result.json under the roots, one per (epoch, method, reaction, seed) (a cluster task keeps a
    copy beside its run folder)."""
    out = {}
    for root in roots:
        for fp in sorted(Path(root).rglob("result.json")):
            r = json.loads(fp.read_text())
            r["_path"] = str(fp.parent)
            key = (epoch_of(r), r["method"], r["reaction"], r["seed"])
            if key not in out or (fp.parent / "irc_ends.xyz").exists():
                out[key] = r
    return list(out.values())


EPOCH_ALIASES: dict[str, str] = {}      # --epoch-alias NEW=OLD (now rarely needed: tags are mepd/ content hashes)
_TREES: dict = {}


def epoch_of(r: dict) -> str:
    """The run's numerics epoch: mepd/'s content hash + axtb version (common.epoch_tag). Results recorded
    before the tag changed (2026-11-17, HEAD-based tags) are re-tagged from their recorded commit (git's tree
    of mepd/ at that commit) and diff hash."""
    from common import REPO, epoch_tag

    e = r.get("epoch") or {}
    tree = e.get("mepd_tree")
    if not tree and e.get("mepd_commit"):
        c = e["mepd_commit"]
        if c not in _TREES:
            import subprocess

            _TREES[c] = subprocess.run(["git", "rev-parse", f"{c}:mepd"], cwd=REPO, capture_output=True,
                                       text=True).stdout.strip() or None
        tree = _TREES[c]
    tag = epoch_tag(tree, e.get("mepd_diff_sha"), e.get("axtb_version")) if tree else e.get("epoch", "?")
    return EPOCH_ALIASES.get(tag, tag)


def ref_key(r: dict) -> str:
    """References are pooled over numerics epochs (coordinator, 2026-11-17: local and cluster counts differ by
    floating point); each run keeps its epoch, and epoch_spread() flags a reaction whose per-epoch references
    differ by more than EPOCH_FLAG_KCAL."""
    return r["reaction"]


EPOCH_FLAG_KCAL = 0.1


def epoch_spread(results: list[dict], ok, value) -> dict:
    """Numerics check across epochs: for each (reaction, method, seed) run in more than one epoch, the values per
    epoch; returned where they differ by > EPOCH_FLAG_KCAL. (Comparing each epoch's lowest over methods would
    compare methods whenever an epoch holds only some of them.)"""
    per = {}
    for r in results:
        if ok(r):
            per.setdefault((r["reaction"], r["method"], r["seed"]), {})[epoch_of(r)] = value(r)
    return {f"{k[0]}|{k[1]}|s{k[2]}": v for k, v in per.items()
            if len(v) > 1 and max(v.values()) - min(v.values()) > EPOCH_FLAG_KCAL}


def references(results: list[dict], extra: list[dict] | None = None) -> dict:
    """{reaction: {"barrier_kcal", "method", "seed", "path", "epoch"}} over verified TSs, pooled over epochs."""
    refs = {}
    for r in list(results) + list(extra or []):
        if r.get("status") != "verified":
            continue
        key = ref_key(r)
        if key not in refs or r["barrier_kcal"] < refs[key]["barrier_kcal"]:
            refs[key] = {"barrier_kcal": r["barrier_kcal"], "method": r["method"], "seed": r["seed"], "path": r.get("_path"),
                         "epoch": epoch_of(r)}
    return refs


def fail_reason(r: dict) -> str:
    if r["status"] == "verified":
        return "-"
    if r["status"] == "not_connected":
        return "irc_ends:" + "+".join(sorted(r.get("irc_ends") or []))
    if r["status"] == "timeout":
        return "timeout:" + (r.get("failure") or "").split(":")[0]
    f = r.get("failure") or ""
    phase = f.split(":")[0]
    if "first-order" in f or "imaginary modes" in f:
        return f"{phase}:not_first_order"
    return f"{phase}:{f.split(':')[1].strip() if ':' in f else f}"


def classify(r: dict, refs: dict) -> str:
    ends = sorted(r.get("irc_ends") or [])
    if r.get("status") == "not_connected" and ends in (["R", "other"], ["P", "other"]):
        return "step"          # a TS from one end to a new minimum: an intermediate, if the reaction is stepwise
    if r.get("status") != "verified":
        return "fail"
    ref = refs.get(ref_key(r))
    return "success" if r["barrier_kcal"] <= ref["barrier_kcal"] + TOL_KCAL else "partial"


def cost(r: dict, ratios: dict) -> dict:
    c = r["counts"]
    ratio = ratios.get(r["reaction"], {}).get("ratio", float("nan"))
    ge = c["grad"] + c["hess"] * ratio
    by_phase = {p: v["grad"] + v["hess"] * ratio for p, v in c["by_phase"].items()}
    return {"grad": c["grad"], "hess": c["hess"], "ratio": ratio, "cost_ge": ge, "by_phase_ge": by_phase,
            "method_ge": ge - by_phase.get("verify", 0.0)}


def _q(xs, q):
    return float(np.percentile(xs, q)) if xs else float("nan")


def site_group(site: str) -> str:
    """Coarse home of a calculation for the 'where calls go' table."""
    phase = site.split(":", 1)[0]
    s = site.split(":", 1)[1] if ":" in site else site
    if phase == "ts_refine" and "ase_opt" in s:
        return "Sella"
    if phase == "handoff_check":
        return "failed hand-off's verification"
    for key, name in (("mode_check", "hand-off mode check (Hessian)"), ("elem_check", "elementary-step check"), ("climb_refine", "climbing refinement"),
                      ("ts+pseudo_irc", "FSM-TS TS + pseudo-IRC"), ("fallback", "fallback method"),
                      ("split_pseudo_irc", "splitter pseudo-IRC"), ("split_irc", "splitter IRC"),
                      ("split_confirm_min", "splitter minimum check"), ("split_band_min", "splitter band minima"),
                      ("engine_server", "GSM string (server)"), ("modes", "FD Hessian (pseudo-IRC)"),
                      ("find_ts", "TS refinement"), ("sella", "Sella"), ("irc>minimize", "IRC end minimizations"),
                      ("irc", "IRC"), ("freq", "frequency check")):
        if key in s:
            return name
    return "band/string iterations" if phase == "band" else "energies of the TS and ends"


def summarize_methods(results: list[dict], refs: dict, ratios: dict) -> dict:
    by_m = defaultdict(list)
    for r in results:
        by_m[r["method"]].append(r)
    table = {}
    for m, rs in sorted(by_m.items()):
        cls = [classify(r, refs) for r in rs]
        costs = [cost(r, ratios) for r in rs]
        ok = [c for c, k in zip(costs, cls) if k == "success"]
        per_rxn = defaultdict(list)
        for r, k in zip(rs, cls):
            per_rxn[r["reaction"]].append(k)
        phase = Counter()
        where = Counter()
        for r, c in zip(rs, costs):
            for p, v in c["by_phase_ge"].items():
                phase[p] += v
            for site, v in r["counts"]["by_site"].items():
                where[f"{site.split(':')[0]} / {site_group(site)}"] += v["grad"] + v["hess"] * c["ratio"]
        tot = sum(phase.values()) or 1.0
        table[m] = {
            "runs": len(rs), "success": cls.count("success"), "partial": cls.count("partial"), "fail": cls.count("fail"),
            "step": cls.count("step"),
            "median_method_ge_success": _q([c["method_ge"] for c in ok], 50),
            "p90_method_ge_success": _q([c["method_ge"] for c in ok], 90),
            "success_rate": cls.count("success") / len(rs),
            "reactions": len(per_rxn), "reactions_all_seeds": sum(all(k == "success" for k in v) for v in per_rxn.values()),
            "reactions_any_seed": sum(any(k == "success" for k in v) for v in per_rxn.values()),
            "median_cost_ge_success": _q([c["cost_ge"] for c in ok], 50), "p90_cost_ge_success": _q([c["cost_ge"] for c in ok], 90),
            "median_grad_success": _q([c["grad"] for c in ok], 50), "p90_grad_success": _q([c["grad"] for c in ok], 90),
            "median_hess_success": _q([c["hess"] for c in ok], 50),
            "median_cost_ge_all": _q([c["cost_ge"] for c in costs], 50), "p90_cost_ge_all": _q([c["cost_ge"] for c in costs], 90),
            "median_wall_s_success": _q([r["wall_s"] for r, k in zip(rs, cls) if k == "success"], 50),
            "median_cold_s": _q([r["cold_s"] for r in rs if r.get("cold_s") is not None], 50),
            "median_eval_share_of_wall": _q([r["counts"]["eval_wall_s"] / r["wall_s"] for r in rs if r["wall_s"] > 0], 50),
            "core_hours": sum(r["wall_s"] * r.get("cores", 1) for r in rs) / 3600.0,
            "phase_share": {p: v / tot for p, v in sorted(phase.items())},
            "where": {k: v / tot for k, v in where.most_common(8)},
            "fail_reasons": dict(Counter(fail_reason(r) for r, k in zip(rs, cls) if k == "fail").most_common()),
        }
    return table


def markdown(table: dict, title: str) -> str:
    lines = [f"### {title}", "",
             "| method | runs | success | partial | step | fail | rxns solved (any seed / all seeds) | median cost (grad-eq) | p90 cost | median band+refine (grad-eq) | p90 band+refine | median grads | p90 grads | median Hessians | median wall s (1 core) | core-h |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, t in table.items():
        lines.append(f"| {m} | {t['runs']} | {t['success']} ({100 * t['success_rate']:.0f}%) | {t['partial']} | {t['step']} | {t['fail']} | "
                     f"{t['reactions_any_seed']} / {t['reactions_all_seeds']} of {t['reactions']} | {t['median_cost_ge_success']:.0f} | "
                     f"{t['p90_cost_ge_success']:.0f} | {t['median_method_ge_success']:.0f} | {t['p90_method_ge_success']:.0f} | "
                     f"{t['median_grad_success']:.0f} | {t['p90_grad_success']:.0f} | "
                     f"{t['median_hess_success']:.0f} | {t['median_wall_s_success']:.1f} | {t['core_hours']:.2f} |")
    lines += ["", "Where the cost goes (share of grad-equivalents, all runs):", ""]
    for m, t in table.items():
        ph = ", ".join(f"{p} {100 * v:.0f}%" for p, v in t["phase_share"].items())
        wh = "; ".join(f"{k} {100 * v:.0f}%" for k, v in t["where"].items())
        lines.append(f"- **{m}**: {ph}. Top: {wh}. Time inside the engine: {100 * t['median_eval_share_of_wall']:.0f}% of warm wall "
                     f"(median); cold first-run cost per process {t['median_cold_s']:.1f} s (median, where recorded). Fails: {t['fail_reasons'] or '-'}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--split", default="dev", choices=["dev", "heldout", "all"])
    ap.add_argument("--refs-extra", nargs="*", default=[], help="result roots whose verified TSs only join the references")
    ap.add_argument("--out", default=None)
    ap.add_argument("--epoch-alias", nargs="*", default=[], metavar="NEW=OLD",
                    help="score epoch NEW as OLD (only when `git diff OLD NEW -- mepd` is empty and axtb/level agree)")
    a = ap.parse_args()
    EPOCH_ALIASES.update(dict(x.split("=", 1) for x in a.epoch_alias))
    from methods import DIAGNOSTIC

    results = [r for r in load_results([Path(p) for p in a.roots]) if r["method"] not in DIAGNOSTIC]
    extra = load_results([Path(p) for p in a.refs_extra])
    ratios = json.loads((HERE / "set" / "hess_ratio.json").read_text())["ratios"]
    refs = references(results, extra)          # references always over every split and method read
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        old = json.loads((out / "refs.json").read_text())["refs"] if (out / "refs.json").exists() else {}
        moved = {k: {"was": old[k]["barrier_kcal"], "now": v["barrier_kcal"]} for k, v in refs.items()
                 if k in old and abs(old[k]["barrier_kcal"] - v["barrier_kcal"]) > 1e-6}
        spread = epoch_spread(list(results) + list(extra), lambda r: r.get("status") == "verified", lambda r: r["barrier_kcal"])
        (out / "refs.json").write_text(json.dumps({"tolerance_kcal": TOL_KCAL, "pooled_over_epochs": True, "refs": refs,
                                                   "moved_since_last": moved, "epoch_spread_over_0.1_kcal": spread},
                                                  indent=1) + "\n")
        if spread:
            print(f"WARNING: per-epoch references differ by > {EPOCH_FLAG_KCAL} kcal/mol: {spread}")
    chosen = [r for r in results if a.split == "all" or r.get("split") == a.split]
    table = summarize_methods(chosen, refs, ratios)
    md = markdown(table, f"NEB speed baselines, {a.split} set ({len({r['reaction'] for r in chosen})} reactions)")
    print(md)
    if out:
        (out / f"summary_{a.split}.json").write_text(json.dumps(table, indent=1) + "\n")
        (out / f"summary_{a.split}.md").write_text(md)
        rows = []
        for r in chosen:
            c = cost(r, ratios)
            rows.append({"reaction": r["reaction"], "method": r["method"], "seed": r["seed"], "class": classify(r, refs),
                         "reason": fail_reason(r), "barrier_kcal": r.get("barrier_kcal"),
                         "ref_kcal": (refs.get(ref_key(r)) or {}).get("barrier_kcal"),
                         "grad": c["grad"], "hess": c["hess"], "cost_ge": c["cost_ge"], "wall_s": r["wall_s"],
                         "irc_ends": r.get("irc_ends"), "band": {k: (r.get("band") or {}).get(k) for k in ("converged", "path_method_used", "fallback_reason", "is_elem_step")}})
        (out / f"runs_{a.split}.json").write_text(json.dumps(rows, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
