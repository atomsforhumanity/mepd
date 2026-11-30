"""Relabel the IRC ends of finished runs with the current common.end_label (after the end-identity rule
changed) and update result.json in place; the previous labels are kept as irc_ends_prev.

    python relabel.py RESULTS_DIR [...]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import end_label, load_end, signature  # noqa: E402


def main(roots):
    import mepd

    ends = {}
    changed = 0
    for root in roots:
        for fp in sorted(Path(root).rglob("result.json")):
            r = json.loads(fp.read_text())
            f = fp.parent / "irc_ends.xyz"
            if not f.exists() or r.get("irc_ends") is None:
                continue
            rid = r["reaction"]
            if rid not in ends:
                ends[rid] = (load_end(rid, "reactant"), load_end(rid, "product"))
            R, P = ends[rid]
            nodes = mepd.read_frames(f, charge=R.structure.charge, multiplicity=R.structure.multiplicity)
            labels = [end_label(n, R, P) for n in nodes]
            if labels != r["irc_ends"]:
                changed += 1
                r.setdefault("irc_ends_prev", r["irc_ends"])
                r["irc_ends"] = labels
                r["connects"] = sorted(labels) == ["P", "R"]
                if r["status"] in ("verified", "not_connected"):
                    r["status"] = "verified" if r["connects"] else "not_connected"
                fp.write_text(json.dumps(r, indent=1, default=str) + "\n")
                print(fp.parent, r["irc_ends_prev"], "->", labels)
    same = [rid for rid, (R, P) in ends.items() if signature(R) == signature(P)]
    print(f"{changed} relabelled; reactions whose ends share a signature: {same or 'none'}")


if __name__ == "__main__":
    main(sys.argv[1:])
