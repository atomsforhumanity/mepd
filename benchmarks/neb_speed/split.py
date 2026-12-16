"""Development / held-out split of the NEB speed set, by a rule fixed before any run (2026-11-17).

Rule: within each category of sources.json, order the reactions by sha256("team42-split:" + id);
positions 0, 3, 6, ... of that order are held out (about one third of each category), the rest
are development. Arms tune on development only; held-out is scored once, at the end.
A reaction prepare.py drops leaves both sets; nothing is redrawn.

    python split.py        # writes split.json beside it
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def split(reactions: list[dict]) -> dict:
    by_cat = defaultdict(list)
    for r in reactions:
        by_cat[r["cat"]].append(r["id"])
    out = {}
    for cat, ids in by_cat.items():
        for k, rid in enumerate(sorted(ids, key=lambda i: hashlib.sha256(f"team42-split:{i}".encode()).hexdigest())):
            out[rid] = "heldout" if k % 3 == 0 else "dev"
    return out


if __name__ == "__main__":
    reactions = json.loads((HERE / "sources.json").read_text())["reactions"]
    s = split(reactions)
    doc = {"rule": __doc__.strip().splitlines()[2:6], "split": dict(sorted(s.items())),
           "counts": {k: sum(v == k for v in s.values()) for k in ("dev", "heldout")}}
    (HERE / "split.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(doc["counts"])
    for cat in sorted({r["cat"] for r in reactions}):
        print(cat, [r["id"] for r in reactions if r["cat"] == cat and s[r["id"]] == "heldout"])
