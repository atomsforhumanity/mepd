"""Diagnostic for the multi-step part: does the first guess show an intermediate? For each multi-step reaction,
the seeded geodesic path every mepd NEB run starts from (GIInputs defaults, seed 0), its energies, and its
interior local minima (an image lower than both neighbours). Not counted, not a run.

    python ms_diag.py [--out set_ms/guess_minima.json]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import HARTREE_TO_KCAL, load_end, load_set, make_engine  # noqa: E402


def main():
    import mepd

    from methods import _initial_chain, _run_inputs
    from mepd.msmep import MSMEP
    from multistep import _local_minima

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "set_ms" / "guess_minima.json"))
    a = ap.parse_args()
    mepd.set_threads(1)
    eng = make_engine()
    out = {}
    for r in load_set():
        if r["part"] != "multi":
            continue
        R, P = load_end(r["id"], "reactant"), load_end(r["id"], "product")
        ri = _run_inputs("NEB", 0)
        ri.engine = eng
        path = MSMEP(inputs=ri)._create_interpolation(_initial_chain(R, P, ri))
        E = mepd.energies(path.nodes, eng)
        rel = [(float(e) - float(E[0])) * HARTREE_TO_KCAL for e in E]
        out[r["id"]] = {"energies_kcal": [round(x, 2) for x in rel], "interior_minima": _local_minima(rel)}
        print(r["id"], out[r["id"]]["interior_minima"], [round(x) for x in rel])
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
