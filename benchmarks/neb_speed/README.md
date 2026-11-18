# NEB speed benchmark (team42)

The instrument every NEB optimizer arm is scored on. Level: g-xTB 2.0.1 through axtb, g-xTB conventions,
1 thread per path (`common.LEVEL`). Rules and scoring: team42 BRIEF.md.

## The set

`set/set.json`: 39 reactions (3-37 atoms), from `sources.json`: Birkholz & Schlegel 2015 (20), Zimmerman
2013 (11), Transition1x (3, random draw, `sample_t1x.py`), mepd systems / classics from SMILES (5).
Categories (pericyclic, H transfer, addition/elimination, multi-bond, two-barrier candidates, T1x) were
assigned before any run. `split.json`: 24 development / 15 held-out, by `split.py`'s rule (fixed before
any run). Arms tune on development only. `prepare.py` minimized every end at the level
(`set/prepare_log.json`); `calibrate.py` measured each molecule's Hessian/gradient wall ratio
(`set/hess_ratio.json`).

## Running

```bash
export PYTHONPATH=<worktree>                      # mepd venv python
python run_one.py REACTION METHOD SEED OUTDIR     # one run -> OUTDIR/result.json, records.jsonl, band/ts/irc xyz
python run_set.py OUT --methods neb_cg fsm_ts --split dev --seeds 0 1 2 --cores 8-15
python score.py OUT [OTHER_RESULTS ...] --split dev --out OUT/score
python cluster/make_run.py ~/afh-runs/<run> --methods ... --seeds 0 1 2   # AFH cluster run dir
```

Run every measurement under `data/runs/explorer-team/bin/recorded.py`.

## Adding an arm

Register a `methods.Method` (a `run_band(R, P, engine, seed, outdir) -> Band` and its full `settings(seed)`;
optionally its own `refine`). An arm that follows BRIEF's interface calls the evaluate boundary directly:
`engine.evaluate(X_list, image_ids) -> (E, G)` (`evaluate.Evaluator`), one batch per step; it is counted
there, by phase and call site. Today's mepd methods run on `evaluate.counted_engine`, mepd's engine with
every calculation routed through the same boundary.

A method may also give a `fallback(band, engine, outdir) -> Band` (team42/handoff): when its refiner fails, the
TS is not first order, or the verified ends leave the band's saddle (R+R, P+P, two new minima), run_one relabels
that verification `handoff_check` (counted in the method's cost, not in the common verification), calls the
fallback once (phase band) and refines and verifies its guess again. Ends R/P + a new minimum are an
intermediate (scored "step"), not a fall-back.

## The hand-off arm (team42/handoff)

`handoff_gate.py` (pure functions of coordinates, energies, gradients and a Hessian) and `handoff.py` (mepd's
NEB wrapped, neb.py unchanged): climbing image on during the run, gated early stop, hand-off to mepd.find_ts
(qcopt) or Sella, fallback to the band. Methods `handoff`, `handoff_sella`, `handoff_noalign` and the sweep
grid `ho_c<climb>_s<stop>_a<cos|off>_l<latch>[_sella]`; recommended `handoff_rec`. On team42/core's neb_core:
`core_handoff` (recommended), `core_handoff_sella`, grid `coreho_s<stop>_a<cos|off>`. Tests:
tests/test_handoff_gate.py, tests/test_handoff_run.py.

## What a run records

Gradients (every phase: band, TS refinement, verification), Hessians computed and cache hits, by phase and
call site; wall time per phase on 1 core; the evaluate batches (steps); the method's own convergence and
fallback info; the numerics epoch (mepd commit + diff hash, axtb version, conventions, GSM binary hash) and
the method's full settings. `score.py` takes the reference barrier per reaction as the lowest verified TS
over all results read (union over methods and seeds, per epoch) and classifies each run success / partial /
step / fail. Headline cost: gradients + Hessians x the molecule's ratio (gradient equivalents).
