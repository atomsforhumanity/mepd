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

## The combination (team42/combine)

Kept from the arms (the rest lost on the dev split; their results stay in team42/<arm>/runs/):
- team42/core: `mepd/pathminimizers/neb_core.py` (FIRE 2.0, CG control, rigid-motion-free tangent, DyNEB,
  climbing during the run); method `core_fire_rt_dyneb_ci` (and `_rec` inside MSMEP).
- team42/handoff: `handoff_gate.py` (pure gate) and `handoff.py`: `core_handoff`, the gate on neb_core with a
  hand-off to mepd.find_ts (qcopt) and a fall-back to the band; `core_handoff_n9` the same from a 9-image
  geodesic start (team42/start's image count). Tests: tests/test_handoff_gate.py, tests/test_handoff_run.py.
- team42/split: `split_rules.py`, `splitter.py`: `split_ho_irc` (core_handoff band -> TS -> mepd.irc -> split
  at a new minimum), `split_ho_irc_n9`. Tests: tests/test_splitter.py, tests/test_identity.py.

## What a run records

Gradients (every phase: band, TS refinement, verification), Hessians computed and cache hits, by phase and
call site; wall time per phase on 1 core; the evaluate batches (steps); the method's own convergence and
fallback info; the numerics epoch (mepd commit + diff hash, axtb version, conventions, GSM binary hash) and
the method's full settings. `score.py` takes the reference barrier per reaction as the lowest verified TS
over all results read (union over methods and seeds, per epoch) and classifies each run success / partial /
step / fail. Headline cost: gradients + Hessians x the molecule's ratio (gradient equivalents).

## Multi-step part (Jan, 2026-11-17)

`set_ms/set.json`: 18 reactions that must split, fixed before any multi-step run (`ms_sources.json`):
10 two-step chains of Zimmerman reactions sharing a reactant (`ms_build.py`: P_a -> X -> P_b, both steps and
X checked to exist at the level; its rule is in its docstring), 4 literature/textbook mechanisms from SMILES
(imine via carbinolamine, aldol via the enol, acetal via the hemiacetal, Staudinger via the zwitterion), and
the single set's 4 reactions whose baseline TSs led to new minima. `set_ms/split.json`: split.py's rule per
category; the 4 from the single set keep their split. `ms_prepare.py` builds it.

```bash
python run_set.py OUT --part multi --methods fsm_ts_rec fneb_rec ... --split dev --cores 20-23
python score_ms.py OUT --split dev --out OUT/score
```

A multi-step run (`run_one.run_route`, chosen by the reaction's part) runs the method's route: for the
`*_rec` methods, mepd's recursive splitting (MSMEP, as `mepd run --recursive`), every band, check and split in
the band phase; for the others their single band (no splitting, reported as is). Each leaf's TS is then
refined and verified between the leaf's own two minima. `score_ms.py` scores the whole decomposition: every
step verified, the steps chained R -> ... -> P, rate-limiting barrier within 0.5 kcal/mol of the reference
route (lowest over all methods' verified routes); also intermediates found / missed / extra against the
reference, spurious splits (an intermediate equal to a neighbour: a conformer split), missed splits (a step
whose TS leads to a new minimum), path searches, and the total cost.

### An arm inside the splitting loop

```python
from methods import METHODS, recursive_method

def my_minimizer(initial_chain, inputs, engine):      # one piece of the route
    return MyPathMinimizer(initial_chain, engine, ...)  # optimize_chain() -> ElemStepResults,
                                                        # .chain_trajectory, .optimized, optional .ts_node
METHODS["my_arm_rec"] = recursive_method("my_arm_rec", "NEB", minimizer=my_minimizer)
```

MSMEP keeps doing the interpolation of each piece, the splits at minima and the recursion; the arm decides
when its band is done and whether it is elementary (`mepd.elementarystep.check_if_elem_step` on its band, or
its own check returning an `ElemStepResults` with `minimization_results` to split at). Calculations go
through the same evaluate boundary as single steps (`engine.evaluate`). Test:
`tests/test_counting.py::test_an_arm_minimizer_runs_inside_the_splitting_loop`.
