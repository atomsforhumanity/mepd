# team42/combine: the winning pieces in one optimizer, dev re-measure, held-out once

Brief: ../BRIEF.md (all rules), plus the orchestrator's combine brief (2026-11-17): local cores 4-15 only, no
cluster, every measurement under bin/recorded.py, commits as jandestrada, no pushes, sealed set untouched.
Worktree /home/user/astera/data/worktrees/team42-combine, branch team42/combine from origin/develop 3794858.
Python /home/user/astera/mepd/.venv/bin/python (axtb 0.1.0), PYTHONPATH=<worktree>:<worktree>/benchmarks/neb_speed.
Skills: afh-research. Runs: runs/<name>/ (each under recorded.py, provenance/ inside).

## Branch
- e639d00 merge team42/split dc5a6cc (contains bench 1e6a390, handoff 512b256, core 012617d; only adds
  benchmarks/neb_speed/, mepd/pathminimizers/neb_core.py, tests/test_neb_core.py: no conflicts with develop).
  team42/start 6bba7d4 not merged: the 9-image setting needed only an `nimages` argument (below).
- 459a823 kept the winners, dropped what lost on dev: neb_core's L-BFGS; core variants other than
  core_fire_rt_dyneb_ci (+_rec); the neb.py hand-off arm, its Sella refiner and threshold grids; split_ho
  (pseudo-IRC). Added `nimages` to core_handoff_method / split_method (core_handoff_n9, split_ho_irc_n9).
  tests/test_neb_core.py now compares with develop's chainhelpers on the rigid-motion-free tangent (9eda03d made
  it neb.py's): same forces and metrics to 1e-12 (the old comparison, without it, failed on the new develop).
  New test: test_handoff_run.py::test_core_handoff_n9_starts_from_nine_images.
- Full suite at 459a823 (pinned 4-11, -n 8; tests + benchmarks/neb_speed/tests): 1835 passed, 6 skipped,
  1 failed: test_channels_parallel_workers_auto_coordinates_with_workers, the known taskset artifact.
  runs/suite_459a823.log.
- Numerics epoch of every run here: mepd-5770e5d34f/axtb-0.1.0/gxtb (mepd/ tree at 459a823), g-xTB via axtb,
  gxtb conventions, 1 thread per path, one path per core.

## Dev re-measure (2026-11-18; dev split: 24 single-step + 9 multi-step, seeds 0-2)
Runs: runs/dev_single (neb_cg fsm_ts fneb core_handoff core_handoff_n9; cores 4-12), runs/dev_multi
(neb_cg_rec fsm_ts_rec fneb_rec; started on cores 13-15; its run_set was stopped at 26/79 because three
neb_cg_rec runs held all 3 cores for 30 min; the rest resumed into the same folder as runs/dev_multi_resume1
(cores 4-12) and dev_multi_resume2 (cores 4-15); the three in-flight runs finished on their own), runs/dev_split
(split_ho_irc, both parts, cores 4-12, timeout 1800 s). Scores: runs/score_dev/{single_dev,multi_dev}.md (+ .json),
by analyze.py / analyze_ms.py (score.py / score_ms.py rules; references pooled with every earlier team42 result
on these reactions: extra_single.lst, extra_multi.lst; no epoch spread > 0.1 kcal/mol).

Single-step dev (72 runs each; band+refine = all phases but the common verification; grad-eq of successes):

| method | S / P / step / F | solved any / every seed | band+refine med / p90 | all-in med / p90 | warm wall s med / p90 |
|---|---|---|---|---|---|
| neb_cg (develop) | 58 / 3 / 3 / 8 | 20 / 18 | 692 / 1066 | 940 / 1550 | 4.7 / 13.6 |
| fsm_ts | 57 / 4 / 5 / 6 | 19 / 19 | 245 / 330 | 482 / 702 | 4.3 / 8.4 |
| fneb | 57 / 6 / 4 / 5 | 19 / 19 | 182 / 265 | 456 / 627 | 6.5 / 15.1 |
| core_handoff | 60 / 3 / 4 / 5 | 20 / 20 | 109 / 254 | 404 / 664 | 1.9 / 5.4 |
| core_handoff_n9 | 60 / 1 / 7 / 4 | 20 / 20 | 106 / 374 | 400 / 850 | 2.2 / 6.5 |
| split_ho_irc | 60 / 3 / 3 / 6 | 20 / 20 | 351 / 593 | 583 / 942 | 3.0 / 10.2 |

Paired band+refine (geo-mean ratio on runs both solve): core_handoff vs neb_cg 0.18, fsm_ts 0.51, fneb 0.65,
core_handoff_n9 0.91 (n9 vs 10: 1.10, median 0.98; n9 turns zm016 s1/s2 into R+other steps, p90 374 vs 254).
split_ho_irc vs neb_cg 0.49, fsm_ts 1.38, fneb 1.77 (its band+refine holds the splitter's IRC; all-in 0.58 / 1.10 /
1.23). No run lost by core_handoff or split_ho_irc against any baseline; they gain bs10_grignard x3 (fsm_ts / fneb
partial) and bs16 s0, claisen s0 (neb_cg).

Multi-step dev (27 routes each):

| method | S / P / F | any / every seed of 9 | band+splits+refine med / p90 | all-in med / p90 | total route cost | intermediates found / missed / extra | spurious / missed splits | warm wall s med / p90 |
|---|---|---|---|---|---|---|---|---|
| neb_cg_rec | 8 / 2 / 17 | 4 / 2 | 2063 / 2817 | 2404 / 3299 | 595053 | 18 / 15 / 9 | 0 / 8 | 11.9 / 14.1 |
| fsm_ts_rec | 17 / 7 / 3 | 6 / 5 | 651 / 1579 | 1131 / 2543 | 49722 | 22 / 11 / 12 | 0 / 2 | 10.7 / 42.0 |
| fneb_rec | 12 / 3 / 12 | 4 / 4 | 327 / 594 | 693 / 1110 | 17064 | 7 / 26 / 0 | 0 / 6 | 14.7 / 19.4 |
| split_ho_irc | 18 / 6 / 3 | 7 / 5 | 615 / 1984 | 1015 / 3175 | 47124 | 26 / 7 / 4 | 0 / 1 | 4.0 / 24.5 |

Paired band+splits+refine: split_ho_irc vs fsm_ts_rec 0.90 on 14 (gains zmc_011_015 s1/s2, zmc_042_045 s1,
zmc_088_092 s2; loses ms_aldol_enol x3: 74.6 vs 73.9, a 0.7 kcal/mol higher TS of the same step), vs fneb_rec 1.46
on 12 (gains 6, loses 0), vs neb_cg_rec 0.24 on 7 (gains 11, loses zmc_039_040 s2).
Against the arms (older epoch): core_handoff, split_ho_irc, fsm_ts(_rec), fneb(_rec) reproduce the arms' numbers
(neb_core and FSM-TS/FNEB numerics unchanged by develop's fixes). neb_cg changed: single 57 -> 58 S, 891/4908 ->
692/1066; neb_cg_rec 6 -> 8 S. Two neb_cg_rec timeouts (zmc_088_092 s0/s1, 1800 s) and one mepd failure inside
its band (ms_aldol_enol s0: EnergiesNotComputedError; bench saw the same error on neb_cg_rec zmc_042_045 s2).
Wall times: dev_multi baselines ran partly 3 per 3 cores and partly beside other runs; warm walls are per path on
1 core but the machine load differed between batches.
Dev compute: 2.93 core-h (sum of warm walls of all dev runs) on cores 4-15.

## PRE-REGISTRATION (written and committed before any held-out run; nothing below changes after it)

Final method: **split_ho_irc** at team42/combine 459a823 (the code that runs; this notes commit adds only
documentation and scorers under benchmarks/neb_speed/combine/), numerics epoch mepd-5770e5d34f/axtb-0.1.0/gxtb:
team42/core's neb_core (optimizer "fire", rigid_tangent True, freeze "dyneb", climb "during", every other
NEBSettings default), the 10-image mepd geodesic start (GIInputs defaults, random_seed = seed), team42/handoff's
gate (GateParams defaults: stop_frac 0.5, cos_min 0.7, latch 2, recheck_factor 0.5, max_checks 3,
min_drop_kcal 0.5; climb_frac 0 and rigid_tangent True as core_handoff_method sets them) handing off to
mepd.find_ts (qcopt, TSInputs().find_ts_keywords), fall-back to the band, and team42/split's IRC-driven splitter
(SplitParams connect "irc", max_depth 5, max_leaves 8, max_minimum_kcal 150, band_min_drop_kcal 0.5,
pseudo_irc_bohr 0.3), species identity rule 1 (dc5a6cc). Every parameter of it and of the baselines, per seed:
final_settings.json (level: g-xTB, axtb backend, gxtb conventions, 1 thread).
Reported beside it, single-step only: **core_handoff** (the same band and gate without the splitter: the
band-only form; not a second final method).
Why (dev only): split_ho_irc has the most multi-step successes (18 vs fsm_ts_rec 17), the most intermediates found
(26) and fewest missed splits (1), 0.90x fsm_ts_rec's cost on shared routes, and on single steps the top success
count (60/72, = core_handoff, no run lost to any baseline); deployment splits. 10 images, not 9: n9 is 1.10x
(geo-mean) of 10 images with p90 374 vs 254 and two more step outcomes.

Held-out run (once): runs/heldout.sh as committed beside this file: the 15 single-step held-out reactions with
neb_cg fsm_ts fneb core_handoff split_ho_irc (cores 4-9, timeout 3600 s) and the 9 multi-step held-out
reactions with neb_cg_rec fsm_ts_rec fneb_rec split_ho_irc (cores 10-15, timeout 1800 s), seeds 0-2, all under
recorded.py. Develop's methods are the baselines (neb_cg = develop's fixed NEB-CG).
Scoring (fixed now): analyze.py / analyze_ms.py as committed (score.py / score_ms.py rules: success within
0.5 kcal/mol of the lowest verified TS / route; rule 1 species identity), references pooled over the held-out runs
here and every earlier result on those reactions (extra_single.lst, extra_multi.lst: bench's 7-method cluster runs
seeds 0-2 included). Sensitivity, also reported: references from this held-out run only. Headline numbers:
success / partial / step / fail; band+refine grad-eq median / p90 of successes; paired geo-mean ratio vs each
baseline on runs both solve, runs only one solves; multi-step success / partial / fail, intermediates
found / missed / extra, spurious / missed splits, total route cost; warm wall per path on 1 core. bs03 (Cope) and
bs07 (CP + ethylene) are reported whatever happens.
Rules after: no tuning on held-out results; a harness crash (not a bad result) is fixed, said so, and every
affected run is rerun.
