# team42/control: the IRC-driven splitter on FSM-TS (attribution control)

Jan (2026-11-18): "try the new splitter you proposed using FSM-TS". Question: split_ho_irc (core_handoff band +
IRC-driven splitter) verified 20/27 held-out multi-step routes vs fsm_ts_rec's 9. The audit (../audit/NOTES.md,
finding 4) says the gain probably belongs to the splitter, which no baseline was given. This control gives the
same splitter to FSM-TS and measures how much of the gain the splitter alone carries, and whether the
core_handoff band adds anything on top.

Brief: ../BRIEF.md rules; local cores 16-23 only, every measurement under bin/recorded.py, commits as
jandestrada, no pushes, sealed set untouched, < ~4 core-h.
Worktree /home/user/astera/data/worktrees/team42-control, branch team42/control from team42/combine 0866b2f.
Python /home/user/astera/mepd/.venv/bin/python (axtb 0.1.0), PYTHONPATH=<worktree>:<worktree>/benchmarks/neb_speed.
Runs: data/runs/explorer-team/team42/control/runs/<name>/ (each under recorded.py, provenance/ inside).

## PRE-REGISTRATION (committed before any run of the new methods; nothing below changes after results)

### Code (the only changes vs 0866b2f)
- methods.py mepd_method: the Band it returns keeps the path minimizer object as `resume` (not recorded; no
  baseline uses it: mepd methods have no `fallback`, so run_one never reads it).
- splitter.py: `split_method(..., band_method=None)`: the splitter on any band Method (None: core_handoff, as
  before; split_ho_irc's recorded settings are byte-identical to final_settings.json for seeds 0-2).
  `fsm_ts_band(name, path_min_inputs=None)`: FSM-TS as the splitter's band. Two registrations:
  - **split_fsm_irc**: SplitParams(connect="irc") = connect irc, max_depth 5, max_leaves 8, max_minimum_kcal 150,
    band_min_drop_kcal 0.5, pseudo_irc_bohr 0.3 (the same object split_ho_irc uses), band = FSM-TS with mepd's
    defaults exactly as the `fsm_ts` method runs it (RunInputs(path_min_method="FSM-TS"), GIInputs defaults with
    random_seed = seed: the same 10-image geodesic start; FSM-TS's own TS search, pseudo-IRC and GSM fall-back).
  - **split_fsm_irc_nopirc**: the same with FSM-TS's path_min_inputs do_elem_step_checks = False (FSM-TS stops
    after the FSM string: no TS search of its own, no pseudo-IRC, no internal GSM fall-back).
- tests/test_split_fsm.py (3 tests: settings equal fsm_ts's / split_ho_irc's; both run end to end on bs18_sn2 and
  verify the same TS; fsm_ts_band's string, guess and one fall-back).
- Numerics epoch: mepd/ untouched, so mepd-5770e5d34f/axtb-0.1.0/gxtb, the combine runs' epoch (checked:
  common.numerics_epoch() in this worktree gives it; same GSM binary sha 28a376fb8a88bad6). g-xTB via axtb, gxtb
  conventions, 1 thread per path, one path per core. Combine runs are therefore not rerun.
- Exact settings per seed: control/settings.json (written by the harness's own settings(seed)).

### What differs from split_ho_irc (everything else is the same code path)
1. Band: FSM-TS instead of core_handoff (neb_core FIRE + DyNEB + climbing + gate). Inside FSM-TS, per mepd
   defaults: FSM string (3 beads per growth, 3 minimization steps, max 20 growths), its TS optimization from the
   string's highest image (qcopt via the g-xTB engine, exact Hessian at the start, fmax 0.001 eV/A, maxiter 500),
   its pseudo-IRC (Hessian from gradients for g-xTB, 0.3 bohr push, both sides minimized) and its fall-back to
   GSM (NEB if GSM fails) when the TS optimization fails, is not first order, or its pseudo-IRC ends are both one
   end / lead to an earlier species.
2. Guess handed to the splitter's refiner: fsm_ts's own guess (the harness's mepd_method rule): FSM-TS's TS when
   its pseudo-IRC called the pair elementary, otherwise the highest image of the path it ended on (FSM's string
   when its pseudo-IRC found a new species: mepd discards that TS, so the splitter optimizes again from the same
   image: a duplicated TS search, charged; the GSM/NEB path after FSM-TS's fall-back). The refiner is the same as
   split_ho_irc's and fsm_ts's ts_refine: mepd.find_ts at `mepd ts` defaults.
3. FSM-TS's own split verdict is not used: the splitter's IRC decides (that is the point of the control). Its
   pseudo-IRC still runs (mepd default) and is charged; cost is also reported without those sites.
4. Band interior minima (the splitter's band split): read on FSM-TS's own string (the FSM path the TS came from,
   not FSM-TS's [R, TS, P] summary), or on the GSM/NEB path after its fall-back.
5. The hand-off gate's no-intermediate rule: no equivalent (FSM-TS has no early stop; FSM always finishes its
   string). Nothing added.
6. Fall-back / retry (the splitter's one retry when the IRC ends are A+A, B+B, ...): core_handoff continues its
   stopped band; FSM-TS gets its own fall-back: GSM on the piece (NEB if GSM fails), mepd's FSMTS._fallback,
   only when the band is still FSM's path (a band that is already GSM/NEB, or FSM failed, has none: once, as
   core_handoff has none for a band it did not stop). In _nopirc the GSM fall-back inherits
   do_elem_step_checks = False (mepd shares that key with its fall-back).
7. FSM-TS's ancestor check (pairs split above: "earlier") is never set by the splitter (it is MSMEP's); the
   splitter's own behind/ahead labels and shortcuts cover that case, as for split_ho_irc.
8. _nopirc: the TS search starts from the same image FSM-TS's own TS optimization starts from (the string's
   highest image); only the optimizer call differs (find_ts, the same qcopt route + frequency check), and the
   cases where FSM-TS's pseudo-IRC would have sent the pair to GSM go straight to the splitter's IRC (and its
   retry to GSM).

### Runs (once; control/runs.sh as committed)
Both new methods, seeds 0-2: multi-step dev 9 + held-out 9 (timeout 1800 s, as combine's dev_split / ho_multi),
then single-step dev 24 + held-out 15 (timeout 3600 s, as ho_single). Cores 16-23 (run_set --cores 16-23, one
path per core), all under recorded.py. 342 runs. Stop and report if compute would pass ~4 core-h.

### Scoring (fixed now)
- Team scorers as committed: combine/analyze.py (score.py: success within 0.5 kcal/mol of the lowest verified TS,
  pooled refs) and combine/analyze_ms.py (score_ms.py, rule 1 species identity, pooled route refs). Roots: the
  control runs + combine runs (dev_single, dev_split, dev_multi, ho_single, ho_multi); refs-extra: combine's
  extra_single.lst / extra_multi.lst + audit/runs1. Methods compared: split_fsm_irc, split_fsm_irc_nopirc,
  split_ho_irc, fsm_ts_rec, fsm_ts, core_handoff (+ neb_cg/fneb rows as scored).
- Multi-step, per split and pooled: success / partial / fail; reactions solved on any / every seed;
  intermediates found / missed / extra; spurious / missed splits; band+splits+refine median / p90 of successes;
  total route cost (all routes) / successes; all-in; warm wall. Per reaction (successes out of 3 seeds):
  better / worse / tied vs split_ho_irc and vs fsm_ts_rec, two-sided sign test on reactions. Every number also
  without zmc_016_027 and zmc_030_031 (dev/held-out overlap), and with strict species identity (rule 1 off:
  audit a5_rule1.py's relabelling of IRC ends and chain joins) as a sensitivity check.
- Cost with and without FSM-TS's pseudo-IRC sites (audit a2_paired.py's rule: sites containing
  "ts+pseudo_irc>min" or "ts+pseudo_irc>modes"; and "elem_check" sites of its fall-back).
- Single-step: score.py classes and cost (band+refine, all-in) as the combine tables; also each method's own
  connectivity checks removed (sites listed in the report); spurious splits = single-step runs whose route split
  (more than one leaf) on a reaction that every other method solves as one step.
- The answer: fraction of split_ho_irc's held-out (and dev) multi-step success gain over fsm_ts_rec that
  split_fsm_irc reproduces = (S_fsm_irc - S_fsm_ts_rec) / (S_ho_irc - S_fsm_ts_rec), counted on reactions as well
  as routes; band effect = split_ho_irc vs split_fsm_irc (success per reaction, cost on shared successes).
- Harness crash (not a bad result): fixed, said so, every affected run rerun. No tuning on results.

Pre-registration committed: team42/control 59f9b5c (2026-11-18), before any run of the new methods.

## Results (2026-11-18, run once as pre-registered)
Runs: runs/c_multi (108 routes, 322 s wall on cores 16-23), runs/c_single (234 runs, 539 s), both under
recorded.py. No harness crash: rc 0 for all 342, no failed/timeout status; nothing rerun. Epoch of every run
mepd-5770e5d34f/axtb-0.1.0/gxtb (= combine's). Compute 1.50 core-h warm wall + 0.28 core-h cold start, plus
scoring and the suite (~0.4 core-h).
Scores: runs/score/control.md (+ .json; control/analyze_control.py), and the team tables runs/score/
{multi,single}_{dev,heldout}.md (combine/analyze_ms.py, analyze.py, unchanged). Pooled references with my runs
added change no class of any combine method (split_ho_irc 20/5/2 and 18/6/3, fsm_ts_rec 9/9/9 and 17/7/3, single
tables identical to combine's); new references set by these runs: ms_isoprene_ma_para 47.0, ms_zm095 84.9,
zmc_030_031 49.7 (same saddles as before within 0.1), bs07_dacp_eth 26.20 (= bench gsm's).

Multi-step, S / P / F (routes) and reactions solved any / every seed:

| subset | split_fsm_irc | split_fsm_irc_nopirc | split_ho_irc | fsm_ts_rec |
|---|---|---|---|---|
| held-out 9 | 14/12/1, 6/3 | 15/12/0, 6/4 | 20/5/2, 8/5 | 9/9/9, 4/2 |
| held-out 7 (no overlap) | 11/9/1, 5/2 | 12/9/0, 5/3 | 15/4/2, 6/4 | 9/9/3, 4/2 |
| dev 9 | 16/9/2, 6/4 | 16/9/2, 6/4 | 18/6/3, 7/5 | 17/7/3, 6/5 |
| pooled 18 | 30/21/3, 12/7 | 31/21/2, 12/8 | 38/11/5, 15/10 | 26/16/12, 10/7 |
| pooled 16 (no overlap) | 27/18/3, 11/6 | 28/18/2, 11/7 | 33/10/5, 13/9 | 26/16/6, 10/7 |

Share of split_ho_irc's success gain over fsm_ts_rec reproduced by the splitter on FSM-TS (routes; fsm_irc /
nopirc): held-out 0.45 / 0.55 (reactions any seed 0.50), held-out without overlap 0.33 / 0.50, pooled 0.33 / 0.42,
pooled without overlap 0.14 / 0.29; dev: no gain to share (16 vs 17). Strict identity changes only split_ho_irc's
ms_zm087 x3 (dev) and none of the candidates' routes.
Splitter effect = failures turned into verified routes (pooled F 12 -> 3 / 2; missed splits 11 -> 0); band
effect = which saddle: FSM-based routes stay partial where fsm_ts_rec is partial (zmc_039_040, 075_078, 088_092,
096_097, zmc_016_027 at 112.3 vs 91.9). Per reaction, pooled: split_fsm_irc vs split_ho_irc 1/6/11 (p 0.125),
vs fsm_ts_rec 3/1/14 (p 0.63); nopirc vs split_ho_irc 1/5/12 (p 0.22).
Cost (band+splits+refine median of successes, pooled): fsm_irc 1145, nopirc 750, ho_irc 976, fsm_ts_rec 723;
paired on shared successes nopirc / ho_irc 0.77 (29 routes, cheaper on 7 / 11 reactions), fsm_irc / ho_irc 1.33
(0.94 without FSM-TS's pseudo-IRC sites). Total all-in / successes: 3824, 2657, 3039, 3195.
Single-step: no spurious split (every candidate split is on a reaction that every method calls stepwise or on
zm016 / bs03 seeds where fsm_ts itself gives the same "step"); dev 58/4/6/4 and 58/4/5/5 vs split_ho_irc
60/3/3/6 (loses bs10_grignard x3 to partial 33.95 vs 30.46, as fsm_ts; gains bs07_dacp_eth on one seed each);
held-out 34/0/10/1 and 33/3/9/0 vs 33/0/9/3.
Suite at the results commit (pinned 16-23, -n 8, tests + benchmarks/neb_speed/tests): 1838 passed, 6 skipped,
1 failed (the known taskset artifact test_channels_parallel_workers_auto_coordinates_with_workers). runs/suite.log.
