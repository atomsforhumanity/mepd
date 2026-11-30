# Single-step, heldout split (15 reactions)

Results: /home/user/astera/data/runs/explorer-team/team42/control/runs/c_single, /home/user/astera/data/runs/explorer-team/team42/combine/runs/dev_single, /home/user/astera/data/runs/explorer-team/team42/combine/runs/dev_split, /home/user/astera/data/runs/explorer-team/team42/combine/runs/ho_single. References pooled over these and 45 extra roots (lowest verified TS per reaction, any method, any epoch). Epochs scored: ['mepd-5770e5d34f/axtb-0.1.0/gxtb']. Epoch spread > 0.1 kcal/mol (same reaction, method, seed): none.

| method | runs | success | partial | step | fail | solved any / every seed | band+refine median | p90 | all-in median | p90 | warm wall s median | p90 | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 45 | 34 | 0 | 10 | 1 | 12 / 11 of 15 | 524 | 736 | 676 | 1146 | 3.9 | 19.7 | 0.26 |
| split_fsm_irc_nopirc | 45 | 33 | 3 | 9 | 0 | 11 / 11 of 15 | 186 | 522 | 305 | 886 | 2.5 | 10.6 | 0.10 |
| split_ho_irc | 45 | 33 | 0 | 9 | 3 | 11 / 11 of 15 | 247 | 604 | 318 | 956 | 1.3 | 8.5 | 0.09 |
| fsm_ts | 45 | 34 | 0 | 9 | 2 | 12 / 11 of 15 | 270 | 528 | 555 | 819 | 3.6 | 12.4 | 0.12 |
| core_handoff | 45 | 33 | 0 | 9 | 3 | 11 / 11 of 15 | 88 | 213 | 260 | 674 | 0.8 | 6.6 | 0.07 |
| fneb | 45 | 33 | 1 | 7 | 4 | 11 / 11 of 15 | 137 | 256 | 294 | 733 | 4.4 | 13.3 | 0.10 |
| neb_cg | 45 | 32 | 0 | 7 | 6 | 11 / 10 of 15 | 441 | 906 | 583 | 1361 | 2.5 | 14.2 | 0.10 |

Paired (reaction, seed): band+refine cost ratio candidate / other on runs both solve; runs only one solves.

| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |
|---|---|---|---|---|---|---|
| split_fsm_irc | split_fsm_irc_nopirc | 33 | 1.76 | 1.56 | 1 (bs03_cope s1) | 0  |
| split_fsm_irc | split_ho_irc | 33 | 1.54 | 1.48 | 1 (bs03_cope s1) | 0  |
| split_fsm_irc | fsm_ts | 34 | 1.61 | 1.61 | 0  | 0  |
| split_fsm_irc | core_handoff | 33 | 3.68 | 3.59 | 1 (bs03_cope s1) | 0  |
| split_fsm_irc | fneb | 33 | 2.58 | 2.34 | 1 (bs03_cope s1) | 0  |
| split_fsm_irc | neb_cg | 32 | 0.83 | 0.70 | 2 (bs03_cope s1, methanolysis_accl s0) | 0  |
| split_fsm_irc_nopirc | split_fsm_irc | 33 | 0.57 | 0.64 | 0  | 1 (bs03_cope s1) |
| split_fsm_irc_nopirc | split_ho_irc | 33 | 0.88 | 0.91 | 0  | 0  |
| split_fsm_irc_nopirc | fsm_ts | 33 | 0.93 | 1.05 | 0  | 1 (bs03_cope s1) |
| split_fsm_irc_nopirc | core_handoff | 33 | 2.10 | 2.25 | 0  | 0  |
| split_fsm_irc_nopirc | fneb | 33 | 1.47 | 1.47 | 0  | 0  |
| split_fsm_irc_nopirc | neb_cg | 32 | 0.47 | 0.45 | 1 (methanolysis_accl s0) | 0  |

Paired (reaction, seed): all-in (incl. the common verification) cost ratio candidate / other on runs both solve; runs only one solves.

| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |
|---|---|---|---|---|---|---|
| split_fsm_irc | split_fsm_irc_nopirc | 33 | 1.45 | 1.32 | 1 (bs03_cope s1) | 0  |
| split_fsm_irc | split_ho_irc | 33 | 1.35 | 1.31 | 1 (bs03_cope s1) | 0  |
| split_fsm_irc | fsm_ts | 34 | 1.26 | 1.26 | 0  | 0  |
| split_fsm_irc | core_handoff | 33 | 1.86 | 1.82 | 1 (bs03_cope s1) | 0  |
| split_fsm_irc | fneb | 33 | 1.61 | 1.45 | 1 (bs03_cope s1) | 0  |
| split_fsm_irc | neb_cg | 32 | 0.83 | 0.76 | 2 (bs03_cope s1, methanolysis_accl s0) | 0  |
| split_fsm_irc_nopirc | split_fsm_irc | 33 | 0.69 | 0.76 | 0  | 1 (bs03_cope s1) |
| split_fsm_irc_nopirc | split_ho_irc | 33 | 0.93 | 0.95 | 0  | 0  |
| split_fsm_irc_nopirc | fsm_ts | 33 | 0.87 | 0.96 | 0  | 1 (bs03_cope s1) |
| split_fsm_irc_nopirc | core_handoff | 33 | 1.28 | 1.30 | 0  | 0  |
| split_fsm_irc_nopirc | fneb | 33 | 1.11 | 1.05 | 0  | 0  |
| split_fsm_irc_nopirc | neb_cg | 32 | 0.57 | 0.57 | 1 (methanolysis_accl s0) | 0  |

Per reaction (class per seed 0/1/2: S success, p partial, t step, F fail; reference barrier kcal/mol and its method):

| reaction | ref | split_fsm_irc | split_fsm_irc_nopirc | split_ho_irc | fsm_ts | core_handoff | fneb | neb_cg |
|---|---|---|---|---|---|---|---|---|
| bs01_c5ht | 36.90 (split_fsm_irc s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs02_hcn | 51.76 (geometric_neb s1) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs03_cope | 38.87 (fsm_ts s2) | FSt | ppp | FFF | FSt | FFF | FpF | tFt |
| bs04_cpht | 32.35 (split_fsm_irc s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs08_dfcp | 9.39 (gsm s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs11_h2co | 83.49 (core_handoff s2) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs12_hf_eth | 59.20 (neb_cg s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs13_hydro | 44.63 (gsm s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs15_oxirane | 32.46 (fneb s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs17_silane | 9.79 (neb_cg_noelem s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| isoprene_ma_para | none | ttt | ttt | ttt | ttt | ttt | ttt | ttF |
| methanolysis_accl | 35.20 (split_fsm_irc s2) | SSS | SSS | SSS | SSS | SSS | SSS | FSS |
| t1x_rxn8095 | none | ttt | ttt | ttt | ttt | ttt | ttt | FFF |
| zm055 | 69.03 (neb_cg s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| zm095 | none | ttt | ttt | ttt | Ftt | ttt | FtF | ttt |

Failures (not success), by method:

- **split_fsm_irc**: bs03_cope s0 fail (irc_ends:R+R); bs03_cope s2 step (P+other); isoprene_ma_para s0 step (P+other); isoprene_ma_para s1 step (P+other); isoprene_ma_para s2 step (R+other); t1x_rxn8095 s0 step (R+other); t1x_rxn8095 s1 step (R+other); t1x_rxn8095 s2 step (R+other); zm095 s0 step (P+other); zm095 s1 step (P+other); zm095 s2 step (R+other)
- **split_fsm_irc_nopirc**: bs03_cope s0 partial (48.46 vs 38.87); bs03_cope s1 partial (48.46 vs 38.87); bs03_cope s2 partial (48.46 vs 38.87); isoprene_ma_para s0 step (P+other); isoprene_ma_para s1 step (P+other); isoprene_ma_para s2 step (P+other); t1x_rxn8095 s0 step (R+other); t1x_rxn8095 s1 step (R+other); t1x_rxn8095 s2 step (R+other); zm095 s0 step (P+other); zm095 s1 step (P+other); zm095 s2 step (R+other)
- **split_ho_irc**: bs03_cope s0 fail (irc_ends:other+other); bs03_cope s1 fail (irc_ends:R+R); bs03_cope s2 fail (irc_ends:other+other); isoprene_ma_para s0 step (P+other); isoprene_ma_para s1 step (P+other); isoprene_ma_para s2 step (P+other); t1x_rxn8095 s0 step (R+other); t1x_rxn8095 s1 step (R+other); t1x_rxn8095 s2 step (R+other); zm095 s0 step (R+other); zm095 s1 step (R+other); zm095 s2 step (R+other)
- **fsm_ts**: bs03_cope s0 fail (irc_ends:R+R); bs03_cope s2 step (P+other); isoprene_ma_para s0 step (R+other); isoprene_ma_para s1 step (R+other); isoprene_ma_para s2 step (R+other); t1x_rxn8095 s0 step (R+other); t1x_rxn8095 s1 step (R+other); t1x_rxn8095 s2 step (R+other); zm095 s0 fail (irc_ends:other+other); zm095 s1 step (P+other); zm095 s2 step (R+other)
- **core_handoff**: bs03_cope s0 fail (irc_ends:other+other); bs03_cope s1 fail (irc_ends:R+R); bs03_cope s2 fail (irc_ends:other+other); isoprene_ma_para s0 step (P+other); isoprene_ma_para s1 step (P+other); isoprene_ma_para s2 step (P+other); t1x_rxn8095 s0 step (R+other); t1x_rxn8095 s1 step (R+other); t1x_rxn8095 s2 step (R+other); zm095 s0 step (R+other); zm095 s1 step (R+other); zm095 s2 step (R+other)
- **fneb**: bs03_cope s0 fail (irc_ends:other+other); bs03_cope s1 partial (48.46 vs 38.87); bs03_cope s2 fail (irc_ends:other+other); isoprene_ma_para s0 step (R+other); isoprene_ma_para s1 step (R+other); isoprene_ma_para s2 step (R+other); t1x_rxn8095 s0 step (R+other); t1x_rxn8095 s1 step (R+other); t1x_rxn8095 s2 step (R+other); zm095 s0 fail (irc_ends:other+other); zm095 s1 step (R+other); zm095 s2 fail (irc_ends:other+other)
- **neb_cg**: bs03_cope s0 step (R+other); bs03_cope s1 fail (irc_ends:other+other); bs03_cope s2 step (R+other); isoprene_ma_para s0 step (R+other); isoprene_ma_para s1 step (R+other); isoprene_ma_para s2 fail (irc_ends:other+other); methanolysis_accl s0 fail (ts_refine:ConvergenceError); t1x_rxn8095 s0 fail (irc_ends:other+other); t1x_rxn8095 s1 fail (irc_ends:other+other); t1x_rxn8095 s2 fail (irc_ends:other+other); zm095 s0 step (R+other); zm095 s1 step (R+other); zm095 s2 step (R+other)
