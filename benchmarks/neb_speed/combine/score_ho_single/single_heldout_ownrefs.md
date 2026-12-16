# Single-step, heldout split (15 reactions)

Results: runs/ho_single. References pooled over these and 0 extra roots (lowest verified TS per reaction, any method, any epoch). Epochs scored: ['mepd-5770e5d34f/axtb-0.1.0/gxtb']. Epoch spread > 0.1 kcal/mol (same reaction, method, seed): none.

| method | runs | success | partial | step | fail | solved any / every seed | band+refine median | p90 | all-in median | p90 | warm wall s median | p90 | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| neb_cg | 45 | 32 | 0 | 7 | 6 | 11 / 10 of 15 | 441 | 906 | 583 | 1361 | 2.5 | 14.2 | 0.10 |
| fsm_ts | 45 | 34 | 0 | 9 | 2 | 12 / 11 of 15 | 270 | 528 | 555 | 819 | 3.6 | 12.4 | 0.12 |
| fneb | 45 | 33 | 1 | 7 | 4 | 11 / 11 of 15 | 137 | 256 | 294 | 733 | 4.4 | 13.3 | 0.10 |
| core_handoff | 45 | 33 | 0 | 9 | 3 | 11 / 11 of 15 | 88 | 213 | 260 | 674 | 0.8 | 6.6 | 0.07 |
| split_ho_irc | 45 | 33 | 0 | 9 | 3 | 11 / 11 of 15 | 247 | 604 | 318 | 956 | 1.3 | 8.5 | 0.09 |

Paired (reaction, seed): band+refine cost ratio candidate / other on runs both solve; runs only one solves.

| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |
|---|---|---|---|---|---|---|
| core_handoff | neb_cg | 32 | 0.23 | 0.22 | 1 (methanolysis_accl s0) | 0  |
| core_handoff | fsm_ts | 33 | 0.44 | 0.51 | 0  | 1 (bs03_cope s1) |
| core_handoff | fneb | 33 | 0.70 | 0.64 | 0  | 0  |
| core_handoff | split_ho_irc | 33 | 0.42 | 0.40 | 0  | 0  |
| split_ho_irc | neb_cg | 32 | 0.53 | 0.50 | 1 (methanolysis_accl s0) | 0  |
| split_ho_irc | fsm_ts | 33 | 1.06 | 1.15 | 0  | 1 (bs03_cope s1) |
| split_ho_irc | fneb | 33 | 1.68 | 1.85 | 0  | 0  |
| split_ho_irc | core_handoff | 33 | 2.39 | 2.52 | 0  | 0  |

Paired (reaction, seed): all-in (incl. the common verification) cost ratio candidate / other on runs both solve; runs only one solves.

| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |
|---|---|---|---|---|---|---|
| core_handoff | neb_cg | 32 | 0.45 | 0.43 | 1 (methanolysis_accl s0) | 0  |
| core_handoff | fsm_ts | 33 | 0.68 | 0.70 | 0  | 1 (bs03_cope s1) |
| core_handoff | fneb | 33 | 0.87 | 0.87 | 0  | 0  |
| core_handoff | split_ho_irc | 33 | 0.73 | 0.72 | 0  | 0  |
| split_ho_irc | neb_cg | 32 | 0.61 | 0.60 | 1 (methanolysis_accl s0) | 0  |
| split_ho_irc | fsm_ts | 33 | 0.94 | 1.02 | 0  | 1 (bs03_cope s1) |
| split_ho_irc | fneb | 33 | 1.19 | 1.19 | 0  | 0  |
| split_ho_irc | core_handoff | 33 | 1.38 | 1.38 | 0  | 0  |

Per reaction (class per seed 0/1/2: S success, p partial, t step, F fail; reference barrier kcal/mol and its method):

| reaction | ref | neb_cg | fsm_ts | fneb | core_handoff | split_ho_irc |
|---|---|---|---|---|---|---|
| bs01_c5ht | 36.90 (fsm_ts s0) | SSS | SSS | SSS | SSS | SSS |
| bs02_hcn | 51.76 (core_handoff s1) | SSS | SSS | SSS | SSS | SSS |
| bs03_cope | 38.87 (fsm_ts s1) | tFt | FSt | FpF | FFF | FFF |
| bs04_cpht | 32.35 (fsm_ts s0) | SSS | SSS | SSS | SSS | SSS |
| bs08_dfcp | 9.39 (neb_cg s0) | SSS | SSS | SSS | SSS | SSS |
| bs11_h2co | 83.49 (core_handoff s2) | SSS | SSS | SSS | SSS | SSS |
| bs12_hf_eth | 59.20 (fneb s1) | SSS | SSS | SSS | SSS | SSS |
| bs13_hydro | 44.63 (core_handoff s1) | SSS | SSS | SSS | SSS | SSS |
| bs15_oxirane | 32.46 (fsm_ts s2) | SSS | SSS | SSS | SSS | SSS |
| bs17_silane | 9.79 (core_handoff s1) | SSS | SSS | SSS | SSS | SSS |
| isoprene_ma_para | none | ttF | ttt | ttt | ttt | ttt |
| methanolysis_accl | 35.20 (fsm_ts s2) | FSS | SSS | SSS | SSS | SSS |
| t1x_rxn8095 | none | FFF | ttt | ttt | ttt | ttt |
| zm055 | 69.03 (neb_cg s0) | SSS | SSS | SSS | SSS | SSS |
| zm095 | none | ttt | Ftt | FtF | ttt | ttt |

Failures (not success), by method:

- **neb_cg**: bs03_cope s0 step (R+other); bs03_cope s1 fail (irc_ends:other+other); bs03_cope s2 step (R+other); isoprene_ma_para s0 step (R+other); isoprene_ma_para s1 step (R+other); isoprene_ma_para s2 fail (irc_ends:other+other); methanolysis_accl s0 fail (ts_refine:ConvergenceError); t1x_rxn8095 s0 fail (irc_ends:other+other); t1x_rxn8095 s1 fail (irc_ends:other+other); t1x_rxn8095 s2 fail (irc_ends:other+other); zm095 s0 step (R+other); zm095 s1 step (R+other); zm095 s2 step (R+other)
- **fsm_ts**: bs03_cope s0 fail (irc_ends:R+R); bs03_cope s2 step (P+other); isoprene_ma_para s0 step (R+other); isoprene_ma_para s1 step (R+other); isoprene_ma_para s2 step (R+other); t1x_rxn8095 s0 step (R+other); t1x_rxn8095 s1 step (R+other); t1x_rxn8095 s2 step (R+other); zm095 s0 fail (irc_ends:other+other); zm095 s1 step (P+other); zm095 s2 step (R+other)
- **fneb**: bs03_cope s0 fail (irc_ends:other+other); bs03_cope s1 partial (48.46 vs 38.87); bs03_cope s2 fail (irc_ends:other+other); isoprene_ma_para s0 step (R+other); isoprene_ma_para s1 step (R+other); isoprene_ma_para s2 step (R+other); t1x_rxn8095 s0 step (R+other); t1x_rxn8095 s1 step (R+other); t1x_rxn8095 s2 step (R+other); zm095 s0 fail (irc_ends:other+other); zm095 s1 step (R+other); zm095 s2 fail (irc_ends:other+other)
- **core_handoff**: bs03_cope s0 fail (irc_ends:other+other); bs03_cope s1 fail (irc_ends:R+R); bs03_cope s2 fail (irc_ends:other+other); isoprene_ma_para s0 step (P+other); isoprene_ma_para s1 step (P+other); isoprene_ma_para s2 step (P+other); t1x_rxn8095 s0 step (R+other); t1x_rxn8095 s1 step (R+other); t1x_rxn8095 s2 step (R+other); zm095 s0 step (R+other); zm095 s1 step (R+other); zm095 s2 step (R+other)
- **split_ho_irc**: bs03_cope s0 fail (irc_ends:other+other); bs03_cope s1 fail (irc_ends:R+R); bs03_cope s2 fail (irc_ends:other+other); isoprene_ma_para s0 step (P+other); isoprene_ma_para s1 step (P+other); isoprene_ma_para s2 step (P+other); t1x_rxn8095 s0 step (R+other); t1x_rxn8095 s1 step (R+other); t1x_rxn8095 s2 step (R+other); zm095 s0 step (R+other); zm095 s1 step (R+other); zm095 s2 step (R+other)
