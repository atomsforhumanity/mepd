# Single-step, dev split (24 reactions)

Results: runs/dev_single, runs/dev_split. References pooled over these and 44 extra roots (lowest verified TS per reaction, any method, any epoch). Epochs scored: ['mepd-5770e5d34f/axtb-0.1.0/gxtb']. Epoch spread > 0.1 kcal/mol (same reaction, method, seed): none.

| method | runs | success | partial | step | fail | solved any / every seed | band+refine median | p90 | all-in median | p90 | warm wall s median | p90 | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| neb_cg | 72 | 58 | 3 | 3 | 8 | 20 / 18 of 24 | 692 | 1066 | 940 | 1550 | 4.7 | 13.6 | 0.19 |
| fsm_ts | 72 | 57 | 4 | 5 | 6 | 19 / 19 of 24 | 245 | 330 | 482 | 702 | 4.3 | 8.4 | 0.18 |
| fneb | 72 | 57 | 6 | 4 | 5 | 19 / 19 of 24 | 182 | 265 | 456 | 627 | 6.5 | 15.1 | 0.23 |
| core_handoff | 72 | 60 | 3 | 4 | 5 | 20 / 20 of 24 | 109 | 254 | 404 | 664 | 1.9 | 5.4 | 0.08 |
| core_handoff_n9 | 72 | 60 | 1 | 7 | 4 | 20 / 20 of 24 | 106 | 374 | 400 | 850 | 2.2 | 6.5 | 0.10 |
| split_ho_irc | 72 | 60 | 3 | 3 | 6 | 20 / 20 of 24 | 351 | 593 | 583 | 942 | 3.0 | 10.2 | 0.15 |

Paired (reaction, seed): band+refine cost ratio candidate / other on runs both solve; runs only one solves.

| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |
|---|---|---|---|---|---|---|
| core_handoff | neb_cg | 58 | 0.18 | 0.18 | 2 (bs16_oxycope s0, claisen_ave s0) | 0  |
| core_handoff | fsm_ts | 57 | 0.51 | 0.47 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| core_handoff | fneb | 57 | 0.65 | 0.62 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| core_handoff | core_handoff_n9 | 60 | 0.91 | 1.02 | 0  | 0  |
| core_handoff | split_ho_irc | 60 | 0.37 | 0.39 | 0  | 0  |
| core_handoff_n9 | neb_cg | 58 | 0.19 | 0.18 | 2 (bs16_oxycope s0, claisen_ave s0) | 0  |
| core_handoff_n9 | fsm_ts | 57 | 0.56 | 0.47 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| core_handoff_n9 | fneb | 57 | 0.72 | 0.62 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| core_handoff_n9 | core_handoff | 60 | 1.10 | 0.98 | 0  | 0  |
| core_handoff_n9 | split_ho_irc | 60 | 0.41 | 0.41 | 0  | 0  |
| split_ho_irc | neb_cg | 58 | 0.49 | 0.51 | 2 (bs16_oxycope s0, claisen_ave s0) | 0  |
| split_ho_irc | fsm_ts | 57 | 1.38 | 1.42 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| split_ho_irc | fneb | 57 | 1.77 | 1.79 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| split_ho_irc | core_handoff | 60 | 2.69 | 2.56 | 0  | 0  |
| split_ho_irc | core_handoff_n9 | 60 | 2.45 | 2.42 | 0  | 0  |

Paired (reaction, seed): all-in (incl. the common verification) cost ratio candidate / other on runs both solve; runs only one solves.

| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |
|---|---|---|---|---|---|---|
| core_handoff | neb_cg | 58 | 0.41 | 0.43 | 2 (bs16_oxycope s0, claisen_ave s0) | 0  |
| core_handoff | fsm_ts | 57 | 0.78 | 0.75 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| core_handoff | fneb | 57 | 0.87 | 0.86 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| core_handoff | core_handoff_n9 | 60 | 0.97 | 1.01 | 0  | 0  |
| core_handoff | split_ho_irc | 60 | 0.71 | 0.70 | 0  | 0  |
| core_handoff_n9 | neb_cg | 58 | 0.42 | 0.44 | 2 (bs16_oxycope s0, claisen_ave s0) | 0  |
| core_handoff_n9 | fsm_ts | 57 | 0.80 | 0.74 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| core_handoff_n9 | fneb | 57 | 0.89 | 0.83 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| core_handoff_n9 | core_handoff | 60 | 1.03 | 0.99 | 0  | 0  |
| core_handoff_n9 | split_ho_irc | 60 | 0.73 | 0.72 | 0  | 0  |
| split_ho_irc | neb_cg | 58 | 0.58 | 0.61 | 2 (bs16_oxycope s0, claisen_ave s0) | 0  |
| split_ho_irc | fsm_ts | 57 | 1.10 | 1.09 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| split_ho_irc | fneb | 57 | 1.23 | 1.23 | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) | 0  |
| split_ho_irc | core_handoff | 60 | 1.41 | 1.42 | 0  | 0  |
| split_ho_irc | core_handoff_n9 | 60 | 1.37 | 1.39 | 0  | 0  |

Per reaction (class per seed 0/1/2: S success, p partial, t step, F fail; reference barrier kcal/mol and its method):

| reaction | ref | neb_cg | fsm_ts | fneb | core_handoff | core_handoff_n9 | split_ho_irc |
|---|---|---|---|---|---|---|---|
| aminolysis_meoac | 44.61 (coreho_s0.2_a0.7 s0) | SSS | SSS | SSS | SSS | SSS | SSS |
| bs00_c2no2 | 35.34 (core_geodesic_n7 s2) | SSS | SSS | SSS | SSS | SSS | SSS |
| bs05_cycbut | 38.44 (core_c2f_geodesic_7p1 s0) | SSS | SSS | SSS | SSS | SSS | SSS |
| bs06_dacp2 | 25.50 (core_cg s2) | SSS | SSS | SSS | SSS | SSS | SSS |
| bs07_dacp_eth | 26.20 (gsm s2) | FFF | FFF | tFF | FFF | tFt | FFF |
| bs09_ene | 61.12 (core_fire_rt_dyneb_ci s1) | SSS | SSS | SSS | SSS | SSS | SSS |
| bs10_grignard | 30.46 (pre_gfnff_fire s0) | SSS | ppp | ppp | SSS | SSS | SSS |
| bs14_meoh | 69.29 (handoff_sella s0) | SSS | SSS | SSS | SSS | SSS | SSS |
| bs16_oxycope | 32.16 (ho_c0.5_s0.31_a0.85_l2 s0) | FSS | SSS | SSS | SSS | SSS | SSS |
| bs18_sn2 | 3.51 (neb_mlpgi_cached_n10 s0) | SSS | SSS | SSS | SSS | SSS | SSS |
| bs19_sulfolene | 34.42 (ase_neb_fire_ci s1) | SSS | SSS | SSS | SSS | SSS | SSS |
| claisen_ave | 70.58 (core_fire_rt_ci s0) | FSS | SSS | SSS | SSS | SSS | SSS |
| hcooh_dehydration | 77.69 (gsm s2) | SSS | SSS | SSS | SSS | SSS | SSS |
| t1x_rxn0440 | 58.89 (pre_gfnff_fire_ho s2) | SSS | SSS | SSS | SSS | SSS | SSS |
| t1x_rxn1641 | 89.79 (pre_lindh_fire s0) | SSS | SSS | SSS | SSS | SSS | SSS |
| zm011 | 51.98 (fneb s1) | SSS | SSS | SSS | SSS | SSS | SSS |
| zm016 | 54.91 (core_c2f_geodesic_5p2 s2) | ppp | ptt | ppp | ppp | ptt | ppp |
| zm031 | 38.68 (bandho_cw s0) | SSS | SSS | SSS | SSS | SSS | SSS |
| zm032 | 75.40 (neb_cg s1) | SSS | SSS | SSS | SSS | SSS | SSS |
| zm040 | 35.67 (core_cg s0) | SSS | SSS | SSS | SSS | SSS | SSS |
| zm045 | 90.54 (pre_lindh_fire_ho s0) | SSS | SSS | SSS | SSS | SSS | SSS |
| zm087 | none | ttt | ttt | ttt | ttt | ttt | ttt |
| zm089 | 31.76 (neb_geodesic_n5 s0) | FFF | FFF | FFF | FFt | FFF | FFF |
| zm101 | 25.70 (handoff_noalign s0) | SSS | SSS | SSS | SSS | SSS | SSS |

Failures (not success), by method:

- **neb_cg**: bs07_dacp_eth s0 fail (irc_ends:other+other); bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 fail (irc_ends:other+other); bs16_oxycope s0 fail (ts_refine:ConvergenceError); claisen_ave s0 fail (irc_ends:P+P); zm016 s0 partial (59.05 vs 54.91); zm016 s1 partial (59.05 vs 54.91); zm016 s2 partial (59.05 vs 54.91); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:P+P); zm089 s2 fail (irc_ends:P+P)
- **fsm_ts**: bs07_dacp_eth s0 fail (irc_ends:other+other); bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 fail (irc_ends:other+other); bs10_grignard s0 partial (33.95 vs 30.46); bs10_grignard s1 partial (33.95 vs 30.46); bs10_grignard s2 partial (33.95 vs 30.46); zm016 s0 partial (59.05 vs 54.91); zm016 s1 step (R+other); zm016 s2 step (R+other); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:P+P); zm089 s2 fail (irc_ends:P+P)
- **fneb**: bs07_dacp_eth s0 step (R+other); bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 fail (irc_ends:other+other); bs10_grignard s0 partial (33.95 vs 30.46); bs10_grignard s1 partial (33.95 vs 30.46); bs10_grignard s2 partial (33.95 vs 30.46); zm016 s0 partial (59.05 vs 54.91); zm016 s1 partial (59.05 vs 54.91); zm016 s2 partial (59.05 vs 54.91); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:P+P); zm089 s2 fail (irc_ends:P+P)
- **core_handoff**: bs07_dacp_eth s0 fail (irc_ends:other+other); bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 fail (irc_ends:other+other); zm016 s0 partial (59.05 vs 54.91); zm016 s1 partial (59.05 vs 54.91); zm016 s2 partial (59.05 vs 54.91); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:P+P); zm089 s2 step (P+other)
- **core_handoff_n9**: bs07_dacp_eth s0 step (R+other); bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 step (R+other); zm016 s0 partial (59.05 vs 54.91); zm016 s1 step (R+other); zm016 s2 step (R+other); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:P+P); zm089 s2 fail (irc_ends:P+P)
- **split_ho_irc**: bs07_dacp_eth s0 fail (irc_ends:other+other); bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 fail (irc_ends:other+other); zm016 s0 partial (59.05 vs 54.91); zm016 s1 partial (59.05 vs 54.91); zm016 s2 partial (59.05 vs 54.91); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:other+other); zm089 s2 fail (irc_ends:other+other)
