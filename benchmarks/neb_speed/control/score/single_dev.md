# Single-step, dev split (24 reactions)

Results: /home/user/astera/data/runs/explorer-team/team42/control/runs/c_single, /home/user/astera/data/runs/explorer-team/team42/combine/runs/dev_single, /home/user/astera/data/runs/explorer-team/team42/combine/runs/dev_split, /home/user/astera/data/runs/explorer-team/team42/combine/runs/ho_single. References pooled over these and 45 extra roots (lowest verified TS per reaction, any method, any epoch). Epochs scored: ['mepd-5770e5d34f/axtb-0.1.0/gxtb']. Epoch spread > 0.1 kcal/mol (same reaction, method, seed): none.

| method | runs | success | partial | step | fail | solved any / every seed | band+refine median | p90 | all-in median | p90 | warm wall s median | p90 | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 72 | 58 | 4 | 6 | 4 | 20 / 19 of 24 | 435 | 648 | 639 | 959 | 5.8 | 12.1 | 0.31 |
| split_fsm_irc_nopirc | 72 | 58 | 4 | 5 | 5 | 20 / 19 of 24 | 284 | 443 | 502 | 761 | 4.6 | 10.0 | 0.25 |
| split_ho_irc | 72 | 60 | 3 | 3 | 6 | 20 / 20 of 24 | 351 | 593 | 583 | 942 | 3.0 | 10.2 | 0.15 |
| fsm_ts | 72 | 57 | 4 | 5 | 6 | 19 / 19 of 24 | 245 | 330 | 482 | 702 | 4.3 | 8.4 | 0.18 |
| core_handoff | 72 | 60 | 3 | 4 | 5 | 20 / 20 of 24 | 109 | 254 | 404 | 664 | 1.9 | 5.4 | 0.08 |
| fneb | 72 | 57 | 6 | 4 | 5 | 19 / 19 of 24 | 182 | 265 | 456 | 627 | 6.5 | 15.1 | 0.23 |
| neb_cg | 72 | 58 | 3 | 3 | 8 | 20 / 18 of 24 | 692 | 1066 | 940 | 1550 | 4.7 | 13.6 | 0.19 |

Paired (reaction, seed): band+refine cost ratio candidate / other on runs both solve; runs only one solves.

| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |
|---|---|---|---|---|---|---|
| split_fsm_irc | split_fsm_irc_nopirc | 57 | 1.54 | 1.51 | 1 (bs07_dacp_eth s1) | 1 (bs07_dacp_eth s0) |
| split_fsm_irc | split_ho_irc | 57 | 1.34 | 1.38 | 1 (bs07_dacp_eth s1) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |
| split_fsm_irc | fsm_ts | 57 | 1.84 | 1.82 | 1 (bs07_dacp_eth s1) | 0  |
| split_fsm_irc | core_handoff | 57 | 3.64 | 3.72 | 1 (bs07_dacp_eth s1) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |
| split_fsm_irc | fneb | 57 | 2.37 | 2.56 | 1 (bs07_dacp_eth s1) | 0  |
| split_fsm_irc | neb_cg | 55 | 0.64 | 0.69 | 3 (bs07_dacp_eth s1, bs16_oxycope s0, claisen_ave s0) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |
| split_fsm_irc_nopirc | split_fsm_irc | 57 | 0.65 | 0.66 | 1 (bs07_dacp_eth s0) | 1 (bs07_dacp_eth s1) |
| split_fsm_irc_nopirc | split_ho_irc | 57 | 0.87 | 0.92 | 1 (bs07_dacp_eth s0) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |
| split_fsm_irc_nopirc | fsm_ts | 57 | 1.19 | 1.22 | 1 (bs07_dacp_eth s0) | 0  |
| split_fsm_irc_nopirc | core_handoff | 57 | 2.36 | 2.35 | 1 (bs07_dacp_eth s0) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |
| split_fsm_irc_nopirc | fneb | 57 | 1.54 | 1.60 | 1 (bs07_dacp_eth s0) | 0  |
| split_fsm_irc_nopirc | neb_cg | 55 | 0.41 | 0.44 | 3 (bs07_dacp_eth s0, bs16_oxycope s0, claisen_ave s0) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |

Paired (reaction, seed): all-in (incl. the common verification) cost ratio candidate / other on runs both solve; runs only one solves.

| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |
|---|---|---|---|---|---|---|
| split_fsm_irc | split_fsm_irc_nopirc | 57 | 1.31 | 1.29 | 1 (bs07_dacp_eth s1) | 1 (bs07_dacp_eth s0) |
| split_fsm_irc | split_ho_irc | 57 | 1.20 | 1.22 | 1 (bs07_dacp_eth s1) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |
| split_fsm_irc | fsm_ts | 57 | 1.32 | 1.33 | 1 (bs07_dacp_eth s1) | 0  |
| split_fsm_irc | core_handoff | 57 | 1.70 | 1.76 | 1 (bs07_dacp_eth s1) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |
| split_fsm_irc | fneb | 57 | 1.48 | 1.52 | 1 (bs07_dacp_eth s1) | 0  |
| split_fsm_irc | neb_cg | 55 | 0.70 | 0.74 | 3 (bs07_dacp_eth s1, bs16_oxycope s0, claisen_ave s0) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |
| split_fsm_irc_nopirc | split_fsm_irc | 57 | 0.77 | 0.77 | 1 (bs07_dacp_eth s0) | 1 (bs07_dacp_eth s1) |
| split_fsm_irc_nopirc | split_ho_irc | 57 | 0.92 | 0.96 | 1 (bs07_dacp_eth s0) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |
| split_fsm_irc_nopirc | fsm_ts | 57 | 1.01 | 1.03 | 1 (bs07_dacp_eth s0) | 0  |
| split_fsm_irc_nopirc | core_handoff | 57 | 1.30 | 1.33 | 1 (bs07_dacp_eth s0) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |
| split_fsm_irc_nopirc | fneb | 57 | 1.13 | 1.16 | 1 (bs07_dacp_eth s0) | 0  |
| split_fsm_irc_nopirc | neb_cg | 55 | 0.53 | 0.57 | 3 (bs07_dacp_eth s0, bs16_oxycope s0, claisen_ave s0) | 3 (bs10_grignard s0, bs10_grignard s1, bs10_grignard s2) |

Per reaction (class per seed 0/1/2: S success, p partial, t step, F fail; reference barrier kcal/mol and its method):

| reaction | ref | split_fsm_irc | split_fsm_irc_nopirc | split_ho_irc | fsm_ts | core_handoff | fneb | neb_cg |
|---|---|---|---|---|---|---|---|---|
| aminolysis_meoac | 44.61 (coreho_s0.2_a0.7 s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs00_c2no2 | 35.34 (core_geodesic_n7 s2) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs05_cycbut | 38.44 (core_c2f_geodesic_7p1 s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs06_dacp2 | 25.50 (core_cg s2) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs07_dacp_eth | 26.20 (split_fsm_irc_nopirc s0) | FSt | SFF | FFF | FFF | FFF | tFF | FFF |
| bs09_ene | 61.12 (core_fire_rt_dyneb_ci s1) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs10_grignard | 30.46 (pre_gfnff_fire s0) | ppp | ppp | SSS | ppp | SSS | ppp | SSS |
| bs14_meoh | 69.29 (handoff_sella s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs16_oxycope | 32.16 (ho_c0.5_s0.31_a0.85_l2 s0) | SSS | SSS | SSS | SSS | SSS | SSS | FSS |
| bs18_sn2 | 3.51 (neb_mlpgi_cached_n10 s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| bs19_sulfolene | 34.42 (ase_neb_fire_ci s1) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| claisen_ave | 70.58 (core_fire_rt_ci s0) | SSS | SSS | SSS | SSS | SSS | SSS | FSS |
| hcooh_dehydration | 77.69 (gsm s2) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| t1x_rxn0440 | 58.89 (pre_gfnff_fire_ho s2) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| t1x_rxn1641 | 89.79 (pre_lindh_fire s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| zm011 | 51.98 (fneb s1) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| zm016 | 54.91 (core_c2f_geodesic_5p2 s2) | ptt | ptt | ppp | ptt | ppp | ppp | ppp |
| zm031 | 38.68 (bandho_cw s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| zm032 | 75.40 (neb_cg s1) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| zm040 | 35.67 (core_cg s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| zm045 | 90.54 (pre_lindh_fire_ho s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |
| zm087 | none | ttt | ttt | ttt | ttt | ttt | ttt | ttt |
| zm089 | 31.76 (neb_geodesic_n5 s0) | FFF | FFF | FFF | FFF | FFt | FFF | FFF |
| zm101 | 25.70 (handoff_noalign s0) | SSS | SSS | SSS | SSS | SSS | SSS | SSS |

Failures (not success), by method:

- **split_fsm_irc**: bs07_dacp_eth s0 fail (irc_ends:other+other); bs07_dacp_eth s2 step (R+other); bs10_grignard s0 partial (33.95 vs 30.46); bs10_grignard s1 partial (33.95 vs 30.46); bs10_grignard s2 partial (33.95 vs 30.46); zm016 s0 partial (59.05 vs 54.91); zm016 s1 step (R+other); zm016 s2 step (R+other); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:P+P); zm089 s2 fail (irc_ends:P+P)
- **split_fsm_irc_nopirc**: bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 fail (irc_ends:other+other); bs10_grignard s0 partial (33.95 vs 30.46); bs10_grignard s1 partial (33.95 vs 30.46); bs10_grignard s2 partial (33.95 vs 30.46); zm016 s0 partial (59.05 vs 54.91); zm016 s1 step (R+other); zm016 s2 step (R+other); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:P+P); zm089 s2 fail (irc_ends:P+P)
- **split_ho_irc**: bs07_dacp_eth s0 fail (irc_ends:other+other); bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 fail (irc_ends:other+other); zm016 s0 partial (59.05 vs 54.91); zm016 s1 partial (59.05 vs 54.91); zm016 s2 partial (59.05 vs 54.91); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:other+other); zm089 s2 fail (irc_ends:other+other)
- **fsm_ts**: bs07_dacp_eth s0 fail (irc_ends:other+other); bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 fail (irc_ends:other+other); bs10_grignard s0 partial (33.95 vs 30.46); bs10_grignard s1 partial (33.95 vs 30.46); bs10_grignard s2 partial (33.95 vs 30.46); zm016 s0 partial (59.05 vs 54.91); zm016 s1 step (R+other); zm016 s2 step (R+other); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:P+P); zm089 s2 fail (irc_ends:P+P)
- **core_handoff**: bs07_dacp_eth s0 fail (irc_ends:other+other); bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 fail (irc_ends:other+other); zm016 s0 partial (59.05 vs 54.91); zm016 s1 partial (59.05 vs 54.91); zm016 s2 partial (59.05 vs 54.91); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:P+P); zm089 s2 step (P+other)
- **fneb**: bs07_dacp_eth s0 step (R+other); bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 fail (irc_ends:other+other); bs10_grignard s0 partial (33.95 vs 30.46); bs10_grignard s1 partial (33.95 vs 30.46); bs10_grignard s2 partial (33.95 vs 30.46); zm016 s0 partial (59.05 vs 54.91); zm016 s1 partial (59.05 vs 54.91); zm016 s2 partial (59.05 vs 54.91); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:P+P); zm089 s2 fail (irc_ends:P+P)
- **neb_cg**: bs07_dacp_eth s0 fail (irc_ends:other+other); bs07_dacp_eth s1 fail (irc_ends:other+other); bs07_dacp_eth s2 fail (irc_ends:other+other); bs16_oxycope s0 fail (ts_refine:ConvergenceError); claisen_ave s0 fail (irc_ends:P+P); zm016 s0 partial (59.05 vs 54.91); zm016 s1 partial (59.05 vs 54.91); zm016 s2 partial (59.05 vs 54.91); zm087 s0 step (R+other); zm087 s1 step (R+other); zm087 s2 step (R+other); zm089 s0 fail (irc_ends:P+P); zm089 s1 fail (irc_ends:P+P); zm089 s2 fail (irc_ends:P+P)
