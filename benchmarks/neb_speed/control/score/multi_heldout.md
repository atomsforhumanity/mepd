# Multi-step routes, heldout split (9 reactions)

Results: /home/user/astera/data/runs/explorer-team/team42/control/runs/c_multi, /home/user/astera/data/runs/explorer-team/team42/combine/runs/dev_multi, /home/user/astera/data/runs/explorer-team/team42/combine/runs/dev_split, /home/user/astera/data/runs/explorer-team/team42/combine/runs/ho_multi; route references pooled with 59 extra roots. Epochs: ['mepd-5770e5d34f/axtb-0.1.0/gxtb'].

| method | routes | success | partial | fail | solved any / every seed | band+splits+refine median | p90 | all-in median | p90 | total route cost (sum, all routes) | intermediates found / missed / extra | spurious splits | missed splits | warm wall s median | p90 | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 27 | 14 | 12 | 1 | 6 / 3 of 9 | 1151 | 2451 | 1798 | 3185 | 53904 | 16 / 20 / 10 | 0 | 0 | 23.4 | 63.1 | 0.20 |
| split_fsm_irc_nopirc | 27 | 15 | 12 | 0 | 6 / 4 of 9 | 761 | 991 | 1423 | 1764 | 36910 | 16 / 20 / 10 | 0 | 0 | 14.3 | 30.1 | 0.13 |
| split_ho_irc | 27 | 20 | 5 | 2 | 8 / 5 of 9 | 1206 | 3206 | 1888 | 3944 | 68346 | 22 / 14 / 13 | 0 | 1 | 12.0 | 62.4 | 0.19 |
| fsm_ts_rec | 27 | 9 | 9 | 9 | 4 / 2 of 9 | 788 | 1485 | 1406 | 2259 | 33344 | 10 / 26 / 7 | 0 | 9 | 15.1 | 37.4 | 0.14 |
| fneb_rec | 27 | 4 | 6 | 17 | 2 / 1 of 9 | 326 | 521 | 694 | 1073 | 18121 | 1 / 35 / 3 | 0 | 14 | 12.8 | 19.8 | 0.12 |
| neb_cg_rec | 27 | 7 | 1 | 19 | 3 / 2 of 9 | 1808 | 2197 | 2440 | 2781 | 141785 | 6 / 30 / 10 | 0 | 12 | 15.8 | 23.2 | 0.69 |

Paired routes (reaction, seed): band+splits+refine ratio candidate / other where both succeed.

| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |
|---|---|---|---|---|---|---|
| split_fsm_irc | split_fsm_irc_nopirc | 14 | 1.72 | 1.56 | 0  | 1 (ms_isoprene_ma_para s2) |
| split_fsm_irc | split_ho_irc | 13 | 1.14 | 1.28 | 1 (ms_zm095 s0) | 7 (ms_isoprene_ma_para s2, zmc_016_027 s1, zmc_016_027 s2, zmc_075_078 s0, zmc_075_078 s1, zmc_075_078 s2, zmc_096_097 s0) |
| split_fsm_irc | fsm_ts_rec | 9 | 1.37 | 1.46 | 5 (ms_isoprene_ma_para s0, ms_isoprene_ma_para s1, zmc_030_031 s0, zmc_030_031 s1, zmc_030_031 s2) | 0  |
| split_fsm_irc | fneb_rec | 3 | 1.90 | 1.91 | 11 (ms_imine s0, ms_imine s1, ms_isoprene_ma_para s0, ms_isoprene_ma_para s1, ms_t1x_rxn8095 s0, ms_t1x_rxn8095 s1, ms_t1x_rxn8095 s2, ms_zm095 s0, zmc_030_031 s0, zmc_030_031 s1, zmc_030_031 s2) | 1 (ms_acetal s0) |
| split_fsm_irc | neb_cg_rec | 4 | 0.60 | 0.66 | 10 (ms_acetal s2, ms_isoprene_ma_para s0, ms_isoprene_ma_para s1, ms_t1x_rxn8095 s0, ms_t1x_rxn8095 s1, ms_t1x_rxn8095 s2, ms_zm095 s0, zmc_030_031 s0, zmc_030_031 s1, zmc_030_031 s2) | 3 (zmc_075_078 s0, zmc_075_078 s1, zmc_075_078 s2) |
| split_fsm_irc_nopirc | split_fsm_irc | 14 | 0.58 | 0.64 | 1 (ms_isoprene_ma_para s2) | 0  |
| split_fsm_irc_nopirc | split_ho_irc | 14 | 0.62 | 0.71 | 1 (ms_zm095 s0) | 6 (zmc_016_027 s1, zmc_016_027 s2, zmc_075_078 s0, zmc_075_078 s1, zmc_075_078 s2, zmc_096_097 s0) |
| split_fsm_irc_nopirc | fsm_ts_rec | 9 | 0.89 | 0.95 | 6 (ms_isoprene_ma_para s0, ms_isoprene_ma_para s1, ms_isoprene_ma_para s2, zmc_030_031 s0, zmc_030_031 s1, zmc_030_031 s2) | 0  |
| split_fsm_irc_nopirc | fneb_rec | 3 | 1.20 | 1.22 | 12 (ms_imine s0, ms_imine s1, ms_isoprene_ma_para s0, ms_isoprene_ma_para s1, ms_isoprene_ma_para s2, ms_t1x_rxn8095 s0, ms_t1x_rxn8095 s1, ms_t1x_rxn8095 s2, ms_zm095 s0, zmc_030_031 s0, zmc_030_031 s1, zmc_030_031 s2) | 1 (ms_acetal s0) |
| split_fsm_irc_nopirc | neb_cg_rec | 4 | 0.39 | 0.43 | 11 (ms_acetal s2, ms_isoprene_ma_para s0, ms_isoprene_ma_para s1, ms_isoprene_ma_para s2, ms_t1x_rxn8095 s0, ms_t1x_rxn8095 s1, ms_t1x_rxn8095 s2, ms_zm095 s0, zmc_030_031 s0, zmc_030_031 s1, zmc_030_031 s2) | 3 (zmc_075_078 s0, zmc_075_078 s1, zmc_075_078 s2) |

Per route (seeds 0/1/2: S success, P partial, F fail); reference route: steps, rate-limiting barrier, method:

| reaction | reference | split_fsm_irc | split_fsm_irc_nopirc | split_ho_irc | fsm_ts_rec | fneb_rec | neb_cg_rec |
|---|---|---|---|---|---|---|---|
| ms_acetal | 1 steps, 79.3 (fneb_rec s0) | PSS | PSS | PSS | PSS | SSS | FSF |
| ms_imine | 2 steps, 50.7 (neb_cg_rec s1) | SSS | SSS | SSS | SSS | FFS | SSS |
| ms_isoprene_ma_para | 2 steps, 47.0 (split_fsm_irc s1) | SSF | SSS | SSS | FFF | FFF | FFF |
| ms_t1x_rxn8095 | 2 steps, 82.5 (fsm_ts_rec s1) | SSS | SSS | SSS | SSS | FFF | FFF |
| ms_zm095 | 4 steps, 84.9 (split_fsm_irc s0) | SPP | SPP | PPP | SPP | FFF | FFF |
| zmc_016_027 | 3 steps, 91.9 (split_ho_irc s1) | PPP | PPP | PSS | FFF | FFF | FFF |
| zmc_030_031 | 2 steps, 49.7 (split_fsm_irc s0) | SSS | SSS | SSS | FFF | FFF | FFF |
| zmc_075_078 | 2 steps, 116.5 (neb_cg_rec s0) | PPP | PPP | SSS | PPP | PPP | SSS |
| zmc_096_097 | 3 steps, 91.4 (gsm_rec s0) | PPP | PPP | SFF | PPP | PPP | FFP |

Not success, by method:

- **split_fsm_irc**: ms_acetal s0 partial (79.9 vs 79.3); ms_isoprene_ma_para s2 fail (step_irc:R+R); ms_zm095 s1 partial (96.8 vs 84.9); ms_zm095 s2 partial (158.6 vs 84.9); zmc_016_027 s0 partial (112.3 vs 91.9); zmc_016_027 s1 partial (112.3 vs 91.9); zmc_016_027 s2 partial (112.3 vs 91.9); zmc_075_078 s0 partial (122.8 vs 116.5); zmc_075_078 s1 partial (122.8 vs 116.5); zmc_075_078 s2 partial (122.8 vs 116.5); zmc_096_097 s0 partial (103.3 vs 91.4); zmc_096_097 s1 partial (103.3 vs 91.4); zmc_096_097 s2 partial (103.3 vs 91.4)
- **split_fsm_irc_nopirc**: ms_acetal s0 partial (79.9 vs 79.3); ms_zm095 s1 partial (96.8 vs 84.9); ms_zm095 s2 partial (158.6 vs 84.9); zmc_016_027 s0 partial (112.3 vs 91.9); zmc_016_027 s1 partial (112.3 vs 91.9); zmc_016_027 s2 partial (112.3 vs 91.9); zmc_075_078 s0 partial (122.8 vs 116.5); zmc_075_078 s1 partial (122.8 vs 116.5); zmc_075_078 s2 partial (122.8 vs 116.5); zmc_096_097 s0 partial (103.3 vs 91.4); zmc_096_097 s1 partial (103.3 vs 91.4); zmc_096_097 s2 partial (103.3 vs 91.4)
- **split_ho_irc**: ms_acetal s0 partial (79.9 vs 79.3); ms_zm095 s0 partial (158.6 vs 84.9); ms_zm095 s1 partial (158.6 vs 84.9); ms_zm095 s2 partial (158.6 vs 84.9); zmc_016_027 s0 partial (112.3 vs 91.9); zmc_096_097 s1 fail (step_irc:P+other); zmc_096_097 s2 fail (step_irc:other+other)
- **fsm_ts_rec**: ms_acetal s0 partial (79.9 vs 79.3); ms_isoprene_ma_para s0 fail (step_irc:R+other); ms_isoprene_ma_para s1 fail (step_irc:R+other); ms_isoprene_ma_para s2 fail (step_irc:R+other); ms_zm095 s1 partial (96.8 vs 84.9); ms_zm095 s2 partial (158.3 vs 84.9); zmc_016_027 s0 fail (step_irc:P+other); zmc_016_027 s1 fail (step_irc:P+other); zmc_016_027 s2 fail (step_irc:P+other); zmc_030_031 s0 fail (step_irc:P+other); zmc_030_031 s1 fail (step_irc:P+other); zmc_030_031 s2 fail (step_irc:P+other); zmc_075_078 s0 partial (122.8 vs 116.5); zmc_075_078 s1 partial (122.8 vs 116.5); zmc_075_078 s2 partial (122.8 vs 116.5); zmc_096_097 s0 partial (103.3 vs 91.4); zmc_096_097 s1 partial (103.3 vs 91.4); zmc_096_097 s2 partial (103.3 vs 91.4)
- **fneb_rec**: ms_imine s0 fail (step_irc:P+other); ms_imine s1 fail (step_irc:P+other); ms_isoprene_ma_para s0 fail (step_irc:R+other); ms_isoprene_ma_para s1 fail (step_irc:R+other); ms_isoprene_ma_para s2 fail (step_irc:R+other); ms_t1x_rxn8095 s0 fail (step_irc:R+other); ms_t1x_rxn8095 s1 fail (step_irc:R+other); ms_t1x_rxn8095 s2 fail (step_irc:R+other); ms_zm095 s0 fail (step_irc:other+other); ms_zm095 s1 fail (step_irc:R+other); ms_zm095 s2 fail (step_irc:other+other); zmc_016_027 s0 fail (step_irc:P+other); zmc_016_027 s1 fail (step_irc:P+other); zmc_016_027 s2 fail (step_irc:P+other); zmc_030_031 s0 fail (step_irc:other+other); zmc_030_031 s1 fail (step_irc:P+other); zmc_030_031 s2 fail (step_irc:P+other); zmc_075_078 s0 partial (122.8 vs 116.5); zmc_075_078 s1 partial (122.8 vs 116.5); zmc_075_078 s2 partial (122.8 vs 116.5); zmc_096_097 s0 partial (103.3 vs 91.4); zmc_096_097 s1 partial (103.3 vs 91.4); zmc_096_097 s2 partial (103.3 vs 91.4)
- **neb_cg_rec**: ms_acetal s0 fail (step_irc:R+R); ms_acetal s2 fail (chain_broken); ms_isoprene_ma_para s0 fail (chain_broken); ms_isoprene_ma_para s1 fail (step_irc:R+other); ms_isoprene_ma_para s2 fail (wall limit 1800 s:timeout); ms_t1x_rxn8095 s0 fail (chain_broken); ms_t1x_rxn8095 s1 fail (chain_broken); ms_t1x_rxn8095 s2 fail (chain_broken); ms_zm095 s0 fail (step_irc:R+other); ms_zm095 s1 fail (step_irc:R+other); ms_zm095 s2 fail (step_irc:R+other); zmc_016_027 s0 fail (step_irc:P+other); zmc_016_027 s1 fail (step_irc:P+other); zmc_016_027 s2 fail (step_irc:P+other); zmc_030_031 s0 fail (step_irc:R+other); zmc_030_031 s1 fail (step_irc:R+other); zmc_030_031 s2 fail (step_irc:R+other); zmc_096_097 s0 fail (step_irc:R+other); zmc_096_097 s1 fail (step_irc:R+other); zmc_096_097 s2 partial (103.3 vs 91.4)

Where the cost goes:

- **split_fsm_irc**: band / FSM-TS TS + pseudo-IRC 26%; band / splitter IRC 26%; verify / IRC 20%; verify / IRC end minimizations 9%; band / GSM string (server) 7%; band / TS refinement 5%; band / splitter minimum check 2%; verify / frequency check 1%
- **split_fsm_irc_nopirc**: band / splitter IRC 39%; verify / IRC 28%; band / TS refinement 14%; verify / IRC end minimizations 13%; band / splitter minimum check 2%; band / band/string iterations 2%; verify / frequency check 2%
- **split_ho_irc**: band / splitter IRC 27%; band / band/string iterations 27%; verify / IRC 19%; verify / IRC end minimizations 9%; band / TS refinement 8%; band / hand-off mode check (Hessian) 6%; verify / frequency check 2%; band / splitter minimum check 2%
- **fsm_ts_rec**: band / FSM-TS TS + pseudo-IRC 43%; verify / IRC 30%; verify / IRC end minimizations 13%; band / GSM string (server) 7%; ts_refine / TS refinement 4%; band / band/string iterations 3%; band / elementary-step check 0%; verify / frequency check 0%
- **fneb_rec**: verify / IRC 37%; ts_refine / TS refinement 20%; band / elementary-step check 18%; verify / IRC end minimizations 17%; band / band/string iterations 8%; verify / frequency check 0%
- **neb_cg_rec**: band / band/string iterations 63%; band / elementary-step check 17%; ts_refine / TS refinement 8%; verify / IRC 7%; verify / IRC end minimizations 3%; band / climbing refinement 1%; verify / frequency check 0%
