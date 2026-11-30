# Multi-step routes, heldout split (9 reactions)

Results: runs/ho_multi; route references pooled with 0 extra roots. Epochs: ['mepd-5770e5d34f/axtb-0.1.0/gxtb'].

| method | routes | success | partial | fail | solved any / every seed | band+splits+refine median | p90 | all-in median | p90 | total route cost (sum, all routes) | intermediates found / missed / extra | spurious splits | missed splits | warm wall s median | p90 | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| neb_cg_rec | 27 | 7 | 1 | 19 | 3 / 2 of 9 | 1808 | 2197 | 2440 | 2781 | 141785 | 6 / 30 / 10 | 0 | 12 | 15.8 | 23.2 | 0.69 |
| fsm_ts_rec | 27 | 9 | 9 | 9 | 4 / 2 of 9 | 788 | 1485 | 1406 | 2259 | 33344 | 10 / 26 / 7 | 0 | 9 | 15.1 | 37.4 | 0.14 |
| fneb_rec | 27 | 4 | 6 | 17 | 2 / 1 of 9 | 326 | 521 | 694 | 1073 | 18121 | 1 / 35 / 3 | 0 | 14 | 12.8 | 19.8 | 0.12 |
| split_ho_irc | 27 | 20 | 5 | 2 | 8 / 5 of 9 | 1206 | 3206 | 1888 | 3944 | 68346 | 23 / 13 / 12 | 0 | 1 | 12.0 | 62.4 | 0.19 |

Paired routes (reaction, seed): band+splits+refine ratio candidate / other where both succeed.

| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |
|---|---|---|---|---|---|---|
| split_ho_irc | neb_cg_rec | 7 | 0.51 | 0.52 | 13 (ms_acetal s2, ms_isoprene_ma_para s0, ms_isoprene_ma_para s1, ms_isoprene_ma_para s2, ms_t1x_rxn8095 s0, ms_t1x_rxn8095 s1, ms_t1x_rxn8095 s2, zmc_016_027 s1, zmc_016_027 s2, zmc_030_031 s0, zmc_030_031 s1, zmc_030_031 s2, zmc_096_097 s0) | 0  |
| split_ho_irc | fsm_ts_rec | 8 | 1.21 | 1.10 | 12 (ms_isoprene_ma_para s0, ms_isoprene_ma_para s1, ms_isoprene_ma_para s2, zmc_016_027 s1, zmc_016_027 s2, zmc_030_031 s0, zmc_030_031 s1, zmc_030_031 s2, zmc_075_078 s0, zmc_075_078 s1, zmc_075_078 s2, zmc_096_097 s0) | 1 (ms_zm095 s0) |
| split_ho_irc | fneb_rec | 3 | 1.39 | 1.19 | 17 (ms_imine s0, ms_imine s1, ms_isoprene_ma_para s0, ms_isoprene_ma_para s1, ms_isoprene_ma_para s2, ms_t1x_rxn8095 s0, ms_t1x_rxn8095 s1, ms_t1x_rxn8095 s2, zmc_016_027 s1, zmc_016_027 s2, zmc_030_031 s0, zmc_030_031 s1, zmc_030_031 s2, zmc_075_078 s0, zmc_075_078 s1, zmc_075_078 s2, zmc_096_097 s0) | 1 (ms_acetal s0) |

Per route (seeds 0/1/2: S success, P partial, F fail); reference route: steps, rate-limiting barrier, method:

| reaction | reference | neb_cg_rec | fsm_ts_rec | fneb_rec | split_ho_irc |
|---|---|---|---|---|---|
| ms_acetal | 1 steps, 79.3 (fneb_rec s0) | FSF | PSS | SSS | PSS |
| ms_imine | 2 steps, 50.7 (neb_cg_rec s1) | SSS | SSS | FFS | SSS |
| ms_isoprene_ma_para | 2 steps, 47.0 (split_ho_irc s2) | FFF | FFF | FFF | SSS |
| ms_t1x_rxn8095 | 2 steps, 82.5 (fsm_ts_rec s1) | FFF | SSS | FFF | SSS |
| ms_zm095 | 4 steps, 84.9 (fsm_ts_rec s0) | FFF | SPP | FFF | PPP |
| zmc_016_027 | 3 steps, 91.9 (split_ho_irc s1) | FFF | FFF | FFF | PSS |
| zmc_030_031 | 2 steps, 49.7 (split_ho_irc s0) | FFF | FFF | FFF | SSS |
| zmc_075_078 | 2 steps, 116.5 (neb_cg_rec s0) | SSS | PPP | PPP | SSS |
| zmc_096_097 | 3 steps, 91.4 (split_ho_irc s0) | FFP | PPP | PPP | SFF |

Not success, by method:

- **neb_cg_rec**: ms_acetal s0 fail (step_irc:R+R); ms_acetal s2 fail (chain_broken); ms_isoprene_ma_para s0 fail (chain_broken); ms_isoprene_ma_para s1 fail (step_irc:R+other); ms_isoprene_ma_para s2 fail (wall limit 1800 s:timeout); ms_t1x_rxn8095 s0 fail (chain_broken); ms_t1x_rxn8095 s1 fail (chain_broken); ms_t1x_rxn8095 s2 fail (chain_broken); ms_zm095 s0 fail (step_irc:R+other); ms_zm095 s1 fail (step_irc:R+other); ms_zm095 s2 fail (step_irc:R+other); zmc_016_027 s0 fail (step_irc:P+other); zmc_016_027 s1 fail (step_irc:P+other); zmc_016_027 s2 fail (step_irc:P+other); zmc_030_031 s0 fail (step_irc:R+other); zmc_030_031 s1 fail (step_irc:R+other); zmc_030_031 s2 fail (step_irc:R+other); zmc_096_097 s0 fail (step_irc:R+other); zmc_096_097 s1 fail (step_irc:R+other); zmc_096_097 s2 partial (103.3 vs 91.4)
- **fsm_ts_rec**: ms_acetal s0 partial (79.9 vs 79.3); ms_isoprene_ma_para s0 fail (step_irc:R+other); ms_isoprene_ma_para s1 fail (step_irc:R+other); ms_isoprene_ma_para s2 fail (step_irc:R+other); ms_zm095 s1 partial (96.8 vs 84.9); ms_zm095 s2 partial (158.3 vs 84.9); zmc_016_027 s0 fail (step_irc:P+other); zmc_016_027 s1 fail (step_irc:P+other); zmc_016_027 s2 fail (step_irc:P+other); zmc_030_031 s0 fail (step_irc:P+other); zmc_030_031 s1 fail (step_irc:P+other); zmc_030_031 s2 fail (step_irc:P+other); zmc_075_078 s0 partial (122.8 vs 116.5); zmc_075_078 s1 partial (122.8 vs 116.5); zmc_075_078 s2 partial (122.8 vs 116.5); zmc_096_097 s0 partial (103.3 vs 91.4); zmc_096_097 s1 partial (103.3 vs 91.4); zmc_096_097 s2 partial (103.3 vs 91.4)
- **fneb_rec**: ms_imine s0 fail (step_irc:P+other); ms_imine s1 fail (step_irc:P+other); ms_isoprene_ma_para s0 fail (step_irc:R+other); ms_isoprene_ma_para s1 fail (step_irc:R+other); ms_isoprene_ma_para s2 fail (step_irc:R+other); ms_t1x_rxn8095 s0 fail (step_irc:R+other); ms_t1x_rxn8095 s1 fail (step_irc:R+other); ms_t1x_rxn8095 s2 fail (step_irc:R+other); ms_zm095 s0 fail (step_irc:other+other); ms_zm095 s1 fail (step_irc:R+other); ms_zm095 s2 fail (step_irc:other+other); zmc_016_027 s0 fail (step_irc:P+other); zmc_016_027 s1 fail (step_irc:P+other); zmc_016_027 s2 fail (step_irc:P+other); zmc_030_031 s0 fail (step_irc:other+other); zmc_030_031 s1 fail (step_irc:P+other); zmc_030_031 s2 fail (step_irc:P+other); zmc_075_078 s0 partial (122.8 vs 116.5); zmc_075_078 s1 partial (122.8 vs 116.5); zmc_075_078 s2 partial (122.8 vs 116.5); zmc_096_097 s0 partial (103.3 vs 91.4); zmc_096_097 s1 partial (103.3 vs 91.4); zmc_096_097 s2 partial (103.3 vs 91.4)
- **split_ho_irc**: ms_acetal s0 partial (79.9 vs 79.3); ms_zm095 s0 partial (158.6 vs 84.9); ms_zm095 s1 partial (158.6 vs 84.9); ms_zm095 s2 partial (158.6 vs 84.9); zmc_016_027 s0 partial (112.3 vs 91.9); zmc_096_097 s1 fail (step_irc:P+other); zmc_096_097 s2 fail (step_irc:other+other)

Where the cost goes:

- **neb_cg_rec**: band / band/string iterations 63%; band / elementary-step check 17%; ts_refine / TS refinement 8%; verify / IRC 7%; verify / IRC end minimizations 3%; band / climbing refinement 1%; verify / frequency check 0%
- **fsm_ts_rec**: band / FSM-TS TS + pseudo-IRC 43%; verify / IRC 30%; verify / IRC end minimizations 13%; band / GSM string (server) 7%; ts_refine / TS refinement 4%; band / band/string iterations 3%; band / elementary-step check 0%; verify / frequency check 0%
- **fneb_rec**: verify / IRC 37%; ts_refine / TS refinement 20%; band / elementary-step check 18%; verify / IRC end minimizations 17%; band / band/string iterations 8%; verify / frequency check 0%
- **split_ho_irc**: band / splitter IRC 27%; band / band/string iterations 27%; verify / IRC 19%; verify / IRC end minimizations 9%; band / TS refinement 8%; band / hand-off mode check (Hessian) 6%; verify / frequency check 2%; band / splitter minimum check 2%
