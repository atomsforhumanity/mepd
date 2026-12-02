# Multi-step routes, dev split (9 reactions)

Results: /home/user/astera/data/runs/explorer-team/team42/control/runs/c_multi, /home/user/astera/data/runs/explorer-team/team42/combine/runs/dev_multi, /home/user/astera/data/runs/explorer-team/team42/combine/runs/dev_split, /home/user/astera/data/runs/explorer-team/team42/combine/runs/ho_multi; route references pooled with 59 extra roots. Epochs: ['mepd-5770e5d34f/axtb-0.1.0/gxtb'].

| method | routes | success | partial | fail | solved any / every seed | band+splits+refine median | p90 | all-in median | p90 | total route cost (sum, all routes) | intermediates found / missed / extra | spurious splits | missed splits | warm wall s median | p90 | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 27 | 16 | 9 | 2 | 6 / 4 of 9 | 893 | 2377 | 1297 | 3712 | 60821 | 22 / 11 / 13 | 0 | 0 | 8.6 | 33.3 | 0.14 |
| split_fsm_irc_nopirc | 27 | 16 | 9 | 2 | 6 / 4 of 9 | 564 | 1643 | 968 | 2977 | 45444 | 22 / 11 / 13 | 0 | 0 | 7.4 | 27.1 | 0.11 |
| split_ho_irc | 27 | 18 | 6 | 3 | 7 / 5 of 9 | 615 | 1984 | 1015 | 3175 | 47124 | 26 / 7 / 4 | 0 | 1 | 4.0 | 24.5 | 0.09 |
| fsm_ts_rec | 27 | 17 | 7 | 3 | 6 / 5 of 9 | 651 | 1579 | 1131 | 2543 | 49722 | 22 / 11 / 12 | 0 | 2 | 10.7 | 42.0 | 0.15 |
| fneb_rec | 27 | 12 | 3 | 12 | 4 / 4 of 9 | 327 | 594 | 693 | 1110 | 17064 | 7 / 26 / 0 | 0 | 6 | 14.7 | 19.4 | 0.10 |
| neb_cg_rec | 27 | 8 | 2 | 17 | 4 / 2 of 9 | 2063 | 2817 | 2404 | 3299 | 595053 | 18 / 15 / 9 | 0 | 8 | 11.9 | 14.1 | 1.66 |

Paired routes (reaction, seed): band+splits+refine ratio candidate / other where both succeed.

| candidate | vs | both solve | geo-mean ratio | median ratio | only candidate | only other |
|---|---|---|---|---|---|---|
| split_fsm_irc | split_fsm_irc_nopirc | 16 | 1.59 | 1.53 | 0  | 0  |
| split_fsm_irc | split_ho_irc | 15 | 1.51 | 1.41 | 1 (zmc_011_015 s0) | 3 (zmc_011_015 s2, zmc_042_045 s1, zmc_088_092 s2) |
| split_fsm_irc | fsm_ts_rec | 14 | 1.28 | 1.26 | 2 (zmc_011_015 s0, zmc_011_015 s1) | 3 (ms_aldol_enol s0, ms_aldol_enol s1, ms_aldol_enol s2) |
| split_fsm_irc | fneb_rec | 11 | 2.14 | 1.95 | 5 (ms_zm087 s0, ms_zm087 s1, ms_zm087 s2, zmc_011_015 s0, zmc_011_015 s1) | 1 (zmc_042_045 s1) |
| split_fsm_irc | neb_cg_rec | 7 | 0.33 | 0.34 | 9 (ms_zm087 s0, ms_zm087 s1, ms_zm087 s2, zmc_001_002 s0, zmc_001_002 s1, zmc_001_002 s2, zmc_011_015 s0, zmc_011_015 s1, zmc_042_045 s2) | 1 (zmc_039_040 s2) |
| split_fsm_irc_nopirc | split_fsm_irc | 16 | 0.63 | 0.66 | 0  | 0  |
| split_fsm_irc_nopirc | split_ho_irc | 15 | 0.94 | 0.92 | 1 (zmc_011_015 s0) | 3 (zmc_011_015 s2, zmc_042_045 s1, zmc_088_092 s2) |
| split_fsm_irc_nopirc | fsm_ts_rec | 14 | 0.84 | 0.82 | 2 (zmc_011_015 s0, zmc_011_015 s1) | 3 (ms_aldol_enol s0, ms_aldol_enol s1, ms_aldol_enol s2) |
| split_fsm_irc_nopirc | fneb_rec | 11 | 1.41 | 1.28 | 5 (ms_zm087 s0, ms_zm087 s1, ms_zm087 s2, zmc_011_015 s0, zmc_011_015 s1) | 1 (zmc_042_045 s1) |
| split_fsm_irc_nopirc | neb_cg_rec | 7 | 0.22 | 0.23 | 9 (ms_zm087 s0, ms_zm087 s1, ms_zm087 s2, zmc_001_002 s0, zmc_001_002 s1, zmc_001_002 s2, zmc_011_015 s0, zmc_011_015 s1, zmc_042_045 s2) | 1 (zmc_039_040 s2) |

Per route (seeds 0/1/2: S success, P partial, F fail); reference route: steps, rate-limiting barrier, method:

| reaction | reference | split_fsm_irc | split_fsm_irc_nopirc | split_ho_irc | fsm_ts_rec | fneb_rec | neb_cg_rec |
|---|---|---|---|---|---|---|---|
| ms_aldol_enol | 2 steps, 73.9 (fsm_ts_rec s2) | PPP | PPP | PPP | SSS | PPP | FPP |
| ms_staudinger | 1 steps, 30.2 (band_nesb0.03_rec s0) | SSS | SSS | SSS | SSS | SSS | SSS |
| ms_zm087 | 3 steps, 68.3 (band_nesb0.03_rec s0) | SSS | SSS | SSS | SSS | FFF | FFF |
| zmc_001_002 | 2 steps, 92.1 (fsm_ts_rec s0) | SSS | SSS | SSS | SSS | SSS | FFF |
| zmc_011_015 | 4 steps, 47.8 (split_ho_irc s1) | SSF | SSF | FSS | FFP | FFF | FFF |
| zmc_039_040 | 3 steps, 72.5 (pre_lindh_fire_e5_rec s0) | PPP | PPP | PPF | PPP | FFF | FFS |
| zmc_042_045 | 1 steps, 88.8 (band_nesb1_rec s0) | SFS | SFS | SSS | SFS | SSS | SFF |
| zmc_061_071 | 2 steps, 105.0 (fsm_ts_rec s2) | SSS | SSS | SSS | SSS | SSS | SSS |
| zmc_088_092 | 2 steps, 64.6 (split_ho_irc s2) | PPP | PPP | PFS | PPP | FFF | FFF |

Not success, by method:

- **split_fsm_irc**: ms_aldol_enol s0 partial (74.6 vs 73.9); ms_aldol_enol s1 partial (74.6 vs 73.9); ms_aldol_enol s2 partial (74.6 vs 73.9); zmc_011_015 s2 fail (step_irc:other+other); zmc_039_040 s0 partial (105.4 vs 72.5); zmc_039_040 s1 partial (105.4 vs 72.5); zmc_039_040 s2 partial (105.4 vs 72.5); zmc_042_045 s1 fail (step_irc:P+P); zmc_088_092 s0 partial (83.8 vs 64.6); zmc_088_092 s1 partial (83.8 vs 64.6); zmc_088_092 s2 partial (83.8 vs 64.6)
- **split_fsm_irc_nopirc**: ms_aldol_enol s0 partial (74.6 vs 73.9); ms_aldol_enol s1 partial (74.6 vs 73.9); ms_aldol_enol s2 partial (74.6 vs 73.9); zmc_011_015 s2 fail (step_irc:other+other); zmc_039_040 s0 partial (105.4 vs 72.5); zmc_039_040 s1 partial (105.4 vs 72.5); zmc_039_040 s2 partial (105.4 vs 72.5); zmc_042_045 s1 fail (step_irc:P+P); zmc_088_092 s0 partial (83.8 vs 64.6); zmc_088_092 s1 partial (83.8 vs 64.6); zmc_088_092 s2 partial (83.8 vs 64.6)
- **split_ho_irc**: ms_aldol_enol s0 partial (74.6 vs 73.9); ms_aldol_enol s1 partial (74.6 vs 73.9); ms_aldol_enol s2 partial (74.6 vs 73.9); zmc_011_015 s0 fail (step_irc:R+other); zmc_039_040 s0 partial (105.4 vs 72.5); zmc_039_040 s1 partial (105.4 vs 72.5); zmc_039_040 s2 fail (step_no_ts_guess); zmc_088_092 s0 partial (67.9 vs 64.6); zmc_088_092 s1 fail (step_irc:P+P)
- **fsm_ts_rec**: zmc_011_015 s0 fail (step_irc:R+other); zmc_011_015 s1 fail (step_irc:R+other); zmc_011_015 s2 partial (49.2 vs 47.8); zmc_039_040 s0 partial (73.9 vs 72.5); zmc_039_040 s1 partial (73.9 vs 72.5); zmc_039_040 s2 partial (73.9 vs 72.5); zmc_042_045 s1 fail (step_irc:P+P); zmc_088_092 s0 partial (83.8 vs 64.6); zmc_088_092 s1 partial (83.8 vs 64.6); zmc_088_092 s2 partial (83.8 vs 64.6)
- **fneb_rec**: ms_aldol_enol s0 partial (83.2 vs 73.9); ms_aldol_enol s1 partial (83.2 vs 73.9); ms_aldol_enol s2 partial (83.2 vs 73.9); ms_zm087 s0 fail (step_irc:R+other); ms_zm087 s1 fail (step_irc:R+other); ms_zm087 s2 fail (step_failed_ts_refine); zmc_011_015 s0 fail (step_irc:other+other); zmc_011_015 s1 fail (step_irc:other+other); zmc_011_015 s2 fail (step_irc:other+other); zmc_039_040 s0 fail (step_irc:other+other); zmc_039_040 s1 fail (step_irc:R+other); zmc_039_040 s2 fail (step_irc:other+other); zmc_088_092 s0 fail (step_irc:R+other); zmc_088_092 s1 fail (step_irc:R+other); zmc_088_092 s2 fail (step_irc:R+other)
- **neb_cg_rec**: ms_aldol_enol s0 fail (band); ms_aldol_enol s1 partial (83.2 vs 73.9); ms_aldol_enol s2 partial (83.2 vs 73.9); ms_zm087 s0 fail (step_irc:R+other); ms_zm087 s1 fail (step_irc:R+other); ms_zm087 s2 fail (step_irc:R+other); zmc_001_002 s0 fail (step_irc:P+other); zmc_001_002 s1 fail (step_irc:P+other); zmc_001_002 s2 fail (step_irc:P+other); zmc_011_015 s0 fail (step_irc:other+other); zmc_011_015 s1 fail (step_irc:other+other); zmc_011_015 s2 fail (step_irc:other+other); zmc_039_040 s0 fail (step_failed_ts_refine); zmc_039_040 s1 fail (chain_broken); zmc_042_045 s1 fail (wall limit 1800 s:timeout); zmc_042_045 s2 fail (step_irc:P+P); zmc_088_092 s0 fail (wall limit 1800 s:timeout); zmc_088_092 s1 fail (wall limit 1800 s:timeout); zmc_088_092 s2 fail (step_irc:P+P)

Where the cost goes:

- **split_fsm_irc**: band / FSM-TS TS + pseudo-IRC 23%; band / splitter IRC 22%; verify / IRC 17%; band / GSM string (server) 17%; verify / IRC end minimizations 10%; band / TS refinement 5%; verify / frequency check 2%; band / splitter minimum check 2%
- **split_fsm_irc_nopirc**: band / splitter IRC 30%; verify / IRC 23%; band / GSM string (server) 14%; band / TS refinement 13%; verify / IRC end minimizations 13%; verify / frequency check 2%; band / splitter minimum check 2%; band / band/string iterations 2%
- **split_ho_irc**: band / splitter IRC 28%; band / band/string iterations 22%; verify / IRC 21%; verify / IRC end minimizations 10%; band / TS refinement 9%; band / hand-off mode check (Hessian) 6%; verify / frequency check 2%; band / splitter minimum check 2%
- **fsm_ts_rec**: band / FSM-TS TS + pseudo-IRC 39%; verify / IRC 22%; band / GSM string (server) 19%; verify / IRC end minimizations 11%; ts_refine / TS refinement 4%; band / band/string iterations 3%; band / elementary-step check 2%; verify / frequency check 0%
- **fneb_rec**: verify / IRC 36%; band / elementary-step check 21%; verify / IRC end minimizations 17%; ts_refine / TS refinement 16%; band / band/string iterations 10%; verify / frequency check 0%
- **neb_cg_rec**: band / band/string iterations 84%; band / elementary-step check 12%; verify / IRC 2%; verify / IRC end minimizations 1%; band / climbing refinement 1%; ts_refine / TS refinement 1%; verify / frequency check 0%
