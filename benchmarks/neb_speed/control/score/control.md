# team42/control: the IRC-driven splitter on FSM-TS

## Multi-step (score_ms.py, rule 1, references pooled with every combine and audit run)

### held-out

| method | routes | S / P / F | any / every seed | band+splits+refine med / p90 (S) | same w/o FSM-TS pseudo-IRC sites med / p90 | all-in med / p90 (S) | total all-in / successes | int. found / missed / extra | spurious / missed splits | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 27 | 14 / 12 / 1 | 6 / 3 of 9 | 1151 / 2451 | 811 / 1892 | 1798 / 3185 | 53904 / 14 = 3850 | 16 / 20 / 10 | 0 / 0 | 23.4 / 63.1 | 0.20 |
| split_fsm_irc_nopirc | 27 | 15 / 12 / 0 | 6 / 4 of 9 | 761 / 991 | 761 / 991 | 1423 / 1764 | 36910 / 15 = 2461 | 16 / 20 / 10 | 0 / 0 | 14.3 / 30.1 | 0.13 |
| split_ho_irc | 27 | 20 / 5 / 2 | 8 / 5 of 9 | 1206 / 3206 | 1206 / 3206 | 1888 / 3944 | 68346 / 20 = 3417 | 22 / 14 / 13 | 0 / 1 | 12.0 / 62.4 | 0.19 |
| fsm_ts_rec | 27 | 9 / 9 / 9 | 4 / 2 of 9 | 788 / 1485 | 283 / 852 | 1406 / 2259 | 33344 / 9 = 3705 | 10 / 26 / 7 | 0 / 9 | 15.1 / 37.4 | 0.14 |
| fneb_rec | 27 | 4 / 6 / 17 | 2 / 1 of 9 | 326 / 521 | 136 / 222 | 694 / 1073 | 18121 / 4 = 4530 | 1 / 35 / 3 | 0 / 14 | 12.8 / 19.8 | 0.12 |
| neb_cg_rec | 27 | 7 / 1 / 19 | 3 / 2 of 9 | 1808 / 2197 | 1184 / 1574 | 2440 / 2781 | 141785 / 7 = 20255 | 6 / 30 / 10 | 0 / 12 | 15.8 / 23.2 | 0.69 |

Per reaction (successes of 3 seeds), better / worse / tied, two-sided sign test on reactions:

- split_fsm_irc vs split_ho_irc: 1 / 4 / 4 (p = 0.375); better: ms_zm095; worse: ms_isoprene_ma_para, zmc_016_027, zmc_075_078, zmc_096_097
- split_fsm_irc vs fsm_ts_rec: 2 / 0 / 7 (p = 0.500); better: ms_isoprene_ma_para, zmc_030_031; worse: -
- split_fsm_irc_nopirc vs split_ho_irc: 1 / 3 / 5 (p = 0.625); better: ms_zm095; worse: zmc_016_027, zmc_075_078, zmc_096_097
- split_fsm_irc_nopirc vs fsm_ts_rec: 2 / 0 / 7 (p = 0.500); better: ms_isoprene_ma_para, zmc_030_031; worse: -
- split_fsm_irc_nopirc vs split_fsm_irc: 1 / 0 / 8 (p = 1.000); better: ms_isoprene_ma_para; worse: -

Paired band+splits+refine (geo-mean ratio candidate / other on routes both solve; per-reaction median of those):

- split_fsm_irc vs split_ho_irc: 13 routes on 5 reactions; geo-mean 1.14 (w/o FSM-TS pseudo-IRC sites 0.82); cheaper on 2 / 5 reactions
- split_fsm_irc vs fsm_ts_rec: 9 routes on 4 reactions; geo-mean 1.37 (w/o FSM-TS pseudo-IRC sites 2.39); cheaper on 1 / 4 reactions
- split_fsm_irc_nopirc vs split_ho_irc: 14 routes on 5 reactions; geo-mean 0.62 (w/o FSM-TS pseudo-IRC sites 0.62); cheaper on 4 / 5 reactions
- split_fsm_irc_nopirc vs fsm_ts_rec: 9 routes on 4 reactions; geo-mean 0.89 (w/o FSM-TS pseudo-IRC sites 2.26); cheaper on 3 / 4 reactions
- split_fsm_irc_nopirc vs split_fsm_irc: 14 routes on 6 reactions; geo-mean 0.58 (w/o FSM-TS pseudo-IRC sites 0.81); cheaper on 6 / 6 reactions

### dev

| method | routes | S / P / F | any / every seed | band+splits+refine med / p90 (S) | same w/o FSM-TS pseudo-IRC sites med / p90 | all-in med / p90 (S) | total all-in / successes | int. found / missed / extra | spurious / missed splits | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 27 | 16 / 9 / 2 | 6 / 4 of 9 | 893 / 2377 | 617 / 1743 | 1297 / 3712 | 60821 / 16 = 3801 | 22 / 11 / 13 | 0 / 0 | 8.6 / 33.3 | 0.14 |
| split_fsm_irc_nopirc | 27 | 16 / 9 / 2 | 6 / 4 of 9 | 564 / 1643 | 564 / 1643 | 968 / 2977 | 45444 / 16 = 2840 | 22 / 11 / 13 | 0 / 0 | 7.4 / 27.1 | 0.11 |
| split_ho_irc | 27 | 18 / 6 / 3 | 7 / 5 of 9 | 615 / 1984 | 615 / 1984 | 1015 / 3175 | 47124 / 18 = 2618 | 26 / 7 / 4 | 0 / 1 | 4.0 / 24.5 | 0.09 |
| fsm_ts_rec | 27 | 17 / 7 / 3 | 6 / 5 of 9 | 651 / 1579 | 261 / 742 | 1131 / 2543 | 49722 / 17 = 2925 | 22 / 11 / 12 | 0 / 2 | 10.7 / 42.0 | 0.15 |
| fneb_rec | 27 | 12 / 3 / 12 | 4 / 4 of 9 | 327 / 594 | 184 / 277 | 693 / 1110 | 17064 / 12 = 1422 | 7 / 26 / 0 | 0 / 6 | 14.7 / 19.4 | 0.10 |
| neb_cg_rec | 27 | 8 / 2 / 17 | 4 / 2 of 9 | 2063 / 2817 | 1572 / 2083 | 2404 / 3299 | 595053 / 8 = 74382 | 18 / 15 / 9 | 0 / 8 | 11.9 / 14.1 | 1.66 |

Per reaction (successes of 3 seeds), better / worse / tied, two-sided sign test on reactions:

- split_fsm_irc vs split_ho_irc: 0 / 2 / 7 (p = 0.500); better: -; worse: zmc_042_045, zmc_088_092
- split_fsm_irc vs fsm_ts_rec: 1 / 1 / 7 (p = 1.000); better: zmc_011_015; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_ho_irc: 0 / 2 / 7 (p = 0.500); better: -; worse: zmc_042_045, zmc_088_092
- split_fsm_irc_nopirc vs fsm_ts_rec: 1 / 1 / 7 (p = 1.000); better: zmc_011_015; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_fsm_irc: 0 / 0 / 9 (p = 1.000); better: -; worse: -

Paired band+splits+refine (geo-mean ratio candidate / other on routes both solve; per-reaction median of those):

- split_fsm_irc vs split_ho_irc: 15 routes on 6 reactions; geo-mean 1.51 (w/o FSM-TS pseudo-IRC sites 1.06); cheaper on 0 / 6 reactions
- split_fsm_irc vs fsm_ts_rec: 14 routes on 5 reactions; geo-mean 1.28 (w/o FSM-TS pseudo-IRC sites 2.07); cheaper on 2 / 5 reactions
- split_fsm_irc_nopirc vs split_ho_irc: 15 routes on 6 reactions; geo-mean 0.94 (w/o FSM-TS pseudo-IRC sites 0.94); cheaper on 3 / 6 reactions
- split_fsm_irc_nopirc vs fsm_ts_rec: 14 routes on 5 reactions; geo-mean 0.84 (w/o FSM-TS pseudo-IRC sites 1.96); cheaper on 3 / 5 reactions
- split_fsm_irc_nopirc vs split_fsm_irc: 16 routes on 6 reactions; geo-mean 0.63 (w/o FSM-TS pseudo-IRC sites 0.89); cheaper on 6 / 6 reactions

### pooled dev + held-out

| method | routes | S / P / F | any / every seed | band+splits+refine med / p90 (S) | same w/o FSM-TS pseudo-IRC sites med / p90 | all-in med / p90 (S) | total all-in / successes | int. found / missed / extra | spurious / missed splits | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 54 | 30 / 21 / 3 | 12 / 7 of 18 | 1145 / 2578 | 799 / 1975 | 1731 / 3400 | 114726 / 30 = 3824 | 38 / 31 / 23 | 0 / 0 | 13.9 / 61.7 | 0.34 |
| split_fsm_irc_nopirc | 54 | 31 / 21 / 2 | 12 / 8 of 18 | 750 / 1099 | 750 / 1099 | 1340 / 2118 | 82355 / 31 = 2657 | 38 / 31 / 23 | 0 / 0 | 12.0 / 28.7 | 0.23 |
| split_ho_irc | 54 | 38 / 11 / 5 | 15 / 10 of 18 | 976 / 2024 | 976 / 2024 | 1754 / 3550 | 115469 / 38 = 3039 | 48 / 21 / 17 | 0 / 2 | 10.5 / 38.5 | 0.28 |
| fsm_ts_rec | 54 | 26 / 16 / 12 | 10 / 7 of 18 | 723 / 1628 | 273 / 772 | 1266 / 2592 | 83066 / 26 = 3195 | 32 / 37 / 19 | 0 / 11 | 13.0 / 42.9 | 0.29 |
| fneb_rec | 54 | 16 / 9 / 29 | 6 / 5 of 18 | 326 / 600 | 136 / 277 | 694 / 1165 | 35186 / 16 = 2199 | 8 / 61 / 3 | 0 / 20 | 12.8 / 19.6 | 0.22 |
| neb_cg_rec | 54 | 15 / 3 / 36 | 7 / 4 of 18 | 1878 / 2347 | 1516 / 1899 | 2420 / 2812 | 736839 / 15 = 49123 | 24 / 45 / 19 | 0 / 20 | 14.4 / 21.7 | 2.34 |

Per reaction (successes of 3 seeds), better / worse / tied, two-sided sign test on reactions:

- split_fsm_irc vs split_ho_irc: 1 / 6 / 11 (p = 0.125); better: ms_zm095; worse: ms_isoprene_ma_para, zmc_016_027, zmc_042_045, zmc_075_078, zmc_088_092, zmc_096_097
- split_fsm_irc vs fsm_ts_rec: 3 / 1 / 14 (p = 0.625); better: ms_isoprene_ma_para, zmc_011_015, zmc_030_031; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_ho_irc: 1 / 5 / 12 (p = 0.219); better: ms_zm095; worse: zmc_016_027, zmc_042_045, zmc_075_078, zmc_088_092, zmc_096_097
- split_fsm_irc_nopirc vs fsm_ts_rec: 3 / 1 / 14 (p = 0.625); better: ms_isoprene_ma_para, zmc_011_015, zmc_030_031; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_fsm_irc: 1 / 0 / 17 (p = 1.000); better: ms_isoprene_ma_para; worse: -

Paired band+splits+refine (geo-mean ratio candidate / other on routes both solve; per-reaction median of those):

- split_fsm_irc vs split_ho_irc: 28 routes on 11 reactions; geo-mean 1.33 (w/o FSM-TS pseudo-IRC sites 0.94); cheaper on 2 / 11 reactions
- split_fsm_irc vs fsm_ts_rec: 23 routes on 9 reactions; geo-mean 1.31 (w/o FSM-TS pseudo-IRC sites 2.19); cheaper on 3 / 9 reactions
- split_fsm_irc_nopirc vs split_ho_irc: 29 routes on 11 reactions; geo-mean 0.77 (w/o FSM-TS pseudo-IRC sites 0.77); cheaper on 7 / 11 reactions
- split_fsm_irc_nopirc vs fsm_ts_rec: 23 routes on 9 reactions; geo-mean 0.86 (w/o FSM-TS pseudo-IRC sites 2.07); cheaper on 6 / 9 reactions
- split_fsm_irc_nopirc vs split_fsm_irc: 30 routes on 12 reactions; geo-mean 0.61 (w/o FSM-TS pseudo-IRC sites 0.85); cheaper on 12 / 12 reactions

Per route (seeds 0/1/2: S success, P partial, F fail):

| reaction | ref (steps, rate-limiting, by) | split_fsm_irc | split_fsm_irc_nopirc | split_ho_irc | fsm_ts_rec | fneb_rec | neb_cg_rec |
|---|---|---|---|---|---|---|---|
| ms_acetal | 1, 79.3, fneb_rec s0 | PSS | PSS | PSS | PSS | SSS | FSF |
| ms_aldol_enol | 2, 73.9, fsm_ts_rec s2 | PPP | PPP | PPP | SSS | PPP | FPP |
| ms_imine | 2, 50.7, neb_cg_rec s1 | SSS | SSS | SSS | SSS | FFS | SSS |
| ms_isoprene_ma_para | 2, 47.0, split_fsm_irc s1 | SSF | SSS | SSS | FFF | FFF | FFF |
| ms_staudinger | 1, 30.2, band_nesb0.03_rec s0 | SSS | SSS | SSS | SSS | SSS | SSS |
| ms_t1x_rxn8095 | 2, 82.5, fsm_ts_rec s1 | SSS | SSS | SSS | SSS | FFF | FFF |
| ms_zm087 | 3, 68.3, band_nesb0.03_rec s0 | SSS | SSS | SSS | SSS | FFF | FFF |
| ms_zm095 | 4, 84.9, split_fsm_irc s0 | SPP | SPP | PPP | SPP | FFF | FFF |
| zmc_001_002 | 2, 92.1, fsm_ts_rec s0 | SSS | SSS | SSS | SSS | SSS | FFF |
| zmc_011_015 | 4, 47.8, split_ho_irc s1 | SSF | SSF | FSS | FFP | FFF | FFF |
| zmc_016_027 | 3, 91.9, split_ho_irc s1 | PPP | PPP | PSS | FFF | FFF | FFF |
| zmc_030_031 | 2, 49.7, split_fsm_irc s0 | SSS | SSS | SSS | FFF | FFF | FFF |
| zmc_039_040 | 3, 72.5, pre_lindh_fire_e5_rec s0 | PPP | PPP | PPF | PPP | FFF | FFS |
| zmc_042_045 | 1, 88.8, band_nesb1_rec s0 | SFS | SFS | SSS | SFS | SSS | SFF |
| zmc_061_071 | 2, 105.0, fsm_ts_rec s2 | SSS | SSS | SSS | SSS | SSS | SSS |
| zmc_075_078 | 2, 116.5, neb_cg_rec s0 | PPP | PPP | SSS | PPP | PPP | SSS |
| zmc_088_092 | 2, 64.6, split_ho_irc s2 | PPP | PPP | PFS | PPP | FFF | FFF |
| zmc_096_097 | 3, 91.4, gsm_rec s0 | PPP | PPP | SFF | PPP | PPP | FFP |

Not success (candidates):

- **split_fsm_irc**: ms_acetal s0 partial (79.9 vs 79.3); ms_aldol_enol s0 partial (74.6 vs 73.9); ms_aldol_enol s1 partial (74.6 vs 73.9); ms_aldol_enol s2 partial (74.6 vs 73.9); ms_isoprene_ma_para s2 fail (step_irc:R+R); ms_zm095 s1 partial (96.8 vs 84.9); ms_zm095 s2 partial (158.6 vs 84.9); zmc_011_015 s2 fail (step_irc:other+other); zmc_016_027 s0 partial (112.3 vs 91.9); zmc_016_027 s1 partial (112.3 vs 91.9); zmc_016_027 s2 partial (112.3 vs 91.9); zmc_039_040 s0 partial (105.4 vs 72.5); zmc_039_040 s1 partial (105.4 vs 72.5); zmc_039_040 s2 partial (105.4 vs 72.5); zmc_042_045 s1 fail (step_irc:P+P); zmc_075_078 s0 partial (122.8 vs 116.5); zmc_075_078 s1 partial (122.8 vs 116.5); zmc_075_078 s2 partial (122.8 vs 116.5); zmc_088_092 s0 partial (83.8 vs 64.6); zmc_088_092 s1 partial (83.8 vs 64.6); zmc_088_092 s2 partial (83.8 vs 64.6); zmc_096_097 s0 partial (103.3 vs 91.4); zmc_096_097 s1 partial (103.3 vs 91.4); zmc_096_097 s2 partial (103.3 vs 91.4)
- **split_fsm_irc_nopirc**: ms_acetal s0 partial (79.9 vs 79.3); ms_aldol_enol s0 partial (74.6 vs 73.9); ms_aldol_enol s1 partial (74.6 vs 73.9); ms_aldol_enol s2 partial (74.6 vs 73.9); ms_zm095 s1 partial (96.8 vs 84.9); ms_zm095 s2 partial (158.6 vs 84.9); zmc_011_015 s2 fail (step_irc:other+other); zmc_016_027 s0 partial (112.3 vs 91.9); zmc_016_027 s1 partial (112.3 vs 91.9); zmc_016_027 s2 partial (112.3 vs 91.9); zmc_039_040 s0 partial (105.4 vs 72.5); zmc_039_040 s1 partial (105.4 vs 72.5); zmc_039_040 s2 partial (105.4 vs 72.5); zmc_042_045 s1 fail (step_irc:P+P); zmc_075_078 s0 partial (122.8 vs 116.5); zmc_075_078 s1 partial (122.8 vs 116.5); zmc_075_078 s2 partial (122.8 vs 116.5); zmc_088_092 s0 partial (83.8 vs 64.6); zmc_088_092 s1 partial (83.8 vs 64.6); zmc_088_092 s2 partial (83.8 vs 64.6); zmc_096_097 s0 partial (103.3 vs 91.4); zmc_096_097 s1 partial (103.3 vs 91.4); zmc_096_097 s2 partial (103.3 vs 91.4)

### held-out without zmc_016_027, zmc_030_031

| method | routes | S / P / F | any / every seed | band+splits+refine med / p90 (S) | same w/o FSM-TS pseudo-IRC sites med / p90 | all-in med / p90 (S) | total all-in / successes | int. found / missed / extra | spurious / missed splits | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 21 | 11 / 9 / 1 | 5 / 2 of 7 | 1146 / 2566 | 796 / 1961 | 1784 / 3297 | 40125 / 11 = 3648 | 13 / 14 / 4 | 0 / 0 | 16.6 / 63.7 | 0.17 |
| split_fsm_irc_nopirc | 21 | 12 / 9 / 0 | 5 / 3 of 7 | 755 / 917 | 755 / 917 | 1397 / 1496 | 26664 / 12 = 2222 | 13 / 14 / 4 | 0 / 0 | 13.7 / 29.0 | 0.10 |
| split_ho_irc | 21 | 15 / 4 / 2 | 6 / 4 of 7 | 983 / 3264 | 983 / 3264 | 1767 / 3995 | 55200 / 15 = 3680 | 15 / 12 / 11 | 0 / 1 | 12.0 / 63.5 | 0.17 |
| fsm_ts_rec | 21 | 9 / 9 / 3 | 4 / 2 of 7 | 788 / 1485 | 283 / 852 | 1406 / 2259 | 27646 / 9 = 3072 | 10 / 17 / 4 | 0 / 3 | 15.1 / 37.4 | 0.12 |
| fneb_rec | 21 | 4 / 6 / 11 | 2 / 1 of 7 | 326 / 521 | 136 / 222 | 694 / 1073 | 14920 / 4 = 3730 | 1 / 26 / 3 | 0 / 9 | 12.8 / 19.8 | 0.10 |
| neb_cg_rec | 21 | 7 / 1 / 13 | 3 / 2 of 7 | 1808 / 2197 | 1184 / 1574 | 2440 / 2781 | 132752 / 7 = 18965 | 6 / 21 / 9 | 0 / 6 | 15.8 / 23.2 | 0.67 |

Per reaction (successes of 3 seeds), better / worse / tied, two-sided sign test on reactions:

- split_fsm_irc vs split_ho_irc: 1 / 3 / 3 (p = 0.625); better: ms_zm095; worse: ms_isoprene_ma_para, zmc_075_078, zmc_096_097
- split_fsm_irc vs fsm_ts_rec: 1 / 0 / 6 (p = 1.000); better: ms_isoprene_ma_para; worse: -
- split_fsm_irc_nopirc vs split_ho_irc: 1 / 2 / 4 (p = 1.000); better: ms_zm095; worse: zmc_075_078, zmc_096_097
- split_fsm_irc_nopirc vs fsm_ts_rec: 1 / 0 / 6 (p = 1.000); better: ms_isoprene_ma_para; worse: -
- split_fsm_irc_nopirc vs split_fsm_irc: 1 / 0 / 6 (p = 1.000); better: ms_isoprene_ma_para; worse: -

Paired band+splits+refine (geo-mean ratio candidate / other on routes both solve; per-reaction median of those):

- split_fsm_irc vs split_ho_irc: 10 routes on 4 reactions; geo-mean 1.10 (w/o FSM-TS pseudo-IRC sites 0.77); cheaper on 2 / 4 reactions
- split_fsm_irc vs fsm_ts_rec: 9 routes on 4 reactions; geo-mean 1.37 (w/o FSM-TS pseudo-IRC sites 2.39); cheaper on 1 / 4 reactions
- split_fsm_irc_nopirc vs split_ho_irc: 11 routes on 4 reactions; geo-mean 0.59 (w/o FSM-TS pseudo-IRC sites 0.59); cheaper on 3 / 4 reactions
- split_fsm_irc_nopirc vs fsm_ts_rec: 9 routes on 4 reactions; geo-mean 0.89 (w/o FSM-TS pseudo-IRC sites 2.26); cheaper on 3 / 4 reactions
- split_fsm_irc_nopirc vs split_fsm_irc: 11 routes on 5 reactions; geo-mean 0.59 (w/o FSM-TS pseudo-IRC sites 0.84); cheaper on 5 / 5 reactions

### pooled without zmc_016_027, zmc_030_031

| method | routes | S / P / F | any / every seed | band+splits+refine med / p90 (S) | same w/o FSM-TS pseudo-IRC sites med / p90 | all-in med / p90 (S) | total all-in / successes | int. found / missed / extra | spurious / missed splits | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 48 | 27 / 18 / 3 | 11 / 6 of 16 | 1141 / 2616 | 795 / 2018 | 1714 / 3708 | 100947 / 27 = 3739 | 35 / 25 / 17 | 0 / 0 | 13.5 / 62.2 | 0.30 |
| split_fsm_irc_nopirc | 48 | 28 / 18 / 2 | 11 / 7 of 16 | 747 / 1318 | 747 / 1318 | 1323 / 2521 | 72108 / 28 = 2575 | 35 / 25 / 17 | 0 / 0 | 11.5 / 28.5 | 0.20 |
| split_ho_irc | 48 | 33 / 10 / 5 | 13 / 9 of 16 | 877 / 2042 | 877 / 2042 | 1537 / 3590 | 102324 / 33 = 3101 | 41 / 19 / 15 | 0 / 2 | 9.9 / 39.8 | 0.26 |
| fsm_ts_rec | 48 | 26 / 16 / 6 | 10 / 7 of 16 | 723 / 1628 | 273 / 772 | 1266 / 2592 | 77368 / 26 = 2976 | 32 / 28 / 16 | 0 / 5 | 13.0 / 42.9 | 0.27 |
| fneb_rec | 48 | 16 / 9 / 23 | 6 / 5 of 16 | 326 / 600 | 136 / 277 | 694 / 1165 | 31984 / 16 = 1999 | 8 / 52 / 3 | 0 / 15 | 12.8 / 19.6 | 0.20 |
| neb_cg_rec | 48 | 15 / 3 / 30 | 7 / 4 of 16 | 1878 / 2347 | 1516 / 1899 | 2420 / 2812 | 727805 / 15 = 48520 | 24 / 36 / 18 | 0 / 14 | 14.4 / 21.7 | 2.32 |

Per reaction (successes of 3 seeds), better / worse / tied, two-sided sign test on reactions:

- split_fsm_irc vs split_ho_irc: 1 / 5 / 10 (p = 0.219); better: ms_zm095; worse: ms_isoprene_ma_para, zmc_042_045, zmc_075_078, zmc_088_092, zmc_096_097
- split_fsm_irc vs fsm_ts_rec: 2 / 1 / 13 (p = 1.000); better: ms_isoprene_ma_para, zmc_011_015; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_ho_irc: 1 / 4 / 11 (p = 0.375); better: ms_zm095; worse: zmc_042_045, zmc_075_078, zmc_088_092, zmc_096_097
- split_fsm_irc_nopirc vs fsm_ts_rec: 2 / 1 / 13 (p = 1.000); better: ms_isoprene_ma_para, zmc_011_015; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_fsm_irc: 1 / 0 / 15 (p = 1.000); better: ms_isoprene_ma_para; worse: -

Paired band+splits+refine (geo-mean ratio candidate / other on routes both solve; per-reaction median of those):

- split_fsm_irc vs split_ho_irc: 25 routes on 10 reactions; geo-mean 1.33 (w/o FSM-TS pseudo-IRC sites 0.94); cheaper on 2 / 10 reactions
- split_fsm_irc vs fsm_ts_rec: 23 routes on 9 reactions; geo-mean 1.31 (w/o FSM-TS pseudo-IRC sites 2.19); cheaper on 3 / 9 reactions
- split_fsm_irc_nopirc vs split_ho_irc: 26 routes on 10 reactions; geo-mean 0.78 (w/o FSM-TS pseudo-IRC sites 0.78); cheaper on 6 / 10 reactions
- split_fsm_irc_nopirc vs fsm_ts_rec: 23 routes on 9 reactions; geo-mean 0.86 (w/o FSM-TS pseudo-IRC sites 2.07); cheaper on 6 / 9 reactions
- split_fsm_irc_nopirc vs split_fsm_irc: 27 routes on 11 reactions; geo-mean 0.61 (w/o FSM-TS pseudo-IRC sites 0.87); cheaper on 11 / 11 reactions

## Multi-step, strict species identity (rule 1 off), sensitivity

Strict identity: routes no longer verified: split_ho_irc ms_zm087 s0, split_ho_irc ms_zm087 s1, split_ho_irc ms_zm087 s2

### held-out (strict identity)

| method | routes | S / P / F | any / every seed | band+splits+refine med / p90 (S) | same w/o FSM-TS pseudo-IRC sites med / p90 | all-in med / p90 (S) | total all-in / successes | int. found / missed / extra | spurious / missed splits | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 27 | 14 / 12 / 1 | 6 / 3 of 9 | 1151 / 2451 | 811 / 1892 | 1798 / 3185 | 53904 / 14 = 3850 | 16 / 20 / 10 | 0 / 0 | 23.4 / 63.1 | 0.20 |
| split_fsm_irc_nopirc | 27 | 15 / 12 / 0 | 6 / 4 of 9 | 761 / 991 | 761 / 991 | 1423 / 1764 | 36910 / 15 = 2461 | 16 / 20 / 10 | 0 / 0 | 14.3 / 30.1 | 0.13 |
| split_ho_irc | 27 | 20 / 5 / 2 | 8 / 5 of 9 | 1206 / 3206 | 1206 / 3206 | 1888 / 3944 | 68346 / 20 = 3417 | 22 / 14 / 13 | 0 / 1 | 12.0 / 62.4 | 0.19 |
| fsm_ts_rec | 27 | 9 / 9 / 9 | 4 / 2 of 9 | 788 / 1485 | 283 / 852 | 1406 / 2259 | 33344 / 9 = 3705 | 10 / 26 / 7 | 0 / 9 | 15.1 / 37.4 | 0.14 |
| fneb_rec | 27 | 4 / 6 / 17 | 2 / 1 of 9 | 326 / 521 | 136 / 222 | 694 / 1073 | 18121 / 4 = 4530 | 1 / 35 / 3 | 0 / 14 | 12.8 / 19.8 | 0.12 |
| neb_cg_rec | 27 | 7 / 1 / 19 | 3 / 2 of 9 | 1808 / 2197 | 1184 / 1574 | 2440 / 2781 | 141785 / 7 = 20255 | 6 / 30 / 10 | 0 / 12 | 15.8 / 23.2 | 0.69 |

Per reaction (successes of 3 seeds), better / worse / tied, two-sided sign test on reactions:

- split_fsm_irc vs split_ho_irc: 1 / 4 / 4 (p = 0.375); better: ms_zm095; worse: ms_isoprene_ma_para, zmc_016_027, zmc_075_078, zmc_096_097
- split_fsm_irc vs fsm_ts_rec: 2 / 0 / 7 (p = 0.500); better: ms_isoprene_ma_para, zmc_030_031; worse: -
- split_fsm_irc_nopirc vs split_ho_irc: 1 / 3 / 5 (p = 0.625); better: ms_zm095; worse: zmc_016_027, zmc_075_078, zmc_096_097
- split_fsm_irc_nopirc vs fsm_ts_rec: 2 / 0 / 7 (p = 0.500); better: ms_isoprene_ma_para, zmc_030_031; worse: -
- split_fsm_irc_nopirc vs split_fsm_irc: 1 / 0 / 8 (p = 1.000); better: ms_isoprene_ma_para; worse: -

Paired band+splits+refine (geo-mean ratio candidate / other on routes both solve; per-reaction median of those):

- split_fsm_irc vs split_ho_irc: 13 routes on 5 reactions; geo-mean 1.14 (w/o FSM-TS pseudo-IRC sites 0.82); cheaper on 2 / 5 reactions
- split_fsm_irc vs fsm_ts_rec: 9 routes on 4 reactions; geo-mean 1.37 (w/o FSM-TS pseudo-IRC sites 2.39); cheaper on 1 / 4 reactions
- split_fsm_irc_nopirc vs split_ho_irc: 14 routes on 5 reactions; geo-mean 0.62 (w/o FSM-TS pseudo-IRC sites 0.62); cheaper on 4 / 5 reactions
- split_fsm_irc_nopirc vs fsm_ts_rec: 9 routes on 4 reactions; geo-mean 0.89 (w/o FSM-TS pseudo-IRC sites 2.26); cheaper on 3 / 4 reactions
- split_fsm_irc_nopirc vs split_fsm_irc: 14 routes on 6 reactions; geo-mean 0.58 (w/o FSM-TS pseudo-IRC sites 0.81); cheaper on 6 / 6 reactions

### dev (strict identity)

| method | routes | S / P / F | any / every seed | band+splits+refine med / p90 (S) | same w/o FSM-TS pseudo-IRC sites med / p90 | all-in med / p90 (S) | total all-in / successes | int. found / missed / extra | spurious / missed splits | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 27 | 16 / 9 / 2 | 6 / 4 of 9 | 893 / 2377 | 617 / 1743 | 1297 / 3712 | 60821 / 16 = 3801 | 22 / 11 / 13 | 0 / 0 | 8.6 / 33.3 | 0.14 |
| split_fsm_irc_nopirc | 27 | 16 / 9 / 2 | 6 / 4 of 9 | 564 / 1643 | 564 / 1643 | 968 / 2977 | 45444 / 16 = 2840 | 22 / 11 / 13 | 0 / 0 | 7.4 / 27.1 | 0.11 |
| split_ho_irc | 27 | 15 / 6 / 6 | 6 / 4 of 9 | 566 / 1993 | 566 / 1993 | 959 / 3326 | 47124 / 15 = 3142 | 26 / 7 / 4 | 0 / 1 | 4.0 / 18.8 | 0.09 |
| fsm_ts_rec | 27 | 17 / 7 / 3 | 6 / 5 of 9 | 651 / 1579 | 261 / 742 | 1131 / 2543 | 49722 / 17 = 2925 | 22 / 11 / 12 | 0 / 2 | 10.7 / 42.0 | 0.15 |
| fneb_rec | 27 | 12 / 3 / 12 | 4 / 4 of 9 | 327 / 594 | 184 / 277 | 693 / 1110 | 17064 / 12 = 1422 | 7 / 26 / 0 | 0 / 6 | 14.7 / 19.4 | 0.10 |
| neb_cg_rec | 27 | 8 / 2 / 17 | 4 / 2 of 9 | 2063 / 2817 | 1572 / 2083 | 2404 / 3299 | 595053 / 8 = 74382 | 18 / 15 / 9 | 0 / 8 | 11.9 / 14.1 | 1.66 |

Per reaction (successes of 3 seeds), better / worse / tied, two-sided sign test on reactions:

- split_fsm_irc vs split_ho_irc: 1 / 2 / 6 (p = 1.000); better: ms_zm087; worse: zmc_042_045, zmc_088_092
- split_fsm_irc vs fsm_ts_rec: 1 / 1 / 7 (p = 1.000); better: zmc_011_015; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_ho_irc: 1 / 2 / 6 (p = 1.000); better: ms_zm087; worse: zmc_042_045, zmc_088_092
- split_fsm_irc_nopirc vs fsm_ts_rec: 1 / 1 / 7 (p = 1.000); better: zmc_011_015; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_fsm_irc: 0 / 0 / 9 (p = 1.000); better: -; worse: -

Paired band+splits+refine (geo-mean ratio candidate / other on routes both solve; per-reaction median of those):

- split_fsm_irc vs split_ho_irc: 12 routes on 5 reactions; geo-mean 1.59 (w/o FSM-TS pseudo-IRC sites 1.12); cheaper on 0 / 5 reactions
- split_fsm_irc vs fsm_ts_rec: 14 routes on 5 reactions; geo-mean 1.28 (w/o FSM-TS pseudo-IRC sites 2.07); cheaper on 2 / 5 reactions
- split_fsm_irc_nopirc vs split_ho_irc: 12 routes on 5 reactions; geo-mean 0.98 (w/o FSM-TS pseudo-IRC sites 0.98); cheaper on 2 / 5 reactions
- split_fsm_irc_nopirc vs fsm_ts_rec: 14 routes on 5 reactions; geo-mean 0.84 (w/o FSM-TS pseudo-IRC sites 1.96); cheaper on 3 / 5 reactions
- split_fsm_irc_nopirc vs split_fsm_irc: 16 routes on 6 reactions; geo-mean 0.63 (w/o FSM-TS pseudo-IRC sites 0.89); cheaper on 6 / 6 reactions

### pooled dev + held-out (strict identity)

| method | routes | S / P / F | any / every seed | band+splits+refine med / p90 (S) | same w/o FSM-TS pseudo-IRC sites med / p90 | all-in med / p90 (S) | total all-in / successes | int. found / missed / extra | spurious / missed splits | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 54 | 30 / 21 / 3 | 12 / 7 of 18 | 1145 / 2578 | 799 / 1975 | 1731 / 3400 | 114726 / 30 = 3824 | 38 / 31 / 23 | 0 / 0 | 13.9 / 61.7 | 0.34 |
| split_fsm_irc_nopirc | 54 | 31 / 21 / 2 | 12 / 8 of 18 | 750 / 1099 | 750 / 1099 | 1340 / 2118 | 82355 / 31 = 2657 | 38 / 31 / 23 | 0 / 0 | 12.0 / 28.7 | 0.23 |
| split_ho_irc | 54 | 35 / 11 / 8 | 14 / 9 of 18 | 880 / 2035 | 880 / 2035 | 1543 / 3574 | 115469 / 35 = 3299 | 48 / 21 / 17 | 0 / 2 | 10.1 / 39.3 | 0.28 |
| fsm_ts_rec | 54 | 26 / 16 / 12 | 10 / 7 of 18 | 723 / 1628 | 273 / 772 | 1266 / 2592 | 83066 / 26 = 3195 | 32 / 37 / 19 | 0 / 11 | 13.0 / 42.9 | 0.29 |
| fneb_rec | 54 | 16 / 9 / 29 | 6 / 5 of 18 | 326 / 600 | 136 / 277 | 694 / 1165 | 35186 / 16 = 2199 | 8 / 61 / 3 | 0 / 20 | 12.8 / 19.6 | 0.22 |
| neb_cg_rec | 54 | 15 / 3 / 36 | 7 / 4 of 18 | 1878 / 2347 | 1516 / 1899 | 2420 / 2812 | 736839 / 15 = 49123 | 24 / 45 / 19 | 0 / 20 | 14.4 / 21.7 | 2.34 |

Per reaction (successes of 3 seeds), better / worse / tied, two-sided sign test on reactions:

- split_fsm_irc vs split_ho_irc: 2 / 6 / 10 (p = 0.289); better: ms_zm087, ms_zm095; worse: ms_isoprene_ma_para, zmc_016_027, zmc_042_045, zmc_075_078, zmc_088_092, zmc_096_097
- split_fsm_irc vs fsm_ts_rec: 3 / 1 / 14 (p = 0.625); better: ms_isoprene_ma_para, zmc_011_015, zmc_030_031; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_ho_irc: 2 / 5 / 11 (p = 0.453); better: ms_zm087, ms_zm095; worse: zmc_016_027, zmc_042_045, zmc_075_078, zmc_088_092, zmc_096_097
- split_fsm_irc_nopirc vs fsm_ts_rec: 3 / 1 / 14 (p = 0.625); better: ms_isoprene_ma_para, zmc_011_015, zmc_030_031; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_fsm_irc: 1 / 0 / 17 (p = 1.000); better: ms_isoprene_ma_para; worse: -

Paired band+splits+refine (geo-mean ratio candidate / other on routes both solve; per-reaction median of those):

- split_fsm_irc vs split_ho_irc: 25 routes on 10 reactions; geo-mean 1.34 (w/o FSM-TS pseudo-IRC sites 0.95); cheaper on 2 / 10 reactions
- split_fsm_irc vs fsm_ts_rec: 23 routes on 9 reactions; geo-mean 1.31 (w/o FSM-TS pseudo-IRC sites 2.19); cheaper on 3 / 9 reactions
- split_fsm_irc_nopirc vs split_ho_irc: 26 routes on 10 reactions; geo-mean 0.77 (w/o FSM-TS pseudo-IRC sites 0.77); cheaper on 6 / 10 reactions
- split_fsm_irc_nopirc vs fsm_ts_rec: 23 routes on 9 reactions; geo-mean 0.86 (w/o FSM-TS pseudo-IRC sites 2.07); cheaper on 6 / 9 reactions
- split_fsm_irc_nopirc vs split_fsm_irc: 30 routes on 12 reactions; geo-mean 0.61 (w/o FSM-TS pseudo-IRC sites 0.85); cheaper on 12 / 12 reactions

### held-out without zmc_016_027, zmc_030_031 (strict identity)

| method | routes | S / P / F | any / every seed | band+splits+refine med / p90 (S) | same w/o FSM-TS pseudo-IRC sites med / p90 | all-in med / p90 (S) | total all-in / successes | int. found / missed / extra | spurious / missed splits | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 21 | 11 / 9 / 1 | 5 / 2 of 7 | 1146 / 2566 | 796 / 1961 | 1784 / 3297 | 40125 / 11 = 3648 | 13 / 14 / 4 | 0 / 0 | 16.6 / 63.7 | 0.17 |
| split_fsm_irc_nopirc | 21 | 12 / 9 / 0 | 5 / 3 of 7 | 755 / 917 | 755 / 917 | 1397 / 1496 | 26664 / 12 = 2222 | 13 / 14 / 4 | 0 / 0 | 13.7 / 29.0 | 0.10 |
| split_ho_irc | 21 | 15 / 4 / 2 | 6 / 4 of 7 | 983 / 3264 | 983 / 3264 | 1767 / 3995 | 55200 / 15 = 3680 | 15 / 12 / 11 | 0 / 1 | 12.0 / 63.5 | 0.17 |
| fsm_ts_rec | 21 | 9 / 9 / 3 | 4 / 2 of 7 | 788 / 1485 | 283 / 852 | 1406 / 2259 | 27646 / 9 = 3072 | 10 / 17 / 4 | 0 / 3 | 15.1 / 37.4 | 0.12 |
| fneb_rec | 21 | 4 / 6 / 11 | 2 / 1 of 7 | 326 / 521 | 136 / 222 | 694 / 1073 | 14920 / 4 = 3730 | 1 / 26 / 3 | 0 / 9 | 12.8 / 19.8 | 0.10 |
| neb_cg_rec | 21 | 7 / 1 / 13 | 3 / 2 of 7 | 1808 / 2197 | 1184 / 1574 | 2440 / 2781 | 132752 / 7 = 18965 | 6 / 21 / 9 | 0 / 6 | 15.8 / 23.2 | 0.67 |

Per reaction (successes of 3 seeds), better / worse / tied, two-sided sign test on reactions:

- split_fsm_irc vs split_ho_irc: 1 / 3 / 3 (p = 0.625); better: ms_zm095; worse: ms_isoprene_ma_para, zmc_075_078, zmc_096_097
- split_fsm_irc vs fsm_ts_rec: 1 / 0 / 6 (p = 1.000); better: ms_isoprene_ma_para; worse: -
- split_fsm_irc_nopirc vs split_ho_irc: 1 / 2 / 4 (p = 1.000); better: ms_zm095; worse: zmc_075_078, zmc_096_097
- split_fsm_irc_nopirc vs fsm_ts_rec: 1 / 0 / 6 (p = 1.000); better: ms_isoprene_ma_para; worse: -
- split_fsm_irc_nopirc vs split_fsm_irc: 1 / 0 / 6 (p = 1.000); better: ms_isoprene_ma_para; worse: -

Paired band+splits+refine (geo-mean ratio candidate / other on routes both solve; per-reaction median of those):

- split_fsm_irc vs split_ho_irc: 10 routes on 4 reactions; geo-mean 1.10 (w/o FSM-TS pseudo-IRC sites 0.77); cheaper on 2 / 4 reactions
- split_fsm_irc vs fsm_ts_rec: 9 routes on 4 reactions; geo-mean 1.37 (w/o FSM-TS pseudo-IRC sites 2.39); cheaper on 1 / 4 reactions
- split_fsm_irc_nopirc vs split_ho_irc: 11 routes on 4 reactions; geo-mean 0.59 (w/o FSM-TS pseudo-IRC sites 0.59); cheaper on 3 / 4 reactions
- split_fsm_irc_nopirc vs fsm_ts_rec: 9 routes on 4 reactions; geo-mean 0.89 (w/o FSM-TS pseudo-IRC sites 2.26); cheaper on 3 / 4 reactions
- split_fsm_irc_nopirc vs split_fsm_irc: 11 routes on 5 reactions; geo-mean 0.59 (w/o FSM-TS pseudo-IRC sites 0.84); cheaper on 5 / 5 reactions

### pooled without zmc_016_027, zmc_030_031 (strict identity)

| method | routes | S / P / F | any / every seed | band+splits+refine med / p90 (S) | same w/o FSM-TS pseudo-IRC sites med / p90 | all-in med / p90 (S) | total all-in / successes | int. found / missed / extra | spurious / missed splits | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 48 | 27 / 18 / 3 | 11 / 6 of 16 | 1141 / 2616 | 795 / 2018 | 1714 / 3708 | 100947 / 27 = 3739 | 35 / 25 / 17 | 0 / 0 | 13.5 / 62.2 | 0.30 |
| split_fsm_irc_nopirc | 48 | 28 / 18 / 2 | 11 / 7 of 16 | 747 / 1318 | 747 / 1318 | 1323 / 2521 | 72108 / 28 = 2575 | 35 / 25 / 17 | 0 / 0 | 11.5 / 28.5 | 0.20 |
| split_ho_irc | 48 | 30 / 10 / 8 | 12 / 8 of 16 | 842 / 2163 | 842 / 2163 | 1479 / 3638 | 102324 / 30 = 3411 | 41 / 19 / 15 | 0 / 2 | 9.8 / 42.6 | 0.26 |
| fsm_ts_rec | 48 | 26 / 16 / 6 | 10 / 7 of 16 | 723 / 1628 | 273 / 772 | 1266 / 2592 | 77368 / 26 = 2976 | 32 / 28 / 16 | 0 / 5 | 13.0 / 42.9 | 0.27 |
| fneb_rec | 48 | 16 / 9 / 23 | 6 / 5 of 16 | 326 / 600 | 136 / 277 | 694 / 1165 | 31984 / 16 = 1999 | 8 / 52 / 3 | 0 / 15 | 12.8 / 19.6 | 0.20 |
| neb_cg_rec | 48 | 15 / 3 / 30 | 7 / 4 of 16 | 1878 / 2347 | 1516 / 1899 | 2420 / 2812 | 727805 / 15 = 48520 | 24 / 36 / 18 | 0 / 14 | 14.4 / 21.7 | 2.32 |

Per reaction (successes of 3 seeds), better / worse / tied, two-sided sign test on reactions:

- split_fsm_irc vs split_ho_irc: 2 / 5 / 9 (p = 0.453); better: ms_zm087, ms_zm095; worse: ms_isoprene_ma_para, zmc_042_045, zmc_075_078, zmc_088_092, zmc_096_097
- split_fsm_irc vs fsm_ts_rec: 2 / 1 / 13 (p = 1.000); better: ms_isoprene_ma_para, zmc_011_015; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_ho_irc: 2 / 4 / 10 (p = 0.688); better: ms_zm087, ms_zm095; worse: zmc_042_045, zmc_075_078, zmc_088_092, zmc_096_097
- split_fsm_irc_nopirc vs fsm_ts_rec: 2 / 1 / 13 (p = 1.000); better: ms_isoprene_ma_para, zmc_011_015; worse: ms_aldol_enol
- split_fsm_irc_nopirc vs split_fsm_irc: 1 / 0 / 15 (p = 1.000); better: ms_isoprene_ma_para; worse: -

Paired band+splits+refine (geo-mean ratio candidate / other on routes both solve; per-reaction median of those):

- split_fsm_irc vs split_ho_irc: 22 routes on 9 reactions; geo-mean 1.34 (w/o FSM-TS pseudo-IRC sites 0.95); cheaper on 2 / 9 reactions
- split_fsm_irc vs fsm_ts_rec: 23 routes on 9 reactions; geo-mean 1.31 (w/o FSM-TS pseudo-IRC sites 2.19); cheaper on 3 / 9 reactions
- split_fsm_irc_nopirc vs split_ho_irc: 23 routes on 9 reactions; geo-mean 0.77 (w/o FSM-TS pseudo-IRC sites 0.77); cheaper on 5 / 9 reactions
- split_fsm_irc_nopirc vs fsm_ts_rec: 23 routes on 9 reactions; geo-mean 0.86 (w/o FSM-TS pseudo-IRC sites 2.07); cheaper on 6 / 9 reactions
- split_fsm_irc_nopirc vs split_fsm_irc: 27 routes on 11 reactions; geo-mean 0.61 (w/o FSM-TS pseudo-IRC sites 0.87); cheaper on 11 / 11 reactions

## Single-step (score.py, pooled references)

### single-step dev (24 reactions)

| method | runs | S / P / step / F | any / every seed | band+refine med / p90 (S) | all-in med / p90 (S) | all-in w/o own check med / p90 | all-in w/o own check and splitter IRC med / p90 | runs split (>1 step) | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 72 | 58 / 4 / 6 / 4 | 20 / 19 of 24 | 435 / 648 | 639 / 959 | 506 / 765 | 314 / 446 | 7 | 5.8 / 12.1 | 0.31 |
| split_fsm_irc_nopirc | 72 | 58 / 4 / 5 / 5 | 20 / 19 of 24 | 284 / 443 | 502 / 761 | 502 / 761 | 310 / 442 | 7 | 4.6 / 10.0 | 0.25 |
| split_ho_irc | 72 | 60 / 3 / 3 / 6 | 20 / 20 of 24 | 351 / 593 | 583 / 942 | 583 / 942 | 337 / 578 | 8 | 3.0 / 10.2 | 0.15 |
| fsm_ts | 72 | 57 / 4 / 5 / 6 | 19 / 19 of 24 | 245 / 330 | 482 / 702 | 342 / 508 | 342 / 508 | 0 | 4.3 / 8.4 | 0.18 |
| core_handoff | 72 | 60 / 3 / 4 / 5 | 20 / 20 of 24 | 109 / 254 | 404 / 664 | 404 / 664 | 404 / 664 | 0 | 1.9 / 5.4 | 0.08 |
| fneb | 72 | 57 / 6 / 4 / 5 | 19 / 19 of 24 | 182 / 265 | 456 / 627 | 365 / 517 | 365 / 517 | 0 | 6.5 / 15.1 | 0.23 |
| neb_cg | 72 | 58 / 3 / 3 / 8 | 20 / 18 of 24 | 692 / 1066 | 940 / 1550 | 772 / 1226 | 772 / 1226 | 0 | 4.7 / 13.6 | 0.19 |

- split_fsm_irc vs split_ho_irc: reactions better / worse / tied 1 / 1 / 22; on 57 runs both solve, band+refine geo-mean 1.34, all-in without own checks 0.93
- split_fsm_irc vs fsm_ts: reactions better / worse / tied 1 / 0 / 23; on 57 runs both solve, band+refine geo-mean 1.84, all-in without own checks 1.46
- split_fsm_irc vs core_handoff: reactions better / worse / tied 1 / 1 / 22; on 57 runs both solve, band+refine geo-mean 3.64, all-in without own checks 1.31
- split_fsm_irc runs that split into >1 step: bs07_dacp_eth s0, bs07_dacp_eth s2, zm016 s1, zm016 s2, zm087 s0, zm087 s1, zm087 s2
- split_fsm_irc_nopirc vs split_ho_irc: reactions better / worse / tied 1 / 1 / 22; on 57 runs both solve, band+refine geo-mean 0.87, all-in without own checks 0.92
- split_fsm_irc_nopirc vs fsm_ts: reactions better / worse / tied 1 / 0 / 23; on 57 runs both solve, band+refine geo-mean 1.19, all-in without own checks 1.44
- split_fsm_irc_nopirc vs core_handoff: reactions better / worse / tied 1 / 1 / 22; on 57 runs both solve, band+refine geo-mean 2.36, all-in without own checks 1.30
- split_fsm_irc_nopirc runs that split into >1 step: bs07_dacp_eth s1, bs07_dacp_eth s2, zm016 s1, zm016 s2, zm087 s0, zm087 s1, zm087 s2
- not success (candidates): split_fsm_irc bs07_dacp_eth s0 fail (irc_ends:other+other, 79.25 vs ref 26.20); split_fsm_irc bs07_dacp_eth s2 step (irc_ends:R+other, 113.37 vs ref 26.20); split_fsm_irc bs10_grignard s0 partial (-, 33.95 vs ref 30.46); split_fsm_irc bs10_grignard s1 partial (-, 33.95 vs ref 30.46); split_fsm_irc bs10_grignard s2 partial (-, 33.95 vs ref 30.46); split_fsm_irc zm016 s0 partial (-, 59.05 vs ref 54.91); split_fsm_irc zm016 s1 step (irc_ends:R+other, 66.81 vs ref 54.91); split_fsm_irc zm016 s2 step (irc_ends:R+other, 66.81 vs ref 54.91); split_fsm_irc zm087 s0 step (irc_ends:R+other); split_fsm_irc zm087 s1 step (irc_ends:R+other); split_fsm_irc zm087 s2 step (irc_ends:R+other); split_fsm_irc zm089 s0 fail (irc_ends:P+P, 64.03 vs ref 31.76); split_fsm_irc zm089 s1 fail (irc_ends:P+P, 64.03 vs ref 31.76); split_fsm_irc zm089 s2 fail (irc_ends:P+P, 64.03 vs ref 31.76); split_fsm_irc_nopirc bs07_dacp_eth s1 fail (irc_ends:other+other, 88.89 vs ref 26.20); split_fsm_irc_nopirc bs07_dacp_eth s2 fail (irc_ends:other+other, 99.79 vs ref 26.20); split_fsm_irc_nopirc bs10_grignard s0 partial (-, 33.95 vs ref 30.46); split_fsm_irc_nopirc bs10_grignard s1 partial (-, 33.95 vs ref 30.46); split_fsm_irc_nopirc bs10_grignard s2 partial (-, 33.95 vs ref 30.46); split_fsm_irc_nopirc zm016 s0 partial (-, 59.05 vs ref 54.91); split_fsm_irc_nopirc zm016 s1 step (irc_ends:R+other, 66.81 vs ref 54.91); split_fsm_irc_nopirc zm016 s2 step (irc_ends:R+other, 66.81 vs ref 54.91); split_fsm_irc_nopirc zm087 s0 step (irc_ends:R+other); split_fsm_irc_nopirc zm087 s1 step (irc_ends:R+other); split_fsm_irc_nopirc zm087 s2 step (irc_ends:R+other); split_fsm_irc_nopirc zm089 s0 fail (irc_ends:P+P, 64.03 vs ref 31.76); split_fsm_irc_nopirc zm089 s1 fail (irc_ends:P+P, 64.03 vs ref 31.76); split_fsm_irc_nopirc zm089 s2 fail (irc_ends:P+P, 64.03 vs ref 31.76)

### single-step heldout (15 reactions)

| method | runs | S / P / step / F | any / every seed | band+refine med / p90 (S) | all-in med / p90 (S) | all-in w/o own check med / p90 | all-in w/o own check and splitter IRC med / p90 | runs split (>1 step) | warm wall s med / p90 (S) | core-h |
|---|---|---|---|---|---|---|---|---|---|---|
| split_fsm_irc | 45 | 34 / 0 / 10 / 1 | 12 / 11 of 15 | 524 / 736 | 676 / 1146 | 528 / 930 | 380 / 529 | 10 | 3.9 / 19.7 | 0.26 |
| split_fsm_irc_nopirc | 45 | 33 / 3 / 9 / 0 | 11 / 11 of 15 | 186 / 522 | 305 / 886 | 305 / 886 | 227 / 493 | 9 | 2.5 / 10.6 | 0.10 |
| split_ho_irc | 45 | 33 / 0 / 9 / 3 | 11 / 11 of 15 | 247 / 604 | 318 / 956 | 318 / 956 | 263 / 578 | 9 | 1.3 / 8.5 | 0.09 |
| fsm_ts | 45 | 34 / 0 / 9 / 2 | 12 / 11 of 15 | 270 / 528 | 555 / 819 | 416 / 586 | 416 / 586 | 0 | 3.6 / 12.4 | 0.12 |
| core_handoff | 45 | 33 / 0 / 9 / 3 | 11 / 11 of 15 | 88 / 213 | 260 / 674 | 260 / 674 | 260 / 674 | 0 | 0.8 / 6.6 | 0.07 |
| fneb | 45 | 33 / 1 / 7 / 4 | 11 / 11 of 15 | 137 / 256 | 294 / 733 | 250 / 595 | 250 / 595 | 0 | 4.4 / 13.3 | 0.10 |
| neb_cg | 45 | 32 / 0 / 7 / 6 | 11 / 10 of 15 | 441 / 906 | 583 / 1361 | 488 / 1153 | 488 / 1153 | 0 | 2.5 / 14.2 | 0.10 |

- split_fsm_irc vs split_ho_irc: reactions better / worse / tied 1 / 0 / 14; on 33 runs both solve, band+refine geo-mean 1.54, all-in without own checks 1.05
- split_fsm_irc vs fsm_ts: reactions better / worse / tied 0 / 0 / 15; on 34 runs both solve, band+refine geo-mean 1.61, all-in without own checks 1.36
- split_fsm_irc vs core_handoff: reactions better / worse / tied 1 / 0 / 14; on 33 runs both solve, band+refine geo-mean 3.68, all-in without own checks 1.44
- split_fsm_irc runs that split into >1 step: bs03_cope s2, isoprene_ma_para s0, isoprene_ma_para s1, isoprene_ma_para s2, t1x_rxn8095 s0, t1x_rxn8095 s1, t1x_rxn8095 s2, zm095 s0, zm095 s1, zm095 s2
- split_fsm_irc_nopirc vs split_ho_irc: reactions better / worse / tied 0 / 0 / 15; on 33 runs both solve, band+refine geo-mean 0.88, all-in without own checks 0.93
- split_fsm_irc_nopirc vs fsm_ts: reactions better / worse / tied 0 / 1 / 14; on 33 runs both solve, band+refine geo-mean 0.93, all-in without own checks 1.22
- split_fsm_irc_nopirc vs core_handoff: reactions better / worse / tied 0 / 0 / 15; on 33 runs both solve, band+refine geo-mean 2.10, all-in without own checks 1.28
- split_fsm_irc_nopirc runs that split into >1 step: isoprene_ma_para s0, isoprene_ma_para s1, isoprene_ma_para s2, t1x_rxn8095 s0, t1x_rxn8095 s1, t1x_rxn8095 s2, zm095 s0, zm095 s1, zm095 s2
- not success (candidates): split_fsm_irc bs03_cope s0 fail (irc_ends:R+R, 3.02 vs ref 38.87); split_fsm_irc bs03_cope s2 step (irc_ends:P+other, 89.47 vs ref 38.87); split_fsm_irc isoprene_ma_para s0 step (irc_ends:P+other); split_fsm_irc isoprene_ma_para s1 step (irc_ends:P+other); split_fsm_irc isoprene_ma_para s2 step (irc_ends:R+other); split_fsm_irc t1x_rxn8095 s0 step (irc_ends:R+other); split_fsm_irc t1x_rxn8095 s1 step (irc_ends:R+other); split_fsm_irc t1x_rxn8095 s2 step (irc_ends:R+other); split_fsm_irc zm095 s0 step (irc_ends:P+other); split_fsm_irc zm095 s1 step (irc_ends:P+other); split_fsm_irc zm095 s2 step (irc_ends:R+other); split_fsm_irc_nopirc bs03_cope s0 partial (-, 48.46 vs ref 38.87); split_fsm_irc_nopirc bs03_cope s1 partial (-, 48.46 vs ref 38.87); split_fsm_irc_nopirc bs03_cope s2 partial (-, 48.46 vs ref 38.87); split_fsm_irc_nopirc isoprene_ma_para s0 step (irc_ends:P+other); split_fsm_irc_nopirc isoprene_ma_para s1 step (irc_ends:P+other); split_fsm_irc_nopirc isoprene_ma_para s2 step (irc_ends:P+other); split_fsm_irc_nopirc t1x_rxn8095 s0 step (irc_ends:R+other); split_fsm_irc_nopirc t1x_rxn8095 s1 step (irc_ends:R+other); split_fsm_irc_nopirc t1x_rxn8095 s2 step (irc_ends:R+other); split_fsm_irc_nopirc zm095 s0 step (irc_ends:P+other); split_fsm_irc_nopirc zm095 s1 step (irc_ends:P+other); split_fsm_irc_nopirc zm095 s2 step (irc_ends:R+other)

Sites removed as own connectivity checks (non-verify phases; count of successful runs holding each):

- split_fsm_irc: band:FSMTS>ts+pseudo_irc>fallback>GSM>elem_check (3); band:FSMTS>ts+pseudo_irc>fallback>GSM>elem_check>min (9); band:FSMTS>ts+pseudo_irc>min (92); band:FSMTS>ts+pseudo_irc>modes|pool (92); band:split_irc>irc (92); band:split_irc>minimize>min (92)
- split_fsm_irc_nopirc: band:split_irc>irc (91); band:split_irc>minimize>min (91)
- split_ho_irc: band:split_irc>irc (93); band:split_irc>minimize>min (93)
- fsm_ts: band:FSMTS>ts+pseudo_irc>fallback>GSM>elem_check (2); band:FSMTS>ts+pseudo_irc>fallback>GSM>elem_check>min (8); band:FSMTS>ts+pseudo_irc>min (91); band:FSMTS>ts+pseudo_irc>modes|pool (91)
- fneb: band:FreezingNEB>elem_check (90); band:FreezingNEB>elem_check>min (90)
- neb_cg: band:NEB>elem_check (18); band:NEB>elem_check>min (90)

## Attribution: share of split_ho_irc's success gain over fsm_ts_rec that the splitter gives FSM-TS

| subset | identity | fsm_ts_rec S (reactions any) | split_fsm_irc | split_fsm_irc_nopirc | split_ho_irc | share (routes) fsm_irc / nopirc | share (reactions any seed) fsm_irc / nopirc |
|---|---|---|---|---|---|---|---|
| held-out | rule 1 | 9 (4) | 14 (6) | 15 (6) | 20 (8) | 0.45 / 0.55 | 0.50 / 0.50 |
| dev | rule 1 | 17 (6) | 16 (6) | 16 (6) | 18 (7) | -1.00 / -1.00 | 0.00 / 0.00 |
| pooled dev + held-out | rule 1 | 26 (10) | 30 (12) | 31 (12) | 38 (15) | 0.33 / 0.42 | 0.40 / 0.40 |
| held-out without zmc_016_027, zmc_030_031 | rule 1 | 9 (4) | 11 (5) | 12 (5) | 15 (6) | 0.33 / 0.50 | 0.50 / 0.50 |
| pooled without zmc_016_027, zmc_030_031 | rule 1 | 26 (10) | 27 (11) | 28 (11) | 33 (13) | 0.14 / 0.29 | 0.33 / 0.33 |
| held-out | strict | 9 (4) | 14 (6) | 15 (6) | 20 (8) | 0.45 / 0.55 | 0.50 / 0.50 |
| dev | strict | 17 (6) | 16 (6) | 16 (6) | 15 (6) | 0.50 / 0.50 | nan / nan |
| pooled dev + held-out | strict | 26 (10) | 30 (12) | 31 (12) | 35 (14) | 0.44 / 0.56 | 0.50 / 0.50 |
| held-out without zmc_016_027, zmc_030_031 | strict | 9 (4) | 11 (5) | 12 (5) | 15 (6) | 0.33 / 0.50 | 0.50 / 0.50 |
| pooled without zmc_016_027, zmc_030_031 | strict | 26 (10) | 27 (11) | 28 (11) | 30 (12) | 0.25 / 0.50 | 0.50 / 0.50 |
