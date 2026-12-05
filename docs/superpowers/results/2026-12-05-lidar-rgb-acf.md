# LiDAR and RGB-contour existence channels: their own autocorrelation (ET1, 2026-12-05)

IN-SAMPLE (base world, batch-1 tours g1x_tour_S01..S12, route-dependent). Never reads worlds/heldout/. Produced by
`python3 -I docs/superpowers/results/2026-12-05-lidar-rgb-acf.py --out ... --csv-dir common/concept_manifest` (about 8 min, bootstrap 400 reps, seed 20261205).
Tables: `common/concept_manifest/lidar_acf_by_time.csv`, `common/concept_manifest/rgb_acf_by_time.csv` (schema of `mask_acf_by_time.csv`; the bootstrap
intervals and hit rates are in this report only, the CSVs carry value, E = pairs and L = block length).

## Findings

1. Both channels are strongly autocorrelated, as strongly as the mask detector or more. Chair, lag 0.1 s / 1.5-2 s / 3-4 s:
   LiDAR 0.81 / 0.57 / 0.47; contour 0.70 / 0.38 / 0.28; mask (existing table) 0.74 / 0.34 / 0.17. So weighting both by the mask's ACF is, for the
   LiDAR, optimistic about independence at long lags (its ACF decays much more slowly), and for the contour about right at 0.1 s and slightly low at 1-4 s.
2. LiDAR: every measured class has phi >= 0.7 at 0.1 s and still 0.24-0.67 at 3-4 s. The hit rate is far from the 0.85 sensor model and depends on the cell:
   refrigerator 0.87, hood 0.62, bed 0.57, nightstand 0.33, chair 0.25, toilet 0.24. Part of this persistence is the belief's registration error, not the sensor
   (the event is evaluated against the believed box); that is the persistence the engine's looks do carry, but it is not a property of the lidar alone.
3. Contour: chair 0.70->0.28, nightstand 0.72->0.41 (CI [-0.13, 0.72]), hood 0.78->0.63 (wide CI), toilet 0.61->-0.08 (CI crosses 0 after 1.5 s),
   bed 0.43 at 0.1 s then about 0 and slightly negative (CI wide; 257 looks, 6 nodes). Refrigerator and table: events are constant inside every cell (phi undefined,
   CSV value empty); table has only 79 looks and the hit rate 1.000. Few nodes for every class except chair: read the intervals, not the points.
4. Colour is not an existence channel in this code (nothing in countable_existence.cpp reads colour), so there is nothing to measure.

## Event definitions (what "present/absent" means here)

- contour: a look = a ZED frame (pkt_ts changes) with ct_dL != 0. Event = sign of ct_dL = llr * tanh(edge excess + depth verdict). ct_dL = 0 is HOLD
  (nothing measured) and is not a look. Time = ZED capture stamp. Reconstructed exactly from the log: ct_dL IS the channel's verdict.
- lidar: a look = a fresh sweep (ex_locc, ex_lfree, ex_ln differ from the node's previous row, ex_ln > 0). Event = ex_locc > ex_lfree
  (surface-return mass outweighs through-beam mass). NOT the engine's exact sign, see "Missing". Time = log row t_ms.
- unit = one ENGINE NODE's own series (the engine weighs looks per instance history). Pairs: same node, same visibility cell, one continuous run
  (consecutive looks within 3 x the channel's median spacing: 300 ms lidar, 309 ms contour), binned by time between looks.
- truth: node attributed to the base-world instance of its class whose distance to the gt camera best reproduces the node's logged `range` over its fresh
  rows (RMS < 1.0 m and < 0.7 x runner-up; the log's range uses the SLAM pose, so a 0.2-0.5 m floor is expected). The ai2 log's cx,cy are in the room's own
  frame, not the world's. Phantom and ambiguous nodes are excluded (see the attribution table at the end: 94 ok, 40 excluded of ~134 node-tour entries, counting both
  columns). The thresholds 1.0 / 0.7 are association gates for this measurement only; no sensitivity run was done.
- eligibility: same room, 0.3 < range <= 8 m; contour also needs the footprint in the horizontal FOV. Cells: contour (in-FOV fraction bin x range bin, as the mask);
  lidar (range bin x ex_ln bin [1,15) [15,60) [60,inf), N0 = 60). Furniture occlusion is not modelled (as in the mask pipeline).
- block bootstrap: moving blocks over the bin's pairs in time order, block length = FD1 block_len of the later events; 95% percentile interval.

## Missing (what would make the LiDAR event exact and the data larger)

- The engine's LiDAR verdict sign is sign(e_occ*llr_occ + (e_free + e_interior)*llr_free). `e_interior` is not logged (only lfree_eff = (e_free+e_interior)*p_detect_lidar,
  which is 0 when the object is `observed`, when p_detect_lidar = 0 or the sweep is not admissible); ex_lfree is logged before the observed-guard zeroes it.
  Needed: log `dbg_ex_lidar_interior` and the `ev.log_odds_delta` the LiDAR channel integrated (as `ct_dL` does for the contour), per fresh sweep.
- The sweep's own capture stamp (`sweep_stamp_ms`) is not logged; the lidar time axis is the cycle's t_ms, jittered by tens of ms against 100 ms spacing, which blurs
  the 0.1 s bin. Needed: log sweep_stamp_ms per row.
- Older table logs (g1x_tour_S07/table_1, S11/table_3) have no t_ms: table LiDAR is unmeasured (0 looks); table contour is 79 looks, constant events.
- The replay dumps (replay/*.bin) record the belief's update frames, not the existence channels; the replay tool does not run CountableExistence. The scan tapes hold raw
  sweeps but re-deriving the carve needs the believed box state per sweep, i.e. the existence loop itself. Neither can supply the per-look events.
- Only 4-11 nodes per class except chair (44): refrigerator, hood, bed, toilet intervals are wide. More tours (and a held-out world) would be needed before treating
  per-class values as more than the chair's.

FX1 (re-review 4, minor b): each bin's block length L is now never below the class's run block length (the class's alone where a bin's hit the n/4 cap, which none does); the phi values and pair counts are unchanged. The tables below are the regenerated output.

# LiDAR carve (surface return vs through-beam)

median look spacing 100 ms; a run breaks where two consecutive looks are more than 300 ms apart (3 x median).

## Looks and stationary hit rate (event = 1: the channel says present), per class

| class | nodes | looks | hit rate | 95% block-bootstrap | run block L |
|---|---|---|---|---|---|
| chair | 44 | 10926 | 0.245 | [0.162, 0.314] | 270 |
| table | 0 | 0 | n/a | n/a | n/a |
| refrigerator | 4 | 1199 | 0.873 | [0.776, 0.973] | 79 |
| hood | 4 | 910 | 0.615 | [0.370, 0.765] | 82 |
| nightstand | 11 | 2478 | 0.330 | [0.214, 0.426] | 81 |
| bed | 6 | 1296 | 0.566 | [0.229, 0.713] | 183 |
| toilet | 10 | 1790 | 0.240 | [0.116, 0.379] | 97 |

## Within-cell ACF by capture time between two looks: phi [95% block bootstrap] (pairs, L)

| class | 0.05-0.15 s | 0.15-0.25 s | 0.25-0.40 s | 0.40-0.60 s | 0.60-0.80 s | 0.80-1.00 s | 1.00-1.50 s | 1.50-2.00 s | 2.00-3.00 s | 3.00-4.00 s |
|---|---|---|---|---|---|---|---|---|---|---|
| chair | 0.811 [0.76, 0.84] (9873, 270) | 0.764 [0.70, 0.80] (9678, 270) | 0.732 [0.68, 0.78] (14014, 331) | 0.695 [0.64, 0.74] (18055, 413) | 0.661 [0.58, 0.72] (17316, 388) | 0.638 [0.55, 0.71] (16003, 358) | 0.609 [0.52, 0.68] (38466, 853) | 0.570 [0.48, 0.65] (35374, 800) | 0.524 [0.43, 0.60] (60897, 1409) | 0.467 [0.36, 0.57] (50646, 1260) |
| table | n/a (0) | n/a (0) | n/a (0) | n/a (0) | n/a (0) | n/a (0) | n/a (0) | n/a (0) | n/a (0) | n/a (0) |
| refrigerator | 0.764 [0.45, 0.83] (1149, 79) | 0.711 [0.35, 0.77] (1125, 79) | 0.689 [0.31, 0.79] (1658, 110) | 0.590 [0.10, 0.69] (2146, 144) | 0.533 [-0.01, 0.65] (2110, 142) | 0.506 [-0.05, 0.66] (1953, 133) | 0.495 [-0.02, 0.62] (4790, 347) | 0.456 [-0.01, 0.59] (4392, 337) | 0.489 [-0.01, 0.59] (7621, 710) | 0.445 [-0.07, 0.55] (6274, 692) |
| hood | 0.907 [0.84, 0.94] (856, 82) | 0.863 [0.77, 0.90] (869, 82) | 0.837 [0.72, 0.88] (1253, 103) | 0.811 [0.66, 0.87] (1649, 139) | 0.787 [0.62, 0.86] (1579, 125) | 0.781 [0.60, 0.86] (1474, 117) | 0.762 [0.56, 0.86] (3605, 299) | 0.725 [0.45, 0.85] (3345, 286) | 0.655 [0.34, 0.81] (6086, 552) | 0.544 [0.16, 0.77] (5338, 678) |
| nightstand | 0.836 [0.75, 0.88] (2285, 81) | 0.794 [0.70, 0.84] (2238, 81) | 0.754 [0.65, 0.81] (3270, 101) | 0.701 [0.58, 0.78] (4270, 134) | 0.656 [0.54, 0.74] (4209, 130) | 0.629 [0.50, 0.72] (3914, 118) | 0.604 [0.45, 0.71] (9797, 322) | 0.565 [0.40, 0.69] (9436, 304) | 0.517 [0.34, 0.64] (17498, 553) | 0.449 [0.28, 0.60] (16268, 529) |
| bed | 0.927 [0.80, 0.98] (1231, 183) | 0.888 [0.71, 0.97] (1224, 183) | 0.855 [0.58, 0.97] (1779, 259) | 0.827 [0.52, 0.97] (2309, 338) | 0.790 [0.42, 0.96] (2255, 332) | 0.763 [0.30, 0.95] (2047, 301) | 0.763 [0.37, 0.96] (4954, 766) | 0.779 [0.40, 0.94] (4465, 712) | 0.684 [0.16, 0.97] (7966, 1351) | 0.665 [0.15, 0.97] (6784, 1041) |
| toilet | 0.700 [0.49, 0.86] (1641, 97) | 0.661 [0.43, 0.83] (1585, 97) | 0.650 [0.43, 0.82] (2314, 132) | 0.580 [0.32, 0.77] (3024, 171) | 0.540 [0.25, 0.76] (2905, 168) | 0.515 [0.20, 0.74] (2694, 156) | 0.468 [0.10, 0.65] (6590, 392) | 0.401 [0.05, 0.59] (6107, 365) | 0.355 [-0.02, 0.57] (10798, 702) | 0.236 [-0.12, 0.53] (9324, 683) |

## Stationary hit rate per visibility cell (n looks, rate); cells with n >= 30

cell = (ex_ln bin, range bin): ex_ln bins [1,15) [15,60) [60,inf); range bins 0-2 m, 2-3 m, 3-4 m, 4-6 m, 6-8 m, 8-99 m

| class | cell (a,r): n, rate |
|---|---|
| chair | (0,2): 63, 0.17; (0,3): 211, 0.06; (0,4): 86, 0.29; (1,0): 124, 0.23; (1,1): 1072, 0.42; (1,2): 2750, 0.19; (1,3): 2568, 0.24; (1,4): 93, 0.06; (2,0): 692, 0.41; (2,1): 1772, 0.38; (2,2): 1121, 0.01; (2,3): 350, 0.01 |
| table |  |
| refrigerator | (2,0): 223, 0.98; (2,1): 193, 0.97; (2,2): 290, 0.97; (2,3): 458, 0.72 |
| hood | (1,2): 286, 0.43; (1,3): 86, 1.00; (2,1): 109, 0.68; (2,2): 411, 0.66 |
| nightstand | (0,1): 766, 0.34; (0,2): 115, 0.62; (1,1): 558, 0.38; (2,1): 893, 0.30; (2,2): 112, 0.04 |
| bed | (2,0): 490, 0.47; (2,1): 658, 0.65; (2,2): 148, 0.52 |
| toilet | (1,0): 48, 0.25; (1,1): 817, 0.06; (1,2): 285, 0.14; (1,3): 122, 0.39; (2,1): 357, 0.69; (2,2): 71, 0.14; (2,3): 81, 0.23 |

# RGB contour (edge + depth verdict)

median look spacing 103 ms; a run breaks where two consecutive looks are more than 309 ms apart (3 x median).

## Looks and stationary hit rate (event = 1: the channel says present), per class

| class | nodes | looks | hit rate | 95% block-bootstrap | run block L |
|---|---|---|---|---|---|
| chair | 44 | 3952 | 0.578 | [0.511, 0.645] | 66 |
| table | 2 | 79 | 1.000 | [1.000, 1.000] | 1 |
| refrigerator | 4 | 258 | 0.415 | [0.000, 0.629] | 54 |
| hood | 4 | 309 | 0.628 | [0.246, 0.923] | 70 |
| nightstand | 9 | 459 | 0.414 | [0.170, 0.610] | 48 |
| bed | 6 | 257 | 0.226 | [0.125, 0.393] | 17 |
| toilet | 10 | 754 | 0.761 | [0.645, 0.858] | 42 |

## Within-cell ACF by capture time between two looks: phi [95% block bootstrap] (pairs, L)

| class | 0.05-0.15 s | 0.15-0.25 s | 0.25-0.40 s | 0.40-0.60 s | 0.60-0.80 s | 0.80-1.00 s | 1.00-1.50 s | 1.50-2.00 s | 2.00-3.00 s | 3.00-4.00 s |
|---|---|---|---|---|---|---|---|---|---|---|
| chair | 0.703 [0.62, 0.76] (3340, 75) | 0.645 [0.56, 0.71] (3477, 77) | 0.574 [0.47, 0.65] (4962, 104) | 0.534 [0.41, 0.61] (6314, 187) | 0.489 [0.35, 0.58] (5934, 159) | 0.461 [0.33, 0.57] (5664, 162) | 0.419 [0.28, 0.53] (12946, 416) | 0.384 [0.22, 0.50] (11433, 470) | 0.315 [0.14, 0.43] (18998, 787) | 0.280 [0.13, 0.38] (14690, 533) |
| table | n/a [n/a, n/a] (71, 1) | n/a [n/a, n/a] (66, 1) | n/a [n/a, n/a] (102, 1) | n/a [n/a, n/a] (126, 1) | n/a [n/a, n/a] (118, 1) | n/a [n/a, n/a] (111, 1) | n/a [n/a, n/a] (232, 1) | n/a [n/a, n/a] (187, 1) | n/a [n/a, n/a] (244, 1) | n/a [n/a, n/a] (55, 1) |
| refrigerator | n/a [n/a, n/a] (225, 54) | n/a [n/a, n/a] (233, 54) | n/a [n/a, n/a] (345, 70) | n/a [n/a, n/a] (448, 95) | n/a [n/a, n/a] (428, 86) | n/a [n/a, n/a] (407, 78) | n/a [n/a, n/a] (965, 196) | n/a [n/a, n/a] (865, 159) | n/a [n/a, n/a] (1508, 234) | n/a [n/a, n/a] (1224, 81) |
| hood | 0.780 [0.32, 0.86] (270, 70) | 0.762 [0.41, 0.88] (277, 70) | 0.774 [0.35, 0.96] (419, 99) | 0.757 [0.38, 0.90] (555, 130) | 0.726 [0.37, 0.92] (525, 124) | 0.694 [0.36, 0.92] (515, 121) | 0.645 [0.16, 0.89] (1241, 304) | 0.647 [0.18, 0.86] (1166, 287) | 0.665 [0.17, 0.82] (2109, 521) | 0.633 [0.08, 0.88] (1853, 438) |
| nightstand | 0.724 [0.53, 0.83] (396, 50) | 0.692 [0.46, 0.82] (407, 48) | 0.640 [0.35, 0.79] (592, 69) | 0.633 [0.35, 0.79] (753, 102) | 0.619 [0.30, 0.76] (690, 96) | 0.603 [0.36, 0.78] (655, 94) | 0.543 [0.23, 0.80] (1456, 208) | 0.494 [0.11, 0.75] (1223, 165) | 0.473 [-0.03, 0.73] (1971, 283) | 0.407 [-0.13, 0.68] (1440, 195) |
| bed | 0.434 [0.11, 0.68] (186, 17) | 0.108 [-0.17, 0.33] (186, 17) | 0.004 [-0.34, 0.26] (244, 29) | 0.064 [-0.14, 0.19] (274, 33) | 0.093 [-0.14, 0.38] (248, 36) | 0.076 [-0.34, 0.28] (207, 29) | -0.093 [-0.21, -0.05] (451, 72) | -0.118 [-0.32, -0.06] (353, 53) | -0.134 [-0.33, -0.07] (501, 76) | -0.222 [-0.35, -0.14] (285, 17) |
| toilet | 0.607 [0.39, 0.74] (620, 42) | 0.470 [0.30, 0.61] (621, 42) | 0.376 [0.14, 0.55] (841, 42) | 0.355 [0.18, 0.53] (1043, 45) | 0.279 [0.05, 0.44] (931, 42) | 0.224 [0.03, 0.42] (844, 42) | 0.240 [0.06, 0.43] (1801, 114) | 0.082 [-0.11, 0.28] (1464, 152) | -0.068 [-0.36, 0.13] (2322, 241) | -0.081 [-0.34, 0.09] (1697, 181) |

## Stationary hit rate per visibility cell (n looks, rate); cells with n >= 30

cell = (in-FOV fraction bin, range bin): fov bins 0-0.25, 0.25-0.5, 0.5-0.75, 0.75-0.999, 0.999-1.001; range bins 0-2 m, 2-3 m, 3-4 m, 4-6 m, 6-8 m, 8-99 m

| class | cell (a,r): n, rate |
|---|---|
| chair | (1,2): 31, 0.45; (2,1): 44, 0.20; (2,2): 38, 0.45; (3,1): 139, 0.30; (4,0): 83, 0.40; (4,1): 1207, 0.48; (4,2): 1264, 0.67; (4,3): 1033, 0.68 |
| table | (4,1): 73, 1.00 |
| refrigerator | (4,0): 151, 0.00; (4,2): 99, 1.00 |
| hood | (4,2): 302, 0.64 |
| nightstand | (3,1): 32, 0.91; (4,1): 359, 0.41; (4,2): 59, 0.14 |
| bed | (3,0): 123, 0.08; (3,1): 36, 0.03; (4,0): 41, 0.73; (4,1): 34, 0.24 |
| toilet | (1,1): 45, 0.58; (2,1): 42, 0.62; (3,1): 35, 0.54; (4,1): 326, 0.72; (4,2): 248, 0.93 |

# Logs without t_ms (LiDAR looks cannot be time-tagged): g1x_tour_S07/table/table_1, g1x_tour_S11/table/table_3


# Node-to-truth attribution

| tour | class | node | rows | truth instance | RMS (m) | verdict |
|---|---|---|---|---|---|---|
| g1x_tour_S01 | bed | bed_1 | 180 | bed(1) | 0.86 | ok |
| g1x_tour_S01 | bed | bed_2 | 209 | - | 1.06 | rms>=1.0 |
| g1x_tour_S01 | chair | chair_1 | 121 | chair(4) | 0.62 | ok |
| g1x_tour_S01 | chair | chair_2 | 289 | chair(5) | 0.48 | ok |
| g1x_tour_S01 | chair | chair_3 | 220 | chair(3) | 0.78 | ok |
| g1x_tour_S01 | chair | chair_4 | 13 | - | 0.33 | ambiguous |
| g1x_tour_S01 | hood | hood_1 | 331 | KitchenHood | 0.30 | ok |
| g1x_tour_S01 | nightstand | nightstand_1 | 213 | nightstand_bed1_right | 0.33 | ok |
| g1x_tour_S01 | toilet | toilet_1 | 158 | Toilet | 0.71 | ok |
| g1x_tour_S02 | bed | bed_3 | 272 | bed(1) | 0.87 | ok |
| g1x_tour_S02 | chair | chair_5 | 323 | chair(1) | 0.45 | ok |
| g1x_tour_S02 | chair | chair_6 | 29 | chair(1) | 0.43 | ok |
| g1x_tour_S02 | chair | chair_7 | 57 | chair(1) | 0.43 | ok |
| g1x_tour_S02 | chair | chair_8 | 227 | - | 1.12 | rms>=1.0 |
| g1x_tour_S02 | chair | chair_9 | 397 | - | 0.48 | ambiguous |
| g1x_tour_S02 | chair | chair_10 | 316 | - | 0.64 | ambiguous |
| g1x_tour_S02 | chair | chair_11 | 1 | - | n/a | too few fresh frames |
| g1x_tour_S02 | chair | chair_12 | 125 | chair(4) | 0.62 | ok |
| g1x_tour_S02 | chair | chair_13 | 435 | chair(5) | 0.46 | ok |
| g1x_tour_S02 | chair | chair_14 | 19 | chair(1) | 0.36 | ok |
| g1x_tour_S02 | chair | chair_15 | 15 | - | 2.60 | rms>=1.0 |
| g1x_tour_S02 | chair | chair_16 | 12 | - | 0.28 | ambiguous |
| g1x_tour_S02 | hood | hood_2 | 246 | KitchenHood | 0.41 | ok |
| g1x_tour_S02 | nightstand | nightstand_2 | 285 | - | 0.72 | ambiguous |
| g1x_tour_S02 | nightstand | nightstand_3 | 227 | - | 0.24 | ambiguous |
| g1x_tour_S02 | refrigerator | refrigerator_1 | 294 | Fridge | 0.62 | ok |
| g1x_tour_S03 | bed | bed_4 | 251 | - | 1.06 | rms>=1.0 |
| g1x_tour_S03 | chair | chair_17 | 264 | chair(2) | 0.57 | ok |
| g1x_tour_S03 | chair | chair_18 | 333 | chair(5) | 0.54 | ok |
| g1x_tour_S03 | chair | chair_19 | 243 | chair(3) | 0.49 | ok |
| g1x_tour_S03 | chair | chair_20 | 15 | chair(5) | 0.09 | ok |
| g1x_tour_S03 | nightstand | nightstand_4 | 187 | nightstand_bed1_right | 0.21 | ok |
| g1x_tour_S03 | toilet | toilet_2 | 151 | Toilet | 0.74 | ok |
| g1x_tour_S04 | bed | bed_5 | 190 | - | 1.04 | rms>=1.0 |
| g1x_tour_S04 | chair | chair_21 | 349 | chair(5) | 0.43 | ok |
| g1x_tour_S04 | chair | chair_22 | 202 | chair(3) | 0.94 | ok |
| g1x_tour_S04 | chair | chair_23 | 35 | chair(4) | 0.42 | ok |
| g1x_tour_S04 | chair | chair_24 | 319 | chair(5) | 0.39 | ok |
| g1x_tour_S04 | chair | chair_25 | 7 | - | n/a | too few fresh frames |
| g1x_tour_S04 | hood | hood_3 | 291 | - | 1.60 | rms>=1.0 |
| g1x_tour_S04 | nightstand | nightstand_5 | 111 | nightstand_bed1_right | 0.78 | ok |
| g1x_tour_S04 | nightstand | nightstand_6 | 114 | nightstand_bed1_left | 0.40 | ok |
| g1x_tour_S04 | toilet | toilet_3 | 124 | Toilet | 0.68 | ok |
| g1x_tour_S05 | bed | bed_6 | 227 | bed(1) | 0.83 | ok |
| g1x_tour_S05 | bed | bed_7 | 231 | - | 1.15 | rms>=1.0 |
| g1x_tour_S05 | chair | chair_26 | 338 | chair(2) | 0.60 | ok |
| g1x_tour_S05 | chair | chair_27 | 302 | - | 0.57 | ambiguous |
| g1x_tour_S05 | chair | chair_28 | 128 | chair(4) | 0.64 | ok |
| g1x_tour_S05 | chair | chair_29 | 72 | - | 0.60 | ambiguous |
| g1x_tour_S05 | chair | chair_30 | 213 | chair(3) | 0.42 | ok |
| g1x_tour_S05 | chair | chair_31 | 21 | chair(3) | 0.29 | ok |
| g1x_tour_S05 | hood | hood_4 | 11 | KitchenHood | 0.02 | ok |
| g1x_tour_S05 | nightstand | nightstand_7 | 273 | nightstand_bed1_right | 0.50 | ok |
| g1x_tour_S05 | nightstand | nightstand_8 | 203 | - | 0.32 | ambiguous |
| g1x_tour_S05 | refrigerator | refrigerator_2 | 265 | Fridge | 0.55 | ok |
| g1x_tour_S06 | bed | bed_8 | 268 | bed(1) | 0.91 | ok |
| g1x_tour_S06 | chair | chair_32 | 370 | Chair | 0.17 | ok |
| g1x_tour_S06 | chair | chair_33 | 273 | - | 0.92 | ambiguous |
| g1x_tour_S06 | chair | chair_34 | 89 | chair(4) | 0.51 | ok |
| g1x_tour_S06 | chair | chair_35 | 346 | chair(5) | 0.53 | ok |
| g1x_tour_S06 | chair | chair_36 | 18 | chair(1) | 0.09 | ok |
| g1x_tour_S06 | chair | chair_37 | 13 | chair(1) | 0.55 | ok |
| g1x_tour_S06 | nightstand | nightstand_9 | 306 | nightstand_bed1_right | 0.54 | ok |
| g1x_tour_S06 | nightstand | nightstand_10 | 263 | - | 0.50 | ambiguous |
| g1x_tour_S07 | bed | bed_9 | 376 | - | 1.11 | rms>=1.0 |
| g1x_tour_S07 | chair | chair_38 | 326 | chair(5) | 0.41 | ok |
| g1x_tour_S07 | chair | chair_39 | 384 | chair(3) | 0.77 | ok |
| g1x_tour_S07 | hood | hood_5 | 363 | KitchenHood | 0.22 | ok |
| g1x_tour_S07 | hood | hood_6 | 381 | - | 2.06 | rms>=1.0 |
| g1x_tour_S07 | nightstand | nightstand_11 | 281 | - | 0.48 | ambiguous |
| g1x_tour_S07 | refrigerator | refrigerator_3 | 415 | Fridge | 0.32 | ok |
| g1x_tour_S07 | table | table_1 | 74 | Table1 | 0.27 | ok |
| g1x_tour_S07 | toilet | toilet_4 | 141 | Toilet | 0.79 | ok |
| g1x_tour_S08 | bed | bed_10 | 822 | - | 1.05 | rms>=1.0 |
| g1x_tour_S08 | chair | chair_40 | 302 | - | 0.52 | ambiguous |
| g1x_tour_S08 | chair | chair_41 | 383 | chair(5) | 0.54 | ok |
| g1x_tour_S08 | chair | chair_42 | 825 | chair(3) | 0.35 | ok |
| g1x_tour_S08 | chair | chair_43 | 633 | chair(4) | 0.34 | ok |
| g1x_tour_S08 | chair | chair_44 | 418 | chair(5) | 0.34 | ok |
| g1x_tour_S08 | nightstand | nightstand_12 | 699 | nightstand_bed1_right | 0.36 | ok |
| g1x_tour_S08 | table | table_2 | 247 | - | 0.63 | ambiguous |
| g1x_tour_S08 | toilet | toilet_5 | 275 | Toilet | 0.42 | ok |
| g1x_tour_S09 | bed | bed_11 | 296 | bed(1) | 0.93 | ok |
| g1x_tour_S09 | bed | bed_12 | 277 | - | 1.09 | rms>=1.0 |
| g1x_tour_S09 | chair | chair_45 | 365 | - | 1.29 | rms>=1.0 |
| g1x_tour_S09 | chair | chair_46 | 255 | chair(3) | 0.54 | ok |
| g1x_tour_S09 | chair | chair_47 | 7 | - | n/a | too few fresh frames |
| g1x_tour_S09 | chair | chair_48 | 7 | - | n/a | too few fresh frames |
| g1x_tour_S09 | chair | chair_49 | 7 | - | n/a | too few fresh frames |
| g1x_tour_S09 | chair | chair_50 | 8 | - | n/a | too few fresh frames |
| g1x_tour_S09 | chair | chair_51 | 1 | - | n/a | too few fresh frames |
| g1x_tour_S09 | chair | chair_52 | 254 | chair(3) | 0.59 | ok |
| g1x_tour_S09 | chair | chair_53 | 6 | - | n/a | too few fresh frames |
| g1x_tour_S09 | nightstand | nightstand_13 | 289 | nightstand_bed1_right | 0.32 | ok |
| g1x_tour_S09 | nightstand | nightstand_14 | 281 | - | 0.92 | ambiguous |
| g1x_tour_S09 | nightstand | nightstand_15 | 204 | - | 0.50 | ambiguous |
| g1x_tour_S09 | toilet | toilet_6 | 80 | Toilet | 0.43 | ok |
| g1x_tour_S10 | bed | bed_13 | 174 | bed(1) | 0.89 | ok |
| g1x_tour_S10 | chair | chair_54 | 29 | - | 0.93 | ambiguous |
| g1x_tour_S10 | chair | chair_55 | 19 | - | 0.93 | ambiguous |
| g1x_tour_S10 | chair | chair_56 | 22 | - | 0.93 | ambiguous |
| g1x_tour_S10 | chair | chair_57 | 19 | - | 0.93 | ambiguous |
| g1x_tour_S10 | chair | chair_58 | 183 | - | 1.17 | rms>=1.0 |
| g1x_tour_S10 | chair | chair_59 | 276 | - | 0.77 | ambiguous |
| g1x_tour_S10 | chair | chair_60 | 276 | - | 0.63 | ambiguous |
| g1x_tour_S10 | chair | chair_61 | 119 | chair(4) | 0.50 | ok |
| g1x_tour_S10 | chair | chair_62 | 584 | chair(5) | 0.79 | ok |
| g1x_tour_S10 | nightstand | nightstand_16 | 231 | nightstand_bed1_right | 0.35 | ok |
| g1x_tour_S10 | nightstand | nightstand_17 | 150 | nightstand_bed1_right | 0.36 | ok |
| g1x_tour_S10 | refrigerator | refrigerator_4 | 249 | Fridge | 0.55 | ok |
| g1x_tour_S10 | toilet | toilet_7 | 230 | Toilet | 0.38 | ok |
| g1x_tour_S11 | bed | bed_14 | 311 | - | 1.18 | rms>=1.0 |
| g1x_tour_S11 | chair | chair_64 | 344 | chair(5) | 0.25 | ok |
| g1x_tour_S11 | chair | chair_65 | 302 | chair(3) | 0.61 | ok |
| g1x_tour_S11 | chair | chair_66 | 14 | - | 0.47 | ambiguous |
| g1x_tour_S11 | table | table_3 | 67 | Table1 | 0.23 | ok |
| g1x_tour_S11 | toilet | toilet_8 | 212 | Toilet | 0.81 | ok |
| g1x_tour_S12 | bed | bed_15 | 219 | - | 1.11 | rms>=1.0 |
| g1x_tour_S12 | chair | chair_67 | 157 | chair(2) | 0.83 | ok |
| g1x_tour_S12 | chair | chair_69 | 278 | chair(2) | 0.28 | ok |
| g1x_tour_S12 | chair | chair_68 | 291 | chair(2) | 0.38 | ok |
| g1x_tour_S12 | chair | chair_70 | 286 | chair(2) | 0.33 | ok |
| g1x_tour_S12 | chair | chair_71 | 338 | chair(5) | 0.36 | ok |
| g1x_tour_S12 | chair | chair_72 | 221 | chair(3) | 0.39 | ok |
| g1x_tour_S12 | chair | chair_73 | 36 | chair(4) | 0.27 | ok |
| g1x_tour_S12 | chair | chair_74 | 267 | chair(5) | 0.34 | ok |
| g1x_tour_S12 | chair | chair_75 | 2 | - | n/a | too few fresh frames |
| g1x_tour_S12 | nightstand | nightstand_18 | 87 | - | 0.66 | ambiguous |
| g1x_tour_S12 | nightstand | nightstand_19 | 70 | nightstand_bed1_right | 0.56 | ok |
| g1x_tour_S12 | nightstand | nightstand_20 | 594 | - | n/a | too few fresh frames |
| g1x_tour_S12 | table | table_4 | 244 | - | 0.44 | ambiguous |
| g1x_tour_S12 | toilet | toilet_9 | 135 | Toilet | 0.72 | ok |
| g1x_tour_S12 | toilet | toilet_10 | 423 | Toilet | 0.58 | ok |
