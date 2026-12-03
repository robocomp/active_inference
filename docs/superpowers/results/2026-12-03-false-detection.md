# FD1: the ZED detector's per-class false-detection model, measured (2026-12-03)

A measurement table, not a fitted curve. Flagged SENSOR constants for BM1 (model-based birth): how often retina emits a mask of
class c where no instance of c is, and how often it emits one where an instance is in view. Reproduce:
`python3 -I docs/superpowers/results/2026-12-03-false-detection.py` (16 s; reads the dumps in place, never Webots or retina, never `worlds/heldout`).
The tables below are that script's output verbatim (it was run once for this file); the text above and below them is hand-written.

## Source and why

- **Used: the retina `[ZedDump]` mask dumps** (feat/mask-dump, `retina/src/mask_dump_csv.h`: `<stamp>.masks.csv` + `.masks.pts.csv`, written for every kept frame, with `poses.csv` carrying the Webots ground-truth robot pose). Two runs exist that were recorded AFTER the base world was last edited (`threerooms-piso.wbt` mtime 2026-11-22 19:29):
  - `crossing/objects_step0/zed`: 1356 frames, 2026-11-24, start room_1, legs room_2 then room_3 (the Step 0 run).
  - `retina/etc/zed_frames_chair_fig_20261127`: 577 frames, 2026-11-27.
- **Not used:** `crossing/mask_capture1`, `mask_capture2` (2026-11-22 11:55): recorded before the world file was last edited that evening, so their truth may differ from today's file. `zed_frames_before_step0_20261124_0118` has no mask files. The ai2-log fallback in the brief was not needed.
- **Truth:** `threerooms-piso.wbt` through `tools/gt_mesh/mesh_extents.py` (graded layers), `aba_geometry.footprints`, `wbt_rooms.rooms`. Table-like Solids `Desk` and `RoundTable` (no mesh layer) are table instances with their boundingObject footprint. I could not verify that nothing was moved in Webots during the 11-27 run (the chair change tests move chairs); the world file is the only truth used.

## Definitions (every cut is named; nothing is tuned)

- Mask centre: median (x, y) of the mask's support points, placed in the world with the ground-truth camera pose (same convention as `tools/mask_error/measure_mask_error.py`).
- TRUE mask of class c: centre within 1 sigma_c of an instance footprint of c, where **sigma_c = z sigma_px / f** (z the mask's depth, f = 448.1 px) and sigma_px is the class's `sigma_px_boundary` from `2026-11-24-step0.md` Step 4 (nightstand 8.56, bed 24.11, toilet 13.05, refrigerator 4.51, table 63.09 px; bed and table are the ceilings named there). **Chair and hood were not measured in Step 4; they take the refrigerator's 4.51 px.** That is the one borrowed constant; the sensitivity table shows it moves chair 83 -> 68 false (2 sigma) and 62 (0.5 m), not the picture.
- FALSE mask: not true. In view: instance in the camera's room, centre inside the horizontal FOV (1.9198 rad), 0.3 m < range <= 8 m. Occlusion by furniture and the vertical FOV are NOT modelled (so detection rates are lower bounds; a hood or fridge cut by the image top in a close view counts as missed).
- Intervals: false/frame uses the exact Poisson (Garwood) interval over frames and a moving-block bootstrap (block = first autocorrelation lag inside +-2/sqrt(n)); rates use Clopper-Pearson and the same bootstrap. Consecutive frames are strongly correlated, so the Poisson/CP intervals are too narrow; the bootstrap is the honest width. The independent units are few: 1 bed, 1 toilet, 1 fridge, 1 hood, 2 nightstands, 6 chairs, 4 tables (one outside any room polygon).

## Summary (primary tolerance; point, then Poisson / CP, then bootstrap)

| class | false per frame | det rate on in-view instances | false masks / all masks of the class |
|---|---|---|---|
| chair | 0.043 [0.034, 0.053]; boot [0.021, 0.070] | 0.806 [0.781, 0.829]; boot [0.71, 0.91] | 0.081 [0.065, 0.099] |
| table | 0.146 [0.130, 0.165]; boot [0.082, 0.225] | 0.486 [0.430, 0.542]; boot [0.02, 0.77] | 0.518 [0.475, 0.561] |
| refrigerator | 0.0021 [0.0006, 0.0053]; boot [0, 0.0047] | 0.445 [0.363, 0.530]; boot [0.12, 0.80] | 0.057 [0.016, 0.140] |
| hood | 0.0052 [0.0025, 0.0095]; boot [0.001, 0.011] | 0.517 [0.440, 0.594]; boot [0.14, 0.88] | 0.093 [0.046, 0.165] |
| nightstand | 0.0150 [0.0100, 0.0215]; boot [0.004, 0.033] | 0.755 [0.716, 0.790]; boot [0.55, 0.89] | 0.055 [0.037, 0.077] |
| bed | 0.081 [0.069, 0.095]; boot [0.048, 0.129] | 1.000 [0.986, 1.000] (261/261, one bed) | 0.243 [0.210, 0.278] |
| toilet | 0.0010 [0.0001, 0.0037]; boot [0, 0.0026] | 1.000 [0.925, 1.000] (47/47, one toilet) | 0.033 [0.004, 0.115] |

## What the data show (read before using the numbers)

1. **Most "false" table masks are nightstands.** 282 of the 283 false `table` masks lie on a nightstand footprint (151 + 131 of 283 by nearest footprint; the other-direction table: 282 table masks sit on nightstands, 156 on the bed). The detector's `table` class fires on the room_3 bedside furniture. In BM1 terms the clutter model of `table` is a confusion with nightstand/bed, not random clutter; the real table (Table1, Table1(1)) rows are mostly in room_1, where false/frame is 0.111 (and 0.166 per frame in the 1256 frames whose room holds no table, all 208 masks false). Nightstand sits at the same time as the target of the reverse confusion only weakly (5 chair masks).
2. **Chair false masks sit on tables and the bed** (Table1 27, Table1(1) 12, bed 12) and next to a chair (chair(2) 15, a mask centre beyond 1 sigma of the seat footprint). Two datasets differ 17x (objects_step0 0.060, chair_fig 0.0035/frame): the rate depends on which room the run passes through, not on the class alone. 203 `table` masks sit on chairs.
3. **Bed false masks are near-field**: 113 of 157 are on no footprint, median depth 0.26 m (true bed masks 1.15 m); 151 of the 157 false masks have depth < 2 m. This is the camera touching the room_3 furniture/bedding on entry, not a bed in the wrong place. False/frame in room_3 is 0.125; in the 1010 frames whose room holds no bed it is 0.042.
4. **Refrigerator, hood, toilet: false rates near zero** (0.002, 0.005, 0.001 per frame; 4, 10, 2 masks); the hood's 10 are on the bathtub (6) and worktops, 3 of them from the semantic segmenter. With so few masks the intervals reach into the same order as the point: the toilet and fridge rates are bounded above by about 0.004 and 0.005 per frame, not measured to better.
5. **Detection rate depends on range and view, not only class.** Fridge 0/8 at 2-3 m and 17/19 at 3-4 m; hood 34/35 at 3-4 m, 0/61 at 6-8 m; nightstand 57/107 at 0-2 m (cut by the frame), 214/259 at 3-4 m; chair 249/261 at 0-2 m, 13/57 at 6-8 m; table 1/70 at 0-2 m (centre footprint of a large table half in view). The rate is a function of range and visible fraction; the pooled number mixes them. The range table is a measurement, no curve is fitted.
6. **False masks look different from true ones, by score and cloud size.** Median confidence false / true: chair 0.48 / 0.87, nightstand 0.36 / 0.70, bed 0.33 / 0.87, hood 0.31 / 0.55, refrigerator 0.30 / 0.55, toilet 0.28 / 0.93 (table 0.46 / 0.46: no separation, since those are real nightstand masks mislabelled). Cloud size: nightstand 100 / 335 points, chair 1682 / 2861, bed 13322 / 24384. Not a model: the table shows where a continuous likelihood on confidence and n_points would have signal.
7. **Per-frame exposure.** All 1933 frames of the two runs count; the rates are per frame of THESE routes (room_3 holds 923 of 1933 frames, room_1 677, room_2 323), so a class's false/frame is not a world constant; the per-mask false fraction and the in-view table are closer to one.

## Concerns for BM1

- Truth footprints are the graded layers; a mask on the unmodelled part of an object (chair backrest, table legs) counts false at 1 sigma. 2 sigma halves the chair and nightstand false counts (table, bed, hood, fridge, toilet unchanged): the chair and nightstand false rates are the sensitive ones.
- sigma_px for chair and hood is borrowed (flagged above). sigma_px for bed and table is a ceiling (shape-dominated), which makes their tolerance loose, so their false rates are lower bounds under the sigma rule.
- Detection of an object in the frame is not a birth event: BM1 needs the per-frame and per-visit hit probabilities; the dumps give per-frame only. One visit per object per run, so the number of independent visits is 1 to 6 per class.
- Only the seven classes were loaded; other labels (cabinet, shelf, monitor, bathtub) are the nightstand/hood confusion partners and were not scored as classes here.
- The two runs do not cover room_2 well for fridge/hood (they sit in room_1) and the held-out world was not touched, so these numbers are in-sample for the base world and carry no held-out claim.

## Tables (script output)

### Truth instances (base world, footprints in Webots metres)

| class | instances (footprint centre) |
|---|---|
| chair | Chair (-6.91, 1.43) in room_1; chair(4) (-2.18, 12.35) in room_3; chair(1) (-1.45, 2.47) in room_1; chair(3) (-7.97, 9.50) in room_3; chair(5) (0.58, 7.62) in room_2; chair(2) (-6.12, 1.90) in room_1 |
| table | Table1 (-1.84, 4.43) in room_1; Table1(1) (-1.87, 2.47) in room_1; Desk (0.19, 2.36) in none; RoundTable (-6.68, 1.87) in room_1 |
| refrigerator | Fridge (-8.06, 3.95) in room_1 |
| hood | KitchenHood (-8.15, 5.70) in room_1 |
| nightstand | nightstand_bed1_left (-6.36, 13.22) in room_3; nightstand_bed1_right (-4.00, 13.22) in room_3 |
| bed | bed(1) (-5.18, 12.39) in room_3 |
| toilet | Toilet (-0.55, 12.93) in room_2 |

### Exposure

| dataset | frames | masks of the 7 classes (yolo / semantic) |
|---|---|---|
| objects_step0 | 1356 | 2052 (2036 / 16) |
| chair_fig_1127 | 577 | 936 (929 / 7) |
| total | 1933 | 2988 |

Frames by camera room: none 10, room_1 677, room_2 323, room_3 923

### Main table (tolerance = 1 sigma_c = z sigma_px / f)

F = frames; false-rate = false masks per frame over ALL frames; Garwood = exact Poisson 95%, boot = moving-block bootstrap 95% over the time-ordered frames (block = first autocorrelation lag inside +-2/sqrt(n)). det = (frame, instance) pairs in view with a true mask of the class / pairs in view; CP = Clopper-Pearson, boot as above. mask-false-fraction = false / all masks of the class.

| class | masks | false | false/frame (Garwood) | false/frame (boot, block) | pairs in view | detected | det rate (CP) | det rate (boot) | false masks / mask (CP) |
|---|---|---|---|---|---|---|---|---|---|
| chair | 1027 | 83 | 0.0429 [0.0342, 0.0532] | [0.0207, 0.0704] (L=24) | 1073 | 865 | 0.806 [0.781, 0.829] | [0.706, 0.910] (L=46) | 0.081 [0.065, 0.099] |
| table | 546 | 283 | 0.1464 [0.1298, 0.1645] | [0.0817, 0.2251] (L=38) | 323 | 157 | 0.486 [0.430, 0.542] | [0.023, 0.765] (L=79) | 0.518 [0.475, 0.561] |
| refrigerator | 70 | 4 | 0.0021 [0.0006, 0.0053] | [0.0000, 0.0047] (L=2) | 146 | 65 | 0.445 [0.363, 0.530] | [0.122, 0.804] (L=32) | 0.057 [0.016, 0.140] |
| hood | 107 | 10 | 0.0052 [0.0025, 0.0095] | [0.0010, 0.0109] (L=7) | 172 | 89 | 0.517 [0.440, 0.594] | [0.144, 0.878] (L=34) | 0.093 [0.046, 0.165] |
| nightstand | 532 | 29 | 0.0150 [0.0100, 0.0215] | [0.0036, 0.0331] (L=19) | 538 | 406 | 0.755 [0.716, 0.790] | [0.552, 0.889] (L=33) | 0.055 [0.037, 0.077] |
| bed | 646 | 157 | 0.0812 [0.0690, 0.0950] | [0.0481, 0.1293] (L=48) | 261 | 261 | 1.000 [0.986, 1.000] | [1.000, 1.000] (L=48) | 0.243 [0.210, 0.278] |
| toilet | 60 | 2 | 0.0010 [0.0001, 0.0037] | [0.0000, 0.0026] (L=1) | 47 | 47 | 1.000 [0.925, 1.000] | [1.000, 1.000] (L=36) | 0.033 [0.004, 0.115] |

### Likelihood-ratio inputs (per class)

p(mask | object in view) = det rate per (frame, instance). p(false mask) = false per frame. The ratio mixes units (a probability over a rate), so it is the BM1 odds of "a mask in a frame is the object" only when at most one mask of the class is expected per frame; the per-mask false fraction above is the unit-free companion.

| class | det rate | false/frame | det rate / (false/frame) | frames with a false mask |
|---|---|---|---|---|
| chair | 0.806 | 0.0429 | 18.8 | 80 / 1933 |
| table | 0.486 | 0.1464 | 3.3 | 261 / 1933 |
| refrigerator | 0.445 | 0.0021 | 215.1 | 4 / 1933 |
| hood | 0.517 | 0.0052 | 100.0 | 10 / 1933 |
| nightstand | 0.755 | 0.0150 | 50.3 | 27 / 1933 |
| bed | 1.000 | 0.0812 | 12.3 | 156 / 1933 |
| toilet | 1.000 | 0.0010 | 966.5 | 2 / 1933 |

### Sensitivity of the false verdict to the tolerance

false masks (false per frame). sigma = the primary rule; 2 sigma doubles it; fixed = one metre figure for all classes.

| class | 1 sigma_c (primary) | 2 sigma_c | fixed 0 m | fixed 0.25 m | fixed 0.5 m | fixed 1.0 m |
|---|---|---|---|---|---|---|
| chair | 83 (0.0429) | 68 (0.0352) | 162 (0.0838) | 67 (0.0347) | 62 (0.0321) | 56 (0.0290) |
| table | 283 (0.1464) | 283 (0.1464) | 286 (0.1480) | 283 (0.1464) | 283 (0.1464) | 283 (0.1464) |
| refrigerator | 4 (0.0021) | 4 (0.0021) | 14 (0.0072) | 4 (0.0021) | 4 (0.0021) | 4 (0.0021) |
| hood | 10 (0.0052) | 10 (0.0052) | 10 (0.0052) | 10 (0.0052) | 10 (0.0052) | 10 (0.0052) |
| nightstand | 29 (0.0150) | 20 (0.0103) | 48 (0.0248) | 16 (0.0083) | 14 (0.0072) | 10 (0.0052) |
| bed | 157 (0.0812) | 157 (0.0812) | 157 (0.0812) | 157 (0.0812) | 134 (0.0693) | 84 (0.0435) |
| toilet | 2 (0.0010) | 2 (0.0010) | 2 (0.0010) | 2 (0.0010) | 2 (0.0010) | 2 (0.0010) |

Detection rate at the same tolerances:

| class | 1 sigma_c (primary) | 2 sigma_c | fixed 0 m | fixed 0.25 m | fixed 0.5 m | fixed 1.0 m |
|---|---|---|---|---|---|---|
| chair | 865/1073 = 0.806 | 880/1073 = 0.820 | 792/1073 = 0.738 | 881/1073 = 0.821 | 881/1073 = 0.821 | 884/1073 = 0.824 |
| table | 157/323 = 0.486 | 157/323 = 0.486 | 156/323 = 0.483 | 157/323 = 0.486 | 157/323 = 0.486 | 157/323 = 0.486 |
| refrigerator | 65/146 = 0.445 | 65/146 = 0.445 | 55/146 = 0.377 | 65/146 = 0.445 | 65/146 = 0.445 | 65/146 = 0.445 |
| hood | 89/172 = 0.517 | 89/172 = 0.517 | 89/172 = 0.517 | 89/172 = 0.517 | 89/172 = 0.517 | 89/172 = 0.517 |
| nightstand | 406/538 = 0.755 | 412/538 = 0.766 | 389/538 = 0.723 | 415/538 = 0.771 | 416/538 = 0.773 | 417/538 = 0.775 |
| bed | 261/261 = 1.000 | 261/261 = 1.000 | 261/261 = 1.000 | 261/261 = 1.000 | 261/261 = 1.000 | 261/261 = 1.000 |
| toilet | 47/47 = 1.000 | 47/47 = 1.000 | 47/47 = 1.000 | 47/47 = 1.000 | 47/47 = 1.000 | 47/47 = 1.000 |

### Dependence on range (mask depth for false masks; instance range for detections)

| class | 0-2 m | 2-3 m | 3-4 m | 4-6 m | 6-8 m | >8 m |
|---|---|---|---|---|---|---|
| chair | false 58/392; det 249/261 | false 15/271; det 167/186 | false 3/190; det 199/245 | false 7/169; det 237/324 | false 0/5; det 13/57 | false 0/0; det 0/0 |
| table | false 119/141; det 1/70 | false 53/128; det 28/66 | false 42/134; det 70/100 | false 69/143; det 46/46 | false 0/0; det 12/41 | false 0/0; det 0/0 |
| refrigerator | false 0/3; det 0/0 | false 3/13; det 2/8 | false 0/38; det 17/19 | false 1/14; det 36/58 | false 0/2; det 10/61 | false 0/0; det 0/0 |
| hood | false 4/6; det 0/0 | false 0/24; det 3/5 | false 2/40; det 34/35 | false 4/37; det 52/71 | false 0/0; det 0/61 | false 0/0; det 0/0 |
| nightstand | false 5/118; det 57/107 | false 7/195; det 100/120 | false 16/163; det 214/259 | false 1/56; det 35/52 | false 0/0; det 0/0 | false 0/0; det 0/0 |
| bed | false 151/562; det 104/104 | false 4/47; det 130/130 | false 2/37; det 27/27 | false 0/0; det 0/0 | false 0/0; det 0/0 | false 0/0; det 0/0 |
| toilet | false 2/9; det 0/0 | false 0/19; det 0/0 | false 0/23; det 19/19 | false 0/9; det 28/28 | false 0/0; det 0/0 | false 0/0; det 0/0 |

(false k/n = false masks / all masks of the class in that depth bin; det D/E = detected / in-view pairs in that range bin.)

### Dependence on the camera room

| class | none (frames 10) | room_1 (frames 677) | room_2 (frames 323) | room_3 (frames 923) |
|---|---|---|---|---|
| chair | false 0 of 10 masks (0.000/frame); 0 inst | false 56 of 272 masks (0.083/frame); 3 inst | false 12 of 167 masks (0.037/frame); 1 inst | false 15 of 578 masks (0.016/frame); 2 inst |
| table | false 7 of 7 masks (0.700/frame); 1 inst | false 75 of 338 masks (0.111/frame); 3 inst | false 1 of 1 masks (0.003/frame); 0 inst | false 200 of 200 masks (0.217/frame); 0 inst |
| refrigerator | false 0 of 0 masks (0.000/frame); 0 inst | false 4 of 70 masks (0.006/frame); 1 inst | false 0 of 0 masks (0.000/frame); 0 inst | false 0 of 0 masks (0.000/frame); 0 inst |
| hood | false 0 of 0 masks (0.000/frame); 0 inst | false 4 of 101 masks (0.006/frame); 1 inst | false 1 of 1 masks (0.003/frame); 0 inst | false 5 of 5 masks (0.005/frame); 0 inst |
| nightstand | false 1 of 13 masks (0.100/frame); 0 inst | false 2 of 64 masks (0.003/frame); 0 inst | false 4 of 4 masks (0.012/frame); 0 inst | false 22 of 451 masks (0.024/frame); 2 inst |
| bed | false 0 of 7 masks (0.000/frame); 0 inst | false 30 of 97 masks (0.044/frame); 0 inst | false 12 of 12 masks (0.037/frame); 0 inst | false 115 of 530 masks (0.125/frame); 1 inst |
| toilet | false 0 of 1 masks (0.000/frame); 0 inst | false 0 of 0 masks (0.000/frame); 0 inst | false 1 of 56 masks (0.003/frame); 1 inst | false 1 of 3 masks (0.001/frame); 0 inst |

### Frames where the camera room holds NO instance of the class

The clean clutter exposure: every mask of the class here is either through a door or false.

| class | frames | masks | false | false/frame (Garwood) |
|---|---|---|---|---|
| chair | 10 | 10 | 0 | 0.0000 [0.0000, 0.3689] |
| table | 1256 | 208 | 208 | 0.1656 [0.1439, 0.1897] |
| refrigerator | 1256 | 0 | 0 | 0.0000 [0.0000, 0.0029] |
| hood | 1256 | 6 | 6 | 0.0048 [0.0018, 0.0104] |
| nightstand | 1010 | 81 | 7 | 0.0069 [0.0028, 0.0143] |
| bed | 1010 | 116 | 42 | 0.0416 [0.0300, 0.0562] |
| toilet | 1610 | 4 | 1 | 0.0006 [0.0000, 0.0035] |

### By segmenter (false / masks)

| class | yolo | semantic |
|---|---|---|
| chair | 83 / 1027 | 0 / 0 |
| table | 283 / 546 | 0 / 0 |
| refrigerator | 4 / 70 | 0 / 0 |
| hood | 7 / 84 | 3 / 23 |
| nightstand | 29 / 532 | 0 / 0 |
| bed | 157 / 646 | 0 / 0 |
| toilet | 2 / 60 | 0 / 0 |

### By dataset (the two runs are separate; a large gap means the pooled number hides a run effect)

| class | objects_step0: false/frame; det | chair_fig_1127: false/frame; det |
|---|---|---|
| chair | 81/1356 = 0.0597; 575/778 | 2/577 = 0.0035; 290/295 |
| table | 176/1356 = 0.1298; 157/323 | 107/577 = 0.1854; 0/0 |
| refrigerator | 4/1356 = 0.0029; 65/145 | 0/577 = 0.0000; 0/1 |
| hood | 7/1356 = 0.0052; 81/164 | 3/577 = 0.0052; 8/8 |
| nightstand | 8/1356 = 0.0059; 221/326 | 21/577 = 0.0364; 185/212 |
| bed | 119/1356 = 0.0878; 129/129 | 38/577 = 0.0659; 132/132 |
| toilet | 1/1356 = 0.0007; 47/47 | 1/577 = 0.0017; 0/0 |

### What a false mask sits on, and how it looks

Nearest truth object of ANY class (all furniture footprints of aba_geometry.footprints) to a false mask centre, within 0.5 m; "none" = no footprint within 0.5 m (wall, floor, unmodelled node). Medians: cloud size n_points, confidence, depth.

| class | false n | on (top 4) | median n_pts false / true | median conf false / true | median depth false / true |
|---|---|---|---|---|---|
| chair | 83 | Table1 27, chair(2) 15, Table1(1) 12, bed(1) 12 | 1682 / 2861 | 0.48 / 0.87 | 1.62 / 2.52 |
| table | 283 | nightstand_bed1_left 151, nightstand_bed1_right 131, Bathtube 1 | 1182 / 1011 | 0.46 / 0.46 | 2.36 / 3.25 |
| refrigerator | 4 | none 4 | 6648 / 6168 | 0.30 / 0.55 | 2.86 / 3.46 |
| hood | 10 | Bathtube 6, Worktop2 2, Worktop4 1, Worktop3 1 | 2352 / 2346 | 0.31 / 0.55 | 3.48 / 3.55 |
| nightstand | 29 | nightstand_bed1_left 14, bed(1) 9, vanity 5, chair(4) 1 | 100 / 335 | 0.36 / 0.70 | 3.60 / 2.87 |
| bed | 157 | none 113, bed(1) 23, Table1 13, Heater(2) 4 | 13322 / 24384 | 0.33 / 0.87 | 0.26 / 1.15 |
| toilet | 2 | vanity 1, none 1 | 16371 / 1794 | 0.28 / 0.93 | 0.50 / 3.21 |

### Class confusion in the other direction (masks of OTHER labels that sit on an instance of each class)

Masks (all 40+ labels are not loaded; only the 7 classes) of a different class of the seven whose centre is within 1 sigma_c of an instance of this class: e.g. a "table" mask on a chair footprint.

| instance class | other-class masks on it (label: count) |
|---|---|
| chair | table: 203, bed: 2, nightstand: 1 |
| table | chair: 43, bed: 14 |
| refrigerator | - |
| hood | - |
| nightstand | table: 282, chair: 5 |
| bed | table: 156, chair: 12, nightstand: 9 |
| toilet | chair: 9 |
