# Mask-detector frame correlation and P_D by visibility (PMB1 round 3, step 1; 2026-12-05)

Sensor measurements for the post-birth existence model (PMB1 round 2, unblocking order step 1). **In-sample and route-dependent:** base world only (`threerooms-piso.wbt`), the two FD1 dump runs, one or few instances per class, per dump frame of those routes. Not a world constant, not graded, no held-out claim. Reproduce with `python3 -I docs/superpowers/results/2026-12-05-mask-correlation.py` (about 20 s). It reuses FD1's loader, truth, 1 σ_c matching and block bootstrap verbatim (`2026-12-03-false-detection.py`), and never reads `worlds/heldout/`. The tables below are the script's output; this header is hand-written.

## What the numbers say

1. **Detection and miss events are strongly correlated frame to frame.**
   - Lag-1 ρ (phi coefficient over consecutive dump frames of the same instance):

     | class | lag-1 ρ | 95 % interval |
     |---|---|---|
     | chair | 0.73 | [0.61, 0.80] |
     | table | 0.90 | [0.85, 0.94] |
     | refrigerator | 0.77 | [0.61, 0.91] |
     | hood | 0.89 | [0.84, 1.00] |
     | nightstand | 0.81 | [0.70, 0.88] |
     | toilet | 0.64 | [−0.02, 0.90] (62 pairs) |
     | bed | undefined: never missed (254/254) | — |

   - After one miss, a second miss is very likely: P(miss | previous miss) is 0.79–0.95, against P(miss) of 0.24–0.59.
   - The correlation is still 0.37–0.78 at lag 10 (about 1.6 s). It decays slowly, so it is not a one-frame effect.
   - These are larger than the 0.20–0.60 table_concept measured on its own log (existence_belief.h).
   - **The dump spacing is 159 ms median (about 6 Hz). The agent sees masks at 10–20 Hz**, so the correlation between the agent's consecutive frames is at least this high.
2. **P_D depends strongly on visibility; one pooled rate per class hides this.**
   - Fully in view: chair 1.00 at 0–2 m → 0.23 at 6–8 m. Table 0.00 at 0–2 m (the frame cannot hold it) → 1.00 at 4–6 m.
   - Partly in view: a quarter of the footprint in the FOV gives 0.12–0.25 for most classes.
   - Bed is 1.00 in every cell.
   - The envelope × visible × central p_view of `countable_pmb.h` has the right shape. Its scale against these counts is not checked here; that is step 2.
3. **Within a visibility cell** (review fix round 1: the unconditional ρ includes P_D's slow change with the view) the lag-1 ρ is still 0.71 (chair), 0.88 (table), 0.71 (refrigerator), 0.86 (hood), 0.77 (nightstand); bed and toilet have no within-cell variation (ρ undefined, run independent). These within-cell values, with the counts table, are written to `common/concept_manifest/mask_pd_by_visibility.csv` (`--csv`), which the agent's pmb birth reads.
4. **Elapsed time, re-entry, confusion (review fix round 2).** The ρ values are per 159 ms (the median dump spacing); the agent
   applies ρ^(Δt/159 ms). The re-entry pairs that would test whether the chain restarts when an object leaves the view and comes
   back are too few in these dumps (0–17 per class and gap bin, phi mostly undefined): the restart stays an ASSUMPTION. The class
   confusions — P(false mask of c | object of c2 in view) with their persistence — and the residual clutter (false masks on no other
   class's object) are measured and written to the CSV: table on nightstand 0.33 (ρ 0.81), table on bed 0.21 (ρ 0.85), chair on
   table 0.09 (ρ 0.65), chair on toilet 0.15; residual clutter per frame: table 1/1933, bed 141/1933, chair 18/1933.
5. **Not modelled** (same as FD1): occlusion by furniture, and the vertical FOV. Cells where something stands between camera and object, or where the image top cuts the object (hood, refrigerator close up), are therefore lower bounds.

## Tables (script output)

Frames: 1933 (two dump runs). Median spacing between consecutive dump frames 159 ms (p10 104, p90 278); "lag k" below is k dump frames, not k camera frames.

## Frame-to-frame correlation of detection / miss events

Pairs = (instance, dump frame) with any part of the footprint in the horizontal FOV, same room, 0.3-8 m. A lag-k pair needs the SAME instance eligible in two dump frames k apart within one run. rho = phi coefficient; 95 % moving-block bootstrap over the time-ordered lag pairs.

| class | pairs | P(det) | P(miss) | P(miss \| prev miss) | rho lag 1 [boot] | rho lag 2 | rho lag 5 | rho lag 10 | block L |
|---|---|---|---|---|---|---|---|---|---|
| chair | 1184 | 0.763 | 0.237 | 0.785 | 0.731 [0.606, 0.797] | 0.690 | 0.568 | 0.427 | 39 |
| table | 371 | 0.453 | 0.547 | 0.949 | 0.899 [0.846, 0.944] | 0.856 | 0.786 | 0.687 | 38 |
| refrigerator | 160 | 0.412 | 0.588 | 0.899 | 0.774 [0.613, 0.913] | 0.712 | 0.708 | 0.578 | 13 |
| hood | 203 | 0.473 | 0.527 | 0.950 | 0.888 [0.836, 1.000] | 0.852 | 0.801 | 0.782 | 29 |
| nightstand | 599 | 0.698 | 0.302 | 0.870 | 0.813 [0.704, 0.881] | 0.697 | 0.514 | 0.369 | 41 |
| bed | 254 | 1.000 | 0.000 | n/a | n/a [n/a, n/a] | n/a | n/a | n/a | 1 |
| toilet | 62 | 0.887 | 0.113 | 0.600 | 0.644 [-0.017, 0.904] | -0.046 | -0.052 | -0.065 | 2 |

## Frame correlation WITHIN a visibility cell (lag 1)

Both frames of each lag-1 pair in the same (in-FOV fraction bin x range bin) cell, so a change of P_D with the view is not read as correlation. phi pooled over the within-cell pairs, centred per cell (each cell's own mean removed), 95 % moving-block bootstrap. This is the rho the agent carries (Model.MaskFrameCorrelation).

| class | within-cell lag-1 pairs | rho within cells [boot] | P(miss \| prev miss) within cells | block L |
|---|---|---|---|---|
| chair | 970 | 0.711 [0.573, 0.787] | 0.824 | 31 |
| table | 293 | 0.875 [0.790, 0.967] | 0.973 | 32 |
| refrigerator | 128 | 0.714 [0.522, 0.945] | 0.914 | 13 |
| hood | 156 | 0.856 [0.727, 1.000] | 0.987 | 24 |
| nightstand | 487 | 0.771 [0.586, 0.890] | 0.851 | 35 |
| bed | 208 | n/a [n/a, n/a] | n/a | 1 |
| toilet | 47 | n/a [n/a, n/a] | 1.000 | 2 |

## P_D by visibility: detected / eligible pairs, by in-FOV fraction (rows) and range (columns)

In-FOV fraction = the share of the footprint's horizontal angular extent inside the 110 deg FOV. Cells: D/E = rate. Empty = no pairs. No curve is fitted.


### chair

| in-FOV fraction | 0-2 m | 2-3 m | 3-4 m | 4-6 m | 6-8 m | >8 m | all |
|---|---|---|---|---|---|---|---|
| (0, .25] | 3/17 = 0.18 | 0/4 = 0.00 | 4/15 = 0.27 | 3/13 = 0.23 | 0/1 = 0.00 |  | 10/50 = 0.20 |
| (.25, .5] | 14/27 = 0.52 | 1/5 = 0.20 | 7/15 = 0.47 | 5/13 = 0.38 |  |  | 27/60 = 0.45 |
| (.5, .75] | 21/30 = 0.70 | 3/6 = 0.50 | 11/13 = 0.85 | 6/9 = 0.67 | 1/3 = 0.33 |  | 42/61 = 0.69 |
| (.75, 1) | 31/35 = 0.89 | 6/10 = 0.60 | 13/16 = 0.81 | 5/11 = 0.45 | 0/1 = 0.00 |  | 55/73 = 0.75 |
| 1 (whole) | 197/197 = 1.00 | 158/170 = 0.93 | 176/217 = 0.81 | 226/303 = 0.75 | 12/53 = 0.23 |  | 769/940 = 0.82 |

### table

| in-FOV fraction | 0-2 m | 2-3 m | 3-4 m | 4-6 m | 6-8 m | >8 m | all |
|---|---|---|---|---|---|---|---|
| (0, .25] |  | 1/2 = 0.50 | 4/14 = 0.29 | 1/5 = 0.20 | 0/3 = 0.00 |  | 6/24 = 0.25 |
| (.25, .5] | 0/8 = 0.00 | 0/10 = 0.00 | 2/6 = 0.33 | 3/4 = 0.75 | 0/2 = 0.00 |  | 5/30 = 0.17 |
| (.5, .75] | 0/16 = 0.00 | 4/9 = 0.44 | 3/9 = 0.33 | 3/3 = 1.00 | 0/2 = 0.00 |  | 10/39 = 0.26 |
| (.75, 1) | 1/22 = 0.05 | 6/13 = 0.46 | 2/10 = 0.20 | 1/1 = 1.00 | 1/2 = 0.50 |  | 11/48 = 0.23 |
| 1 (whole) | 0/28 = 0.00 | 18/43 = 0.42 | 65/80 = 0.81 | 42/42 = 1.00 | 11/37 = 0.30 |  | 136/230 = 0.59 |

### refrigerator

| in-FOV fraction | 0-2 m | 2-3 m | 3-4 m | 4-6 m | 6-8 m | >8 m | all |
|---|---|---|---|---|---|---|---|
| (0, .25] |  | 0/3 = 0.00 |  | 0/2 = 0.00 | 1/1 = 1.00 |  | 1/6 = 0.17 |
| (.25, .5] |  | 0/4 = 0.00 |  | 0/3 = 0.00 | 0/1 = 0.00 |  | 0/8 = 0.00 |
| (.5, .75] |  | 1/2 = 0.50 |  | 1/3 = 0.33 | 0/1 = 0.00 |  | 2/6 = 0.33 |
| (.75, 1) |  | 0/3 = 0.00 |  | 0/1 = 0.00 | 1/2 = 0.50 |  | 1/6 = 0.17 |
| 1 (whole) |  | 1/3 = 0.33 | 17/19 = 0.89 | 35/54 = 0.65 | 9/58 = 0.16 |  | 62/134 = 0.46 |

### hood

| in-FOV fraction | 0-2 m | 2-3 m | 3-4 m | 4-6 m | 6-8 m | >8 m | all |
|---|---|---|---|---|---|---|---|
| (0, .25] |  | 0/1 = 0.00 | 1/6 = 0.17 | 1/6 = 0.17 | 0/3 = 0.00 |  | 2/16 = 0.12 |
| (.25, .5] |  | 0/2 = 0.00 | 3/6 = 0.50 | 2/6 = 0.33 | 0/1 = 0.00 |  | 5/15 = 0.33 |
| (.5, .75] |  | 0/2 = 0.00 | 2/3 = 0.67 | 5/5 = 1.00 | 0/3 = 0.00 |  | 7/13 = 0.54 |
| (.75, 1) |  | 1/1 = 1.00 | 2/2 = 1.00 | 3/4 = 0.75 | 0/1 = 0.00 |  | 6/8 = 0.75 |
| 1 (whole) |  | 2/2 = 1.00 | 30/30 = 1.00 | 44/62 = 0.71 | 0/57 = 0.00 |  | 76/151 = 0.50 |

### nightstand

| in-FOV fraction | 0-2 m | 2-3 m | 3-4 m | 4-6 m | 6-8 m | >8 m | all |
|---|---|---|---|---|---|---|---|
| (0, .25] | 2/10 = 0.20 | 1/8 = 0.12 | 2/11 = 0.18 | 0/1 = 0.00 |  |  | 5/30 = 0.17 |
| (.25, .5] | 5/11 = 0.45 | 1/10 = 0.10 | 1/7 = 0.14 | 0/3 = 0.00 |  |  | 7/31 = 0.23 |
| (.5, .75] | 2/10 = 0.20 | 3/12 = 0.25 | 2/10 = 0.20 | 0/4 = 0.00 |  |  | 7/36 = 0.19 |
| (.75, 1) | 0/9 = 0.00 | 7/9 = 0.78 | 1/3 = 0.33 | 4/5 = 0.80 |  |  | 12/26 = 0.46 |
| 1 (whole) | 55/87 = 0.63 | 90/99 = 0.91 | 211/247 = 0.85 | 31/43 = 0.72 |  |  | 387/476 = 0.81 |

### bed

| in-FOV fraction | 0-2 m | 2-3 m | 3-4 m | 4-6 m | 6-8 m | >8 m | all |
|---|---|---|---|---|---|---|---|
| (0, .25] |  |  | 1/1 = 1.00 |  |  |  | 1/1 = 1.00 |
| (.25, .5] |  | 11/11 = 1.00 | 10/10 = 1.00 |  |  |  | 21/21 = 1.00 |
| (.5, .75] | 28/28 = 1.00 | 37/37 = 1.00 | 14/14 = 1.00 |  |  |  | 79/79 = 1.00 |
| (.75, 1) | 31/31 = 1.00 | 41/41 = 1.00 | 4/4 = 1.00 |  |  |  | 76/76 = 1.00 |
| 1 (whole) | 14/14 = 1.00 | 55/55 = 1.00 | 8/8 = 1.00 |  |  |  | 77/77 = 1.00 |

### toilet

| in-FOV fraction | 0-2 m | 2-3 m | 3-4 m | 4-6 m | 6-8 m | >8 m | all |
|---|---|---|---|---|---|---|---|
| (0, .25] |  | 1/3 = 0.33 |  | 0/4 = 0.00 |  |  | 1/7 = 0.14 |
| (.25, .5] |  | 2/2 = 1.00 |  | 4/5 = 0.80 |  |  | 6/7 = 0.86 |
| (.5, .75] |  |  | 1/1 = 1.00 | 8/8 = 1.00 |  |  | 9/9 = 1.00 |
| (.75, 1) |  |  |  | 2/2 = 1.00 |  |  | 2/2 = 1.00 |
| 1 (whole) |  |  | 18/18 = 1.00 | 19/19 = 1.00 |  |  | 37/37 = 1.00 |

## Elapsed time: the measured rho is per 159 ms (the median dump spacing)

The agent applies it as rho^(dt / dt_dump) with dt from consecutive mask stamps (review N1). Re-entry pairs test the per-look restart the synthetic world assumes: the same instance eligible at frame i and again at frame j > i + 1 of the same run, NOT eligible in between (it left the view and came back). phi of (state at i, state at j), against rho^(dt/dt_dump) with the class rho measured above (unconditional lag-1, the same frames).

| class | re-entry pairs, gap < 1 s | phi [n] | rho^(dt/dt_dump) mean | gap 1-5 s | phi [n] | rho^(dt/dt_dump) | gap > 5 s | phi [n] |
|---|---|---|---|---|---|---|---|---|
| chair | 1 | n/a | 0.417 | 5 | n/a | 0.060 | 17 | 0.245 |
| table | 1 | n/a | 0.557 | 0 | n/a | n/a | 6 | -0.200 |
| refrigerator | 0 | n/a | n/a | 0 | n/a | n/a | 4 | n/a |
| hood | 0 | n/a | n/a | 0 | n/a | n/a | 5 | n/a |
| nightstand | 0 | n/a | n/a | 3 | -1.000 | 0.086 | 9 | n/a |
| bed | 1 | n/a | n/a | 2 | n/a | n/a | 5 | n/a |
| toilet | 0 | n/a | n/a | 0 | n/a | n/a | 2 | n/a |

## Class confusion: P(a false mask of class c | an object of class c2 in view), and its frame persistence

Per eligible (frame, c2 instance) pair (same eligibility as above). A false c mask counts for that c2 instance when its centre is within c's 1 sigma_c of the c2 footprint. rho_conf = lag-1 phi of the event over consecutive eligible frames. Only pairs with at least one event are listed. IN-SAMPLE.

| mask class c | object class c2 | events / pairs | P(c mask \| c2 in view) | rho_conf (lag 1) |
|---|---|---|---|---|
| chair | table | 34 / 371 | 0.093 | 0.655 |
| chair | nightstand | 4 / 599 | 0.007 | 0.245 |
| chair | toilet | 9 / 62 | 0.151 | 0.344 |
| table | nightstand | 197 / 599 | 0.329 | 0.807 |
| table | bed | 53 / 254 | 0.210 | 0.849 |
| nightstand | chair | 1 / 1184 | 0.001 | -0.001 |
| nightstand | bed | 6 / 254 | 0.025 | 0.164 |
| bed | chair | 2 / 1184 | 0.002 | 0.499 |
| bed | table | 6 / 371 | 0.017 | -0.013 |

## Residual clutter: false masks on no object of another class (per frame)

| class | false masks | of which on another class's object | residual | residual per frame |
|---|---|---|---|---|
| chair | 83 | 65 | 18 | 0.0093 |
| table | 283 | 282 | 1 | 0.0005 |
| refrigerator | 4 | 0 | 4 | 0.0021 |
| hood | 10 | 0 | 10 | 0.0052 |
| nightstand | 29 | 9 | 20 | 0.0103 |
| bed | 157 | 16 | 141 | 0.0729 |
| toilet | 2 | 0 | 2 | 0.0010 |
