# Webots test: true masks against YOLOE, engine against Boxer (result, 2026-12-21)

Spec: `specs/2026-12-21-webots-masks-boxer-design.md` (with its 12-21 amendment on the true mask). One recording (24 scenes, 128 looks),
one scoring. Code frozen at `72ff15d0` before the scored recording. Data: `replay_tapes/webots_masks/` (`rec/`, `engine_score/`,
`boxer_score.json`, `boxer_fused_score.json`, `score.txt`). Boxer error model frozen at `8604dbbb` from the old views.

## Verdict by the spec's table

**R1 FAILS → "Boxer does not replace the engine; back to the owner".** Boxer (YOLOE masks) beat the live engine (YOLOE masks)
in width 22/24 (p < 0.001), but in depth only 15/24 (p = 0.15) and in centre 12/24 (p = 0.58); the rule needs ≥ 17/24 for each.

Everything else went Boxer's way, and against the engine:

| | Boxer, YOLOE | Boxer, TRUE | engine live, YOLOE | engine live, TRUE | engine camera-only, YOLOE | engine camera-only, TRUE |
|---|---|---|---|---|---|---|
| R2 (per object mean (err/prior sd)², need < 1) sofa / armchair / chair | 0.11 / 0.52 / 0.06 PASS | 0.31 / 0.50 / 0.09 PASS | 0.82 / **11.56** / 0.22 FAIL | 0.59 / **3.44** / 0.41 FAIL | 0.39 / **2.18** / 0.96 FAIL | 0.49 / **1.36** / 0.44 FAIL |
| R3 (truth within 2 sd, need 21/24) w / d / centre | 24 / 24 / 24 PASS | 23 / 24 / 24 PASS | 10 / 16 / 21 FAIL | 10 / 14 / 20 FAIL | 10 / 16 / 15 FAIL | 12 / 17 / 14 FAIL |
| R4 (bad look moves all ≤ 1 sd, need 21/24) | 22 PASS | 23 PASS | 14 FAIL | 8 FAIL | 17 FAIL | 17 FAIL |
| rms error w / d / centre (m) | 0.068 / 0.034 / 0.029 | 0.107 / 0.042 / 0.033 | 0.228 / 0.178 / 0.086 | 0.143 / 0.106 / 0.076 | 0.127 / 0.099 / 0.092 | 0.114 / 0.079 / 0.104 |
| median w / d / centre (m) | 0.040 / 0.030 / 0.030 | 0.045 / 0.040 / 0.030 | 0.085 / 0.045 / 0.030 | 0.045 / 0.050 / 0.030 | | |
| worst w / d / centre (m) | 0.12 / 0.06 / 0.05 | 0.41 / 0.11 / 0.06 | 0.98 / 0.79 / 0.39 | 0.55 / 0.27 / 0.32 | | |

Prior alone: w rms 0.169, d 0.088. Visible-points rectangle: w rms 1.36 (YOLOE), 0.88 (TRUE) — YOLOE's mask edges bleed onto the
background, and see the floor strips below.

**H-mask: the engine fails R2 and R3 with TRUE masks as well as with YOLOE → the likelihood is the limit, as in the synthetic test.**
YOLOE's masks cost the live engine +4 cm of width error (paired, 90 % CI [+1, +8] cm), nothing measurable in depth or centre; they
cost Boxer nothing (−1.7 cm [−4.8, +0.3] width, −0.6 cm depth).

## What R1 actually says

R1 fails because on most scenes both methods are good and the scene-by-scene count is close to a coin toss: centre error is 3 cm
median for both; on the chairs the engine is as good as Boxer (median 4 / 3 / 2 cm against 3 / 1 / 2 cm). The engine's failures are
rare but large (armchair_free3: 0.98 m width, 0.79 m depth, 0.39 m centre with YOLOE), Boxer's worst case is 12 cm. The rule
counted wins, not size of loss, and it was fixed before the run; by it, Boxer does not replace the engine.

## Other reports

- Orientation: the live engine finds the front in 24/24 (YOLOE) and 21/24 (TRUE), axis error median 0.9° / 0.6°. Boxer axis error
  median 1.6°; Boxer has no front.
- YOLOE: sofa found 42/42 (label sofa), armchair 43/43 (labelled **sofa** every time), chair 40/43 (the 3 misses are half-cut bad looks).
  Overlap with the true mask median 0.977 / 0.974 / 0.914; boundary error −1.1 / −1.1 / −2.1 px (inward), sd 2.1 px.
- Armchair: Boxer's width is 10–12 cm short in all 8 scenes with either mask — a repeatable bias, exactly what S_q admits; R2 still 0.5.

## Departures and defects, stated before reading anything into the numbers

1. **Scoring code fixed after recording, before scoring:** when the bad look had no YOLOE detection (3 chair scenes), the scorer
   counted Boxer's R4 as failed; it now counts "no detection → nothing moves". Found by a check that did not look at errors (the
   detection list).
2. **Ruling written into the scorer before scoring:** "centre within 2 sd" = the sd along the direction of the error; a 2-D radius
   of 2 fails an honest estimate 14 % of the time and could not meet 21/24.
3. **TRUE-mask defect found AFTER scoring (not fixed, not rescored):** in 2 of 128 looks the with/without-object difference also
   caught a floor strip (sofa_wall1 look2: 14 % of the mask; armchair_free4 look1: 25 %) — the robot settles a little between the
   two frames, and floor seen at a grazing angle then changes depth by more than 5 mm. These two looks explain Boxer/TRUE's worst
   width (0.41 m, sofa_wall1) and the engine/TRUE armchair_free4 depth (0.27 m). R1 uses YOLOE masks and is untouched. Excluding the
   two scenes changes no TRUE-mask verdict (engine/TRUE R2 armchair ≈ 3.1, R3 width ≤ 12/22). The other 1–2 % "floor" pixels in
   chair masks are the chair's own feet.
4. The LiDAR sees the floor only beyond 3.8 m and reads it +2 cm (±1 cm) high there; the camera height in the harness (0.9775 m) is
   5 mm above the measured 0.973 m. Neither was corrected.

## Limits (from the spec)

Noise-free depth, rendered images, one room, one size per class, standing robot, no neighbours of the same kind; the armchair's prior
is a written guess, not a card; the Boxer error model was measured on the same three objects (favours its honesty, not its accuracy).
Boxer licence: publication must acknowledge Boxer Materials.
