# Upper bound: the engine with the TRUE part proportions (design)

Owner, 2026-12-21: "yes, write the design for the upper-bound run and run it". Question: is the class model's fixed shape (part
fractions from 15 products) what keeps the engine from a good posterior on real objects? A model with more free shape parameters can
at best learn the true proportions; this run GIVES it the true proportions. No engine change, no new recording.

## What changes
Only the `[shape]` of the card: part fractions measured on the Webots meshes (`replay_tapes/box_detectors/gt/*_mesh.npz`, cross-checked
with the protos' bounding boxes), card frame (front −y). Size priors (w, d, H) stay the class's (armchair: its guess). The structure stays
(no legs: the seat block still starts at the floor; the real seat base starts at 0.10 m — a mismatch left in on purpose, it is structure, not a parameter).

| fraction | card | Webots sofa (W 1.80, D 1.00, H 0.805) | Webots armchair (1.10, 1.00, 0.805) |
|---|---|---|---|
| arm width / W | 0.078 | 0.20/1.80 = 0.111 | 0.20/1.10 = 0.182 |
| arm top / H | 0.80 | 0.70/0.805 = 0.870 | 0.870 |
| seat top / H | 0.571 | 0.45/0.805 = 0.559 | 0.559 |
| back depth / D (backrest front at mid height) | 0.355 | 0.25 | 0.25 |

Derived: seat w_f = 1 − 2·arm, h_f = 1 − back, y_f = −0.5 + h_f/2; back y_f = 0.5 − back/2; arms x_f = ±(0.5 − arm/2).
`layer_spread_m` follows its own formula with the true parts: w = 2 × arm width (0.40 m both), h = back depth (0.25 m), cx = cy = h/2.

## Run
Engine harness `webots_masks` exactly as in the Webots test (frozen code, 48 frames per look, both masks, camera+LiDAR and camera only),
on the 16 recorded sofa and armchair scenes. Scored by the same scorer, restricted to these 16 scenes. Chair: not run (its card is not the question).

## Rule (fixed before running)
R2 per object (sofa, armchair) and R3 (≥ 14 of 16 for each of w, d, centre — the same 21/24 rate) for the LIVE engine with YOLOE and with TRUE masks.
- Both pass with the true proportions (they failed with the card's) → **the fixed shape is the cause**: design free shape parameters with the card's spreads as priors.
- Still fail → **not the shape**; more shape parameters will not fix the engine.
- Mixed → reported as is, with the rms and worst errors against the original run, and back to the owner.
Also reported: R4 and rms/worst per method, original vs true proportions, scene by scene.

## Limits
One sofa and one armchair; the upper bound is optimistic (exact proportions, never available live); the floor-strip defect of 2 true masks is still in the data.
