# Is the true object a stationary point of our likelihood? — result (2026-12-21)

Spec: `docs/superpowers/specs/2026-12-21-truth-stationary-design.md`. Classifier: `tools/webots_masks/stationary_report.py`
(rule fixed in the spec before the run). Full output: `2026-12-21-truth-stationary.report.txt`. Data: `~/replay_tapes/webots_masks/stationary/`.

144 cases: 40 exact-model synthetic sofas (20 against a wall, 20 free), 16 Webots sofa/armchair scenes × TRUE/YOLOE masks
(oracle proportions), each run live (camera+LiDAR) and camera-only. For each case: the minimum of the data term found by
starting at the truth (θ\*_sens), the same with wall/axis/outline terms (θ\*_full), the engine's own final estimate, and the
engine replayed with its birth state set to the truth.

## Counts (tolerance 2 cm / 2°)

| set | sensor | n | L | P | I | none |
|---|---|---|---|---|---|---|
| synthetic, wall | live | 20 | 0 | 0 | 20 | 0 |
| synthetic, free | live | 20 | 1 | 0 | 19 | 0 |
| synthetic, wall | camera | 20 | 20 | 0 | 0 | 0 |
| synthetic, free | camera | 20 | 20 | 0 | 0 | 0 |
| Webots TRUE masks | live | 16 | 16 | 0 | 0 | 0 |
| Webots YOLOE masks | live | 16 | 16 | 0 | 0 | 0 |
| Webots TRUE masks | camera | 16 | 16 | 0 | 0 | 0 |
| Webots YOLOE masks | camera | 16 | 16 | 0 | 0 | 0 |

No case is P: the wall, axis and outline terms never move the minimum.

## What moves, and by how much (median signed displacement of θ\*_sens from the truth)

- **Synthetic, live:** every DOF within 1 cm / 0.3°. The truth IS a stationary point of the camera+LiDAR likelihood.
- **Synthetic, camera-only:** w −6.5 cm, h −4 cm, other DOFs ≤ 1.3 cm. The mask likelihood alone prefers a box that is
  too small, even when the model shape is exact. This is a defect of the mask term.
- **Webots, live (both masks):** depth h −5.5 cm in all 32 cases (range −4.4 … −7.4), every other DOF ≤ 1.5 cm median.
  TRUE and YOLOE give the same numbers, so it comes from the LiDAR/3D side, not the masks. Synthetic live has no such
  offset, so it is a mismatch between the Webots objects and the card's box in depth — the card's cuboid faces sit about
  5 cm in front of where the real faces are seen (hypothesis, not checked: the mesh's bounding-box depth includes parts
  the faces at sensor height do not reach, e.g. a tilted back or a cushion overhang).
- **Webots, camera-only:** H −3 cm, w −4 cm, h −8 to −9 cm; worst cases 13–19 cm. Mask shrinkage plus the depth offset.

## The engine against its own minimum

| set | sensor | engine estimate, median w / h error | engine started at truth, w / h |
|---|---|---|---|
| synthetic wall | live | 6.5 / 2.3 cm | 6.4 / 2.5 cm |
| synthetic free | live | 6.3 / 10.9 cm (yaw flipped 180° in most) | 6.1 / 2.4 cm |
| Webots TRUE | live | 11.5 / 9.6 cm | 11.4 / 9.2 cm |
| Webots YOLOE | live | 9.5 / 9.4 cm | 8.7 / 8.7 cm |

Started exactly at the truth, the engine walks away to the same place it reaches from its normal birth, in every case
(144/144 leave the tolerance). The data term at the truth is lower than at the engine's estimate in 134/144 cases, by
thousands of nats when LiDAR is present.

## Answer

- With the exact model and camera+LiDAR, **yes**: the truth is a stationary point of the data likelihood (39/40). The
  engine nevertheless leaves it by ~6 cm in width, even when started there. That gap is the inference (class I): the
  filter/latents/prior machinery, not the likelihood.
- The **mask term alone is biased** toward small boxes (w −6.5, h −4 cm on exact geometry).
- On **Webots objects** a ~5.5 cm depth offset comes from geometry vs card, independent of the mask source.
- Mask quality (TRUE vs YOLOE) changes almost nothing at the minimum.

## Limits

Final-belief parameters (wall posterior, mixture weights) used at every frame; shared latents (b_cam, b_L, u) held at
zero, so the engine estimate is scored without the latents it was fitted with — this can make the estimate look worse
than its own objective says, and is the main caveat on the "inference" reading. Nelder–Mead finds the nearest local
minimum from the truth. Every 12th update frame used. The rebirth starts at the truth with 0.3 m sd, not zero.
The synthetic free-standing estimates' 180° yaw flip is the engine's front/back choice from its normal birth; started at the
truth it keeps the right front.

## Follow-ups (2026-12-22, spec amendment; output `2026-12-22-truth-stationary-followups.report.txt`)

**F1 — shared latents free.** The minimum of the data term jointly over θ, the shape latents s_cam/s_L (prior Δ²/12) and the
per-view biases b_cam/b_L (prior = the frame's sig2), started at the truth, energy gradients by central differences.
- Synthetic, camera+LiDAR: the truth stays the minimum (θ within 0.5 cm median). The camera's shrink (w −6.5, h −4 cm in
  the zero-latent probe) is absorbed by the camera shape latent s_cam (w −9 to −11, h −3.5 cm) — the latents do their job.
- Camera only: θ still w −6.5 to −6.9 cm; with no LiDAR the shrink stays in θ.
- Webots, camera+LiDAR: depth h −5.5 → −3.5 cm (still outside tolerance in 31/32); every other DOF ≤ 1 cm. The camera
  latent takes w −6, h −6; the LiDAR latent h −2.5.
So the zero-latent probe overstated the Webots depth offset by ~2 cm, but did not create it.

**Gradient check (found while building F1).** The engine's Gauss–Newton step uses −bd as the gradient. Against the energy's
own gradient (central differences, stable from 1e-3 to 1e-6): LiDAR exact (cos 1.00, error 0.00) everywhere; camera median
cos 0.95–0.99 with relative error 0.15–0.35, and pointing against the energy (cos < 0) in 1–2 of 16 Webots cases per set
(sofa_wall1_true_live: cos −0.39 at the truth). At the 180°-flipped synthetic free estimates the camera error is 8×. The
header documents the cause (mixture weights held fixed). The engine's stop rule reads the GN proposal, so its fixed point is
where −bd = 0, not where ∇E = 0 — a candidate part of the inference gap, not yet measured as such.

**F2 — legs.** Removing every camera point and LiDAR ray below 0.12 m changes the Webots depth offset from −5.4 to −5.2 cm.
The legs do not explain it.
Remaining candidate (argument, not tested): the reclined back. The mesh's seat depth from the front to the backrest face is
0.66–0.72 m at 0.5–0.68 m height; the oracle card's is 0.75·h (back fraction 0.25). A card box matching the seat surface
needs h ≈ 0.92, which pulls the rear face 8 cm forward; with the rear partly seen, the fit compromises at about −5 cm.
