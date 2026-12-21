# Boxer and CuTR on Webots views — result (2026-12-21)

Spec with rules fixed beforehand: `docs/superpowers/specs/2026-12-21-box-detector-test-design.md` (8e221737). Code `tools/box_detectors/`,
data and raw output `/home/pbustos/replay_tapes/box_detectors/` (`score.txt`). One scored run, no retuning.

**Verdict by the rules: A (size) FAIL, B (centre) FAIL, C (uncertainty) PASS → Boxer is not a candidate as it is, for all objects.**
Both failures come from the chair; sofa and armchair pass A and are better than the visible points in the centre.

| object (uncut views) | Boxer rms w / d / centre (m) | visible points rms centre | A: Boxer | A: visible points | A: prior mean |
|---|---|---|---|---|---|
| sofa (4) | 0.077 / 0.064 / 0.053 | 0.126 | 0.35 pass | 4.82 | 0.59 |
| armchair (5) | 0.084 / 0.044 / 0.055 | 0.103 | 0.39 pass | 3.08 | 3.30 |
| chair (8) | 0.091 / 0.123 / 0.053 | 0.022 | 1.36 FAIL | 0.12 | 0.17 |

- A = mean (error / prior sd)² over w, d; must be < 1 for all three. The chair is oversized: +0.09 w, +0.12 d on average.
- B: mean difference −0.016 m, 90 % interval [−0.036, +0.003].
- C: log-variance higher in the cut twin in 9 of 9 views (p = 0.002); rank correlation with corner error 0.68 [0.57, 0.76].
  Most of it separates cut from whole; inside one condition it is weaker (0.53 full uncut, 0.14 twin, 0.28 cut).
  Sigma is about 3 times the actual corner error in every condition (ratio 0.26–0.37): too cautious by a near-constant factor.
- Cut 25 %: width rms 0.374, centre 0.251 — the box itself is poor on a cut view; sigma rises 0.33 → 0.80.
- 2D box off by 5 %: 9 of 170 draws have corner error > 0.25 m (worst 1.09 m); sigma is above its un-jittered value in all 9.
- Height rms ≤ 0.036 m. Yaw within 10° except one cluttered chair (17°).
- CuTR (comparison): found 17/18; sofa width rms 0.575, armchair 0.294, chair 0.095; corner error 2–4 times Boxer's; no uncertainty.
- Time (CPU fully loaded by another run): Boxer 39 ms, CuTR 188 ms. GPU memory: 0.5 GB and 2.0 GB.

## Inside the box (front and seat height)
| box used | front right | seat rms | mean (error / prior sd)² |
|---|---|---|---|
| true | 16/17 | 0.049 m | 2.81, not useful |
| Boxer's | 13/17 | 0.111 m | 7.68, not useful |

By the rule neither is useful: the seat height is worse than the card's own spread. With the true box the error is a steady +2–3 cm
(sofa, chair) and +5–7 cm (armchair, 14 cm in one view). Not investigated further.

## Not covered / caveats
- The 50 % cuts could not be made: no 720-wide window at that cut fits inside the frame. Only 25 % was tested, on 9 views.
- The spec said clean depth favours the networks. It also favours the visible-points comparison, and it matters most on the chair, where
  the legs and frame let the camera see the whole extent: 2 cm centre there needs a perfect mask and noise-free depth. This was noticed AFTER the run,
  so it does not change the verdict; it is a reason for a new test with YOLOE masks, not for re-reading this one.
- The armchair prior is a guess written before the run, not a card. 3 objects, one flat, rendered images.

## Erratum (12-21, found while preparing the Webots test)

The "true" masks of this test were incomplete: the mesh extracted from the Webots protos lacks the outer side and arm faces, so
the mesh-render mask (kept where depth agrees within 8 cm) covered only **51–89 % of the visible object** (19 views, typically about
two-thirds). Every view was re-recorded from its stored pose with and without the object (scene depth matches the old frame to
≤ 4 mm median in all 19; the one view with a recorded 5° robot tilt needed the tilt held and a 2-pixel opening to remove drift
lines), and the mask redefined as the pixels the object's removal changes (`gt_mask_bg.png`; tool `tools/webots_masks/remask_old.py`).
Boxer, CuTR, the inside-box part and the scorer were rerun unchanged with `GT_MASK=gt_mask_bg.png`
(`replay_tapes/box_detectors/{boxer,cutr,inside}_bgmask.json`, `score_bgmask.txt`).

**The verdicts do not change.** A size: sofa 0.32 pass, armchair 0.37 pass, chair 1.46 FAIL. B centre: Boxer rms 0.050 m vs
visible points 0.068 m, mean diff −0.008 [−0.024, +0.007] → FAIL. C uncertainty: 9/9 cut views higher variance, rank correlation
0.59 [0.45, 0.70] → PASS. Boxer's own errors barely move (uncut width rms 0.086 → 0.081 m); what moved is the visible-points
baseline (centre 0.084 → 0.068 m) and the inside-box part: the front side is now right in 17/17 (true box) and 16/17 (Boxer box),
was 16/17 and 13/17. Seat height is still not useful (mean (err/prior sd)² 1.27 true box, 2.97 Boxer box).
