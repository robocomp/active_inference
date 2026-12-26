# LiDAR face observations (step 3, LiDAR half): NEGATIVE result, 2026-12-21

> **Correction 12-21:** the sofa is 1.00 m deep, not 0.92. Rescored in `2026-12-21-sofa-truth-erratum.md`; no verdict changes.

**Verdict: FAIL** on the rule fixed before the run (spec 2026-12-20-lidar-face-observations-design.md §4.2 A3): every final size within 2σ of
truth AND mean size error below base. The second holds (0.207 m vs 0.304 m), the first does not. Flags stay off, no term added.
Truth: s11, s12, s17, sofa_25 = one sofa 1.80 × 0.92; s13, s16 = the armchair 1.10 × 1.00; b28–b30 = the radiator (visible 0.42 × 0.18).
A3's code is behind Model.LidarFaceObservations (default false) and has had NO independent review. base is identical to the earlier runs.

## Measured
1. Final states: `…-negative/score.txt`. lf mean |err| 0.207 m (pre-A3 1.247), both 0.262, base 0.304, fr 0.298. No arm, base included, is within 2σ.
2. Per update: `…-negative/trajectory.txt`. After update 0, `lf` is within 2σ on 9 of 12 sizes (the misses: s17 w −26σ, d −4σ; s16 d just beyond 2σ).
   With more updates, most from a repeated view, σ falls to ~0.02 m while the error does not fall and often grows:
   s12 d 0.92 ± .078 (upd 0) → 0.94 ± .044 (50) → 1.06 ± .034 (200) → 1.20 ± .020 (1137), +13σ. s16 w 1.04 → 0.89, −11σ.
   `base` does the same (s12 d 0.89 ± .077 → 0.64 ± .009, −31σ). Many runs of both arms settle at σ ≈ 0.015–0.02.
3. The face estimate is biased on CLEAN synthetic data (lidar_face_test, box 1.8 × 0.92, no ghosts, seen from the front): side faces e ≈ 0.70–0.72
   (truth 0.90, σ .17–.19), back face e ≈ 0.02–0.03 (truth 0.46, σ .14–.22, m .53). Reproduced outside the code: the share of rays on
   the top is 20 % and the raw 97.5 % quantile sits at y = −0.01 with 2° rings, 0.29 with 0.5° rings; x 0.845 in both.
   With the A3 or the old weights a newborn box (w 1.5, truth 1.8, prior σ 0.3) does not grow in one update: 1.450 / 1.509 (`--growth`).
4. The endpoints behind the object were real (9–31 % of Σq on sofa / armchair tapes) and A3 removes most of their effect: no footprint side
   above 2.2 m on those tapes (was 5.5).
5. b28–b30: w × d 1.70 × 2.09 / 0.49 × 0.32 / 0.50 × 0.27 (lf); `both` gives the bed prior on all three.

## Inferred, not proven
- (I1) A per-view systematic error (estimator bias, box-vs-shape, partial view) of ~0.1–0.2 m is counted as fresh evidence at each update; the
  shared-error latents b_cam / b_L are meant to absorb it, but their configured floors look like the ~1.5–2 cm where σ settles. To check.
- (I2) A fixed trimmed fraction (clutter_frac/4 = 2.5 % of the rays) discards a surface that receives few samples: "clutter" is defined by
  count, not by position. The quantile then depends on the sampling density, not on the object.
- (I3) s17 and s11 are partial views of the same sofa; the first is wrong from update 0, so visibility m_k is wrong there too.

## Reproduce
`tools/step3/lidar_face_matrix.sh LIST SENSOR OUT` (70 s), then `lidar_face_score.py OUT` and `lidar_face_trajectory.py`.
Tapes and outputs: /home/pbustos/replay_tapes/lidar_face/{*.bin,out,out_a3}.
