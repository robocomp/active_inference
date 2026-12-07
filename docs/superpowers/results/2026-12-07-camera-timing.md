# Camera timing: the ZED mask's lag and jitter (BB2 round 1, 2026-12-07)

This document measures the constants of the countable engine's ego-motion model (`countable_concept/src/countable_motion.h`):
- the **mean lag δ̄**, between a mask's exposure and the pose it is registered with, which the engine compensates as a bias;
- the **jitter τ** around that mean, which becomes the fresh common-mode.

| | |
|---|---|
| Script | `room_concept/estimation_scripts/scripts/camera_timing.py` (`python3 -I`, standard library only) |
| Data | bedpilot3 P01–P04: retina `mask_motion_log.csv` and harness `gt_error.csv`, on the same clock. These are base-world development runs. Nothing under `worlds/heldout/` was used, and the script refuses such a path. |
| Pooling | One sensor constant, pooled over every static label. It is not a per-object fit. |

## Result

| pose the mask is registered against | mean lag δ̄ (95 % CI) | jitter τ (95 % CI) | still-frame noise σ_n |
|---|---|---|---|
| **localisation estimate** (`est_*`, what the engine uses) | **+6.4 ms [+2.9, +10.3]** | **5.1 ms [4.0, 6.1]** | 2.0 mrad |
| Webots ground truth (`gt_*`, the camera alone) | +2.8 ms [+0.2, +5.7] | 6.4 ms [4.2, 7.8] | 2.4 mrad |

CIs come from 400 bootstrap resamples over tracks. 598 tracks were used. The mean-lag fit used 1140 (est) and 2138 (gt) frame pairs
whose |Δω| > 0.05 rad/s.

**The engine uses the estimate-referenced pair.** It registers each mask with the localisation pose at the capture stamp. The
error of an object's estimated room position is therefore the mismatch between that pose and the exposure, and the
estimate-referenced pair measures exactly that mismatch. The ground-truth pair isolates the camera: of the 6.4 ms, about 2.8 ms
is the camera and the rest is the estimate lagging the truth.

**Sign convention.** δ̄ > 0 means the pixels are younger than the pose they are registered with, i.e. the pose is older than the
image.

## Method

1. **Select pure rotation.** Keep a mask row when the planar speed of the interpolated ground-truth pose is under 0.02 m/s. The
   robot centre is then fixed, so a static object's bearing *from the robot centre* is constant:
   φ = θ(t) − atan2(x_r, y_r), with (x_r, y_r) = (xn·Z − 0.075, Z) the mask centroid in the body frame. The −0.075 is the ZED's
   lateral mount offset (ROBOT_GEOMETRY.md).
   - If the mask was exposed at t + δ, then φ_k = a − ω_k·δ_k + noise.
   - The sign of atan2 was checked against the data: the other sign gives a residual 3× larger.
2. **Build tracks.** A track is one label that occurs once per frame, is untruncated, and runs over consecutive frames, with the
   robot at one station (within 3 cm).
3. **Mean lag.** Use first differences, Δφ against Δω. The track constant a cancels, and so does any slow drift of the view. The
   fit is a robust (Huber, MAD-scaled) slope, which treats association jumps as outliers. The mean lag is the negative of the slope.
4. **Jitter.** Use second differences d2 = φ_{k+1} − 2φ_k + φ_{k−1} on triples where ω is nearly constant. They remove both the
   mean lag and the smooth drift of the view. For independent δ_k, var(d2)/6 = σ_n² + τ²ω².
   - Take a robust (MAD) variance in each |ω| bin.
   - Fit a weighted least-squares line against ω²: the slope is τ², the intercept σ_n².
   - **Still bins are excluded.** In Webots a still camera renders the same image, YOLO returns the same mask, and 80 % of the
     still triples have d2 exactly 0 (gt-referenced). The still noise therefore does not represent the segmentation noise of a
     changing image; the intercept of the moving bins does.

## Cross-checks

- **Run by run** (gt-referenced): δ̄ = +8.7 / +2.2 / −0.0 / +1.9 ms and τ = 4.9 / 7.3 / 3.9 / 8.4 ms. Est-referenced:
  δ̄ = +9.1 / +1.4 / +6.1 / +12.2 ms and τ = 3.1 / 6.0 / 4.9 / 5.9 ms. Every run's δ̄ interval contains the pooled δ̄. Two τ
  intervals do not contain the pooled τ: P03 gt (upper end 5.1 against 6.4) and P01 est (upper end 4.7 against 5.1). The spread
  across runs is the uncertainty quoted above.
- **Dependence on |xn|** (distortion would show here):
  - gt-referenced: lag 1.5 ms on centred tracks (|xn| < 0.3) against 3.3 ms off-centre. These agree within their intervals.
  - est-referenced: −0.6 ms against +8.5 ms. That is a split of about 2σ. It may be noise, or something of the estimate's that
    depends on bearing. ⚠ It is flagged: the est-referenced δ̄ is the less certain of the two numbers.
  - τ is 7.6 / 4.7 ms (gt) and 6.1 / 4.6 ms (est), centred / off-centre, with no growth off-centre. The tuned periphery factor
    assumed the opposite: zero on the optical axis.
- **rt_lag_s** (capture stamp minus the newest RT block): 5 / 50 / 95 % = −57…−85 / −9…−17 / +34…+36 ms per run. This is stamp
  alignment, not a timing error. The 0.025 s "spread" that BB2 used as a stand-in was this column, and it is 4–5× the measured τ.

## Limits

- Ground truth is logged at about 16 Hz and interpolated linearly. Its error, a·Δt²/8, is under 0.1 mrad at these accelerations.
- Webots's own stamp latency is folded into the gt-referenced numbers.
- The excess noise of a rotating frame is attributed to timing. Any of it that is really view-dependent segmentation noise makes
  τ conservative.
- Rotation only. The along-ray component under translation is not measured. The model applies the same δ to v, as a rigid move
  requires.
- These are simulation numbers. The real ZED needs its own run of this script on a real-robot log with the same columns.
