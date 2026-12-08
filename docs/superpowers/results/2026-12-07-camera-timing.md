# Camera timing: the ZED mask's lag and jitter (BB2 rounds 1–2, 2026-12-07)

**Round 2 (review N4) changed three things, and every number below is the round-2 value:** the ZED mount offset is 7.5 cm
*behind* the robot centre on the forward axis (round 1 applied it laterally); the intervals come from a bootstrap *by run* (runs,
then tracks inside each run), not by track; and the between-run spread of the mean lag enters the model as variance,
τ_eff² = τ² + var(δ̄_run).

This document measures the constants of the countable engine's ego-motion model (`countable_concept/src/countable_motion.h`):
- the **mean lag δ̄**, between a mask's exposure and the pose it is registered with, which the engine compensates as a bias;
- the **jitter τ** around a run's mean, and the **spread of the run means**, which together become the fresh common-mode
  (τ_eff). A lag we cannot tell for the next run is a variance, not a bias to subtract.

| | |
|---|---|
| Script | `room_concept/estimation_scripts/scripts/camera_timing.py` (`python3 -I`, standard library only) |
| Data | bedpilot3 P01–P04: retina `mask_motion_log.csv` and harness `gt_error.csv`, on the same clock. These are base-world development runs. Nothing under `worlds/heldout/` was used, and the script refuses such a path. |
| Pooling | One sensor constant, pooled over every static label. It is not a per-object fit. |

## Result

| pose the mask is registered against | mean lag δ̄ (95 % CI) | jitter τ (95 % CI) | run means (ms) | sd of run means | τ_eff = (τ² + var δ̄_run)^½ | σ_n |
|---|---|---|---|---|---|---|
| **localisation estimate** (`est_*`, what the engine uses) | **+7.5 ms [+2.3, +12.7]** | **5.4 ms [3.1, 7.1]** | +7.9 / +1.7 / +9.3 / +12.0 | **4.3 ms** | **7.0 ms [4.7, 11.5]** | 1.9 mrad |
| Webots ground truth (`gt_*`, the camera alone) | +2.1 ms [−0.6, +7.2] | 6.6 ms [0.0, 9.4] | +7.5 / +2.5 / +0.2 / +1.8 | 3.1 ms | 7.3 ms [3.2, 11.0] | 2.4 mrad |

CIs come from 400 resamples of a run-level bootstrap (the four runs resampled, then the tracks inside each drawn run). 598 tracks
in 4 runs. The mean-lag fit used the frame pairs whose |Δω| > 0.05 rad/s: 1140 (est) and 2138 (gt). With four runs the run-level
intervals are wide (round 1's track-level intervals were narrower because they treated 598 tracks as independent when the lag
varies by run). Two caveats on the between-run spread (re-review 2, m4): (a) the sd of the four run means contains each run's own
sampling error — P02's run interval spans about 16 ms, so its se (~4 ms) is comparable to the 4.3 ms sd, and the true between-run
component may be mostly estimation noise; a random-effects estimate (var − mean se²) was not made, so the value as used is
conservative; (b) inside the bootstrap, the spread of runs drawn with replacement is biased low when duplicates are drawn, and a
four-cluster percentile bootstrap under-covers in general, so τ_eff's lower CI end is too low. Neither moves a constant materially.

**What the engine uses** (`countable_concept/src/countable_motion.h`). BB2 round 4: the DEFAULT engine path uses these numbers for the
BIRTH weight only; the default UPDATE is BASE's (the tuned MotionCm common-mode behind the confirm-only gate). Everything below about
the update holds only with `Model.BB2ContinuousUpdate = true` (default false). δ̄ = 7.5 ms (subtracted, the pooled estimate), and a fresh
common-mode with the jitter τ = 5.4 ms; the run share of the lag (sd 4.3 ms between run means) is ONE draw per run with loading
−u_k on frame k, so it does NOT average down over a run's frames. BB2 round 3 stages it as a persistent variance on the camera's
bias latent b_cam that only grows (σ_run²·max‖u_k‖² so far, isotropic on the centre) instead of as fresh noise. That stand-in is
conservative (never over-confident) ONLY at ρ_cam = 1: the carried share decays with b_cam's own ρ_cam², so at ρ_cam < 1 — set
whenever the camera's viewpoint moves away from its anchor, i.e. the moving case — it decorrelates and averages down along u over a
long steady-u run, over-confident along u (round 4 correction of round 3's claim, re-review 3 I-2; the harness grades ρ_cam = 1
only). The exact form, a scalar run latent with loading −u_k carried at ρ = 1, is ledgered for after the freeze. Round 2 staged it
fresh, which was OVER-confident when u is steady (an in-place spin, a straight drive): N frames averaged it to σ²uuᵀ/N, about
1.2 cm (4.3 ms × 2.8 m/s) left out on the bed spin. The birth weight, a per-frame quantity, still uses the per-frame marginal
τ_eff = (5.4² + 4.3²)^½ = 6.9 ms (the script's unrounded value is 7.0 ms).

**The engine uses the estimate-referenced pair.** It registers each mask with the localisation pose at the capture stamp. The
error of an object's estimated room position is therefore the mismatch between that pose and the exposure, and the
estimate-referenced pair measures exactly that mismatch. The ground-truth pair isolates the camera: of the 7.5 ms, about 2.1 ms
is the camera and the rest is the estimate lagging the truth.

**Sign convention.** δ̄ > 0 means the pixels are younger than the pose they are registered with, i.e. the pose is older than the
image.

## Method

1. **Select pure rotation.** Keep a mask row when the planar speed of the interpolated ground-truth pose is under 0.02 m/s. The
   robot centre is then fixed, so a static object's bearing *from the robot centre* is constant:
   φ = θ(t) − atan2(x_r, y_r), with (x_r, y_r) = (xn·Z, Z − 0.075) the mask centroid in the body frame (x right, y forward).
   The ZED sits 7.5 cm **behind** the robot centre on the forward axis (body (0, −0.075), ROBOT_GEOMETRY.md). Round 1 put the
   offset on the lateral axis by mistake.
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

- **Run by run** (each run alone, track bootstrap inside it). Est-referenced: δ̄ = +7.9 / +1.7 / +9.3 / +12.0 ms and
  τ = 1.9 / 7.3 / 5.2 / 5.8 ms. Gt-referenced: δ̄ = +7.5 / +2.5 / +0.2 / +1.8 ms and τ = 3.0 / 7.4 / 3.8 / 7.9 ms. The run means
  differ by more than their own intervals allow on some pairs (est P02 [−6.0, +9.9] against P04 [+6.3, +21.3]), which is why the
  run is the bootstrap unit and why the spread of the run means enters the model as variance. These four (δ̄_run, τ_run) pairs are
  also the law the BB2 harness draws its TRUTH from (motion_weight_test, review N3) — not the engine's Gaussian.
- **Dependence on |xn|** (distortion would show here; round-1 geometry and track bootstrap, not re-run in round 2):
  - gt-referenced: lag 1.5 ms on centred tracks (|xn| < 0.3) against 3.3 ms off-centre. These agree within their intervals.
  - est-referenced (round-1 geometry): −0.6 ms against +8.5 ms. That is a split of about 2σ. It may be noise, or something of the estimate's that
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
