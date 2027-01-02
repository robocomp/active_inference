# Code comment history: `room_concept/src/localizer_params.h`

Historical comments removed verbatim from `room_concept/src/localizer_params.h` (base commit `b56383ace917`).

## `File header`

Original line 2:

```cpp
// Split out of room_concept.h (refactor step 3, docs/refactor_proposal_2026-10-13.md). The types live in
// rc::loc and RoomConcept re-exports each under its old name (RoomConcept::Params), so no caller changed.
// Contents: Params.
```

## `Params::angular_velocity_threshold`

Original line 109:

```cpp
// rad/s - used for velocity-adaptive gradient weights
                                                   // (boost theta gradient when rotating).
                                                   // NOTE: keep well below max robot rotation speed (~1 rad/s).
                                                   // Previously 1.0 rad/s which was never triggered in practice.
```

## `Params::use_command_velocity_prior`

Original line 118:

```cpp
        // Master switch for the COMMAND (joystick / controller) channel as a motion prior. On, the
        // selection is the historical one: Fused when both channels are fresh, else
        // Measured, else Command, else FallbackZero. Off, the command channel is still COMPUTED and
        // LOGGED (cmd_* columns, cmd_valid/cmd_fresh keep their real values) but never enters the
        // prediction, so the selection collapses to Measured / FallbackZero and `motion_prior_source`
        // in ai2_log.csv reads "measured" instead of "fused" — that column is how you check the flag
        // actually took, since the cmd_* columns deliberately keep reporting what the channel WOULD
        // have said. Computing it regardless is not waste: compute_odometry_prior() also advances
        // last_lidar_timestamp, and skipping the call would break that bookkeeping.
        // Purpose: an open-loop command is a statement of INTENT, not of motion — the wheels may not
        // have obeyed it (slip, stall, a blocked robot). Turning it off asks what the encoder channel
        // alone is worth, which is the A/B the fusion weights were never measured against.
        // DEFAULT OFF since 2026-09-18. Measured on Shadow in Webots room 2, with the LiDAR scans as
        // the witness (range-vs-bearing profile alignment, which needs neither odometry nor the
        // supervisor): over a 34 deg pivot the fused prediction turned 49.3 deg, a gain of 1.41 with
        // 1.67 deg rms about it, and left 2.5 deg of permanent heading error after the pivot returned.
        // Translation over the same recording was right to 2%, so this is the rotation-only signature
        // of following INTENT rather than motion. The config's own note (etc/config.toml:918) had
        // already flagged this as the test to run before blaming the wheels; P3Bot measured +1.70% and
        // set it false. The base is well calibrated — a prior that asserts the commanded turn against
        // a base that does not execute it is subtracting information, not adding it.
```

## `Params::cmd_noise_rot`

Original line 144:

```cpp
        // Fractional rotation noise per radian of COMMANDED rotation. 0.18, not 0.10, kept on
        // measured outcome: it shifts fusion weight to the encoder (the better per-frame predictor),
        // and early exit while rotating went 91.6% -> 95.6% with over-gate frames 3.6% -> 0.5% on
        // matched populations. It is NOT the command's measured error -- properly integrated (the
        // localizer's own cmd_dth/meas_dth, not a re-integration of the velocity columns, which
        // mangles the sparse stepwise command signal) the command runs ~10% below the encoder and
        // ~3% below the room-anchored posterior. See config.toml for the full retraction.
```

## `Params::encoder_rot_slip_k`

Original line 162:

```cpp
        // Fraction of the rotation increment that slips, so the measured-odometry rotation variance
        // gains
        //   rot_var_extra = (encoder_rot_slip_k * |delta_theta|)^2
        // Was (encoder_rot_slip_k * |vel_rot|)^2 — a rate used as an angle, inflating sigma by 1/dt
        // (~16x at the 62 ms update interval); see build_motion_covariance for the measurement.
        //
        // NOTE the premise above this line was also backwards. It read "encoders under-report
        // rotation at high angular speed, so make the fusion trust the COMMAND more". The command is
        // the WORSE per-frame predictor of the two, not the better one: with this term inflated the
        // prior collapsed onto it and the SDF had to push heading further into the turn on 100% of
        // frames. So if either prior deserves an inflation term growing with |omega| it is the
        // command (CmdNoiseRot), not this one. Set to 0 to disable.
        // (An earlier version of this note quoted "encoder 1.068, command 0.747 of true rotation".
        // Those ratios were measurement artefacts — corrected figures are cmd/post 0.967 and
        // meas/post 1.072; see the retraction in config.toml. Note also that under
        // webots-bridge the reported angular speed is the supervisor's GROUND TRUTH
        // (specificworker.cpp: pose_data.rot = shadow_velocity[5]), not wheel odometry, so in sim
        // this term is modelling noise that does not exist on the input.)
```

## `Params::manual_reset_skip_frames`

Original line 189:

```cpp
        // (LearnMotionModel and the MotionLearn* EMA knobs were deleted 2026-08-26 with the
        //  learner they configured — A/B'd and rejected, see compute_motion_covariance.)
```

## `Params::reloc_outlier_frac`

Original line 196:

```cpp
        // ONE mechanism: the rival-hypothesis belief (room_concept_reloc_rivals.cpp; docs/superpowers/specs/
        // 2026-11-01-relocaliser-redesign.md). The tracker's pose is H0; a proposer only ADDS rivals priced by their Bayes
        // factor, each novel scan moves a rival's log odds by the likelihood ratio, and +ln 19 swaps it in.
```

## `Params::reloc_track_s_median`

Original line 205:

```cpp
// m — prior median of s when tracking (measured p50, 09-16)
// prior spread of ln s when tracking (p99/p50 = 0.069/0.034)
```

## `Params::object_anchor_optimize_landmark`

Original line 215:

```cpp
        // The only pose backend. The Adam and L-BFGS backends, the GN-vs-them shadow and the single-step
        // differential test were deleted with torch (2026-10-17); GN had been the default since its
        // 72.7 -> ~4 ms switch, and its fallback to Adam fired 0 times in try42-45.
        // Room optimises each object anchor's position as a PRIVATE variable (birth prior = the
        // producing agent's own belief) instead of pinning it to a frozen snapshot. Never written back
        // to the graph: the producer stays the sole authority for the published pose, so the gap
        // between the two estimates is a diagnostic instead of a silent merge. GN-only — the autograd
        // backends have no landmark variables. Default off.
```

## `Params::boundary_fej_schur`

Original line 252:

```cpp
        // The legacy boundary prior above is a rough approximation to sliding-window
        // marginalization: it anchors the surviving oldest slot to the DROPPED slot's pose with a
        // Hessian that double-counts the survivor's own obs, and it re-anchors mu to drifting slots
        // every slide (a non-FEJ moving linearization point) — the "erroneous information gain" that
        // poisons the prior into the loss_boundary ratchet (0→559) diagnosed 2026-07-15.
        //
        // When boundary_fej_schur is ON, recompute_boundary_prior/append are replaced by
        // marginalize_oldest(), which forms the EXACT Schur complement of the dropped slot over its
        // Markov blanket (the next slot, via the motion factor) — folding the previous marginal, the
        // dropped slot's obs Hessian, and the motion factor into a marginal prior on the survivor —
        // and FREEZES its linearization point (First-Estimates Jacobians). The prior then carries a
        // linear term g (absent in the legacy form). No re-linearization ⇒ no information-gain ratchet.
```

## `Params::boundary_quality_sigma`

Original line 265:

```cpp
        // Continuous quality-as-precision weight on the dropped slot's obs contribution to the Schur
        // fold: w = 1/(1+(sdf_mse_final/σ_q)²). Replaces the hard 0.08/0.10 gates (no threshold) — a
        // poorly-fit dropped slot contributes weak, high-covariance information that cannot anchor.
```

## `Params::condition_number_max`

Original line 270:

```cpp
        // covariance_det_min RETIRED 2026-08-29. It gated the posterior update on
        // det(P) > 1e-10, which for a 3x3 pose covariance means sigma > 21.5 mm on equal axes — so
        // it refused 89 of 102 updates and the published sigma never absorbed an observation.
        // A determinant cannot distinguish a SINGULAR covariance from a PRECISE one. Replaced by
        // the positive-definiteness and condition-number tests already computed alongside it.
```

## `Params::zupt_enabled`

Original line 284:

```cpp
        // WHEEL-reported rates the segment is treated as truly stopped, so dtheta stays on the wheel
        // channel (reads ~0 exactly there, no scrubbing to correct for) instead of the gyro. Without
        // this, a parked robot integrates pure gyro random walk as if it were rotation -- measured
        // ~0.011 rad accumulated per 5 s window with the robot stationary (see the [ImuInject] guard
        // comment a few lines below imu_dtheta_sum_'s use).
```

## `Params::odom_lag_ms`

Original line 292:

```cpp
        // Odometry delivery lag the pose PROPAGATOR (pose_propagator.h, between corrections) subtracts from each wheel
        // sample's stamp. Code default 32 (Shadow spec); the toml sets 0 — compensating it in the prior made the
        // optimiser worse on Shadow. The motion prior's window does not use it.
```

## `Params::default_slot_motion_cov`

Original line 298:

```cpp
        // Fallback diagonal for the slot motion covariance, used ONLY when no odometry prior is valid.
        // Measured over a 71k-frame run: that never happened (prior source = fused 70865 / measured 150 /
        // fallback_zero 1, sel_valid==0 on zero frames), so this value is effectively inert. The prior
        // actually in use is ~2.3e-4 (sigma 15 mm/frame). Do not tune this expecting an effect.
```

## `Params::zupt_as_factor`

Original line 305:

```cpp
        // When true, the motion factor's covariance is PROPAGATED through the interval's samples
        // instead of being asserted by compute_motion_covariance(). The MEAN is unchanged (same
        // midpoint-θ integration, same arithmetic), so this is a covariance-only change and both
        // optimizer backends pick it up with no factor edit — MotionFactor and the torch motion term
        // already consume a full 3×3 precision.
        //
        // What it changes, concretely: the covariance gains the θ↔xy and x↔y cross terms that a
        // heading error rotating the subsequent translation actually produces; dt enters where the
        // physics puts it, so the constants stop being update-rate dependent; and the strided window
        // chains intervals with the transport term instead of summing covariances.
        //
        // ★ WHERE THESE NUMBERS COME FROM. They are not hard-coded: room_config.cpp DERIVES them from
        // the legacy constants (StationaryMotionThreshold / OdomNoiseBase / RotationNoiseBase /
        // OdomNoiseTrans / OdomNoiseRot / EncoderRotSlipK and the Cmd* equivalents) right after those
        // load, so the two models cannot drift apart and the A/B tests the covariance's SHAPE rather
        // than a simultaneous re-tuning. The values below are only the fallback for code that builds a
        // Params without the loader (gn_selftest). An explicit Preint* config key overrides either.
        //
        // ★ MEASURED side by side at the live constants (StationaryMotionThreshold 0.02, OdomNoiseBase
        // 0.01, RotationNoiseBase 0.01, OdomNoiseTrans 0.08, OdomNoiseRot 0.04, EncoderRotSlipK 0.05),
        // Legacy / Propagated, sigma in m and rad, for the MEASURED-ODOMETRY channel. STRIDED rows
        // compare against the per-frame legacy covariance SUMMED over the interval, which is what
        // stride_cov_accum_ actually builds:
        //
        //   parked, 50 ms                sigma_xy 0.0200 / 0.0200   sigma_th 0.0100 / 0.0100   <- IDENTICAL
        //   straight 0.5 m/s, 50 ms               0.0120 / 0.0200            0.0100 / 0.0100
        //   pivot 1.0 rad/s, 50 ms                0.0214 / 0.0200            0.0123 / 0.0105
        //   arc 0.5 m/s + 1.0 rad/s               0.0142 / 0.0201            0.0123 / 0.0105
        //   STRIDED arc, 0.5 s (10 fr)            0.0447 / 0.0637            0.0388 / 0.0450
        //   STRIDED straight, 0.5 s               0.0379 / 0.0634            0.0316 / 0.0316
        //
        // ⚠⚠ THE COMMAND CHANNEL IS NOT IDENTICAL WHILE PARKED, and the table above does not show it.
        // compute_motion_covariance()'s stationary branch overrides BOTH channels' bases with
        // StationaryMotionThreshold, so legacy parked gives the command 0.02 as well — verified live,
        // cmd_cov_xx and meas_cov_xx both read exactly 4e-4. The derivation below takes
        // max(StationaryMotionThreshold, CmdNoiseBase) = 0.05, which is 2.5x LOOSER, so parked:
        //     fused cov_xx  2.00e-4 -> 3.45e-4  (1.7x looser)
        //     fusion weight on the ODOMETRY channel  0.50 -> 0.86
        // That is KEPT DELIBERATELY, not left as an oversight: while parked, an encoder reporting zero
        // is worth far more than an open-loop command reporting zero, and legacy's stationary branch
        // discards that distinction precisely where it is strongest. Shifting weight onto the encoder is
        // also the direction cf26167 established. But it IS a change in the regime the robot occupies
        // >99% of the time, so it belongs in the A/B, and the honest reason it cannot simply be matched
        // is that legacy's floor is NON-MONOTONIC in speed and in opposite directions per channel
        // (odometry 0.02 parked -> 0.01 moving, command 0.02 -> 0.05); no single density reproduces both
        // branches. Set PreintCmdSigmaVLat/Long = 0.0894 to force the legacy parked value if the A/B
        // needs the two runs to differ in one thing only.
        //
        // So: for the ODOMETRY channel the stationary regime matches exactly, and everywhere else the
        // propagated form is broadly 1.3-1.7x LOOSER in position rather than tighter. Two mechanisms,
        // both of them the legacy shape being wrong rather than the new one:
        //   • Legacy's floor DROPS discontinuously from 0.02 m to 0.01 m the moment |Δp| exceeds
        //     StationaryMotionThreshold, so it asserts MORE position uncertainty when barely moving
        //     than when moving fast. The propagated form has no switch and that non-monotonicity goes.
        //   • Legacy's rotation_position_coupling inflates position by 0.15·|Δθ| even for a pivot in
        //     place, where a heading error has no translation to rotate. The propagated form gets 0
        //     there because the geometry says 0 — which is why pivot rows come out tighter.
        //
        // ⚠ AND THE HONEST CAVEAT: at these constants the cross terms are nearly invisible
        // (rho(y,theta) = -0.028 on the strided arc, against -0.19 in the gn_selftest trajectory).
        // The derived floor is 0.02 m per 50 ms = 0.089 m/√s of position random walk for a PARKED
        // wheeled robot, which is not a physical number — it is a stabiliser added to stop loss_motion
        // spiking to 6000 on a 3.4 cm parked pose residual — and it swamps every other term including
        // the structure this change exists to introduce. So the algebra being right (validated against
        // Monte Carlo, see gn_selftest) is NOT yet the same as the covariance being right. Calibrating
        // sigma_* against the real stream is the load-bearing step, not an optional refinement: park
        // the robot and take the sample variance of the odometry stream, then one constant-velocity leg
        // for scale_*. Until then these are a faithful translation of the old constants, not a
        // measurement, and a MOVING A/B (early exit while translating, innov_norm, loss_motion) is the
        // only thing that settles whether the looser prior helps or hurts.
        /// Apply the rest hypothesis as a FACTOR on the state instead of as covariance shaping, so
        /// it can arrest a parked robot's drift rather than only shrinking the covariance around it.
        /// Mutually exclusive with the per-sample form; see NoiseModel::zupt_as_factor.
```

## `Params::sdf_polish_enabled`

Original line 379:

```cpp
        /// Apply the rest hypothesis to the PREDICTED INCREMENT, at prior selection — the only place
        /// it reaches the ~99% of cycles that publish without the solver running. See the block in
        /// select_motion_prior(). Independent of the two covariance forms above; it acts on the mean,
        /// they act on the covariance.
        /// One damped SDF gradient step on cycles that early-exit — the only thing tried so far that
        /// attacks the CAUSE of parked drift rather than its step size. See try_prediction_early_exit.
```

## `Params::zupt_pred_learn_rest`

Original line 389:

```cpp
        /// Decide rest vs moving with RestMotionChannel (rest_density_learner.h): a velocity state per
        /// body-frame channel whose noise is learnt from its own innovations; PreintZuptDensity* become
        /// only a one-cycle prior. false = the legacy per-cycle mixture that failed the creep test.
```

## `Params::motion_noise_learn`

Original line 397:

```cpp
        /// Learn the motion-noise COMPONENT coefficients (per metre / per radian / per second) from the
        /// localiser's corrections (motion_noise_vc.h). Needs odom_preint_noise.motion_proportional.
        /// RoomConcept.MotionNoiseLearn / MotionNoiseMemory.
```

## `Params::motion_noise_memory`

Original line 401:

```cpp
///< corrections remembered (~20 runs of ~1k)
        /// Measure the SCAN-TO-SCAN innovation every cycle and learn the noise components from it
        /// (motion_noise_innov.h, Fable window memo 2026-10-05). Always learns and logs
        /// (tmp/noise_innov/innov_<ts>.csv); the learnt coefficients reach the prediction ONLY when
        /// motion_noise_learn is also true. RoomConcept.MotionNoiseInnov.
```

## `Params::scan_only_iters`

Original line 407:

```cpp
        /// Learn the slow POSE-FIELD bias of the scan-only pose without ground truth (pose_field_bias.h) and
        /// log it (heading CSV pf_*). pose_field_publish additionally ADDS its covariance to the PUBLISHED pose
        /// covariance (never to the solver's). RoomConcept.PoseFieldBias / PoseFieldPublish / PoseFieldSigma0.
        /// Gauss-Newton iterations for the scan-only pose z (scan_only_pose). 1 = the old single step, which
        /// under-stepped (g = 0.81-0.88). RoomConcept.ScanOnlyIters.
```

## `Params::cmd_preint_noise`

Original line 417:

```cpp
        // Command channel. Its floor stays deliberately looser than the encoder's (cmd_noise_base
        // 0.05 m vs odom_noise_base 0.01 m) because an open-loop command really can be wrong while the
        // robot stands still — the wheels may simply not have obeyed it.
```

## `Params::window_stride_enabled`

Original line 427:

```cpp
        // The window holds rfe_window_size poses, but at the lidar rate they are all essentially the
        // SAME pose: measured while moving, the max pairwise separation across the 5 slots is 76 mm
        // (p50) in a ~9 m room, and 75.8% of all frames span under 20 mm. Five near-coincident
        // viewpoints buy five nearly-identical SDF evaluations and almost no independent geometric
        // leverage on lateral position.
        //
        // With striding, a new slot is ADMITTED only once the robot has actually moved; until then the
        // newest slot is REPLACED in place, so the current frame is always represented but does not
        // consume the window's span. Predicted baselines from the same log: 0.10 m spacing -> ~222 mm
        // p50, 0.25 m -> ~448 mm, against 76 mm today.
        //
        // ★ The motion factor between slots must then span the whole skipped interval, so the odometry
        // delta and its covariance are ACCUMULATED across replaced frames (stride_delta_accum_).
        // Getting that wrong would under-constrain the very DOF this is meant to fix.
        // ★ Watch loss_boundary for a ratchet when enabling: room-fast-rotation-track-lag traced an
        // earlier failure to the marginalization prior being poisoned by admitted early-exit poses, and
        // a longer stride means each admitted slot carries more accumulated drift.
```

## `Params::motion_calib`

Original line 449:

```cpp
        // The published sigma is otherwise inert: measured over a 71k-frame run, a 26x change in
        // innovation (2.4 -> 62.7 mm) moves sigma_xy by 6%, and the whole p10..p90 band is
        // 0.0415..0.0508 m. Sigma comes from the Laplace curvature — how SHARP the minimum is, which
        // says nothing about whether it is the RIGHT minimum — so a confident wrong pose is published
        // as confident. Downstream, the controller's speed governor can never engage and all five
        // concept agents fold a constant into their common-mode variance.
        //
        // Two attempts to fix this by accumulating process noise while coasting BOTH failed, measured:
        //   - accumulating the full Q:  mean sigma 0.0443 -> 0.0748 (+69%), 29.7% of frames above the
        //     controller's 0.080 throttle knee, innovation ratio only 1.059 -> 1.122. Q is dominated by
        //     a per-frame constant floor (odom_noise_base is 86% of the term at 0.35 m/s), so that was
        //     really accumulating TIME — and time has r=+0.001 against the correction that follows.
        //   - accumulating only the motion-proportional part: mean preserved (40.7 vs 40.4 mm) but
        //     ratio 1.000, because that term is ~1.6 mm/frame against a 40 mm base. Useless.
        // The base sigma itself is the problem, so no process-noise scheme can repair it.
        //
        // INSTEAD: the innovation (optimised pose - predicted pose) is a direct SAMPLE of the estimate's
        // own error — two independent estimates of the same pose, differenced. Its running second moment
        // is therefore a lower bound on the error covariance that the filter cannot argue with. Publish
        //     sigma_ii = max(laplace_ii, EMA[innovation_i^2])
        // so the covariance can never claim more precision than the estimator's own disagreements
        // demonstrate. This is standard innovation-based adaptive estimation.
        //
        // Why this passes where the others failed: at the median innovation (12 mm) the Laplace term
        // (44 mm) dominates and the mean is untouched — protecting the 0.020 m of headroom under
        // PoseXYStdSlow that a validated -11.2% lap-time tuning depends on — while a sustained run of
        // large innovations (p99 97 mm, i.e. the corridor) lifts sigma above it. Mean unchanged,
        // dynamic range restored, which is exactly the acceptance test.
        // Online motion-model learning: slow parameters (forward scale, mount yaw, gyro scale)
        // estimated from the optimizer's own corrections. See motion_calibration.h. Precision-only
        // adaptation (adaptive_cov below, HierPrec*) cannot do this job: it widens the posterior but
        // never moves the mean, so a biased channel still walks -- the tooth gets longer, not smaller.
```

## `Params::imu_linear_injection`

Original line 483:

```cpp
                // Add the accelerometer's within-segment double integration to the wheel displacement.
        // integrate_odometry_over_window holds a 10 Hz wheel velocity FLAT across each segment; the
        // true displacement is v0*dt + integral(integral(a)), and odom.adv IS v0 (the sample's stamp
        // opens the segment), so the IMU supplies exactly the term the zero-order hold drops. Zero at
        // constant speed, largest under acceleration -- which is when the prediction error grows.
        //
        // It CANNOT replace the wheels the way the gyro replaced them for heading: an accelerometer
        // observes only the CHANGE in velocity, never velocity itself, so the wheels still supply the
        // absolute v this is a change to. It also cannot fix wheel scale (k_v does that) or wheel
        // noise. Bounded by construction: the term is confined to one segment and never chained, so
        // it cannot drift however wrong the accelerometer is.
```

## `Params::heading_fusion`

Original line 495:

```cpp
        // ── HEADING = PRODUCT OF TWO FACTORS, not a switch ──────────────────────────────────────────
        // true: every segment's heading is the precision-weighted mean of the wheel factor and the
        // gyro factor, each corrected by ITS OWN calibration (wheels: k_omega_w + dk_wheel; gyro:
        // k_omega + b_omega). The weights come from each channel's stated noise density plus its
        // scale uncertainty, so the gyro dominates a fast turn and the wheels a stop -- with no gate.
        // false: the legacy 0/1 switch (gyro whenever it brackets the segment and the wheels are not
        // stationary), one shared scale, kept for A/B. ★The bias sign fix applies to BOTH.
```

## `Params::heading_noise_learning`

Original line 503:

```cpp
        // Learn the wheels' heading-noise density as d_w^2 = c0 + c1|v| + c2|omega| from the
        // wheel-minus-gyro disagreement (truth cancels), anchored on the gyro's stated density. Used
        // for the wheel factor's weight in the fusion above. See wheel_noise_learner.h.
```

## `Params::odom_variance_injection`

Original line 507:

```cpp
        // ── The WHEELS' own per-sample velocity variance, as a preintegration density ──────────────
        // OFF by default, like every channel that can move the published pose. When on, each odometry
        // sample's stated velCov (forwarded by robot_concept onto robot_current_speed_variance) is
        // converted to a density -- sigma = sqrt(var_sample * dt_sample), with dt_sample MEASURED --
        // and ADDED IN QUADRATURE to odom_preint_noise for that segment.
        //
        // It can only ever LOOSEN the motion prior, never tighten it: the model constants are lumped
        // MODEL error (slip, timing, unmodelled dynamics) and a sensor's noise is a separate, extra
        // contribution, so the two add. Replacing one with the other was tried on 2026-08-23 and made
        // the prior 135x too confident in heading. What this buys is a prior that widens on its own
        // when a producer says its wheels are degrading, with nobody editing a config file.
```

## `Params::hessian_check`

Original line 520:

```cpp
        /// Measure the published sigma against what the window's own normal equations say about the
        /// newest pose. Writes etc/hessian_check.csv on optimised frames.
        /// ★ It answers a specific question: compute_posterior_covariance() uses the FILTERING form
        ///   (Λ_prev + H_newest_observation), whose prediction step is gated on the SDF polish and
        ///   therefore off — so Λ can only grow and sigma can only shrink. This says by how much,
        ///   with no ground truth required, by comparing the ratio over time since the last solve.
```

## `Params::covariance_from_solver`

Original line 529:

```cpp
        /// into a recursion. See compute_posterior_covariance for the three measured reasons.
```

## `Params::adaptive_cov_lambda`

Original line 533:

```cpp
        // EMA rate for the innovation second moment. 0.02 ~= a 50-frame memory: long enough that one
        // bad frame cannot spike the published sigma (which would hit the speed governor), short enough
        // to track entering and leaving a feature-poor stretch.
```

## `Params::MapMode`

Original line 609:

```cpp
        // The ONE switch for the whole feature. Given ⇒ today's agent, byte for byte: nothing below is
        // read. Estimate ⇒ no layout is loaded; walls are landmarks (wall_map.h), the wall point factors
        // replace the SDF factor, the first pose is the origin until the polygon closes and is
        // re-anchored to the bbox-centred frame the fleet expects (reanchor_map_frame). No second gate
        // inside Estimate mode: freezing is by accumulated precision, structure change by ΔF.
        // Ltsm (warm start, docs/superpowers/specs/2026-11-01-ltsm-warm-start-design.md): a GIVEN room whose layout comes from
        // ltsm's start-up recall instead of an SVG; nothing is localised until it arrives.
```

## `Params::record_wall_input`

Original line 624:

```cpp
        // RoomShape.RecordWallInput — DIAGNOSTIC RECORDER (2026-09-17), default OFF. Writes, per frame, exactly
        // what the wall step receives (robot-frame points + z + observation weights, slot pose, pose covariance,
        // map-frame odometry delta, stride flag, timestamp) to tmp/wall_input_<unix_ms>.bin, so a live run can
        // be replayed through the offline harness core. Read-only: changes no estimate.
```

## `Params::plain_slam`

Original line 629:

```cpp
        /// RoomShape.PlainSlam (2026-10-09): while SEARCHING, the pose comes from plain scan-to-occupancy SLAM
        /// (scan_slam.h), NOT from the provisional layout. The wall map observes at that pose and never feeds it.
```


---

# Contradicting comments corrected (from commit `7da09da1`)

Line 37 (at `7da09da1`):

```cpp
        // the boundary prior anchors ADAM to a bad pose, preventing convergence.
```

Line 138 (at `7da09da1`):

```cpp
        // ===== Online Motion Model Learning =====
        // Continuously adapt noise parameters from post-optimisation residuals.
        // Uses three EMA estimators:
        //   • learned_slip_k       — replaces encoder_rot_slip_k (rot-slip model)
        //   • learned_odom_noise_trans — replaces odom_noise_trans (translational noise fraction)
        //   • odom_bias            — systematic odometry bias subtracted per step
        // All updates are gated on localization quality < boundary_hessian_quality_threshold.
                                                      // (more permissive than boundary_hessian_quality_threshold)
```

Line 246 (at `7da09da1`):

```cpp
   ///< rad/s — the base's plausible range, not a clamp
```

Line 303 (at `7da09da1`):

```cpp
        /// Take the published covariance from the GN solver's own normal equations (the newest
        /// pose's Schur-complemented marginal) instead of a double-backward autograd Hessian folded
        /// into a recursion.
        /// GN only; with any other optimizer the old path runs regardless.
```

Line 315 (at `7da09da1`):

```cpp
// Master switch for corner factors in Adam loss
```

Line 352 (at `7da09da1`):

```cpp
        // whitened residual m=√(rᵀΛ_det r) exceeds corner_early_exit_sigma is rejected → Adam runs and the
```

Line 361 (at `7da09da1`):

```cpp
// # of disagreeing corners required to force Adam
```

