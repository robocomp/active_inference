# Code comment history: `room_concept/src/motion_calibration.h`

Historical comments removed verbatim from `room_concept/src/motion_calibration.h` (base commit `b56383ace917`).

## `File header`

Original line 3:

```cpp
 *  WHY THIS EXISTS
 *  ---------------
 *  The localiser predicts with odometry and corrects with the SDF. Between corrections the
 *  prediction runs open-loop, so any systematic error in the odometry model accumulates until the
 *  early-exit gate trips and the optimizer wipes it. That is the sawtooth: the correction is never
 *  wrong, it is just always late, and it removes the SAME error again every few seconds without ever
 *  learning anything from it. Measured on P3Bot 2026-08-22: the predictor over-rotates ~4% and
 *  over-runs forward ~1.2%, while the CORRECTED output tracks ground truth to <1% — which is why no
 *  amount of looking at the published pose ever revealed it.
 *
 *  A precision (covariance) term cannot fix this. Down-weighting a biased channel widens the
 *  posterior and lengthens the tooth; the mean still walks. What is needed is the LEARNING tier:
 *  slow parameters that change what the model predicts, with precision governing how fast they are
 *  learned. Both fall out of the same free-energy gradient, which is why they live together here.
 *
 *  WHAT IS LEARNED, AND WHY IT IS IDENTIFIABLE
 *  -------------------------------------------
 *  The optimizer hands us a free measurement every time it fires: r = corrected_pose -
 *  predicted_pose, the exact error that accumulated over the ramp. Decomposed in the robot's frame
 *  against the motion that produced it, three parameters load on DIFFERENT components against
 *  DIFFERENT covariates, so they separate instead of blending into one fudge factor:
```

Original line 29:

```cpp
 *  FRAME NOTE, measured not assumed: integrate_odometry_over_window maps body-forward (dy_local)
 *  into the world as (-dy*sin(th), +dy*cos(th)), so the robot's forward axis is th + 90 deg. Verified
 *  live: travel direction minus est_theta = +90 deg on 100% of 725 straight-driving samples across
 *  two runs. Get this backwards and the forward-scale error is read as a yaw offset — it happened.
```

Original line 34:

```cpp
 *  NO THRESHOLDS
 *  -------------
 *  There is deliberately no "is this episode informative enough" test. The Kalman gain already is
 *  one: K = P*H / (H*P*H + R) goes to zero as H (the motion that would reveal the parameter) goes to
 *  zero, so a parked robot teaches nothing without anyone having to say so. Likewise the learning
 *  rate is not a constant — it is the ratio of parameter precision to innovation precision, and R
 *  comes from the optimizer's own posterior covariance, so a low-confidence correction teaches
 *  little and a crisp one teaches a lot. That IS the precision weighting, doing the job it should.
```

Original line 43:

```cpp
 *  MARGINALIZATION: these parameters are deliberately NOT part of the sliding-window state and must
 *  never be handed to marginalize_oldest(). A parameter spans the whole window and beyond; freezing
 *  its Jacobian at a stale value is the mechanism that ratcheted loss_boundary 0->559 once already.
 *  See se2_preintegration.h "SCALE-AS-A-STATE".
```

## `Config::apply`

Original line 105:

```cpp
        /// ── OPEN-LOOP MODE: ESTIMATE, BUT DO NOT APPLY ───────────────────────────────────────────
        /// false severs the estimator's output from the odometry while leaving everything else
        /// running: episodes still close, the window still fills, the solve still runs, and the
        /// value and sigma are still logged (via the estimated_* accessors, which ignore this flag).
        ///
        /// ★ THIS IS AN INSTRUMENT, NOT A TUNING KNOB. The estimator's covariate is the POST-scaled
        /// odometry (room_concept.cpp: dy_local = odom.adv * dt * k_v) and an Episode records no
        /// trace of the parameter values that were active when it was written. So once a value is
        /// applied, later episodes report only the error REMAINING after it acted, while the batch
        /// re-solves the window from scratch as though those leftovers were totals. Fixed point:
        /// v = k* S/(2S + P0), i.e. recovery is capped at 50% however much data arrives.
        /// Measured 2026-08-30 on a +3% injected forward-scale error: the unweighted, prior-free
        /// slope of the saved window was 49.8% of the true deviation -- the ceiling, almost exactly.
        /// Setting apply=false breaks that loop: the covariate stays raw and the residual stays the
        /// FULL error, so recovery should jump toward 100%. That prediction is the whole point of
        /// the flag, and it discriminates this account from any rival that does not involve
        /// feedback. Leave it TRUE for normal operation.
```

## `Config::apply_mask`

Original line 123:

```cpp
        /// WHICH parameters may act, as a bitmask over rc::calib::Param (bit 0 = k_v, 1 = eps_yaw,
        /// 2 = k_omega, 3 = b_omega, 4 = k_lat, 5 = dk_wheel, 6 = k_omega_w). -1 = all, which is
        /// normal operation.
        ///
        /// ★ It exists to separate the CHANNELS, not to tune them. Measured 2026-08-31, arm 3: with
        /// everything applied, translation drift was unchanged (39.59 -> 38.98 mm/m, d = 0.04) while
        /// heading drift got WORSE (1.699 -> 2.955 deg/rad, t = -2.45, d = -1.00) and the localiser
        /// lost tracking in 6 windows against 0. The forward scale is the well-conditioned parameter;
        /// the heading three share one component and are separated only by covariate, and they are
        /// the ones whose values move between runs. Applying a well-estimated k_v with a
        /// poorly-estimated heading correction would produce exactly that split, and a mask is how
        /// you ask. 1 = k_v only.
        ///
        /// ⚠ p_applied records what ACTED, so a masked-out parameter is correctly recorded as not
        /// applied and the feedback undo stays exact. Masking changes what the robot DOES, never
        /// what the estimator learns -- every parameter keeps being estimated and logged.
```

## `Config::apply_lever`

Original line 140:

```cpp
        /// ── THE HELIOS LEVER ARM MAY ACT (plan 2026-10-05, Tasks 1 and 5) ───────────────────────
        /// The lever (P_LEVER_X/Y) is ESTIMATED always but has no odometry-side consumer: it can only
        /// act on the LiDAR points (LidarMountApply). Until that is on, acting() is false for it, so
        /// p_applied records 0 for an estimated-but-unapplied lever and the feedback undo stays exact
        /// (Review Focus #2: a parameter recorded as applied that did not act manufactures the 50% cap).
```

## `Config::lever_sigma`

Original line 146:

```cpp
        /// Prior sigma on the helios lever arm, m (RoomConcept.MotionCalibLeverSigma). Spec §5.
```

## `Config::lidar_side_yaw`

Original line 148:

```cpp
        /// ── THE YAW ACTS ON THE LIDAR POINTS, NOT ON THE ODOMETRY (plan 2026-10-05 Task 5) ───────
        /// Set with LidarMountApply. acting(P_EPS_YAW) is UNCHANGED, so p_applied keeps recording the
        /// yaw that acted -- whichever side applied it -- and the r + J*p_applied undo stays exact
        /// (clearing the apply bit instead would reproduce the 50% cap; Fable review Q4). Only the
        /// odometry-side consumer, yaw_offset(), returns 0, so the same yaw never acts twice.
```

## `Config::episode_min_trans`

Original line 159:

```cpp
        // Model error, not sensor error: during a turn the pose correction contains a component the
        // translation parameters cannot explain, and handing it to them anyway is what stops k_v
        // converging. Rather than gate turns out (a threshold), let the observation covariance GROW
        // with the covariate that predicts the model error, so a turning episode is believed less by
        // exactly as much as it deserves. Measured on 29 live episodes: forward scale estimated from
        // rotation-poor episodes is -1.01% (per-episode -1.49/-0.85/-1.09) and from rotation-heavy
        // ones -0.20% with wild scatter (+4.57/+2.21/-1.02) -- the turns were cancelling the straights
        // and k_v oscillated around 1.0 instead of converging. Order-of-magnitude value: it only sets
        // the RELATIVE weight of turning against straight episodes.
        /// How much motion closes an episode. NOT sensitivity knobs: below these the Jacobian rows
        /// are ~0 and the episode cannot identify anything, so closing one would add a row that only
        /// dilutes the window. A parked robot must never close an episode.
```

## `Config::fit_model_gain`

Original line 174:

```cpp
        // A correction can only be as good as the FIT that produced it. When the localiser is not
        // tracking, the optimizer fires on nearly every cycle and the "episodes" that reach this
        // filter are 1-2 cycle fragments whose corrections are recovery, not model error. Observed
        // 2026-08-23: two 180 s windows produced 497 such episodes and dragged a healthy k_v from
        // 1.0059 to 0.8907 and yaw to -1.78 deg, wiping 20 minutes of correct estimation.
        // Rather than detect the regime and gate it out, let R carry the localiser's own residual:
        // the SDF error during the episode is exactly the statement "this fit is untrustworthy", and
        // during those windows it ran 0.05-0.26 against a normal 0.027, so the gain collapses on its
        // own. Same rule as rot_model_sigma -- grow the covariance with the covariate that predicts
        // the model error, never a threshold on it.
// multiplies mean |SDF| over the episode, into the position R
        // The localiser's SDF observation noise (RoomConcept.SigmaSdf), bound at configure time. Sets the
        // median |SDF| a fit is EXPECTED to show (0.6745 sigma), which the heading R is inflated against.
```

## `Config::episode_carry_max_trans`

Original line 188:

```cpp
        // ── HOW FAR AN UNMEASURED EPISODE MAY BE CARRIED ─────────────────────────────────────────
        // An episode that saw no correction is not flushed (see observe): its motion is carried
        // forward so the covariate survives until a real correction arrives to explain it. These cap
        // that carry. They are a LINEARISATION guard, not a sensitivity knob: the episode's Jacobian
        // rows treat the accumulated motion as one small increment, and that stops being true long
        // before the old 1e4 guard they replace. Ten times the identifiability triggers.
        // ★ Hitting one means the localiser has not corrected the pose across several metres, which
        // is itself worth knowing -- dropped_ counts it rather than letting it pass silently.
```

## `MotionCalibrator::configure`

Original line 222:

```cpp
            // The two newest channels keep the estimator's own defaults: they have never been
            // measured on this robot, and inventing a config knob for a prior nobody has data for
            // would dress an assumption up as a setting.
            // A LONG window is what replaces the prior re-centring: it must hold enough driving to
            // contain each parameter's covariate at least sometimes. 512 episodes is roughly the
            // last half hour at the observed ~0.3 Hz, so a stretch of pure turning no longer erases
            // what the straights before it taught.
```

## `MotionCalibrator::taught`

Original line 239:

```cpp
        /// ── A PARAMETER IS APPLIED ONLY ONCE IT HAS BEEN TAUGHT ──────────────────────────────────
        /// `informed` means the posterior sigma shrank below 0.9x the prior's: this window actually
        /// measured something, as opposed to leaving the parameter where the prior put it.
        ///
        /// ★ WHY THE ACCESSORS GATE ON IT, since 2026-08-26. A solve always returns a NUMBER, and an
        /// unexcited parameter's number is wherever the normal equations happened to leave it — not
        /// zero, just unsupported. Measured live the hour this gate was added: k_v read 0.935209 and
        /// k_omega 0.957712 — a 6.5% and 4.2% correction being applied to every wheel increment —
        /// with sigma still at 0.0200 against a prior of 0.02 and `informed` false for both. The
        /// estimator was saying it had learned nothing while its output steered the odometry.
        /// A value 3.3 prior-sigmas from nominal that its own precision does not support is exactly
        /// the case this project already decided: a value that is honestly absent beats one that is
        /// silently wrong. Untaught therefore returns EXACTLY nominal — 1.0 for a scale, 0.0 for an
        /// offset — and the parameter starts acting the moment, and only the moment, it is measured.
        ///
        /// ★ This does NOT make the estimator quieter about itself. The value and sigma are still
        /// reported and plotted unchanged; what is gated is only whether the number is allowed to
        /// move the robot's odometry. Diagnosis and authority are different questions.
```

## `MotionCalibrator::acting`

Original line 259:

```cpp
        /// Taught AND allowed to act. The applied accessors below gate on this; the estimated_*
        /// accessors gate on taught() alone, so the log keeps its meaning in open-loop mode.
        /// ★ The lever acts ONLY while cfg_.apply_lever (it has no odometry-side consumer; it acts on
        /// the LiDAR points), so p_applied records it exactly when it acts. Plan 2026-10-05 Task 1.
```

## `MotionCalibrator::information`

Original line 330:

```cpp
        /// The window's normal equations in physical units (plan 2026-10-05 Task 4). Iterates the
        /// window: call it on the thread that owns this calibrator.
```

## `MotionCalibrator::carried`

Original line 343:

```cpp
        /// Spans that reached the close trigger with NO correction in them and were carried forward
        /// instead of emitted as a zero. A large ratio against episodes() is the honest signature of
        /// a localiser that is early-exiting almost everything -- it says the teacher has gone quiet,
        /// which used to be invisible because those spans were emitted as confident zeros.
```

## `MotionCalibrator::observe`

Original line 403:

```cpp
            // The rotation since the previous CORRECTION, for the lever covariates (plan 2026-10-05
            // Task 1, Episode::lever_s). Every cycle, corrected or not.
```

Original line 418:

```cpp
                // ── THE FIT THAT PRODUCED A CORRECTION, NOT THE DRIFT THAT PRECEDED IT ───────────
                // Worst fit seen, not the mean: one bad frame is enough to make the whole
                // accumulated correction untrustworthy, and averaging would let a long clean ramp
                // hide it. That rationale is about the fits that ACTUALLY RAN, and this used to be
                // accumulated on every cycle, corrected or not.
                //
                // ★ ON AN EARLY-EXIT CYCLE THE RESIDUAL IS NOT A FIT QUALITY -- IT IS THE
                //   ACCUMULATED DRIFT, which is to say the SIZE OF THE VERY ERROR THE PARAMETERS
                //   EXIST TO EXPLAIN. Taking the max across the whole episode therefore made R grow
                //   with the response rather than with any measure of trustworthiness, so the
                //   episodes carrying the largest true errors were believed least. That is selection
                //   on the outcome, performed by the weights, and it attenuates the fitted slope the
                //   way a regression weighted by |y| would. Measured 2026-08-30 on the live window:
                //   corr(|r_forward|, pos_var) = +0.317, and an unweighted refit of the same 415
                //   episodes moved the slope 16% further from nominal than the weighted one.
                //
                // ⚠ Same term, second inversion. It was added on 2026-08-23 to distrust bad fits;
                //   it had already been found trusting UNMEASURED episodes most (an early-exit
                //   cycle has a small residual by definition, so a span with no correction in it
                //   drew the tightest variance in the window). Both failures come from reading a
                //   number that means "how far off was the prediction" as though it meant "how good
                //   was the fit". They are the same number only on a cycle where a fit happened.
```

Original line 442:

```cpp
                // ★ PER CORRECTION, not on the net turn: each correction's lever residual is
                // (I - R(dth_k)^T)*lever with dth_k the rotation since the previous correction.
```

Original line 452:

```cpp
            // ── WHEN AN EPISODE ENDS ─────────────────────────────────────────────────────────────
            // Originally: one ramp plus the correction that ended it, flushed on the falling edge of
            // "the optimizer ran" — the moment the whole accumulated error had been observed exactly
            // once. That is correct WHEN the optimizer is the only thing that corrects the pose.
            //
            // ★ IT STOPPED BEING TRUE. The optimizer fires on ~0.3-3% of cycles, and the SDF polish
            // now corrects a little on EVERY cycle, so there is no longer a ramp waiting for a single
            // large correction to end it. Measured 2026-08-26: with the calibrator enabled and being
            // fed on every cycle, not one episode had ever been ACCEPTED — every parameter read
            // exactly 0.000 with sigma exactly 0.000, which is "never solved", not "solved and
            // untaught" (that would show the prior's 0.02). The teacher had gone quiet without
            // anything reporting it.
            //
            // ★ SO THE TRIGGER IS THE MOTION, NOT THE CORRECTOR. An episode closes once the robot has
            // done enough to identify something — distance driven or angle turned — and it carries
            // whatever correction accumulated over that span, from the optimizer or the polish or
            // both. The falling edge still closes an episode, so a large correction is never split
            // across two.
            // ★ The two thresholds are IDENTIFIABILITY, not tuning: below them the Jacobian rows are
            // ~0 and the episode teaches nothing whatever its residual says. A parked robot must
            // never close an episode, or the window fills with rows that only dilute.
```

Original line 477:

```cpp
            // ── ★★★ AN EPISODE WITH NO CORRECTION IS NOT AN OBSERVATION OF ZERO ──────────────────
            // Measured 2026-08-30 on a live cold-started run, and this is why the test exists:
            // at 98.4% early exit the optimizer runs on 1.6% of cycles, so 438 of 512 episodes in
            // the window (86%) closed on MOTION having never seen a correction and were emitted as
            // "the correction was exactly zero". Worse, they were the BEST weighted rows in the
            // window -- median pos_var 0.004945 against 0.007436 for real ones, and a larger
            // covariate (0.2512 m against 0.1592) -- because with acc_pos_var_ still 0 the variance
            // is set entirely by fit_model_gain * max|SDF|, and an early-exit cycle is BY DEFINITION
            // one whose SDF residual was small. The term written on 2026-08-23 to distrust bad fits
            // had inverted into one that trusts unmeasured episodes most. Result: 94.2% of the
            // Fisher information on a distance-regressed parameter came from rows in which nothing
            // was measured, every parameter sat at nominal with shrinking sigma, and eps_yaw never
            // became informed at all. See CALIB_UNMEASURED_EPISODES.md.
            //
            // ★ Widening R does NOT fix it and that was checked, not assumed: those rows already
            // carry sigma_pos 0.070 m, about the width of the early-exit gate itself. 438 assertions
            // of "zero" outvote 74 measurements on weight of numbers whatever the variance. The
            // defect is not the precision on the observation -- it is that an observation is
            // asserted when nobody looked.
            //
            // ★ This is NOT a threshold. `corrected` is a boolean fact about whether the optimizer
            // ran; measured-versus-not-measured is the one distinction an estimator may never blur.
            // The motion is CARRIED, not discarded: the covariate survives, and the next real
            // correction simply explains a longer span.
```

## `MotionCalibrator::flush`

Original line 519:

```cpp
            // ★ OFF WHILE THE LEVER ACTS (plan 2026-10-05 Task 5, Fable review Q3). This term charged
            // turning episodes for exactly the effect the lever columns now MODEL; keeping both counts
            // it twice and caps sigma_lever near 15 mm however long the run. Kept while the lever is
            // only estimated (Task 1), so that arm's estimate is conservative.
```

Original line 527:

```cpp
            // ── HEADING R: THE SOLVE'S OWN VARIANCE, INFLATED BY ITS GOODNESS OF FIT (Birge ratio) ──────
            // ★ FIXED 2026-10-04 (arm 7, leg gyro-all). This used to ADD fit_model^2 -- a quantity in
            // METRES -- to a heading variance in RAD^2. A typical 8.8 cm worst fit became 0.031 rad^2
            // (sigma 10 deg for half a second of driving), 7000x the solve's own 4.2e-6, so 113 episodes
            // carried 1% of b_omega's prior information and a +0.002 rad/s injected gyro bias left it at
            // exactly its prior, while the same episodes regressed without the prior read +0.00148.
            // The dimensionless form: the solver's posterior variance already holds the fit's CURVATURE;
            // what it lacks is the MISFIT, which scales it by (observed / expected residual)^2, the
            // expected median |SDF| under the localiser's own noise being 0.6745 sigma. A fit within its
            // noise leaves R ~ the solve's variance; a not-tracking burst (|SDF| 0.26 m, the 08-23 case)
            // inflates it ~7x. The factor 2 is the episode's TWO ends: the residual is a difference of
            // two corrected headings, each with the solve's variance. Offline on that leg's episodes:
            // b_omega +0.00119 +- 0.00015 (informed) instead of +0.00001 +- 0.00050.
            // The POSITION R keeps its additive metres form (dimensionally consistent there); changing
            // it mid-arm would confound arm 7's k_v comparison.
```

Original line 544:

```cpp
            // ── ONE ESTIMATOR, NOT THREE ──────────────────────────────────────────────────────────
            // These used to be three independent scalar Kalman filters. Independence cannot separate
            // parameters that land on the SAME component of the correction and differ only in
            // covariate -- gyro scale from gyro bias (rotation vs elapsed time), or a mount yaw from
            // a sensor lever arm (distance vs rotation) -- and it is what made k_v oscillate around
            // 1.0 for a whole session, every turn cancelling what the straights taught. The joint
            // solve handles that by construction. The scalar path is REPLACED, not kept alongside:
            // two estimators that can disagree is the shape of bug this work spent a day chasing.
```

## `MotionCalibrator::reset_episode`

Original line 584:

```cpp
            // ★ th_since_corr_ is NOT reset here: it is the rotation since the last CORRECTION, a physical
            // quantity independent of episode boundaries. An episode closing on the falling edge (the
            // cycle after a correction) carries rotation that the NEXT correction's residual contains;
            // zeroing it lost that cycle (caught by motion_calib_lever_selftest A: 0.666 vs 0.996).
```

## `MotionCalibrator::th_since_corr_`

Original line 604:

```cpp
        /// Lever covariates (plan 2026-10-05 Task 1): rotation since the last correction, and the
        /// per-correction sums sin / (1 - cos) of it. See rc::calib::Episode::lever_s.
```


---

# Contradicting comments corrected (from commit `7da09da1`)

Line 172 (at `7da09da1`):

```cpp
        /// Multiplies forward (and lateral) wheel displacement.
```

Line 380 (at `7da09da1`):

```cpp
            // OFFER it -- do not assume it will be taken. The intake owns the admission policy and
            // the estimator; this class only BUILDS episodes from whatever the robot happened to do.
            // Source is Passive because this path is ordinary driving; a manoeuvre offers through the
            // same door with a different tag, which changes the reporting and nothing else.
```

