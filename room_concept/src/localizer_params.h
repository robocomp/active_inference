#pragma once
// Localiser parameter struct (rc::loc::Params, re-exported as RoomConcept::Params).

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "object_anchor_factor.h"
#include "image_edge_factor.h"
#include "se2_preintegration.h"
#include "motion_calibration.h"    // rc::calib::Config
#include "room_boxes_channel.h"   // rc::boxch::Params
#include "wall_map.h"             // wallmap::Params
#include "wall_segmenter.h"       // wallseg::Params

namespace rc::loc
{
    struct Params
    {
        float learning_rate_pos = 0.05f;  // Uniform LR for all pose DoF (x, y, θ)

        float wall_thickness = 0.1f;
        float wall_height = 2.4f;        // meters
        int max_lidar_points = 1000;      // Subsample for speed

        // ===== Sliding Window (RFE) =====
        // Paper: "Total-Time Active Inference" - Realized Free Energy over a past window
        // W=1 degenerates to the old single-step behaviour
        int rfe_window_size = 10;             // Number of past timesteps to retain
        int rfe_max_lidar_per_old_slot = 300;  // Subsample older slots to save compute
        float rfe_obs_sigma = 0.05f;           // σ_obs for SDF observation noise (m)
        float rfe_huber_delta = 0.15f;         // Huber threshold (m)

        // ===== Boundary Prior Quality Gate =====
        // When the previous frame's localization was poor (sdf_mse_prev > sigma_sdf),
        // the boundary prior anchors ADAM to a bad pose, preventing convergence.
        // This gate scales the boundary prior weight by:
        //   w = min(1, (sigma_sdf / sqrt(sdf_mse_prev))^2)
        // so a well-localised prior (sdf_mse ≈ 0) has full weight (w≈1),
        // and a bad prior (sdf_mse >> sigma_sdf) is suppressed (w→0).
        // Set to false to use fixed weight=1 (legacy behaviour).
        bool  rfe_boundary_quality_gate = true;

        // ===== Hierarchical precision on the boundary prior (HIERARCHICAL_PRECISION.md) =====
        // When enabled, boundary_weight is no longer min(1, σ_sdf²/sdf_mse_prev). Instead the boundary
        // precision scale π=exp(u_b) is INFERRED (Gamma/log-precision hyperprior) from the boundary
        // factor's own residual r_b, and a slow in-process hyper-state v (map_trust, Option A) predicts
        // u via g(v)=u0+g_gain·v. Default OFF ⇒ identical behaviour to the legacy quality gate.
        bool  hier_prec_boundary_enabled = false;
        float hier_prec_u0        = 0.0f;   // log-precision prior mean (exp(0)=1 → full prior)
        float hier_prec_sigma_u2  = 1.0f;   // how far r_b may pull u from g(v)
        float hier_prec_lr_u      = 0.1f;   // π-step size (fast, per-frame)
        float hier_prec_g_gain    = 1.0f;   // k in g(v)=u0+k·v (top-down map)
        float hier_prec_lr_v      = 0.02f;  // v-step size (slow hyper-state)
        float hier_prec_sigma_v2  = 1.0f;   // prior scale on the map_trust state v


        // ===== Far-point distance weighting =====
        // Far points have a longer lever arm for orientation correction and are
        // under-represented relative to their informational value (lidar point
        // density decreases with range).  When enabled, each point's SDF residual
        // is scaled by  w_i = dist_i / mean(dist)  before averaging, so distant
        // points contribute proportionally more to the gradient.
        // The normalisation keeps the total loss magnitude unchanged.
        bool  far_points_weight = false;       // enable distance-proportional weighting
        // w_i = (dist_i^α / mean(dist^α)), clamped to [far_points_min_weight, ∞), re-normalised.
        // α=1: linear (original); α=2: quadratic boost; α>2: aggressive emphasis on far points.
        // Normalisation preserves total loss magnitude regardless of α.
        float far_points_exponent   = 1.0f;  // α — exponent of the distance weight
        float far_points_min_weight = 0.1f;  // floor weight to avoid silencing near points

        // ===== Incidence-angle weighting =====
        // Grazing hits are more ambiguous against the nearest-face model, so reduce
        // their contribution using the cosine of the angle between the ray and the
        // closest wall normal. The sign of the normal is irrelevant because |dot| is used.
        bool  incidence_angle_weight = false;
        float incidence_angle_exponent = 1.0f;   // β — exponent of the incidence weight
        float incidence_angle_min_weight = 0.2f; // floor weight for grazing rays

        // GPU/CPU selection
        // Note: For small tensors (~200 points), CPU is faster due to GPU transfer overhead
        bool optimizer_timing_csv = true;   // lean per-update timing CSV (etc/optimizer_timing.csv)

        // ===== Prediction-based Early Exit =====
        // If predicted pose already has low SDF error, skip optimization entirely
        // This saves CPU when motion model is accurate (smooth motion)
        bool prediction_early_exit = true;
        float sigma_sdf = 0.15f;              // SDF observation noise (15cm)
        float prediction_trust_factor = 0.5f; // Base threshold = sigma_sdf * factor (~7.5cm)
        int min_tracking_steps = 20;          // Wait for system to stabilize before early exit

        // ===== Rotation-adaptive Early Exit =====
        // During rotation, a small theta error (e.g. 0.02 rad) produces large SDF displacements
        // at room scale (5m × 0.02 rad ≈ 10 cm).  The base threshold (7.5 cm) is too tight.
        // This coupling factor widens the trust threshold proportionally to the measured rotation:
        //   threshold = sigma_sdf * trust_factor + rotation_sdf_coupling * |delta_theta|
        // Set to 0 to disable (reverts to fixed threshold).
        float rotation_sdf_coupling = 0.5f;   // m/rad — extra SDF tolerance per radian of rotation

        // ===== Differential Test (A/B comparison) =====

        // ===== Velocity-Adaptive Gradient Weights =====
        // Adjust optimization emphasis based on current motion profile
        bool velocity_adaptive_weights = true;
        float linear_velocity_threshold = 0.05f;   // m/s - below this = "not moving linearly"
        float angular_velocity_threshold = 0.1f;  // rad/s - boost theta gradient when rotating;
                                                   // keep well below max robot rotation speed (~1 rad/s).
        float weight_boost_factor = 2.0f;          // Multiplier for emphasized parameters
        float weight_reduction_factor = 0.5f;      // Multiplier for de-emphasized parameters
        float weight_smoothing_alpha = 0.3f;       // EMA smoothing for weight transitions

        // ===== Dual-Prior Fusion (command + odometry) =====
        // Master switch for the command velocity channel as a motion prior. When false, the command
        // channel is still computed (advancing last_lidar_timestamp) and logged in cmd_* columns,
        // while prediction uses Measured / FallbackZero only. Default off because commanded velocity
        // reflects intent rather than wheel motion.
        bool use_command_velocity_prior = false;

        // ===== Prior covariance model =====
        // Process noise for commanded velocity prior (open-loop, less reliable)
        float cmd_noise_trans = 0.20f;   // Fractional position noise per meter of motion
        float cmd_noise_rot   = 0.18f;   // Fractional rotation noise per radian of commanded rotation
        float cmd_noise_base  = 0.05f;   // Base position noise even when stationary (m)
        float stationary_noise_damping = 0.7f;  // Multiplier applied to base noise when near-stationary

        // Process noise for measured odometry prior (encoder/IMU, more reliable)
        float odom_noise_trans = 0.08f;  // Fractional position noise per meter of motion
        float odom_noise_rot   = 0.04f;  // Fractional rotation noise per radian of rotation
        float odom_noise_base  = 0.01f;  // Base position noise even when stationary (m)
        float odom_noise_scale = 1.0f;   // Multiplier on all odom noise params (>1 simulates worse odometry)

        // ===== Encoder angular slip model =====
        // Fraction of rotation increment that slips: rot_var_extra = (encoder_rot_slip_k * |delta_theta|)^2.
        // Set to 0 to disable. Note: under webots-bridge angular speed comes from supervisor ground truth.
        float encoder_rot_slip_k = 0.15f;  // dimensionless: fraction of the rotation that slips

        // ===== Online Motion Model Learning =====
        // Continuously adapt noise parameters from post-optimisation residuals.
        // Uses three EMA estimators:
        //   • learned_slip_k       — replaces encoder_rot_slip_k (rot-slip model)
        //   • learned_odom_noise_trans — replaces odom_noise_trans (translational noise fraction)
        //   • odom_bias            — systematic odometry bias subtracted per step
        // All updates are gated on localization quality < boundary_hessian_quality_threshold.
                                                      // (more permissive than boundary_hessian_quality_threshold)

        int manual_reset_skip_frames = 5;      // Frames to skip optimization after manual pose set

        // ===== Relocalisation (reloc_search.h) =====
        // Rival-hypothesis belief (room_concept_reloc_rivals.cpp): tracker pose is H0; proposers add
        // rivals priced by their Bayes factor, novel scans update log-odds by likelihood ratio, and
        // +ln 19 swaps a rival in.
        float reloc_outlier_frac       = 0.30f;  // ε — clutter / through-door fraction ⚠ modelling constant
        float reloc_wall_offset_sigma  = 0.03f;  // m — per-wall common-mode error marginalised from mode Σ
        float reloc_body_clearance     = 0.30f;  // m — robot body radius; no pose closer to a wall
        int   reloc_max_points         = 150;    // wall-band subsample for the lattice
        int   reloc_max_modes          = 4;      // mixture budget
        float reloc_hazard             = 1e-3f;  // per-frame P(kidnap / silent loss) — a birth's kidnap prior AND α
        float reloc_track_s_median     = 0.034f; // m — prior median of s when tracking
        float reloc_track_log_sigma    = 0.30f;  // prior spread of ln s when tracking
        float reloc_lost_s_min         = 0.01f;  // m — support of the broad emission of the adoption verdict (log-uniform)
        float reloc_lost_s_max         = 5.0f;   // m
        bool        scan_tape_enabled = false;   // ScanTape.Enabled: record what the relocaliser sees (scan_tape.h)
        std::string scan_tape_path    = "etc/scan_tape_{ts}.bin";   // {ts} = start time, epoch s
        bool  reloc_enabled            = true;   // false = relocalisation never moves the pose (rival_swap, seed_validation)
        int orientation_search_max_samples = 100;      // Lidar subsample for orientation candidates

        // ===== Gauss-Newton / Levenberg-Marquardt (room_gn_solver.h) =====
        // Sole pose backend. When true, room optimises each object anchor's position as a private
        // variable (never written back to the graph; producer stays sole authority). Default off.
        bool  object_anchor_optimize_landmark = false;

        int   gn_max_iters    = 10;
        float gn_lambda_init  = 1e-3f;   // Levenberg damping relative to diag(H)
        float gn_step_tol     = 1e-5f;   // ‖δ‖∞ (m / rad) convergence test
        float gn_loss_rel_tol = 1e-4f;   // relative loss-improvement convergence test

        // ===== Covariance Numerics =====
        float eigenvalue_clamp_posterior = 1e-4f;      // Min eigenvalue for posterior precision
        float eigenvalue_clamp_boundary = 1e-3f;       // Min eigenvalue for boundary-prior Hessian
        float eigenvalue_clamp_boundary_max = 500.0f;  // Max eigenvalue — prevents over-confident prior from contaminated scans
        // ===== Boundary Prior Quality Gate (Solutions B & C) =====
        // Prevents the boundary prior from being poisoned by bad localization frames
        // (e.g. after a forced displacement or while an obstacle occludes the scan).
        //
        // Solution B — quality-gated Hessian:
        //   When the oldest slot's sdf_mse_final > boundary_hessian_quality_threshold,
        //   the boundary prior precision is computed from the motion factor alone (kinematic
        //   precision only) instead of the full H_obs + H_motion Hessian. This prevents a
        //   contaminated scan from generating a high-confidence prior at a wrong pose.
        //
        // Solution C — quality-gated mu update:
        //   When the oldest slot's sdf_mse_final > boundary_mu_quality_threshold, the
        //   boundary prior mu (the pose anchor) is NOT updated. The prior continues to point
        //   to the last known good pose instead of following the confused estimate.
        float boundary_hessian_quality_threshold = 0.08f; // m — above this: motion-only Hessian
        float boundary_mu_quality_threshold = 0.10f;      // m — above this: keep previous mu

        // ===== FEJ + Schur marginalization boundary prior (replaces Solutions B/C when ON) =====
        // Forms the exact Schur complement of the dropped slot over its Markov blanket (next slot
        // via the motion factor) with frozen linearization point (First-Estimates Jacobians) and
        // linear term g, avoiding non-FEJ information-gain ratchets in loss_boundary.
        bool  boundary_fej_schur = false;
        // Soft obs-quality weight w = 1/(1+(sdf_mse_final/σ_q)^2) on the dropped slot's Schur fold.
        float boundary_quality_sigma = 0.10f;             // m — σ_q for the soft obs-quality weight
        float covariance_regularization = 1e-4f;       // λ added to posterior precision diagonal
        // float covariance_det_min = 1e-10f;
        float condition_number_max = 1e6f;             // Max condition number for valid covariance

        // ===== Motion Model =====
        float lateral_noise_fraction = 0.3f;           // Lateral noise as fraction of forward noise
        float base_rotation_noise_fraction = 0.5f;     // Base rotation noise relative to base translation noise
        float stationary_motion_threshold = 0.001f;    // meters; below this = stationary for covariance
        float stationary_speed_threshold = 0.03f;      // m/s; below this = near-stationary for process noise
        // ZUPT gate for the gyro heading override in integrate_odometry_over_window(): below these
        // wheel-reported rates, dtheta stays on the wheel channel so a parked robot does not
        // integrate gyro random walk.
        bool  zupt_enabled       = true;
        float zupt_wheel_rot_eps = 0.002f;             // rad/s
        float zupt_wheel_lin_eps = 0.001f;             // m/s (adv, side)
        // Odometry delivery lag subtracted from wheel timestamps by pose_propagator.h (not used by
        // the motion prior window). Code default 32 ms; deployment toml may override to 0.
        float odom_lag_ms        = 32.f;               // ms, RoomConcept.OdomLagMs
        float rotation_position_coupling = 0.15f;      // meters of position uncertainty per radian of rotation
        float rotation_noise_base = 0.01f;             // Base rotation std when no commanded motion
        // Fallback diagonal for slot motion covariance, used only when no odometry prior is valid.
        float default_slot_motion_cov = 0.01f;

        // ===== Preintegrated motion covariance (see se2_preintegration.h) =====
        // Propagates covariance through each interval's samples (adding θ↔xy and x↔y cross terms
        // and transport across strided intervals) while keeping the midpoint-θ mean unchanged.
        // room_config.cpp derives odom/cmd Preint* densities from the legacy constants unless
        // explicitly overridden; defaults below are fallbacks when Params is built without the loader.
        /// Apply rest hypothesis as a factor on the state (mutually exclusive with per-sample form;
        /// see NoiseModel::zupt_as_factor).
        bool zupt_as_factor = false;
        /// One damped SDF gradient step on early-exit cycles (see try_prediction_early_exit).
        bool  sdf_polish_enabled = false;
        /// Apply rest hypothesis to the predicted increment at prior selection (acts on the mean).
        bool  zupt_on_prediction = false;
        float zupt_pred_v_max    = 1.0f;   ///< m/s   — width of the "moving" hypothesis, not a limit
        float zupt_pred_w_max    = 2.0f;
        /// Decide rest vs moving with RestMotionChannel (rest_density_learner.h); false uses the
        /// per-cycle mixture.
        bool  zupt_pred_learn_rest = false;
   ///< rad/s — the base's plausible range, not a clamp
        /// Where the calibration WINDOW (evidence, never parameters) is kept between runs.
        std::string calib_state_file = "etc/motion_calib_state.csv";
        bool motion_preintegration = false;
        /// Learn motion-noise component coefficients from localiser corrections (motion_noise_vc.h).
        /// Requires odom_preint_noise.motion_proportional. RoomConcept.MotionNoiseLearn / MotionNoiseMemory.
        bool   motion_noise_learn  = false;
        double motion_noise_memory = 20000.0;   ///< corrections remembered
        /// Measure scan-to-scan innovation each cycle and learn noise components (motion_noise_innov.h,
        /// logs to tmp/noise_innov/innov_<ts>.csv); feeds prediction only when motion_noise_learn is true.
        bool   motion_noise_innov  = true;
        /// Gauss-Newton iterations for scan-only pose z (scan_only_pose). RoomConcept.ScanOnlyIters.
        int    scan_only_iters     = 3;
        /// Learn slow pose-field bias without ground truth (pose_field_bias.h); pose_field_publish
        /// adds its covariance to the published pose covariance only (never the solver's).
        bool   pose_field_bias     = true;
        bool   pose_field_publish  = false;
        double pose_field_sigma0   = 0.02;
        rc::preint::NoiseModel odom_preint_noise{};  // measured-odometry channel
        // Command channel (floor kept looser than encoder because open-loop commands can be ignored).
        rc::preint::NoiseModel cmd_preint_noise{ .sigma_v_lat  = 0.224f,   // cmd_noise_base 0.05 / √0.05
                                                 .sigma_v_long = 0.224f,
                                                 .sigma_omega  = 0.0447f,
                                                 .scale_v      = 0.20f,    // cmd_noise_trans
                                                 .scale_omega  = 0.18f };  // cmd_noise_rot

        // ===== Strided RFE window =====
        // Admit a new window slot only after moving window_min_travel_m or turning window_min_turn_rad;
        // until then replace the newest slot in place and accumulate odometry delta + covariance across
        // skipped frames in stride_delta_accum_.
        bool  window_stride_enabled  = false;
        float window_min_travel_m    = 0.10f;   // admit a new slot after this much travel...
        float window_min_turn_rad    = 0.15f;   // ...or this much turn, whichever comes first

        // ===== Innovation-based adaptive covariance =====
        // Floors published covariance at max(laplace_ii, EMA[innovation_i^2]) so published sigma
        // cannot claim more precision than observed optimiser innovations demonstrate.
        // Online motion-model learning (see motion_calibration.h).
        rc::calib::Config motion_calib{};

        // Add within-segment double-integrated accelerometer delta to zero-order-hold wheel
        // displacement (bounded to one segment, never chained, so accelerometer bias cannot drift).
        bool imu_linear_injection = false;
        // Heading fusion: true combines wheel and gyro factors by precision (each with its own
        // calibration); false uses the binary gyro-vs-wheel switch.
        bool heading_fusion = false;
        // Learn wheel heading-noise density d_w^2 = c0 + c1|v| + c2|omega| from wheel-minus-gyro
        // disagreement anchored on gyro density (wheel_noise_learner.h).
        bool heading_noise_learning = false;
        // Convert per-sample wheel velocity variance (robot_current_speed_variance) to preintegration
        // density sigma = sqrt(var * dt) and add in quadrature to odom_preint_noise (can only loosen
        // the prior, never replace model noise constants). Default off.
        bool odom_variance_injection = false;

        /// Compare published sigma against the window normal equations (writes etc/hessian_check.csv
        /// on optimised frames).
        bool  hessian_check = true;
        /// Take the published covariance from the GN solver's own normal equations (the newest
        /// pose's Schur-complemented marginal) instead of a double-backward autograd Hessian folded
        /// into a recursion.
        /// GN only; with any other optimizer the old path runs regardless.
        bool  covariance_from_solver = true;
        bool  adaptive_cov_enabled = false;
        float adaptive_cov_lambda  = 0.02f;   // EMA rate for innovation second moment (~50-frame memory)

        // ===== Velocity-Adaptive =====
        float combined_motion_weight = 1.2f;           // Weight when both translating and rotating

        // ===== Corner Detection =====
        bool  enable_corner_tracking = true;      // Master switch for corner factors in Adam loss
        bool  sdf_current_slot_only = false;           // If true, SDF obs evaluated only for the newest slot;
                                                       // older slots contribute via motion + corner factors only.
        float corner_obs_sigma = 0.04f;                // Corner measurement noise (meters)
        int   min_tracking_steps_for_corners = 5;      // Require this many tracking steps before adding corner factors
        int   corner_max_slots = 5;                    // Only apply corner factors to the newest N slots
        float corner_huber_delta = 0.3f;               // (legacy, unused) old isotropic Huber in meters
        // Graded anisotropic corner factor: loss = 0.5·gain·huber(m)·rᵀΛ_det r,  m = sqrt(gain·rᵀΛ_det r).
        float corner_precision_gain = 1.0f;            // global scale on corner precision vs the SDF term
        float corner_huber_sigma    = 3.0f;            // Huber saturation in WHITENED (σ) units, not meters
        // CornerDetector geometry/grading (applied to corner_detector_.params() at model init).
        float corner_wall_band      = 0.35f;           // perpendicular gather band (m) — MUST exceed model misfit
        float corner_base_sigma     = 0.04f;           // detection noise floor σ0 (m) per wall
        float corner_orient_tau_deg = 20.0f;           // smooth orientation-trust scale (deg)
        // Exclusion ("two corners cannot occupy the same physical space"): coincident detections are
        // fused when their separation is inside a χ²₂ region of their OWN combined covariance.
        float corner_merge_chi2 = 5.991f;              // χ²₂ @95%; 0 disables the exclusion test
        float corner_merge_prior_sigma = 0.0f;         // m; 0 ⇒ use the detector's search_radius
        // Landmark admissibility in units of the detector's map_sigma — a vertex whose shorter adjacent
        // wall is below this is not a feature the traced layout can assert, so it never becomes a point
        // landmark (it stays in the polygon and in the SDF). 0 disables. See CornerDetector::Params.
        float corner_min_wall_map_sigmas = 3.0f;
        // Landmark retirement by observed information — a corner whose weakest-axis σ never gets below
        // this many map_sigmas is one the robot cannot measure here, whatever the layout claims. Leaky,
        // so it recovers by itself. 0 disables. See CornerDetector::Params::min_yield_map_sigmas.
        float corner_min_yield_map_sigmas = 5.0f;
        float corner_yield_leak           = 0.02f;   // per matched frame (~2.5 s at 20 Hz)
        float corner_yield_release_factor = 2.0f;    // hysteresis: release above this × the retire bar
        int   corner_yield_warmup         = 10;      // MATCHED frames tolerated before retiring — an
                                                     // evidence budget in "uninformative votes", not a
                                                     // time delay. Keep small; see CornerDetector.
        // Per-model-corner attribution CSV (etc/corner_stats.csv), rewritten periodically: which
        // vertices actually earn their keep as landmarks vs cost work and return nothing.
        bool  corner_stats_csv = true;
        // Corner-consistency gate on the prediction early-exit. Without it, the early-exit validates the
        // predicted pose on SDF ALONE — and a rot180-flipped pose is SDF-ambiguous, so a flip slips through
        // while the corners (which DO disagree) are bypassed. When on, a predicted pose whose worst corner
        // whitened residual m=√(rᵀΛ_det r) exceeds corner_early_exit_sigma is rejected → Adam runs and the
        // corner factor pulls it back. Flag-gated (A/B) — the anchor early-exit gate destabilized before,
        // but corners are re-detected per-frame + graded, so a bad detection can't force a bad correction.
        bool  corner_early_exit_check = false;         // OFF by default — flip on to A/B
        float corner_early_exit_sigma = 4.0f;          // per-corner whitened-residual (σ) disagreement tolerance
        // CONSENSUS, not worst-case: a lone mismatched corner (a flaky notch detection / one misassociation)
        // must NOT force a full optimization when the others corroborate the prediction. Reject the
        // early-exit only when at least this many corners disagree (m>σ). A true rot180 flip trips ALL
        // corners, so consensus still catches it; a single outlier is outvoted.
        int   corner_early_exit_min_bad = 2;           // # of disagreeing corners required to force Adam

        // ===== Object anchors (validated modelled objects as SE(2) pose landmarks) =====
        // As the room fills with confidently-localised objects (tables, …) their poses
        // become interior factors that tighten the robot↔room link.  Precision-weighted by
        // each object's own belief covariance — no threshold (see object_anchor_source.h).
        ObjectAnchorFactor::Params object_anchor;      // .enable defaults false (OFF)

        // RGB edge alignment: structural contours (wall-wall corners, floor-wall junction) against
        // the image gradient. OFF by default at three levels — see room_config.h. The precision is
        // DERIVED (Cramer-Rao from the measured gradient profile) and the shared-nuisance cap is
        // physical, so there is deliberately no weight knob here either.
        ImageEdgeFactor::Params image_edge;            // .enable / .drive default false (OFF)
        int         image_edge_max_slots = 1;          // newest slot only, like corners
        bool        image_edge_shadow    = false;      // evaluate + log, do NOT move the pose
        std::string image_edge_csv       = "etc/image_edge.csv";
        int   object_anchor_max_slots = 3;             // Only apply object factors to the newest N slots
        float object_anchor_early_exit_sigma = 2.0f;   // prediction early-exit gate: whitened anchor-residual
                                                       // σ-cutoff above which the optimizer is forced to run

        // ===== Wall-SLAM: estimate the room layout instead of loading it (RoomShape.MapMode) =====
        // Given: load static SVG layout. Estimate: walls are landmarks (wall_map.h) replacing the
        // SDF factor; first pose is origin until the polygon closes and re-anchors to bbox centre.
        // Ltsm: given layout recalled from ltsm at startup; nothing is localised until it arrives.
        enum class MapMode { Given, Estimate, Ltsm };
        MapMode map_mode = MapMode::Given;
        wallseg::Params wall_seg;              // segmenter: sensor σ, χ² levels, RANSAC budget
        /// The box layout sidecar. Off by default; see room_boxes_channel.h for why it is a
        /// sidecar and not a replacement.
        rc::boxch::Params box;
        wallmap::Params wall_map;              // association, birth, Manhattan prior, publish bar
        float wall_gauge_sigma_xy = 1e-3f;     // m — first-pose gauge fix (a gauge, not a model term)
        // RoomShape.RecordWallInput — read-only diagnostic recorder (default off); writes per-frame
        // wall-step inputs to tmp/wall_input_<unix_ms>.bin for offline replay.
        bool  record_wall_input = false;
        /// RoomShape.PlainSlam: while searching, pose comes from scan-to-occupancy SLAM (scan_slam.h)
        /// rather than the provisional layout; wall_map observes at that pose without feeding it.
        bool  plain_slam = false;
        float wall_gauge_sigma_theta = 1e-3f;  // rad
        int   wall_max_slots = 0;              // wall factors on the newest N slots (0 ⇒ every slot)


        // ===== Debug Logging =====
        bool debug_log_enabled = false;      // Write per-frame CSV to tmp/sdf_localizer/log.csv

        // ===== Rerun streaming =====
        bool rerun_enabled = false;
        std::string rerun_host = "127.0.0.1";
        int rerun_port = 9877;
        int rerun_sdf_every_n = 20;
        int rerun_sdf_resolution = 150;
        int rerun_max_queue = 30;
    };
} // namespace rc::loc
