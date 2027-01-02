/*
 * door_config.h
 *
 * Plain-data configuration for the door_concept agent, plus a loader that fills
 * it from a RoboComp ConfigLoader. Kept separate from SpecificWorker so a new
 * concept agent can copy this file and edit only the keys it needs (mirrors
 * bottle_concept/bottle_config.h).
 */

#pragma once

#include <string>

class ConfigLoader;   // RoboComp config façade (defined in genericworker.h)

namespace rc {

// Half-width of the depth band about a door's plane inside which a polygon edge counts as the door's OWN wall
// (door_wall_edges, called with DoorBelief::FieldNuisance depth_lo/hi = -/+0.20 m; door_card_test pins the two equal).
// Read by the perception card's level-1 settings.
inline constexpr float kDoorOwnWallPlaneM = 0.20f;


// ─── the three PRAGMATIC door affordances: approach / open / cross ────────────────────────────────
// The tunables, all PHYSICAL: a body width, a reach, two stand-offs, plus the OFFER POLICY (the one
// decision boundary, stated as the probability it actually is, with a Schmitt band). The model that
// turns these into preconditions is door_pragmatics.h; read its header before changing any of them.
struct DoorPragmaticCfg
{
    bool  enabled              = true;
    // Far edge of the actuation band from the aperture plane (m). The near edge is derived from
    // this door's width (leaf swept arc) and the robot's body width (safe_standoff).
    float actuation_reach_m    = 2.00f;
    float cross_standoff_m     = 1.20f;  // how far PAST the aperture the cross target sits
    // Cross target depth past the aperture plane on the axis (m): > 0 places the target at this
    // distance; <= 0 uses max(cross_standoff_m, leaf swept radius) (door_approach_pose.h).
    // The controller slides the target outward along the axis (never sideways) if the leaf occupies it.
    float cross_target_m       = 0.0f;
    float cross_clearance_m    = 0.80f;  // distance past the aperture plane that counts as fully through
    // ★A MEASUREMENT OF THE ROBOT, not a tuning knob — and the one direction in which a doorway closes.
    // Shadow's lateral half-width measured off the robocomp meshes is 0.2938 m per side (0.588 m across);
    // the hull compiled into rc::RobotFootprint::shadow() is 22.2 mm NARROWER per side than the mesh it
    // claims to come from, and on P3Bot it is a different body altogether. So this belongs in a
    // [Platform.<robot>] overlay per the fleet config convention, NOT in a shared default.
    // See common/robot_footprint/mesh_hull.h and ROBOT_GEOMETRY.md.
    // ⚠The default below is Shadow's and is WRONG for any other base.
    float robot_passage_width_m = 0.60f;
    float passage_margin_m      = 0.10f; // clearance demanded on top of the body width
    // Pose-uncertainty floor for door_reach_prob. Used when the pose-chain covariance is unavailable
    // (RtCovAddChain off, or no mask fitted yet): a probability computed with σ == 0 would be a step
    // function, i.e. exactly the distance threshold this design exists to avoid.
    float pose_sigma_floor_m    = 0.10f;
    // ★CLEARANCE FOR THE LEAF'S OWN SWEPT ARC — a SAFETY quantity, not a preference.
    // A leaf hinged on a vertical aperture edge sweeps a circle of radius equal to its own width, so at
    // 90 degrees it reaches a full `w` out from the wall plane. If it opens TOWARD the robot, anything
    // standing closer than that is inside the arc and gets struck by the door it just asked to be opened.
    // ★AND WE DO NOT KNOW WHICH WAY IT OPENS. `LeafState::swing` is never fitted — door_fitter.cpp sets
    // it once from config and it stays there — so "it opens away from me" is an assumption with nothing
    // behind it. The only safe reading of an unestimated direction is that it could come at us.
    // Hence the minimum stand-off is DERIVED, not configured: aperture width + half the robot's body +
    // this margin. Configuring it as a distance would be silently wrong the first time a wider door
    // appeared; deriving it cannot be.
    float swing_clearance_m     = 0.20f;
    // Provider's leaf swing rate (rad/s), used to predict leaf angle (rate * elapsed) during
    // actuation. If faster than the real hinge, the agent believes the door is open while it is
    // still swinging.
    // ⚠ MUST MATCH webots-bridge [DoorControl] SwingRate (not currently advertised in DoorControl.idsl).
    float actuation_swing_rate = 0.5f;   // rad/s; 90 deg in ~3.1 s
    // Target leaf angle for an OPEN request (rad; request apertureHint and anticipated swing end).
    // ⚠ DoorModel.PhiMaxRad (leaf estimator range) must be >= this.
    float actuation_open_rad = 2.0943951f;
    // Prior width of the leaf-angle belief when estimate_phi() has no fresh mask to refill phi_curve:
    // P(passable) is marginalised over N(phi_est, this). Setting 0 disables this fallback so open/cross
    // appear only while the door is actively segmented. Published via door_open_prob_from_curve.
    float phi_sigma_rad         = 0.25f;

    // ── VALUE: policy placeholders ranked by consumers (deliberately low until a mission layer writes them) ──
    // ⚠ Hazard for any future replacement using ltsm_agent passage history (Beta posterior): do NOT
    // price from the posterior mean alone, or bad luck stops claims and starves the estimator of new
    // evidence forever. Include an epistemic/uncertainty term (or volatility forgetting on float α, β)
    // so uncertain doorways remain worth trying.
    // Units: NATS, on the same scale as the epistemic look gain (controller_door_passage.h).
    // value_approach = 1 nat is a FLAGGED unit choice (~1 nat of info about the door ≈ one approach).
    float value_approach = 1.0f;
    float value_open     = 0.3f;
    float value_cross    = 0.3f;

    float approach_timeout_s = 60.0f;
    // Decay time constant τ (s) for hand-back evidence that a standpoint is blocked (door_approach_pose.h).
    float approach_refusal_memory_s = 60.0f;
    float open_timeout_s     = 12.0f;   // provider latency + swing time, not a navigation budget
    float cross_timeout_s    = 40.0f;

    // Offer policy (rc::pragmatic::PragmaticAffordance::Policy): offer above `offer_prob`, withdraw below
    // `withdraw_prob`, and only after the decision has held `stable_cycles` MEASURED cycles.
    float offer_prob     = 0.60f;
    float withdraw_prob  = 0.35f;
    int   stable_cycles  = 3;

    // ── THE `transitable` SELF-EDGE: door --[transitable]--> door ────────────────────────────────
    // Asserted on the door's own node exactly while this agent believes the robot can get through it,
    // so a consumer can ask the GRAPH rather than re-deriving passability from geometry it would have to
    // fetch, transform and interpret for itself.
    //
    // ★"transitable", NOT "open", AND THE DISTINCTION IS REAL RATHER THAN COSMETIC. The belief behind
    // this edge is `door_open_prob` = P(clear span >= the ROBOT'S passage width), so it does not say the
    // leaf has moved — it says THIS BODY FITS. A door ajar by 20 cm is open and not transitable, and a
    // wide doorway may be transitable for this robot and not for a larger one. Naming the edge after the
    // quantity actually computed stops a consumer reading it as a statement about the door's mechanism.
    // (It is also already a registered cortex edge type, so this needs no reinstall.)
    //
    // ★SAME DECISION SHAPE AS EVERY OTHER BOUNDARY IN THIS AGENT: a Bayesian decision on a probability
    // with a Schmitt band and a debounce in MEASURED cycles — never a bare threshold on phi. Separate
    // keys from the affordance offer band above because this is a different act: an affordance is an
    // offer this agent makes, while this edge is a public ASSERTION ABOUT THE WORLD that other agents
    // may route on, and the two do not have to become confident at the same rate.
    float transitable_prob     = 0.60f;   // assert once P(passable) rises above this …
    float not_transitable_prob = 0.35f;   // … and retract once it falls below THIS (must be < the above)
    int   transitable_stable_cycles = 3;  // … and only after the decision has held this many MEASURED cycles

    // ★MAY THIS AGENT ASK A PROVIDER TO MOVE A DOOR WITHOUT A HUMAN? The `open` affordance's whole point
    // is that it can, and the consumer's claim is the trigger. Left as a switch because the request is an
    // act in the world with a real cost when the provider is a PERSON (DoorActuator::Caps::requires_human).
    bool  autonomous_actuation = true;
    // Fallback provider door id, used only when no provider world frame resolves (otherwise the
    // nearest advertised door to our aperture in the provider's world frame is selected).
    std::string actuation_provider_id;
    // Per-provider-door travel limits, "DOOR_0:90,DOOR_2:110" (degrees), when a wall behind a leaf
    // stops it short of actuation_open_rad. Empty = no limits.
    std::string actuation_open_limits_deg;
    // Max distance (m, provider world frame) between our door and the nearest advertised door for the
    // match to be accepted. ⚠A deliberate gate on an ACT (a door swings), not on a belief: "none of
    // these" must be a possible answer. Set by geometry: advertised doors are >= 2.5 m apart; a correct
    // match is off by localisation (cm) + aperture fit + provider origin vs doorway centre (~0.1-0.3 m).
    float actuation_match_max_m = 1.0f;
};

struct DoorConfig
{
    // Agent convergence
    float state_eps         = 0.04f;   // Σ|Δstate| threshold between cycles for convergence (m+rad)
    int   K_stable          = 30;
    int   detection_alive_max_frames = 40; // cycles without a fresh door mask before detection_alive=false
    float obs_distance      = 1.8f;    // d_obs for epistemic planner
    float min_standoff_m    = 1.8f;    // min stand-off floor for epistemic viewpoints (YOLO misses too-close doors)
    int   epistemic_cooldown_cycles = 200;    // min cycles withdrawn after satisfaction
    int   door_log_period_frames = 30;

    // Primary-input (masks) stream gate: no NEW masks frame for this many ms while Operating ⇒ demote
    // out of Operating rather than integrate stale evidence. 0 disables the gate. Mirrors table_concept.
    int   masks_stall_timeout_ms  = 3000;
    int   support_bank_max_points = 4000;
    float support_bank_quantization_m = 0.02f;
    float support_select_radius_margin_m = 0.50f;
    float support_select_height_margin_m = 0.25f;

    // DoorModel geometry / mask split: on-surface membership for the candidate/residual split in
    // DoorFitter::observe (a mask point within sdf_threshold_for_storage of the compound SDF is a candidate).
    float sigma_obs         = 0.05f;
    float sdf_threshold_for_storage = 0.08f;

    // ── AI2 belief (mirrors table_concept [TableModel].AI2*): recursive-Laplace full-covariance filter ──
    float ai2_sigma_base_m       = 0.03f;
    // ── Detector envelope (common/detectability) — YOLO inverse model ─────────────────────────────
    // Shared by the epistemic planner (stand-off argmax) and removal channel (absence weighting).
    // Defaults are generic priors; fit per object class in etc/config.toml via fit_envelope.
    float detect_min_fill        = 0.10f;
    float detect_max_fill        = 0.60f;
    float detect_soft            = 0.06f;
    float ai2_clutter_frac       = 0.10f;
    float ai2_clutter_scale_m    = 0.12f;
    float ai2_clutter_structure_gain = 1.0f;  // density-aware clutter: shrink clutter prior for coplanar points (0 = flat)
    float ai2_prior_size_std     = 0.15f;
    // Process noise Q is inferred from the class permanence prior in door.concept.toml [prior.permanence]:
    float door_move_rate_per_day = 5.5e-5f;   // moves per day (= DoorBeliefParams default; manifest overrides)
    float door_move_scale_m      = 0.5f;      // move step σ along the wall (m)
    std::string door_permanence_source;       // manifest source tag (empty = compiled-in defaults)
    // Predict period T0 (s) used to age Σ every unseen cycle under the inferred Q. Must be > 0
    // (<= 0 is refused at config load in door_config.cpp).
    float volatility_period_s    = 0.1f;
    float ai2_floor_z            = 0.0f;     // room-frame floor; cz pinned here (Tier-1: removes cz gauge freedom)
    float ai2_floor_std          = 0.03f;    // floor-height uncertainty (m) → common-mode z
    float ai2_seat_anchor_std    = 0.04f;    // seat-layer height anchor obs noise (m); 0 → off. Fixes seat_h gauge runaway
    float ai2_seat_anchor_band   = 0.12f;    // seat-layer mean-shift bandwidth (m) = seat vertical scale
    float ai2_seat_extent_std    = 0.02f;    // seat-layer footprint (seat_w/seat_d) span anchor obs noise (m); 0 → off. Fixes seat_d collapse
    float ai2_common_mode_pos_std  = 0.03f;
    float ai2_common_mode_size_std = 0.35f;   // per-frame SHARED size (w,h) error → caps how far one mask moves them (anti width-drift)
    float ai2_common_mode_yaw_std  = 0.03f;
    float ai2_range_noise_lat_per_m = 0.02f;   // static range → R + position common-mode (m per m)
    float ai2_range_noise_yaw_per_m = 0.03f;   // static range → yaw common-mode (rad per m)
    // Ego-motion common-mode: route a moving frame's shared mask smear into frame.chain_cov_*
    // (not per-point R, which averages shared error away) so moving frames confirm rather than
    // shift the mean. Continuous (0 at stillness); std growth per m/s of motion_dotd (0 disables).
    // Door is pose-only N=3 [cx,cy,yaw] → no size gain.
    float motion_cm_pos_gain = 0.30f;   // position (cx,cy) shared-error std per m/s
    float motion_cm_yaw_gain = 0.50f;   // yaw shared-error std (rad) per m/s
    // Continuous-precision motion attenuation: authority to move the mean falls smoothly with
    // motion * off-axis-position (combining motion_dotd and ego-speed; centroid radius^2).
    // Enters per-frame common-mode and existence reliability weight.
    float ai2_ang_lever_m   = 2.0f;    // rad/s → m/s lever for ego-motion tangential speed
    float ai2_periph_ref    = 0.50f;   // focal-norm centroid radius where periphery penalty saturates (~tan 27°)
    float ai2_motion_ref_mps = 0.60f;  // motion speed (m/s) where a fully-peripheral frame becomes unreliable
    // A/B fallback: hard gate (predict-only when moving and off-centre). Default off; still_*/
    // moving_update_center_radius apply only when this is true.
    bool  ai2_motion_confirm_only = false;
    float ai2_still_lin_mps       = 0.05f;  // (hard gate) camera linear speed (m/s) below which robot counts as "still"
    float ai2_still_ang_radps     = 0.10f;  // (hard gate) camera angular speed (rad/s) below which robot counts as "still"
    float ai2_still_dotd          = 0.05f;  // (hard gate) per-mask ego-motion corruption speed (m/s) still-level
    float ai2_moving_update_center_radius = 0.35f;  // (hard gate) mask centroid radius below which a moving update is allowed
    // ⚠ DEAD KEY: loaded by door_config.cpp but unread. A door has no free yaw DOF (state is [s,w,h]
    // on the wall), and DoorFitter::door_view_obliquity() is diagnostic-only. Wire it before tuning.
    float ai2_obliquity_yaw_gain = 0.05f;
    // Ego-motion reliability of the discrete orientation vote: w = 1/(1+(dotd/ref)²).
    float ai2_orientation_motion_ref = 0.50f;
    // FE-surprise attention baseline (TABLE.md §9): asymmetric EMA (down fast = consolidate a better fit; up
    // slow = a sustained rise, the door moved, stays surprising) + a smoothed positive gap = the surprise.
    float ai2_fe_baseline_adapt_down = 0.05f;
    float ai2_fe_baseline_adapt_up   = 0.005f;
    float ai2_fe_surprise_smooth     = 0.10f;
    float ai2_trunc_gate_frac    = 0.10f;
    // Bpearl LiDAR precision for the leaf-angle branch: 0 leaves the ingestor dormant (no DDS
    // participant); > 0 weights bpearl rays in the leaf free energy.
    float lidar_bpearl_precision = 1.0f;

    // Leaf-tracker diagnostic CSV logs (sampled every phi_debug_every_n cycles; 0 disables both):
    //   phi_curve  : one row per hypothesis with per-channel values and final weight
    //   phi_points : one row per cycle with selected cloud geometry relative to the wall plane
    std::string phi_curve_csv_path  = "etc/door_phi_curve.csv";
    std::string phi_points_csv_path = "etc/door_phi_points.csv";
    int         phi_debug_every_n   = 5;    // 0 disables both
    float phi_max_rad            = 2.0944f;   // 120 deg — max representable leaf opening angle
    // Angular resolution of the phi hypothesis grid; step count is derived from phi_max_rad / this
    // so widening the range does not coarsen the grid.
    float phi_step_rad           = 0.0873f;   // 5 deg
    int   ai2_gn_iters           = 4;
    float ai2_extent_std         = 0.05f;   // extent-observation noise (m) for the coverage/extent likelihood
    std::string ai2_csv_path     = "";
    // Detector truth table (rc::probe, common/detect_probe/detect_probe.h): one row per cycle per
    // live door recording robot pose, door projection, and detector output. Default on.
    std::string detect_probe_csv_path = "etc/detect_probe.csv";

    // RGB contour check: score the projected silhouette against image edges (common/contour_edge),
    // independent of semantic classifiers.
    bool  rgb_contour_check = true;

    // ZED depth half of the contour channel: checks whether a surface exists at the predicted depth
    // with receding space behind its boundary (disabling makes removal rely on mask absence alone).
    // Separately switchable because a systematic ZED depth offset produces false removal votes.
    bool  contour_depth_check = true;

    // Doorway-frame existence channel (door_frame_evidence.h): scores the static jambs and lintel
    // against RGB and relative depth (keeping an open door alive even when the leaf swings out of view).
    bool  frame_contour_check = true;
    // Relative depth half (wall side vs hole side, immune to common-mode ZED bias); read by the
    // existence ledger's leaf-depth channel (core/frame_depth_model.h).
    bool  frame_depth_check = true;
    // Width of the doorway casing boards (m); depth sampling reads the hole side past this width
    // because the casing stands proud of the wall.
    float frame_casing_m = 0.06f;

    // RoboCompDoorControl provider endpoint (empty disables actuation).
    // ⚠ Must match webots-bridge etc/config.toml (port 10017).
    std::string door_control_endpoint = "doorcontrol:tcp -h localhost -p 10017";

    // Upload the door pose covariance onto the room→door RT edge (rt_covariance_att, 6×6 SE3), built
    // from the belief's full Σ over [cx,cy,cz,yaw,...]: x←cx, y←cy, z←cz, yaw←ψ; roll/pitch are
    // unobservable (large). rt_cov_scale calibrates the raw variance toward NEES≈1.
    bool  rt_cov_upload = true;
    float rt_cov_scale  = 1.0f;
    bool  rt_cov_add_chain = true;   // add localization/chain covariance J·Σ_chain·Jᵀ to published RT cov
    // Interaction-anchor diagnostic recorders (both default off; flushed every kAnchorRecordFlushEvery
    // records and at close): binary frames for tests/replay_anchor_frames (~17 KB/frame, <= 200 MB)
    // and per-cycle CSV log.
    bool  anchor_frame_record = false;
    bool  anchor_log = false;
    // DecisionLog: etc/door_decisions.bin ("DDEC" v1, decision_log.h) — reference log for DoorCore replay. Default off.
    bool  decision_log = false;
    // RecordInputs: write each compute() cycle's DoorCycleInput ("DCIN" v1, core/door_cycle_io.h) to
    // record_inputs_path (rotated per run; stops at record_max_mb). Default off.
    bool  record_inputs = false;
    std::string record_inputs_path = "etc/door_inputs.bin";
    int   record_max_mb = 12000;

    // ── Multi-instance birth/associate/death tracker (shared rc::InstanceTracker) ──────────────────
    // "door" masks are associated to instances by a covariance-gated 1-to-1 (cov from the belief Σ),
    // a persistently-unexplained mask spawns a new door, and (if death_enabled) an unobserved instance
    // is retired. Doors are persistent furniture: death OFF by default; birth_min_sep wide.
    float tracker_gate_mahalanobis = 9.0f;    // χ²₂ gate (~3σ) for a mask↔instance match once it has a cov
    float tracker_gate_fallback_m  = 0.40f;   // metric XY gate (m) before an instance has a usable covariance
    float tracker_detection_noise_m = 0.20f;  // R in the association innovation cov S=P+R²I (≥ centroid-vs-fit offset)
    float ricoh_plane_std_m = 0.10f, ricoh_decorrelation_s = 5.0f, ricoh_forget_s = 120.0f;   // ricoh birth bank (ricoh_door_birth.h)
    // Generative-model probabilities for an open leaf and crossing evidence (door_leaf_visibility.h).
    float ricoh_open_detect_rel = 0.02f;      // Ricoh.OpenDetectRel — ricoh detection rate of an open leaf relative to a shut one
    float ricoh_birth_p_open    = 0.20f;      // Birth.RicohOpenPrior — prior P(ricoh door slice is an open leaf off the wall); 0 = wall-agreement only
    float exist_cross_passable_prior = 0.5f;  // Existence.CrossPassablePrior — P(a doorway is passable) before crossing
    float exist_cross_leak      = 0.05f;      // Existence.CrossLeak — P(localisation error alone reports the body through a wall)
    float tracker_birth_min_sep_m  = 0.70f;   // a birth must be ≥ this (m) from every existing door (anti-dup)
    float tracker_merge_overlap    = 0.20f;   // merge two instances whose footprints overlap ≥ this
                                              // fraction of the smaller, keeping the more-observed. 0 disables.
    // ── Existence belief (shared rc::exist log-odds channel) ───────────────────────────────────────
    // View-ledger pixel-level silhouette evidence: occupancy confirms, absence removes, occlusion
    // and out-of-frustum hold. Detectability is measured from the projection itself.
    bool  exist_enabled            = true;   // Existence.Enabled — use the log-odds belief
    bool  exist_one_currency       = false;   // Existence.OneCurrency — (under OneModel) express every mask cause as a density in the same two quantities
    bool  names_from_ltsm          = true;    // Identity.NamesFromLtsm — door names' counter + change hazard come from ltsm (no door is named before they arrive); false = counter from live names only
    float exist_mask_seg_sigma_px  = 4.0f;    // Existence.MaskSegSigmaPx — mask edge segmentation sd (px); PROVISIONAL, to be measured live
    float exist_mask_fragment_prob = 0.5f;    // Existence.MaskFragmentProb — P(door mask covers only part of it); PROVISIONAL, to be measured live
    bool  exist_object_confusion   = false;   // Existence.ObjectConfusion — explain a door mask on a modelled object via p(door label | class) (object_confusion.h)
    // Existence.PassageEpsImmovable / PassageEpsMovable — passage occupancy (object_confusion.h):
    // P(a real door is blocked by a solid of this kind in its passage). 1 = no constraint (term is 0);
    // deployment config sets immovable panel fronts (e.g. 0.02) vs movable objects (1.0).
    float exist_passage_eps_immovable = 1.0f;
    float exist_passage_eps_movable   = 1.0f;
    bool  exist_view_rate_model    = true;   // Existence.ViewRateModel — one detection rate per view + look-alike likelihood (view_ledger.h)
    bool  exist_one_model          = false;   // Existence.OneModel — unified one-model door decision path
    float exist_typical_w_m = 0.85f, exist_typical_w_std = 0.12f;   // Existence.TypicalWidthM/Std — typical-door size prior for existence only (one-model)
    float exist_typical_h_m = 2.05f, exist_typical_h_std = 0.06f;   // Existence.TypicalHeightM/Std
    float exist_lookalike_prob     =  0.002f; // Existence.LookalikeProb — pi_K, per-wall prior of a door-shaped non-door; ⚑sensor-model constant, learn offline
    float exist_actuation_llr      =  3.0f;  // Existence.ActuationLlr — log-odds of "it changed state when commanded"
    float exist_occlusion_margin_m = 0.30f;  // Existence.OcclusionMarginM — an occluder must be ≥ this much closer to count
    // Wall-band pose prior (door_room_band.h): a door lies in the wall band between the room
    // polygon (room-side face) and far face T beyond it. Static log-prior -0.5*(dist/σ)^2 (0 on the
    // band, replaced each cycle, never summed); leaf samples past the room-side face attenuate P(detect).
    float exist_wall_thickness_m   = 0.20f;  // Existence.WallThicknessM — T, room-side face → far face (m)
    float exist_boundary_sigma_m   = 0.10f;  // Existence.BoundarySigmaM — σ of door registration ⊕ polygon face (m)
    bool  exist_geometry_may_refute = false; // Existence.GeometryMayRefute — geometry channel may only raise L when false
    float exist_max_room_s         = 300.0f; // Existence.MaxRoomS — mirrors controller ExploreTour.MaxRoomS (s); C_delete(route) = C_delete(ordinary) + this
    float exist_look_speed_mps     = 0.50f;  // Existence.LookSpeedMps — mirrors controller nominal advance speed; look travel time = straight line / this
    float exist_look_dwell_s       = 3.0f;   // Existence.LookDwellS — mirrors controller post-arrival dwell (s)
    // ── Openable door: APERTURE / LEAF decomposition (M0 = structure only) ─────────────────────────
    // A door is an APERTURE (a static hole in a wall) plus a LEAF (a rigid panel hinged on one of its
    // vertical edges) — see door_geometry.h. M0 introduces the decomposition with phi PINNED at 0, so the
    // leaf is flush in the aperture and behaviour is unchanged; phi becomes a fitted DOF in M1 and the
    // hinge side / swing direction become discrete hypotheses in M2. This flag does NOT enable estimation:
    // with it ON, phi is a CONSTANT read from PhiInitRad — a structural smoke test (open the door in the
    // model and confirm the existence channel no longer deletes it), not an inference.
    // Read in exactly one place, DoorFitter::make_belief_params, so the M0 pin cannot drift.
    bool  openable_enabled     = false;      // Openable.Enabled — false ⇒ phi is the literal 0.0f everywhere
    float openable_phi_init    = 0.0f;       // Openable.PhiInitRad — constant opening angle (rad)
    int   openable_hinge_side  = 0;          // Openable.HingeSide — 0 = near (s) edge, 1 = far (s+w) edge
    float openable_swing_dir   = 1.0f;       // Openable.SwingDir — +1 / −1: side of the wall it opens toward
    float openable_phi_max_rad = 1.5707963f; // Openable.PhiMaxRad — physical hinge travel limit (M1 uses it)
    // ── Door panel priors (wall-frame belief θ=[s,w,h]) ────────────────────────────────────────────
    // s (along-wall offset) has a broad prior; w and h have tight template priors (realised via
    // seed Σ + tiny process noise). Thickness is fixed (not a DOF).
    // ⚠ Defaults match the deployment's doors (1.00 m × 2.10 m); override per deployment in etc/config.toml.
    float door_prior_w_m   = 1.00f;   // width prior mean (m)
    float door_prior_w_std = 0.06f;   // width prior std (m) — strong
    float door_prior_h_m   = 2.10f;   // height prior mean (m)
    float door_prior_h_std = 0.08f;   // height prior std (m) — strong
    float door_prior_s_std = 0.60f;   // along-wall offset prior std (m) — broad (the fit localises s)
    // Prior σ of leaf plane depth d off the wall line (m); < 0 derives sqrt(T²/12 + σ_b²) from wall band.
    float door_recess_prior_std = -1.0f;
    // Replay-only ablation (never read from config): disables hull_mismatch_var in mask common mode.
    bool  replay_ablate_hull_midpoint = false;
    // Replay-only switch (never read from config): score leaf-angle field via exhaustive reference path.
    bool  replay_phi_exhaustive = false;
    float door_thickness_m = 0.05f;   // fixed panel thickness (m, across the wall)
    bool  tracker_nll_cost         = false;   // association cost = ½(m²+ln|S|) NLL (vs raw m²); see InstanceTracker
    // ── RGB-360 bearing-only hypothesis birth (RICOH_360_PERIPHERAL_DETECTION.md) ───────────────────
    // Persistent unmatched peripheral 360 bearing births a broad-Σ hypothesis (huge along ray, tight
    // across ray) that authors an Orient affordance; a depth mask then collapses Σ or it dies. Opt-in.
    bool  bearing_birth_enabled    = false;   // Bearing.BirthEnabled
    float bearing_confirm_gate_rad = 0.17f;   // Bearing.ConfirmGateRad — bearing within this of a live door's azimuth = "explained"
    int   bearing_birth_frames     = 8;       // Bearing.BirthFrames — unmatched-bearing streak before promotion
    float bearing_match_rad        = 0.17f;   // Bearing.MatchRad — candidate↔bearing azimuth match tolerance
    int   bearing_max_miss         = 4;       // Bearing.MaxMiss — streak gap tolerance (intermittent 360 detection)
    float bearing_nominal_range_m  = 2.0f;    // Bearing.NominalRangeM — where the mean starts on the ray (Σ carries the real uncertainty)
    float bearing_along_std_m      = 3.0f;    // Bearing.AlongStdM — Σ std ALONG the ray (unknown range)
    float bearing_across_std_m     = 0.30f;   // Bearing.AcrossStdM — Σ std ACROSS the ray (bearing known)
    float bearing_yaw_std_rad      = 3.14f;   // Bearing.YawStdRad — orientation fully unknown at birth

    // The three pragmatic affordances (approach / open / cross) — see DoorPragmaticCfg above.
    DoorPragmaticCfg pragmatic{};
};

// Fill a DoorConfig from a RoboComp ConfigLoader (all keys optional, defaults above).
DoorConfig load_door_config(const ConfigLoader& cfg);

}  // namespace rc
