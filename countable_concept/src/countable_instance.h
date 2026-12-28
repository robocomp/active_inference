/*
 * countable_instance.h  —  per-bed runtime state owned by the fitter (mirrors bottle_concept/bottle_instance.h).
 *
 * Bundles the geometry/state container, the AI2 full-covariance belief, convergence bookkeeping, the
 * per-frame sensor/diagnostics snapshots, the bed-owned support-point memory bank, the existence log-odds, and
 * the epistemic affordance request — everything CountableFitter carries per tracked bed.
 */

#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "countable_frame_fe.h"   // GF2: rc::fe::NoiseScale

#include <Eigen/Dense>

#include "countable_model.h"        // CountableModel / CountableState
#include "countable_belief.h"       // AI2 full-covariance belief (COUNTABLE.md)
#include "countable_solid_write.h"  // NI1 v3 (R15): rc::WrittenSolid, the atomic solid write
#include "countable_own_height.h"
#include "countable_given_shape.h"  // owner rule 12-28: the shape given out changes only at standstill
#include "countable_support_engines.h"   // OF1 per-support engines
#include "countable_elapsed.h"      // ET1: belief clock + evidence span
#include "countable_beam_staging.h" // rc::BeamLog (lidar-measures §7c.8 a0)
#include "countable_viewpoint.h"    // rc::ViewpointPath (lidar-measures §7c.2: ρ from odometry)
#include "countable_class_evidence.h"   // class factor + existence_product
#include "epistemic_planner.h"          // rc::EpistemicProposal (the held offer)
#include "../../common/epistemic_step/offer_cache.h"   // rc::epistemic::OfferCache
#include "../../common/object_affordance/object_affordance.h"   // rc::ObjectAffordance (SHARED)
#include "../../common/pragmatic_affordance/object_approach.h"   // rc::pragmatic::ObjectApproach (SHARED; K2b, Concept.ApproachEnabled)
#include "../../common/appearance_belief/appearance_belief.h"     // per-instance colour (K2b, Concept.AppearanceEnabled; DISPLAY + names only)
#include "../../common/thumbs/thumb_select.h"                     // rc::thumbs::ThumbSet (K2b, Concept.ThumbnailsEnabled)
#include <chrono>
#include "../../common/existence_belief/existence_belief.h"
#include "../../common/ask/belief_history.h"          // rc::ask::BeliefHistory (SHARED): what to ask the person about
#include "countable_answers.h"                        // what the person answered about this object
#include "../../common/exclusion/exclusion.h"        // rc::exclusion::Seniority (SHARED)   // per-instance existence log-odds (removal)

namespace rc::replay { class Writer; }   // countable_replay.h (Model.ReplayDump)

namespace rc {

struct CountableInstance
{
    // ── Identity ──────────────────────────────────────────────────────────────────────────────────
    uint64_t    node_id;
    std::string node_name;

    // ── Geometry / state container ────────────────────────────────────────────────────────────────
    // Holds the accepted pose+dims and the compound SDF used to split the mask's support points into
    // on-surface (candidate) vs off-surface (residual) sets.
    CountableModel  model;

    // ── AI2 belief (COUNTABLE.md) ─────────────────────────────────────────────────────────────
    // Full-covariance recursive filter over θ=[cx,cy,H,w,h,yaw]. Lazily initialised from the model state on
    // the first cycle; its result is written back into `model` so downstream publish/viewer code is unchanged.
    CountableBelief ai2_belief;
    bool        ai2_initialized = false;
    // Model.ReplayDump (countable_replay.h): this belief's replay stream since its birth; null when the dump is off.
    std::shared_ptr<rc::replay::Writer> replay;
    rc::ask::BeliefHistory history;     // views, wandering, unexplained births; read by the log and the asker, never by the belief
    // What a person has answered about this object and what the later views say against it (countable_answers.h).
    rc::ask::Answers answers;
    std::optional<rc::countable::CarriedAnswers> carried;   // answers of a merged-away twin, until this instance has a belief to state them to
    int   answer_turns    = 0;                              // the belief's quarter turns the answers' side names have followed
    float class_view_base = std::numeric_limits<float>::quiet_NaN();   // Λ when the current view began

    // ── Per-frame mask corruption / range (from the selected mask slice) ──────────────────────────
    // motion_var is the retina's per-mask blur + timing-jitter variance: it inflates per-point R on the DEFAULT path (BASE); the
    // flagged continuous path (Model.BB2ContinuousUpdate) leaves it out of R (the timing is the fitter's measured common-mode).
    // trunc_frac gates the update (truncated → biased mask); dotd is the motion-corruption speed (motion_magnitude, the gate).
    float last_motion_var      = 0.0f;
    float last_motion_dotd     = 0.0f;
    float last_trunc_frac      = 0.0f;
    float last_centroid_radius = 0.0f;
    Eigen::Vector3f last_centroid_room = Eigen::Vector3f::Zero();   // the mask centroid (room frame): the timing model's lever
    float last_range           = 0.0f;   // mean camera→mask depth Z (m), this frame — static range weighting
    // Depth-uncertainty of the mask (common/depth_projection): σ_range² (m²) added to R, sibling to
    // last_motion_var. 0 for dense-depth zed masks; the scored range variance for lidar-depth ricoh masks.
    float last_depth_var       = 0.0f;

    // ── LiDAR range-channel diagnostics (this frame) ──────────────────────────────────────────────
    // #returns fed to the factor, #returns in a generous box, and their mean |dist| to the current model
    // surface. Few rays / large resid ⇒ wrong lidar→room frame.
    int   dbg_lidar_rays     = 0;
    int   dbg_lidar_raw      = 0;
    float dbg_lidar_resid_m  = -1.0f;
    float dbg_lidar_meanz_m  = -1.0f;   // mean z of selected returns (room frame) — vs H detects a z-offset
    float dbg_lidar_topz_m   = -1.0f;   // mean z of the HIGHEST 20% of selected returns ≈ observed bedtop z
    float dbg_lidar_floorz_m = -1.0f;   // mean z of the LOWEST 20% ≈ floor; should read ~0 if z-calib OK
    float dbg_lidar_cov_ang  = -1.0f;   // angular-coverage weight (1−R)^p ∈[0,1]; low ⇒ one-sided sweep
    int   dbg_lidar_bpearl_rays = 0;    // low-bpearl returns staged into the extra ray-set this frame (0 = OFF/none)

    // ── Camera attributes, LiDAR measures (Model.LidarMeasuresOnGated; spec 2026-11-15 lidar-measures §7c.2). Read and
    //    written only when the flag is on. ───────────────────────────────────────────────────────────────────────────
    // F1 (task-F1): the sensors' viewpoints about this object at the last accepted update and the latents' anchors (ρ_cam, ρ_L
    // from the SEPARATION of views, rc::ai::view::ViewState), and the odometry displacement since that update that will advance
    // them (integrable steps only: a stretch the odometry cannot integrate moves no viewpoint — fails closed, ρ → 1).
    rc::ViewState   view;
    Eigen::Vector2f view_dr = Eigen::Vector2f::Zero();
    // The localiser's correction since the chain latent's last update (robot body centre, room frame): ρ_chain =
    // exp(−½cᵀΣ⁻¹c), c = rc::chain_correction(chain). Fails closed on a stretch whose odometry cannot be integrated.
    rc::ChainTracker chain;
    // The robot's room-frame displacement since this instance's last persistent update (spec 7c.7 b): odometry steps, plus
    // the pose increment over a stretch the odometry cannot integrate. It moves e's lever and transports e (F = I + …Δr).
    Eigen::Vector2f chain_dr = Eigen::Vector2f::Zero();
    std::uint64_t   last_odo_ts = 0;           // robot_current_speed_timestamp of the last integrated odometry sample
    int   dbg_lidar_only  = 0;                 // 1 ⇔ this cycle's update was a LiDAR-only frame (a gated camera cycle)
    float dbg_lidar_msum  = 0.0f;              // Σ membership of the staged helios rays (0 = no membership this cycle)
    // ρ USED by THIS cycle's accepted update (cx component), per channel that measured; 1 = none applied (no update, a
    // rejected update, or that channel did not measure). Δφ/Δz = the camera path that ρ_cam consumed; 0 otherwise.
    float dbg_rho_cam = 1.0f, dbg_rho_L = 1.0f, dbg_rho_chain = 1.0f;
    float dbg_dphi_cam = 0.0f, dbg_dz_cam = 0.0f;
    int   dbg_ray_n = 0;                       // rays in the frame the belief was updated with this cycle
    // The persistent path's beam staging this cycle (spec 7c.8 a0; ai2_log beam_staged, beam_nolabel, beam_kappa, nomem_cycle,
    // gap_rays) and the cumulative count of cycles without membership. begin_cycle() each run_inference call.
    rc::BeamLog beam_log;
    float dbg_itr_cam = 0.0f, dbg_itr_L = 0.0f;   // trace of each channel's information I_ch at the last accepted update
    bool  dbg_rhoL_absent_logged = false;      // "no Helios SensorModel ⇒ ρ_L = 1" printed once per instance
    // e's inputs at the last staged frame (logged every cycle, also while parked): the correction c (x, y, ψ) ρ_chain used,
    // √diag Σ_pose (x, y, ψ) at the capture stamp; "no pose covariance ⇒ Σ_pose = 0" printed once per instance.
    Eigen::Vector3f dbg_chain_c   = Eigen::Vector3f::Zero();
    Eigen::Vector3d dbg_spose_sd  = Eigen::Vector3d::Zero();
    bool  dbg_pose_cov_absent_logged = false;

    // ── Divergence safety net (mirrors bottle) ────────────────────────────────────────────────────
    // Consecutive frames whose centre GN step was rejected as an outlier (exceeded cfg.max_step_m). Non-zero
    // ⇒ the fit tried to run away and was held.
    int   frames_diverged = 0;

    // ── Convergence / association bookkeeping ─────────────────────────────────────────────────────
    int  matched_frames        = 0;   // frames with fresh sensing data
    // RO5: the owner's published existence statements (obj_exist_prob) pooled over this life — RO3's "what the memory is worth",
    // kept here so an in-room death can be offered back at once (common/recall_match/own_deaths.h).
    double exist_pub_sum = 0.0;
    int    exist_pub_n   = 0;
    float frames_converged     = 0.0f;   // settled time with |Δstate| < state_eps, in nominal periods (ET1; was consecutive frames)
    int  last_masks_frame_seen = -1;  // last masks packet frame consumed
    std::uint64_t last_mask_timestamp_ms = 0;  // capture stamp of the last consumed mask (chain-cov pinning)
    // ET1 (one clock): the belief's clock on CAPTURE time (countable_elapsed.h) — the instant its predict has covered up to; fresh
    // captures and stale aging (by the scene's latest capture) both move it, so no interval is counted twice.
    rc::BeliefClock belief_clock;
    // ET1: matched_frames re-expressed as evidence — the nominal looks (Σ look span, once per capture) that updated this belief.
    float matched_looks = 0.0f;
    std::uint64_t matched_looks_stamp_ms = 0;   // the capture last counted into matched_looks
    // ET1 fix round 2: this instance's looks, ONE history per channel (N1), each worth the N_eff it raises under the measured
    // detector ACF (rc::capture::LookHistory): the fresh captures assigned to it (matched_looks, the class debounce), and the
    // existence channels — the mask silhouette, the RGB/depth contour, the LiDAR carve — each on its own capture stamps.
    rc::capture::LookHistory fit_looks, ex_mask_looks, ex_rgb_looks, ex_lidar_looks;
    // FX2: the fit's LiDAR beam channel's own history (the Helios sweeps that reached this belief), and each fit channel's weight per
    // capture (rc::FitLook: the span add() returned for it — M4, an out-of-order capture keeps its own)
    rc::capture::LookHistory fit_lidar_looks;
    rc::FitLook fit_cam_w, fit_lidar_w;
    // Step 3a (2026-12-20): the CAMERA WEIGHT's history is per VIEW CELL (existence's bearing sector × range bin). The detector ACF is
    // a within-cell statistic; one lifelong history per object charged a new viewpoint as a correlated repeat, and a capture-rate change
    // latched the weight to 0 for good (step 0, fault 2: sofa_12 weighed 0 from cycle 597 on, new views included). fit_looks above
    // still counts the object's looks for birth/warm-up/the class debounce; fit_cam_looks_nocell is used while no cell is known.
    std::map<int, rc::capture::LookHistory> fit_cam_cell_looks;
    rc::capture::LookHistory fit_cam_looks_nocell;
    // ET1: capture stamp (ms) of the last fresh detection — detection_alive is a TIME since it (DetectionAliveMaxFrames × T₀)
    std::uint64_t last_detection_ms = 0;
    std::uint32_t last_detection_epoch = 0;   // FX1: the scene-time epoch of that stamp (another epoch: no detection in this one)
    float chain_cov_xx = 0.0f, chain_cov_yy = 0.0f;  // Part B localization/chain cov (m²), added to the RT cov
    // Per-frame ROBOT-frame observation z_o (x,y,yaw) for the room localizer's object-anchor factor.
    // Computed by the fitter (gated), published by the scene-graph writer. See common/object_anchor.
    Eigen::Vector3f obs_robot = Eigen::Vector3f::Zero();
    // Anisotropic 2×2 measurement covariance R_o (ROBOT/body frame) for this single-view centroid: tight
    // ⊥-ray, loose along-ray so the near-face/partial-view bias falls in R_o's null-space and can't drag
    // the robot pose. Built in compute_object_observation via ray_anisotropic_cov; published as
    // obj_obs_robot_cov=[Rxx,Ryy,Rxy]. See COUNTABLE_TRIANGULATION.md.
    Eigen::Matrix2f obs_robot_cov = Eigen::Matrix2f::Identity();
    bool obs_robot_valid = false;
    int  processed_cycles = 0;        // per-bed compute cycles for log throttling
    // Tracker's gated mask assignments for THIS frame (indices into the masks packet slices). With
    // multi-detection fusion a bed can be seen by BOTH the ZED and the ricoh-360 masks in one cycle, so
    // this is a LIST — process_countable_node runs one belief update per slice (sequential = joint likelihood,
    // each sensor keeping its own R + common-mode). Empty = no association this frame. Set by run_instance_tracker.
    std::vector<int>  assigned_mask_idxs;
    bool model_stable     = false;
    int  model_generation = 0;
    CountableState prev_conv_state{};      // accepted state at the previous cycle (for state-delta convergence)
    bool       has_prev_conv_state = false;

    // ── Epistemic affordance state (Schmitt-trigger hysteresis, anti-oscillation) ─────────────────
    bool epistemic_pending   = false;
    float epistemic_cooldown = 0.0f;   // nominal periods of time remaining before a satisfied bed may re-arm (ET1; was cycles)
    // The offer, computed once per persistent update serial / standing-world version and held through a cooldown (plan rev 2
    // F1.1; the engine1 bed paid ~25 ms per tick recomputing an unchanged offer).
    rc::epistemic::OfferCache<rc::EpistemicProposal> offer_cache;

    // ── NI1 v2 (ruling R12): the PUBLISHED state ───────────────────────────────────────────────────
    // `model` (and ai2_belief) are the DATA-ONLY belief; what goes to the graph (RT pose, width/depth/height, mesh) is the estimate
    // projection of it against the neighbours' published solids (CountableFitter::project_published, recomputed every cycle from
    // the data-only state, never fed back). pub_projected false ⇒ the published state IS model.state() (NonInterpenetration off,
    // the flag-off persistent path, or not seeded yet). Read it through rc::published_state(inst).
    CountableState pub_state;
    bool pub_projected = false;
    // Owner's rule 12-28 (countable_given_shape.h): the shape given out changes only at standstill. pub_kept: pub_state carries it.
    GivenShape given_shape;
    rc::countable::OwnHeight own_height;   // a hanging class that states its spread: this object's own height (countable_own_height.h)
    bool pub_kept = false, shape_kept_last_cycle = false;
    // R18: the resolution of the published state — kSolidPosEps (3 mm) in normal motion; while the projection is active (a pair
    // penetrates at θ̂, so θ_pub ≠ θ̂) (1 − ρ)·3 mm, ρ the projection's contraction bound (countable_solid_write.h)
    float pub_eps = rc::kSolidPosEps;
    // NI1 v3: the projection's last inputs and answer (rc::interp::ProjectionMemo) — a parked object against parked neighbours solves once
    rc::interp::ProjectionMemo pub_memo;

    // ── The last SOLID written to the graph (NI1 v3, ruling R15: countable_solid_write.h) ─────────────
    // The RT translation + yaw, width/depth/height and the mesh, all from ONE published state, rewritten together when any of them
    // moved (R18): beyond (1 − ρ)·3 mm while the NI projection is active, else beyond the 3 mm corner-motion / extent
    // resolution (which also
    // freezes the mesh once settled: no viewer jitter). Replaces the
    // separate 5 cm RT corner band (last_written_*) and the 3 mm dims gate (last_pub_*), which let the two drift apart.
    WrittenSolid last_solid;
    // NI1 v3 R16: the last DATA-ONLY solid written (data_solid, countable_data_solid.h), on the 3 mm normal-motion
    // resolution (the data-only state is not an iterate of the agents' joint solve, so R17's exact regime does not apply to it)
    WrittenSolid last_data_solid;
    // OF1 per-support engines (countable_support_engines.h, spec 2026-12-10): a rests_on instance's support hypotheses, ONE persistent
    // posterior each on its own support's top, and their responsibilities r_k (prior × contact term × accumulated Laplace evidence),
    // re-read after every change of any hypothesis. ai2_belief is then the PUBLISHED mixture (support::publish), never updated itself.
    // Both empty for every other class.
    rc::countable::support::Bank support_bank;
    rc::countable::support::State support_r;
    // Trace of the last RT-edge covariance published, so a stationary-but-still-tightening bed refreshes its
    // edge covariance on a meaningful uncertainty change (not only on a pose move).
    bool  size_std_published = false;   // size_std_m has been written once since the belief was seeded (S1)
    float last_pub_cov_trace = std::numeric_limits<float>::quiet_NaN();

    // ── Countable-owned support-point memory bank (room frame), independent of per-frame uploads ──────────────
    std::vector<Eigen::Vector3f> support_bank_pts;
    std::unordered_set<std::uint64_t> support_bank_keys;
    bool cloud_dumped = false;   // one-shot guard for the diagnostic support-bank dump (cfg_.dump_cloud_path)

    // ── Shape model-selection (round vs square), set by CountableFitter::evaluate_shape ──────────────
    // Published as the node's object_subtype string (the retina renders the matching mesh). Chosen by
    // free-energy / model evidence, NOT a threshold: shape_evidence is a bounded accumulated log-Bayes-
    // factor (round − square) over periodic support-bank comparisons; subtype flips at the zero boundary.
    std::string subtype;               // CLASS discriminator (object_subtype) = Concept.Class, set by the fitter
    float       shape_evidence = 0.0f;       // >0 ⇒ round better explains the accumulated cloud
    int         shape_eval_ctr = 0;
    // Most recent fresh-frame residual points (model-unexplained), held for the viewer.
    std::vector<Eigen::Vector3f> last_residual_pts;
    // Epistemic action request published to DSR (filled by the epistemic planner).
    ObjectAffordance affordance;

    // ── Active-perception aids for the controller's local lock-on search ──────────────────────────
    // Detection aliveness: how recently YOLO produced a "bed" mask for this instance, and the confidence
    // of the last one. The controller hill-climbs these during the micro-search.
    // FX2 (M3): NOMINAL PERIODS since the last fresh detection on the SCENE clock (rc::detection_age_at; 0 only on a detection tick,
    // 100000 = never), and the same in scene seconds. Within a tick, before the per-tick evaluation, the fitter's reset to 0 still
    // marks "detected this tick".
    int   frames_since_detection = 100000;
    float since_detection_s      = -1.0f;
    float last_mask_confidence   = 0.0f;     // YOLO confidence of the last bed detection
    bool  detection_alive        = false;    // frames_since_detection < threshold
    // The FRONT camera's verdict on the newest mask frame (K2b, from the legacy chair): was a ZED slice assigned to this instance
    // on it, and on which mask_frame_id it last was — the controller's chair look contract (chair_front_seen / _frame) counts
    // each distinct advance as one front look. Decided once per new mask frame, never latched across frames.
    bool  front_seen          = false;
    int   front_seen_frame    = -1;   // mask_frame_id of the last ZED win (-1 never)

    // ── Consumers' channels beyond the common set (K2b: what the legacy chair agent published) ───────────────────────────
    rc::pragmatic::ObjectApproach approach;                    // aff_<name>_approach (Concept.ApproachEnabled)
    rc::appearance::AppearanceBelief appearance;               // colour (Concept.AppearanceEnabled); never read by the fit
    std::uint64_t last_appearance_ms = 0;   // ET1: RAW stamp the colour was last aged to (K2b drift; interval via scene time)
    std::uint32_t last_appearance_epoch = 0;
    rc::thumbs::ThumbSet thumbs;                               // the best crop per viewing angle (Concept.ThumbnailsEnabled)
    // The identity link (changed object, Concept.ChangedObjectEnabled): "I believe this is <remembered object>, p". 0 = none.
    std::uint64_t link_uid = 0;
    float link_prob = 0.0f;
    float link_left_spot_prob = 0.0f;

    // ── Existence log-odds (EX1: countable_existence_model.h, the one model) ─────────────────────────────────
    // Predicted by the class's permanence hazard, updated once per NEW mask frame by the association outcome under the measured
    // detector; NO clamp (the hazard bounds it). Deleted only when the published P(exists) x in-room mass is 0 (underflow).
    rc::exist::ExistenceBelief existence;
    int           ex_run        = 0;      // the previous look's outcome (+1 hit, −1 miss, 0 none / out of view): the detector chain
    std::uint64_t ex_last_ms    = 0;      // RAW stamp of the node's previous look (intervals through the scene time, ET1)
    std::uint32_t ex_last_epoch = 0;      // ... and its scene-time epoch (another epoch: a first look)
    float         ex_p_false    = -1.0f;  // P(a false mask is associated | ¬E) at the last look (<0: no look yet) — the look gain's p_f
    float         ex_own_share  = 1.0f;   // PH1: P(this node's own mask is associated to it) at the last look (a twin nearby takes the rest)
    float         ex_in_room    = 1.0f;   // share of the pose belief inside the room (3×3 quadrature) at the last look
    // (step 1c, 2026-12-20: the view cells' detectability moved to the CLASS, CountableExistence::class_cells_)
    // EX1: no longer advanced (the debounce is gone); kept because the ai2 CSV still writes its streak column (always 0 now).
    rc::exist::RemovalDebounce existence_debounce;

    // SHARED mutual exclusion (common/exclusion): was another concept's object already standing here when this
    // instance appeared? Resolved once, on the first cycle it is evaluated; a junior instance stops counting
    // its senior's returns as evidence that IT exists. See exclusion.h for the measured door/bed collision.
    rc::exclusion::Seniority exclusion;

    // ── CLASS FACTOR of existence (spec 2026-11-14 countable class existence) ──────────────────────────
    // existence = occupancy x class. `existence` above is OCCUPANCY ("something is there"); class_belief is "that
    // something is this class", with its own log-odds L_cls (same ±Model.ExistenceLogOddsMax) that starts at
    // logit(π_cls) and moves only with the shape evidence Λ of MEASURED cycles (class_seen_frames pins it: a frozen
    // belief re-judged is the same evidence counted N times). class_debounce is its own removal streak, driven by
    // the SAME RemovalPolicy as the occupancy one; the class factor removes only what its own evidence argued against.
    // class_lambda = the last Λ (nats), for logs.
    rc::exist::ExistenceBelief class_belief;
    rc::exist::RemovalDebounce class_debounce;
    float class_lambda       = 0.0f;
    int   class_seen_frames  = -1;
    // PMB1 round 2: a node born by countable_pmb.h carries the detector's per-class label confusion in its occupancy already (FD1's
    // false rate counts a mask of class c on a non-c object as false), so the class factor contributes only its EVIDENCE, the
    // shift of L_cls from its prior logit(π_cls): P = σ(L_occ + L_cls − logit π). At birth that is exactly r. An instance not born
    // here (restart, external node) keeps the product. label_prior_L is logit(π_cls), set with class_belief.
    bool  label_in_occupancy = false;
    float label_prior_L      = 0.0f;
    float p_exists() const { return rc::countable::existence_p(existence, class_belief, label_in_occupancy, label_prior_L); }
    // Verification-gated removal (active-inference): a predicted-visible-but-absent observation from a view that
    // CANNOT resolve the bed (far / peripheral / edge-on) does NOT vote removal; P(exists) stays open, and the
    // epistemic offer prices a resolving look at I(E;Y) (EG1: replaced the wants_verification flag + its floor).

    // ── EvidenceMonitor per-cycle snapshots (persisted copies of transient fit/existence values) ──
    int   dbg_n_zed_slices = 0;   // ZED mask slices fused this cycle (ricoh is bearing-only, never fused)
    int   dbg_cand_pts     = 0;   // this frame's on-surface (candidate) support point count
    int   dbg_resid_pts    = 0;   // this frame's off-surface (residual/unexplained) support point count
    float dbg_energy       = 0.0f;  // mean per-point data energy (NLL proxy) at the converged state
    float dbg_R            = 0.0f;  // per-point measurement variance used this frame (m²)
    // FE ATTENTION / SURPRISE (active-perception trigger). fe_baseline = the "well-fit" free-energy level this
    // bed settles to (slow EMA; tracks DOWN fast to consolidate a better fit, UP slow so a SUSTAINED rise — the
    // world changed, e.g. the bed was moved — shows as surprise before the baseline accepts it). fe_surprise =
    // the smoothed positive gap (FE − baseline): ~0 when the belief matches the data, spikes when the bed moves
    // and decays as the robot re-observes and the fit re-converges. This is the signal that will raise the bed's
    // epistemic priority in the controller's EFE (attend + dwell until FE settles). See active-perception thread.
    float fe_baseline = -1.0f;    // <0 = uninitialised
    float fe_surprise = 0.0f;
    // ── GF1: the PUBLISHED free energy (attribute `free_energy`), in nats, extensive over objects ──────────────────────
    // F_object = the last update's Laplace free energy (data + prior + complexity, rc::ai::engine::FreeEnergy) on a cycle that
    // measured; on a cycle that did not, the information the belief has lost since its last measured update (½log|P| − ½log|P_ref|);
    // plus the existence evidence of the last existence step as a Bayes factor against "nothing there" (fe_exist_nats). The
    // per-point mean energy (dbg_energy) is a diagnostic only. fe_ref_half_logdet = ½log|Σθθ| at the last measured update.
    double fe_data = 0.0, fe_prior = 0.0, fe_complexity = 0.0;   // the last measured update's three parts (nats)
    bool   fe_measured_now = false;                              // this cycle's update measured (else the loss term is published)
    double fe_ref_half_logdet = std::numeric_limits<double>::quiet_NaN();
    double fe_exist_nats = 0.0;                                  // existence step's surprise, −log(1 − p + p e^Δ)
    double fe_total_nats = 0.0;                                  // what is published
    // The last frame's innovation likelihood (rc::fe::step_innovation): chi-square, its DOF, and the inlier weight it produced.
    float dbg_innov_d2 = 0.0f; int dbg_innov_k = 0; float dbg_inlier_w = 1.0f;
    // GF2 (spec 2026-12-14 rev 1): the learned measurement-noise scale λ (Gamma posterior on 1/λ, countable_frame_fe.h), and the last
    // update's evidence about it (q = the VB statistic, r = the three-way "noise" responsibility).
    rc::fe::NoiseScale noise_scale;
    float dbg_noise_q = 0.0f, dbg_noise_r = 0.0f;
    int   dbg_self_body_pts = 0;   // SELF-BODY in updates: this frame's points more likely the robot's body than the world's (P_world < ½; a log)
    bool  dbg_gated   = false;    // truncation-gated (predict-only, no geometric update) this frame
    // ★★AND WHETHER THAT VERDICT MEANS ANYTHING THIS CYCLE. run_inference returns EARLY when no fresh mask
    // reaches it, before `gated` is recomputed — so dbg_gated keeps whatever it held on the last cycle that
    // DID have a mask, indefinitely. A phantom has no mask by definition, so its gate verdict is frozen at
    // whatever the last real look happened to be; if that look was gated (robot moving, or an off-centre
    // mask) the existence channel's absence guard reads "this view is untrustworthy" forever and admits
    // ZERO absence evidence, no matter how long the robot then stares at empty space. Ported from
    // table_concept, where the same freshness defect was fixed on 2026-08-06.
    bool  dbg_gate_fresh = false; // the gate verdict above was computed THIS cycle from a real mask

    // Provenance of the mask packet this fit consumed (instrumentation; NO effect on the fit). The CSV showed
    // long runs of fits whose GEOMETRY was bit-identical (npts/range pinned) while the belief ratcheted — i.e.
    // the same capture re-integrated as independent evidence. These two columns say WHICH identity signal
    // moved: fid = mask_frame_id (a publish counter, advances on every republish), ts = mask_timestamp_ms
    // (the capture stamp; absent ⇒ 0 ⇒ the capture-stamp half of the freshness gate is disabled).
    int           dbg_pkt_frame_id = -1;
    std::uint64_t dbg_pkt_ts_ms    = 0;

    // ── Rogue-mask yaw diagnostics (instrumentation; NO effect on the fit) ─────────────────────────
    // Captured per fresh cycle to CATCH the abrupt-rotation frames (robot turning / entering-leaving FoV /
    // passing by, where an in-frame-but-partial mask snaps yaw). yaw at cycle entry + the per-channel yaw split,
    // plus the two view-geometry covariates the truncation gate does NOT measure: obliquity (how grazing the
    // bedtop view is → foreshortened footprint) and completeness (observed vs believed footprint area).
    float dbg_yaw_pre       = 0.0f;   // belief yaw at cycle start, before the update (rad)
    float dbg_obliquity_cos = 1.0f;   // |cos(incidence)| of camera→bed ray vs bedtop normal +z (1=top-down, →0 grazing)
    float dbg_completeness  = 1.0f;   // observed footprint area / believed w·h (<1 = partial/foreshortened mask)
    float dbg_dyaw_points   = 0.0f;   // this cycle's yaw move attributed to the per-point GN channel (rad)
    float dbg_dyaw_moment   = 0.0f;   // ...to the footprint-moment channel (rad)
    float dbg_dyaw_flip     = 0.0f;   // ...to the resolve_orientation 90° flip (rad)

    // ── Appearance FRONT (door) detection state (CountableProjection::detect_front + belief.resolve_front) ─────
    // Capture stamp of the last RGB frame whose door-ness cue this instance folded in — gates re-integration of
    // the SAME frame (freshness-as-precision). Plus the last emitted cue for diagnostics/logging.
    std::uint64_t last_front_stamp_ms = 0;
    float         last_front_conf     = 0.0f;   // confidence of the last accepted FrontCue (0 = none this cycle)
    float         last_front_bearing  = 0.0f;   // room-frame bearing the detected door faces (rad)
    // Existence channel readouts from the last update_existence_and_remove (per-modality occ/free + counts).
    // *_free is the RAW sensor count; *_free_eff is what actually drove the log-odds after the range/occlusion
    // absence-confidence scaling AND the observed-guard (so raw→eff shows how much the absence was degraded).
    float dbg_ex_lidar_occ = 0.0f, dbg_ex_lidar_free = 0.0f, dbg_ex_lidar_free_eff = 0.0f;  int dbg_ex_lidar_n   = 0;
    float dbg_ex_sil_occ   = 0.0f, dbg_ex_sil_free   = 0.0f, dbg_ex_sil_free_eff   = 0.0f;  int dbg_ex_sil_ndet  = 0;
    // Silhouette samples ATTEMPTED — the denominator of the phantom log's in_fov_frac. Storing ndet
    // without it is why that column carried a 0-or-1 flag in a field documented as a fraction.
    int   dbg_ex_sil_ntotal = 0;
    // Verification-gated removal diagnostics: p_detect (how resolving this view is), central_frac, and the
    // decayed go-verify surprise. Show why an absence went to REMOVAL (high p_detect) vs VERIFICATION (low).
    float dbg_ex_pdetect = 1.0f, dbg_ex_central = 0.0f;
    // Sum of every log_odds_delta*weight integrated into `existence` this cycle, BEFORE the clamp (reset each cycle).
    float occ_delta_cycle = 0.0f;
    // Classifier-free contour channel (common/contour_edge). ★n == 0 means NOT MEASURED, which is a
    // different state from a verdict of 0 and must stay distinguishable in the log — conflating the two
    // is how "no measurement" gets read as "refuted".
    float dbg_ex_edge_excess   = 0.0f;  int dbg_ex_edge_n  = 0;   // RGB: excess over its own controls
    float dbg_ex_depth_verdict = 0.0f;  int dbg_ex_depth_n = 0;   // depth: signed, [-1,+1]
    float dbg_ex_depth_bias_m  = 0.0f;                            // mean (observed − predicted) depth, SIGNED
    float dbg_ex_contour_dL    = 0.0f;                            // what the two together contributed
    // FX1 (the LiDAR ACF measurement's missing columns, 2026-12-05-lidar-rgb-acf.md "Missing"): per FRESH sweep, the LiDAR channel's
    // own verdict — its log_odds_delta (0 = not probed, HOLD), e_interior BEFORE the observed-guard zeroes it, and the sweep's
    // capture stamp (a new value marks a new sweep, as pkt_ts does for the camera). Held between sweeps.
    float dbg_ex_lidar_dL = 0.0f, dbg_ex_lidar_interior = 0.0f;
    std::uint64_t dbg_ex_lidar_sweep_ms = 0;

    // ── Predicted in-image bed ROI (current model projected through the camera extrinsic) ───────
    // Normalised so the controller is resolution-agnostic: drive offset→0 (centre the bed in the frame)
    // and fill→target (stand-off sweet spot) to maximise YOLO's firing probability.
    bool  roi_valid    = false;
    float roi_offset_x = 0.0f;   // [-1,1], 0 = horizontally centred in the image
    float roi_offset_y = 0.0f;   // [-1,1], 0 = vertically centred
    float roi_fill     = 0.0f;   // max(w/W, h/H): projected extent as a fraction of the image
    // ★The two axes SEPARATELY, for envelope calibration. The detector envelope is a function of roi_fill, the
    // MAX, which cannot tell "large in both axes" from "tall sliver" — so an edge-on view reads as well-filled
    // and its misses land in fill bins where framing was never the cause. A fit over a tour containing grazing
    // views is dragged by that (measured: max_fill 0.850 → 0.715 with a third slivers). The max cannot be
    // un-mixed afterwards, so log both axes now even though the model consumes only the max.
    float roi_fill_h   = 0.0f;   // Δcol / W
    float roi_fill_v   = 0.0f;   // Δrow / H

    // ── Last NBV proposal (diagnostic mirror, written to ai2_log) ────────────────────────────────────
    // The proposal only ever went to stdout, so "the target is too close" could not be checked without
    // watching the agent's terminal live — and the affordance node holds the FROZEN pose while a claim is
    // executing, not the current one, so the graph does not answer it either. These make the planner's
    // actual output durable. Set in step_epistemic(); the CSV row is written earlier in the same cycle, so
    // the logged values lag the state columns by one cycle. Diagnostic only — nothing reads them back.
    float dbg_nbv_standoff = 0.0f;   // m, FACE-relative — the number "too close" is a claim about
    float dbg_nbv_target_x = 0.0f;   // room frame
    float dbg_nbv_target_y = 0.0f;
    float dbg_nbv_pdetect  = 0.0f;   // P(detect) at the proposed pose: ~0 here means we are proposing a blind spot
    // ★The PUBLISHED epistemic_gain — the number the controller's affordance selection actually ranks on
    // (efe_score = gain − lambda_cost*dist, lambda_cost = 0.2/m, switch_margin = 0.5). Logged because
    // cross-agent selection was UNAUDITABLE without it: door_concept was the only agent recording its gain,
    // so "why does the robot never visit a door" could not be answered — a door's 0.2 nats loses to 0.2/m
    // of travel within two metres, but nobody could compare that against what a table or a bed offers.
    // ★TWO GAINS, TWO COLUMNS — the single `dbg_nbv_gain` that used to be here meant the RAW planner gain in
    // hood/bed/table and the PUBLISHED one in bottle/cabinet/chair, because the mirror sat on
    // opposite sides of the cooldown suppression. The same column therefore answered two different questions
    // depending on which log you opened, and during a cooldown hold the two differ by the whole gain.
    float dbg_nbv_gain_raw = 0.0f;   // ΔH the planner computed — "how uncertain is the belief?"
    float dbg_nbv_gain_pub = 0.0f;   // after the cooldown suppression and p_stand: the number
                                     // the controller actually ranks on — "why did/didn't the robot come?"
    float dbg_nbv_exist_nats = 0.0f; // EG1: I(E;Y) at the offered face — the existence part of the gain (≤ ln 2)
    float dbg_nbv_exist_p    = 0.0f; // EG1: the P(exists) that term was priced on
    float dbg_nbv_vfov     = 0.0f;   // rad; 0 ⇒ the sensor model was incomplete and NO proposal was made
};

// What the graph is given for this instance: the projected state when there is one, else the data-only model state (BASE).
inline const CountableState& published_state(const CountableInstance& inst) { return inst.pub_projected or inst.pub_kept ? inst.pub_state : inst.model.state(); }
// ... and the vertical span that goes with it.
inline rc::countable::VerticalSpan published_span(const CountableInstance& inst)
{ const auto s = inst.ai2_belief.params().span(); return inst.pub_kept ? given_span(s, inst.given_shape) : s; }

}  // namespace rc
