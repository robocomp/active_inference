/*
 * countable_config.h  —  plain-data configuration for the countable_concept agent + its ConfigLoader loader.
 *
 * Kept separate from SpecificWorker so a new concept agent can copy this file and edit only the keys it
 * needs (mirrors bottle_concept/bottle_config.h). Every field carries its default here; the loader
 * (countable_config.cpp) overrides from the RoboComp TOML when the key is present.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include "../../common/concept_manifest/shape_parts.h"
#include "../../common/concept_manifest/layer_spread.h"
#include "../../common/concept_manifest/manifest_toml.h"   // rc::manifest::SupportBlock (OF1)
#include "countable_vertical_span.h"                         // rc::countable::VerticalSpan (birth_span)
#include "../../common/concept_manifest/size_mixture.h"
#include "../../common/capture_clock/capture_clock.h"   // rc::capture::LookAcf (ET1)
#include "../../common/pragmatic_affordance/object_approach_options.h"   // rc::pragmatic::ApproachSides (approach_sides)

class ConfigLoader;   // RoboComp config façade (defined in genericworker.h)

namespace rc {

// Own-wall skip of this agent's wall line-of-sight test (rc::occlusion::walls_block radius form, countable_projection.cpp):
// a wall segment closer than this to a silhouette sample never occludes it -- ≈ bed depth: protects the whole carcass of a wall-flush bed.
// A code constant, not a config key; it lives here so the projection and the perception card read ONE definition.
inline constexpr float kCountableOwnWallSkipM = 0.70f;

struct CountableConfig
{
    // ── Identity (the object class is a RUN-TIME string, not compiled in) ────────────────────────────
    std::string concept_class;                    // Concept.Class — REQUIRED, e.g. "bed"; the YOLO label, the node-name
                                                  // prefix, object_subtype and the manifest file all derive from it
    std::string mask_label;                       // Concept.Label — the detector's word for the class ("bathroom vanity"); default = concept_class
    std::string agent_name;                       // Agent.name, e.g. "bed_concept" — log/registry/dashboard label

    // ── Agent convergence & cadence ───────────────────────────────────────────────────────────────
    float state_eps                    = 0.04f;   // Σ|Δstate| convergence threshold between cycles (m+rad)
    int   K_stable                     = 30;      // consecutive converged cycles before model_stable
    int   detection_alive_max_frames   = 40;      // cycles without a fresh mask before detection_alive=false
    int   matched_frames_before_aging  = 5;       // a barely-born belief (fewer matched frames than this) is NOT
                                                  // aged by a stale no-mask cycle — protects it from decaying before
                                                  // it has ever been fit. Small integer; not a belief threshold.
    float central_region_frac          = 0.25f;   // central image box is [frac, 1-frac]×[frac, 1-frac]; a detectable
                                                  // sample inside it counts toward central_frac → p_detect → removal
    int   epistemic_cooldown_cycles    = 200;     // min cycles withdrawn after satisfaction
    int   countable_log_period_frames      = 30;      // per-cycle log throttle
    int   support_bank_max_points        = 4000;    // cap on the bed-owned support-point memory bank
    float support_bank_quantization_m    = 0.02f;   // support-bank dedup grid (m)
    float support_select_radius_margin_m = 0.50f;   // XY margin (m) around the model for support-bank selection
    float support_select_height_margin_m = 0.25f;   // Z margin (m) around the model for support-bank selection

    // ── Primary-input stream gate (readiness + staleness) — LIFECYCLE, not a belief knob ──────────────
    // Demote Operating→Degraded→Waiting when the retina's `masks` node stops advancing its mask_frame_id
    // for this long (producer dead/stalled) — don't integrate stale evidence; re-admit when it returns.
    // Orthogonal to ai2_age_nominal_dt_s (belief-axis Σ-aging). MUST exceed the retina HOLD_ENTER_S so a
    // legitimately empty scene (still-advancing counter) never trips it. 0 = disable the gate.
    int   masks_stall_timeout_ms       = 3000;

    // Show the combined GUI window (belief timeseries dashboard + evidence monitor in one splitter).
    // false ⇒ no GUI windows are built at all (headless); the compute feed no-ops on the null widgets.
    bool  show_dashboard         = true;

    // ── Shape model-selection (round vs square) — free-energy evidence, no threshold ──────────────────
    // Every shape_eval_period cycles (once the support bank has ≥ shape_eval_min_points) fit a ROUND model to
    // the accumulated cloud and accumulate a bounded log-Bayes-factor (round − square) → inst.subtype. The
    // accumulator is clamped to ±shape_evidence_clamp so a converged run can still RECANT if evidence turns.
    int   shape_eval_period      = 30;
    int   shape_eval_min_points  = 300;
    float shape_evidence_clamp   = 8.0f;

    // DIAGNOSTIC one-shot: if non-empty, dump a fitted bed's accumulated support-bank point cloud (room
    // frame, XYZ per line) to this path ONCE (when the bank exceeds ~200 pts), for the offline
    // square-vs-round model-comparison harness (tests/compare_models). "" = off. Not a runtime knob.
    std::string dump_cloud_path        = "";

    // ── Top/leg SDF split band ────────────────────────────────────────────────────────────────────
    // Forwarded to CountableModelParams.sigma_obs: a mask point within TOP_THICKNESS + sigma_obs below the top
    // face is attributed to the slab (candidate) vs a leg.
    float sigma_obs                 = 0.05f;
    // On-surface membership for the candidate/residual split in CountableFitter::observe.
    float sdf_threshold_for_storage = 0.08f;

    // ── AI2 belief (COUNTABLE.md) — full-covariance recursive filter ──────────────────────────
    float ai2_sigma_base_m    = 0.03f;   // base on-surface obs noise std (m); R = σ² (+ motion_var + …)
    float ai2_clutter_frac    = 0.10f;   // ε: prior weight of the uniform clutter mixture component
    float ai2_clutter_scale_m = 0.12f;   // a point further than ~this from every surface is likely clutter
    float ai2_prior_size_std  = 0.30f;   // (legacy; the size prior is now split into footprint vs height below)
    // FOOTPRINT + HEIGHT prior (a standard bed footprint ≈ 0.60×0.60 is TIGHT; HEIGHT varies a lot). The
    // footprint std is small (strong pull on w,h≡depth so a partial front-only view can't float the depth);
    // the height std is broad (weak/data-driven). Split CountableBeliefParams' prior_footprint_* / prior_height_*.
    float ai2_prior_footprint_m   = 0.60f;   // mean of the w & h(depth) prior (m)
    float ai2_prior_footprint_std = 0.08f;   // TIGHT → strong footprint prior (m)
    float ai2_prior_depth_std     = -1.0f;   // depth's own std (m), Model.AI2PriorDepthStd; <=0 = the footprint std
    // The body's vertical extent below its top when the class HANGS (manifest [model.geometry] support = "hangs", extent_m);
    // <= 0 = floor-anchored (z ∈ [0, H]). A class fact from the manifest, no config key (CountableBeliefParams::span()).
    float vertical_extent_m       = -1.0f;
    // The spread of that extent over the class ([model.geometry] extent_std_m). Stated ⇒ each object's own height is learned from there
    // (countable_own_height.h, owner 12-28); 0 = not stated: the extent is the class's constant (the hood).
    float vertical_extent_std_m   = 0.0f;
    // OF1: the class RESTS ON a surface (manifest [model.geometry] support = "rests_on"): its [model.rests_on] block — the support
    // classes and P(rests on k) for the floor / an unmodelled surface / each `on` class, the unmodelled surface's top, the object's
    // own height, the room-area prior (manifest_toml.h, rc::manifest::SupportBlock). nullopt for every floor-anchored or hanging
    // class, whose path is unchanged. A class fact, no config key.
    std::optional<rc::manifest::SupportBlock> support_block;
    // The span an instance is SEEDED with at birth (and a hypothetical prior-sized box, e.g. a ghost, is evaluated with): the
    // class's extent, and for a rests_on class rests = true with the base on the floor (0, variance 0) until the support
    // mixture's readout moves it (OF1 Task 8). Every live z-band reads the instance's span (CountableBeliefParams::span()).
    rc::countable::VerticalSpan birth_span() const 
    { return {vertical_extent_m, support_block.has_value(), 0.0f, 0.0f, vertical_extent_std_m * vertical_extent_std_m}; }
    // OF1: σ (m) of the contact between a rests_on object's bottom face and its support's top (the bottom face's points carry
    // base_var + σ², Task 7). Model.SupportContactSigmaM; REQUIRED (> 0) when support_block is set, unread (−1) otherwise.
    float support_contact_sigma_m = -1.0f;
    float ai2_headboard_h_m       = -1.0f;   // headboard panel top (m); <=0 = no headboard (plain box)
    // Class existence (spec 2026-11-14): π_cls from the manifest's [prior.class]; the rest from [Model].
    float class_p_label_true        = 0.8f;    // P(a mask with this label is really this class)
    float class_fit_H_m = 0, class_fit_w_m = 0, class_fit_h_m = 0;   // per-class box-fit error (m), manifest [prior.class] fit_error_*_m
    float class_alt_std_m           = 1.0f;    // "other furniture" size std (m) per variable, about the class mean
    float birth_height_noise_m      = 0.05f;   // birth height noise σ_z (m)
    float birth_height_outlier_frac = 0.05f;   // birth mask-bleed outlier fraction ε
    std::vector<rc::manifest::ShapePart> shape_parts;   // [[shape.part]] of the class manifest (empty = whole box)
    bool solid_parts = false;                           // [shape] solid = "parts": the parts ARE the model's solid (K2a)
    std::vector<rc::manifest::ShapeProportion> shape_proportions;   // [[shape.proportion]]: the class proportions (K2a-L)
    bool shape_symmetric = false;                       // [shape] symmetry = "c2v": no front, no labelled sides (K2c, a table)
    // TB1: the manifest's [[prior.size_mixture]] expanded over (H, w, h) (swap images included for a c2v class); empty = the class
    // size prior is the single Gaussian of AI2Prior{Footprint,Depth,Height}{M,Std}. When present those keys MUST be its moments.
    std::vector<rc::manifest::SizeComponent> size_mixture;
    // Δ per DOF (cx, cy, H, w, h, yaw), the manifest's [shape].layer_spread_m (spec shared-engine G4): the class's layer
    // spread, the persistent path's shape latent (marginal Δ²/12, ρ = 1). Absent ⇒ zeros (no layering declared, said so).
    std::array<float, 6> layer_spread_m{};
    std::string          layer_spread_source;           // [shape].layer_spread_source (mandatory with the array)
    float ai2_headboard_t_m       = 0.10f;   // headboard panel thickness (m)
    float ai2_wall_flush_prior    = 0.0f;    // class P(stands against a wall) — furniture prior
    float ai2_room_axis_std_deg   = 0.0f;    // room-axis alignment std (deg); <=0 = off
    float ai2_prior_depth_m       = -1.0f;   // depth (local Y) mean (m); ≤0 = same as the footprint (square)
    float ai2_prior_height_m      = 1.90f;   // mean of the H (vertical) static anchor (m) — a standard tall bed
    // [model] shape = "cylinder" (cylinder primitive, Task 6): CylinderBelief instead of the box; the radius prior is [prior.radius].
    bool  cylinder          = false;
    float prior_radius_m    = -1.0f, prior_radius_std = -1.0f;
    float ai2_prior_height_std    = 0.30f;   // anchor std (m); stops the box top floating above the cloud
    // DEPTH-OBSERVABILITY prior: depth (h) is only identifiable when the cloud spans the depth extent (front AND
    // back face seen). A front-only view is a thin ly-slab; its many points still spuriously drag depth to the
    // clamp (the size common-mode caps σ, not the mean). This EXTRA depth-prior precision is applied ∝ (1 − observed
    // depth-extent / footprint), so a single-face view holds depth at the footprint prior and it relaxes to
    // data-driven once an orbit reveals the back face. Covariance keyed on the covariate, not a gate. 0 = OFF.
    float ai2_depth_unobs_precision = 1500.0f;  // extra 1/m² when depth extent is unobserved (single face)
    float ai2_depth_obs_band_m      = 0.10f;    // ly-spread (m) below which the cloud is a single depth face
    // TOP anchor: resist the floor-anchored box top ratcheting ABOVE the observed cloud top (H→2.37 for a 1.9 m
    // cloud). A firm TWO-SIDED anchor pins H to z_top_obs (p97); the junk tail above it is faded via per-point R
    // (ai2_top_overseg_sigma_per_m). Data still sets the lower bound (front points force H ≥ real top).
    float ai2_top_no_float_precision = 10000.0f; // firm two-sided anchor pinning H → observed robust cloud top (1/m²)
    float ai2_top_no_float_margin_m  = 0.02f;   // upward allowance (m) added to the observed top as the anchor target
    float ai2_top_overseg_sigma_per_m = 2.0f;   // R inflation (σ per m) for points ABOVE the robust top — fades the
                                                // over-segmentation junk tail so it can't ratchet H up. 0 = OFF
    // WALL-FLUSH + WALL-PARALLEL factor (a bed's back face rests against a room wall — ported from
    // cabinet_concept). Precision is the marginal of a {flush, free-standing} mixture keyed on the back-to-wall
    // gap, so it decays CONTINUOUSLY to 0 for a genuine mid-room bed (no proximity gate). 0 = OFF.
    float ai2_wall_precision          = 400.0f;   // 1/m² at zero gap (back face → wall)
    float ai2_wall_reach_m            = 0.15f;    // gap scale over which the flush hypothesis loses its weight
    // WALL as a competing per-point explanation (explaining away — see CountableBeliefParams). π_wall and the
    // extra wall-plane std. 0 = OFF (mixture stays box+clutter, i.e. the pre-existing behaviour).
    // Door CLEARANCE prior: nats of preference, at full flush, for the door mode facing INTO the room over
    // one facing into the wall. Scaled by the flush mixture weight, so it vanishes for a mid-room bed.
    float ai2_door_clearance_gain     = 3.0f;
    // INFERRED VOLATILITY (MODEL_HISTORY.md §3) — the HISTORY stage. Q becomes exp(ω) per DOF, inferred from
    // how much the belief actually moves, so retention grows with consistent experience and collapses when the
    // object genuinely moves. false ⇒ Q is the constant process_std_* exactly as before.
    // DETECTOR ENVELOPE (common/detectability): P(detect) is unimodal in projected fill — too far = too few
    // pixels to segment, too close = the object overflows the frame and the mask truncates. Drives BOTH the
    // viewpoint stand-off and the weight given to absence. Properties of YOLO+ZED, measurable from a tour
    // (log fill vs mask-present and fit the shoulders); the defaults are a conservative prior, not a fit.
    float detect_min_fill             = 0.10f;
    float detect_max_fill             = 0.60f;
    float detect_soft                 = 0.06f;
    bool  ai2_volatility_infer        = false;
    float ai2_volatility_lr           = 0.02f;
    float ai2_volatility_sigma        = 2.0f;
    float ai2_wall_explain_frac       = 0.25f;
    float ai2_wall_explain_sigma_m    = 0.05f;
    // WALL NO-CROSS (ONE-SIDED): the flush factor above is two-sided (drives the back-face gap → 0) and its weight
    // decays away from the wall, so a fit can end up CROSSING the wall (back extending past it into the wall/
    // exterior) with the flush factor too weak there to recover it. This one-sided term resists penetration ONLY:
    // active when gap = (back_centre − wall.p)·(inward normal) goes negative (crossed) or within WallNoCrossMarginM,
    // with a precision that GROWS with how far past — leaving flush (gap≈0) untouched. STRONG (a wall is a hard
    // physical boundary), continuous/soft (no clamp). wall.ok==false ⇒ inert. 0 = OFF.
    // LEGACY (flag-off) PATH ONLY: the persistent path does not read WallNoCrossPrecision / WallNoCrossMarginM (its hinge was
    // deleted, F1 amendment 11-24); its containment is CW1's support term on the footprint's corners (countable_containment.h).
    float ai2_wall_no_cross_precision = 2000.0f;  // 1/m² per m of penetration past the wall (>> the flush precision)
    float ai2_wall_no_cross_margin_m  = 0.0f;     // interior offset (m) inside which the constraint activates
    // [prior.attachment] stand-off (manifest; F1.4): the back face's typical real distance off its wall, mean and std (m).
    float wall_standoff_m     = 0.0f;
    float wall_standoff_std_m = 0.0f;   // 0 ⇒ none declared: the flush prior keeps its old form
    // [prior.placement] (manifest; final fix wave F2): the placement mixture's P(against a wall), normalised. nullopt ⇒ not
    // declared: the birth's placement mixture takes WallFlushPrior instead (rc::placement_prior; XP1 — no longer p = 1 implied).
    std::optional<float> placement_p_against_wall;
    // [prior.permanence] (manifest; F1 round 6): the volatility's hyperprior on the persistent path
    float move_rate_per_day = 0.0f, move_scale_m = 0.0f, move_scale_rad = 0.0f;
    float replace_share = 1.0f;   // GF2: [prior.permanence].replace_share (absent ⇒ 1, the single move slab)
    float ai2_process_std_m   = 0.005f;  // predict process-noise std, length DOFs (m/frame)
    float ai2_process_std_yaw = 0.01f;   // predict process-noise std, yaw (rad/frame)
    // Stale-belief aging (measurement-age → covariance). Nominal inter-frame period (s) of the mask stream,
    // used to convert the per-frame process noise Q into a RATE so Σ keeps inflating on the AGENT's own clock
    // while the sensor is silent (rc::ai::inflate_for_age). <=0 DISABLES it → the belief simply freezes on
    // stale (historic information-filter behaviour). A dead ZED/mask feed then reads as a growing Σ downstream.
    float ai2_age_nominal_dt_s = 0.0f;
    // ET1: T₀, the period every per-step quantity of the engine is stated per — Q, the jump probability, the volatility memory,
    // and the frame/cycle counts (BirthFrames, ExistenceRemoveFrames, DetectionAliveMaxFrames, MatchedFramesBeforeAging, KStable,
    // EpistemicCooldownCycles), which ET1 reads as NOMINAL PERIODS of looking or of time, not as cycles. AI2AgeNominalDtS when set,
    // else the belief's default predict period (CountableBeliefParams::predict_period_s, 0.1 s — the 10 Hz the counts were set at).
    float nominal_period_s() const { return ai2_age_nominal_dt_s > 0.0f ? ai2_age_nominal_dt_s : 0.1f; }
    // ET1 fix round 2 (N2): the mask detector's MEASURED within-cell ACF by scene time for this class, with its nominal-look map for
    // T₀ (common/capture_clock: LookAcf; mask_detection_table.h loads it from common/concept_manifest/mask_acf_by_time.csv). ⚠ In-sample
    // sensor measurement. A look's worth is the N_eff it raises (rc::capture::LookHistory). The agent refuses to start without it.
    rc::capture::LookAcf look_acf;
    // FX1 (per-channel ACF): the LiDAR carve's and the RGB contour's OWN measured within-cell ACFs (common/concept_manifest/
    // lidar_acf_by_time.csv, rgb_acf_by_time.csv; docs/superpowers/results/2026-12-05-lidar-rgb-acf.md), for those existence
    // channels' look histories. A class the channel's table does not measure (no table, or every bin undefined: contour
    // refrigerator/table, LiDAR table) BORROWS the mask ACF above, logged loudly at startup. ⚠ The LiDAR event is approximate
    // (the engine's verdict was not logged; the ai2 log now carries it, FX1).
    rc::capture::LookAcf lidar_look_acf, rgb_look_acf;
    // ET1 fix round 3 (I-a): a count set in frames at T₀, converted ONCE to effective independent looks under this class's ACF —
    // N_eff* = n_nom(count). Birth, removal and warm-up compare accumulated independent looks (LookHistory::d_eff) to it.
    float neff_of(float count) const { return look_acf.valid() ? float(look_acf.n_nom(double(count))) : count; }
    // Per-frame COMMON-MODE error (shared by all points of a mask → doesn't average out). The frame's
    // information saturates here, so N≈10⁴ correlated points can't collapse σ → calibrated posterior.
    float ai2_common_mode_pos_std  = 0.03f;  // shared position error (m); pose-chain cov adds to it
    float ai2_common_mode_size_std = 0.02f;  // shared size error w,h,H (m)
    float ai2_common_mode_yaw_std  = 0.03f;  // shared yaw error (rad)
    // Ego-motion → COMMON-MODE ("be still to UPDATE, else CONFIRM" — the VOR/fixation term). Routes the per-mask
    // ego-motion smear (a SHARED error) into the per-frame common-mode so Woodbury caps the frame's authority to
    // move the GEOMETRY MEAN: a moving frame confirms but can't reshape/reposition/rotate the bed; geometry
    // updates concentrate at stillness. Std growth per unit motion_dotd (m/s), CONTINUOUS (0 at stillness, no
    // gate). Reshape (w,h≡size) is the worst offender while rotating → size gain is largest. 0 disables a channel.
    // BB2 round 4: BASE's (902a59a4) tuned form, restored for the DEFAULT update path (bb2_continuous_update = false). The
    // flagged continuous path uses the measured camera timing model instead (countable_motion.h); the birth weight always does.
    // ⚠ The gains are not measured (an effective lag); ledgered, as in BASE.
    float motion_cm_pos_gain  = 0.10f;   // position (cx,cy) shared-error std per m/s of motion_dotd
    float motion_cm_size_gain = 0.20f;   // extent (w,h,H) shared-error std per m/s — the anti-RESHAPE lever
    float motion_cm_yaw_gain  = 0.12f;   // yaw shared-error std (rad) per m/s      — the anti-ROTATE lever
    // ── Robust ego-motion magnitude (BASE, ported 1:1 from chair_concept). motion_magnitude(inst) =
    // max(|motion_dotd|, ego_lin_mps + ai2_ang_lever_m·ego_ang_radps): a producer-INDEPENDENT motion signal built from
    // the robot's OWN camera linear/angular speed via the transform chain. It feeds the continuous common-mode above
    // (motion_cm_* · motion_magnitude · periphery) on the default path.
    float ai2_ang_lever_m   = 2.0f;    // rad/s → m/s lever (tangential speed of a bed ~this far away) for ego-motion
    float ai2_periph_ref    = 0.50f;   // centroid radius (focal-norm) at which the off-axis periphery penalty → 1 (also the
                                       // birth detectability's off-axis term, birth_evidence.h)
    float ai2_motion_ref_mps = 0.60f;  // motion magnitude (m/s) at which a fully-peripheral frame is fully unreliable
    // GF1 (2026-12-10): NO motion gate on the update. A moving frame updates like any other; the ego-motion smear it carries is the
    // interaction-matrix variance staged as the fresh (ρ = 0) latents u_cam / u_L (and chain_cov_* on the flag-off path), so a moving
    // frame's σ is inflated by what the motion costs, continuously, instead of the frame being thrown away AND its variance inflated
    // (the old confirm-only gate counted the same smear twice: 959 of 1034 bed rows were gated). Birth is continuous (frame_weight).
    // bb2_continuous_update now only chooses WHICH motion model feeds those variances.
    bool  bb2_continuous_update  = false;  // true ⇒ the measured timing common-mode (countable_motion.h); false ⇒ BASE's tuned MotionCm* gains
    // STATIC range weighting (motion-free): the common-mode error grows with view distance, so a far, vague
    // mask cannot resolve pose — orientation least of all (a far view confirms existence, can't rotate the
    // bed). Continuous, no gate. lat feeds R + position common-mode (m per m of range); yaw feeds the yaw
    // common-mode (rad per m), the binding term. Set 0 to disable. Range Z comes from the retina (mask_range).
    float ai2_range_noise_lat_per_m  = 0.02f;  // lateral deprojection std growth (m per m of range)
    // yaw / size: read only by the flag-off (per-frame Woodbury) path since shared-engine Task 5; the persistent latents'
    // camera marginal is the constant common-mode stds. lat also feeds the per-point R on both paths.
    float ai2_range_noise_yaw_per_m  = 0.03f;  // yaw common-mode std growth (rad per m of range)
    float ai2_range_noise_size_per_m = 0.08f;  // SIZE (w,h,H) common-mode std growth (m per m of range): a distant
                                               // mask can't reshape/inflate a converged bed (freezes geometry afar)
    // GF1: no truncation gate. A mask cut by the image border bounds the visible extent from below; it does not measure it. The one
    // channel that reads an extent off the cloud's edge, the observed top (z_top_obs), is a CENSORED observation on a clipped frame
    // (CountableFrame::top_censor): the pull from above is dropped, the lower bound stays (the points themselves).
    int   ai2_gn_iters        = 4;       // Gauss-Newton iterations per frame
    std::string ai2_csv_path  = "";      // if non-empty, append per-cycle belief (state + Σ diag + mask R) to CSV
    // The DETECTOR's truth table (rc::probe) — one row per cycle per instance: viewpoint, framing, and what
    // YOLO did about it. Separate file, shared format across agents; see common/detect_probe/detect_probe.h.
    // ON by default: this is the dataset the removal channel's p_detect has to be calibrated against, and a
    // knob that defaults off produces a file nobody has when the question is finally asked.
    std::string detect_probe_csv_path = "etc/detect_probe.csv";
    // The per-update TRACK LOG (common/track_log/track_log.h): one row per belief-update cycle per owned instance — room-frame
    // pose and extents, their stds, existence, the evidence used, the robot pose. Empty = off. A relative path is under the
    // agent's working directory; the tour runner collects etc/track_log.csv of every object agent into the run dir.
    std::string track_log_path = "etc/track_log.csv";
    // Anisotropic per-point R (PRECISION_AS_INFORMATION.md Stage 1). Replaces the scalar per-point variance with
    // the deprojection noise projected on the SDF normal → a grazing view carries ~0 yaw information by
    // construction (no obliquity/range yaw gains needed). The 4 constants are PHYSICAL (ZED sensor), not tuning.
    float pixel_sigma_over_f     = 0.0015f;  // σ_px/f → transverse std per m of range
    float depth_sigma0_m         = 0.006f;   // depth std floor (m)
    float depth_sigma_range_coef = 0.004f;   // depth std growth (m per m² of range)
    float model_sigma_m          = 0.010f;   // residual model std floor (m)
    // a1′+a2′: weighted 2-D footprint residual + shared depth-affine nuisance (replaces the moment channel; the
    // real grazing-yaw fix). depth_bias/scale_std are the ZED depth-affine priors (physical). See belief params.
    bool  camera_visibility      = false;   // Model.CameraVisibility (TB1 round 1, C1): CountableBeliefParams::camera_visibility
    bool  face_occlusion         = false;   // Model.FaceOcclusion (step 3, 2026-12-20): CountableBeliefParams::face_occlusion
    bool  lidar_face_observations = false;   // Model.LidarFaceObservations (2026-12-20): CountableBeliefParams::lidar_face_observations
    bool  room_axis_quarter      = false;   // Model.RoomAxisQuarter (2026-12-21): CountableBeliefParams::room_axis_quarter
    bool  size_from_prior        = false;   // Model.SizeFromPrior (2026-12-21): CountableBeliefParams::size_from_prior
    bool  face_resolved          = false;   // Model.FaceResolved (2026-12-20): CountableBeliefParams::face_resolved
    bool  face_observations      = false;   // Model.FaceObservations (step 3b, 2026-12-20): CountableBeliefParams::face_observations
    bool  mask_complement        = true;    // Model.MaskComplement (2026-12-23): false = no camera mask-complement term (live counterpart of replay --no-complement)
    bool  footprint_residual     = false;
    // C2v symmetry-quotient chart (PRECISION_AS_INFORMATION.md Stage 3): optimise the footprint in [s,a₁,a₂]
    // so the 4 box representatives collapse to one point — no fold/flip/mode-accumulator, no 90°/180° yaw snaps,
    // and σ_yaw diverges honestly near-square. Global (set once at startup). Pairs with footprint_residual.
    bool  quotient_chart         = false;
    float depth_tilt_std         = 0.020f;   // shared per-frame depth tilt prior std (m/rad) — the yaw nuisance
    float depth_bias_std         = 0.015f;   // shared per-frame depth bias prior std (m)
    float depth_scale_std        = 0.010f;   // shared per-frame depth scale prior std (fraction)
    // EXPERIMENTAL birth-surprise probe (read-only): read residual_concept's `grid` node as an unexplained-
    // occupancy (surprise) field, cluster it, and LOG uncovered high-surprise regions next to the tracker's
    // birth decision — to check whether surprise flags births cleanly before it drives the lifecycle. OFF = no
    // read, no log, zero cost. See birth_surprise_probe.h. Writes etc/birth_surprise.csv when on.
    bool birth_surprise_probe = false;

    // ── YOLO-INDEPENDENT LiDAR first-hit range factor (common/ai_belief/lidar_ray_factor.h) ───────
    // Second, sensor-independent evidence channel: lidar3D returns landing on the bed (legs + rim) pin the
    // extent and centre in METRIC range, ALONG the viewing ray — an error mechanism uncorrelated with the
    // YOLO segmentation, so it attacks the mask-erosion under-size the mask cannot self-correct. Consumes
    // the lidar3D media plane via ConceptLidarIngestor; dormant (no DDS participant) while precision == 0.
    float lidar_precision       = 0.0f;   // per-ray range precision (1/m², ≈1/σ_range²); 0 = OFF
    // Low "bpearl" LiDAR as a SEPARATE per-device ray-set (own origin, occlusion-aware first-hit; sees the legs
    // the high helios grazes over). Summed into the SAME GN as helios — NOT merged (merging loses the origin the
    // ray geometry needs). Also feeds the existence leg-occupancy carve from its own origin. 0 = OFF (helios only).
    float lidar_bpearl_precision = 0.0f;
    float lidar_robust_c_m      = 0.05f;  // Cauchy scale (m): returns this far off the surface fade out
    float lidar_select_margin_m = 0.10f;  // pre-select returns within (birth half-extent + margin), all z up to top
    float lidar_coverage_n0     = 60.0f;  // LiDAR ray count for FULL weight; fewer → proportionally down-weighted
    // Angular-coverage weighting: precision ×= (1−R)^p, R = mean-resultant length of return bearings about the
    // centre. p=0 disables (flat), p=1 = pure circular variance. Down-weights ONE-SIDED sweeps (which over-
    // commit the near-square w↔h mode from a single view); the recursive belief still accumulates over an orbit.
    float lidar_coverage_ang_power = 1.0f;

    // ── Per-frame innovation likelihood (GF1; replaced the MaxStepM step guard) ─────────────────────────────────────
    // A frame is an INLIER (innovation ν ~ N(0, P̄ + R)) or an OUTLIER (ν ~ N(0, κ(P̄ + R)): a corrupted mask cloud, a one-sided
    // LiDAR run-away). The posterior inlier weight tempers the frame's likelihood (rc::fe::inlier_weight, countable_frame_fe.h). Model
    // parameters, not a bound: π_o is how often a frame is that wrong, κ how much wronger than its own noise.
    float frame_outlier_rate      = 0.0f;   // π_o, DERIVED (no key): clutter/(clutter + mean P_D) of the class's detection table (or the generic Jeffreys prior) = the share of masks that are false associations
    // "STABLE" needs information, not only stillness: ½log|Σ₀| − ½log|P| (nats) the posterior must have gained over the class prior.
    // ⚠ the verdict is a threshold by nature (state_eps, K_stable already are); this one says "measured at all".

    // ── Coverage / traction (EXISTENCE_BELIEF_PLAN.md) ────────────────────────────────────────────
    // Grow-only pull from on-plane mask points the mixture ceded to clutter, so a model under-covering a
    // large mask grows to explain it (fixes countable_1.png). 0 = OFF.
    float coverage_precision  = 0.0f;
    float coverage_robust_c_m = 0.15f;

    // ── Free-space / VACATE (EXISTENCE_BELIEF_PLAN.md Step 4) ──────────────────────────────────────
    // The counter-force that BOUNDS coverage. A LiDAR beam that traverses the TOP-SLAB z-band and continues
    // beyond (endpoint past the far face) demonstrates that slab region is EMPTY → a shrink-only pull retreats
    // the bedtop boundary past the empty crossing. Coverage occupies where masked; free-space vacates where
    // the beam passed through. Together they settle the extent where camera and LiDAR agree, so coverage can
    // no longer run away onto clutter. 0 = OFF. Needs the LiDAR sweep staged (auto-staged whenever this OR
    // LidarPrecision > 0).
    float free_space_precision = 0.0f;

    // ── Footprint SECOND-MOMENT factor (countable_belief.h) ───────────────────────────────────────────
    // Measures (w,h,yaw) from the top-band cloud's 2D inertia tensor and folds it as a linear Gaussian factor —
    // the escape from the clutter-trap that leaves a dense, bigger/yawed mask unable to rotate/resize the box
    // (beds_5.png). Also seeds (w,h,yaw) at birth. yaw pull scales with extent anisotropy; capped by the
    // range-driven common-mode. 0 = OFF (baseline unchanged).
    float footprint_moment_precision = 0.0f;
    // GENTLE range term (m per m of range): shared per-frame moment variance grows as (this·range)². Much
    // smaller than AI2RangeNoiseSizePerM because a global footprint fit is range-robust; it makes the moment
    // accumulate over frames (stable) rather than snap to each frame's footprint.
    float footprint_moment_range_per_m = 0.03f;

    // ── FE attention / surprise dynamics (active-perception trigger) ───────────────────────────────
    // Baseline EMA rates: DOWN fast (consolidate a better fit), UP slow (a sustained mismatch — the bed
    // moved — stays surprising long enough to attend); surprise = smoothed positive gap FE−baseline.
    float fe_baseline_adapt_down = 0.05f;
    float fe_baseline_adapt_up   = 0.005f;
    float fe_surprise_smooth     = 0.10f;
    // Ego-motion (motion_dotd) coupling: moment variance grows by (this·motion_dotd)² so a "going-away/rotation"
    // frame (degraded/split mask) can't reshape the established fit; the mode accumulator is halved at
    // motion_dotd = OrientationMotionRef. The observed reshapes/flips all arrived on motion frames.
    float footprint_moment_motion_gain = 0.30f;
    float orientation_motion_ref       = 0.50f;
    // Grazing-view yaw stability (CSV rogue-rotation fix). The continuity fold (canonicalize, fixed yaw scale) and
    // the per-point obliquity yaw cap (kObliquityYawGain in countable_fitter.cpp) were validated live 2026-07-11 and
    // are now always on — no flags. The MOMENT-channel backoff below is still A/B.
    // obliquity_moment_gain: same view-angle backoff, but on the MOMENT channel — moment_extra_var +=
    //   (gain·(1/|cosθ|−1))². The per-point cap only protects the GN; the CSV rogue rotations came in on the
    //   MOMENT channel (dyaw_moment), which the per-point cap never sees. A grazing/foreshortened frame biases the
    //   2D inertia → back the whole moment off, not just its per-point yaw. 0 = OFF.
    float obliquity_moment_gain        = 0.0f;
    // footprint_moment_completeness_gain / _min_completeness: forwarded to CountableBeliefParams — inflate the moment
    //   measurement variance as the observed footprint area falls below the believed area (partial view). This is
    //   the direct fix for the going-away / detour-return yaw snap (ai2_log.csv: completeness≈0.01). 0 = OFF.
    float footprint_moment_completeness_gain = 0.0f;
    float footprint_moment_min_completeness  = 0.02f;

    // ── Appearance-based FRONT (door) detection + yaw resolver ─────────────────────────────────────
    // A bed's square-ish footprint + wall-flush leave the YAW discrete-ambiguous (geometry can't tell which
    // way the DOOR faces). The door is an APPEARANCE feature (handle + seams = strong vertical lines), so we
    // project the FITTED box into the live ZED RGB, score vertical-edge energy per visible face, and fold the
    // winning face's bearing into the belief's sequential-Bayes door-mode resolver (CountableBelief::resolve_front).
    // Because it uses the belief's own box (not YOLO's mask) it keeps working when the robot is too close for YOLO.
    bool  front_detect_enabled   = true;    // master switch: subscribe to ZED RGB + run detect_front/resolve_front
    // The classifier-free existence channel: score the believed silhouette against the RGB's own gradient
    // and against the DEPTH plane's agreement with the predicted range. Independent of front_detect —
    // either one alone is reason enough to bring the camera planes up.
    bool  contour_check_enabled  = true;
    float front_min_face_area_px = 900.0f;  // min projected face area (px²) to score for door-ness
    float front_min_confidence   = 0.10f;   // min door-ness margin (max−second)/(max+eps) for detect_front to emit
    bool  front_log              = false;    // log each adopted door-mode flip / accepted cue

    // ── Existence / removal (common/existence_belief.h) ───────────────────────────────────────────
    // Each cycle carve the LiDAR sweep against the bed footprint → occupancy/free-space log-odds; remove
    // when P(occupied) < removal_prob. Evidence-based, not a miss counter. OFF by default (a mis-removal
    // deletes furniture); enable to replace merge-only removal.
    bool  existence_removal_enabled = false;
    bool  existence_carve_parts     = false;  // LiDAR carve against the class's composed parts, not the solid fitted box
    // Camera attributes, LiDAR measures (spec 2026-11-15 lidar-measures §7c, rev 3): the belief carries persistent shared
    // errors (CountableBeliefParams::persistent), counts the class prior once, and on a GATED camera cycle with an assigned
    // mask runs a LiDAR-only update whose rays are weighted by the mask's membership. false ⇒ byte-identical to before.
    bool  lidar_measures_on_gated   = false;
    // NI1 (spec 2026-12-11 object non-interpenetration): Model.NonInterpenetration — REQUIRED, no default (the loader refuses a
    // config without it). true ⇒ the PUBLISHED pose is projected out of its neighbours' solids (R12; CountableBelief::project_published).
    bool  non_interpenetration      = false;
    int   gn_trace                  = 0;       // Model.GnTrace (diagnostic; 0 off)
    // Model.ReplayDump (diagnostic, shared-engine plan rev 2 Task R1): with LidarMeasuresOnGated, write every call that changes
    // a persistent belief (seed, frames, predicts, …) to etc/replay/<node>_<run>_<serial>.bin for tools/replay. No model effect.
    bool  replay_dump               = false;
    // Measurement only (spec 7c.8 a0, plan Task 15b): with LidarMeasuresOnGated, write label_dump.csv (one row per Helios
    // return in the select box: the camera label inputs) next to AI2CsvPath. Changes no behaviour.
    bool  label_dump_enabled        = false;
    // Measurement only: grow the DUMP's select region (XY radius and z-band) by this many metres to expose the far tail;
    // the fit's LiDAR selection is untouched.
    float label_dump_margin_m       = 0.0f;
    // eps_px (spec 7c.8 a0): the camera mask's pixel-error rate, MEASURED per class (countable_concept/tools/eps_px_measure.py).
    // No default; with LidarMeasuresOnGated the loader refuses a value outside (0, 1/2) (refuse_bad_beam_config).
    double mask_pixel_error_rate    = 0.0;
    // The floor's known-surface σ (spec 7c.8 rev 3.3.8): the floor enters the beam's foreign density p_f with this σ. No
    // default; with LidarMeasuresOnGated the loader refuses a value ≤ 0 (refuse_bad_beam_config).
    double floor_sigma_m            = 0.0;
    float existence_removal_prob    = 0.12f;  // decision boundary: remove when L < log(p/(1−p))
    float existence_out_of_room_gain = 1.5f;  // |ΔL| per evidence cycle while the centre is outside the room (chair's value)
    // rho: frame-to-frame correlation of MISSES. 0 = independent trials (the historic behaviour and
    // the default); opt in only with a value MEASURED from this agent's own log. Added 2026-08-11
    // when the shared rc::exist::RemovalPolicy showed bed and cabinet were the only two
    // agents without the knob at all — a silent divergence, not a decision.
    float existence_frame_correlation = 0.0f;
    float existence_logodds_max     = 4.0f;   // clamp |L| so evidence stays finite AND recoverable
    float existence_detection_prob  = 0.85f;  // P(beam through OCCUPIED footprint returns from it)
    float existence_clutter_prob    = 0.05f;  // UNREAD since EX1 (table clutter in update and gain); parsed for old configs
    float existence_sensor_sigma_m  = 0.03f;  // LiDAR range σ (m) for the soft occ/free surface split
    int   existence_remove_frames   = 15;     // debounce: require the removal decision this many consecutive
                                              // cycles before deleting (transient association hiccups don't remove)
    // ABSENCE evidence degradation (no gate). "Predicted-visible but no mask/return there" is weak evidence of
    // removal when the sensor likely could not resolve the object anyway — a distant view (small projection /
    // sparse beams) or a largely-occluded one. So the FREE/absence half of BOTH channels is scaled by a
    // confidence factor c = (range_ref/range)^power (capped at 1) × visible_fraction, degrading it continuously
    // with range and occlusion while OCCUPANCY stays fully informative (a distant detection still confirms).
    // This is P(detect|present) falling with range, the codebase's "range→precision, not a gate" pattern.
    float existence_absence_range_ref_m = 2.5f;   // range (m) below which absence is trusted at full weight
    float existence_absence_range_power = 2.0f;   // decay exponent (2 ≈ angular-area ∝ 1/range²); 0 disables
    // (EG1: existence_verify_surprise / verify_surprise_smooth / existence_verify_gain are RETIRED — the verify pull is the
    // offer's I(E;Y) from P(exists) and the face's P(detect); their keys are refused, countable_sections.h kRetiredKeys.)
    // LiDAR carve: the WHOLE solid box z∈[0,H] from each available ray-set (helios + bpearl), OCCUPANCY only.
    // Free-space is model-consistent for a solid bed (unlike the thin-plate tabletop this was cloned from),
    // but removal deliberately stays the camera silhouette's job — it HOLDs out-of-FoV, so an unseen bed is
    // never deleted. There is no leg carve: a bed has no legs.

    // ── "Is this really a bed?" plausibility filter + soft singleton (model-evidence mis-detection reject) ─
    // A YOLO "bed" mis-detection (e.g. a ~70 cm elongated cabinet) contradicts the bed shape priors
    // (square-ish footprint, tall) → poorly explained by the bed model → high free energy. Rather than a hard
    // `if (H<1) reject`, the candidate's class probability gates BIRTH (scales the tracker's birth evidence) and the
    // fitted shape's class evidence Λ is the CLASS factor of existence (existence = occupancy × class; own log-odds,
    // own debounce, apply_class_factor). A per-room CARDINALITY prior (a kitchen has ~one hood) and a mutual exclusion between
    // hypotheses that claim the SAME data (merge's one_or_two) replace the old distance-blind singleton (VO1). All continuous, all bounded, no cuts.
    bool  countable_filter_enabled   = true;    // master switch for the whole plausibility filter
    float plaus_aspect_scale      = 0.15f;   // aspect_ok = exp(−(|w−h|/(w+h)/scale)²): ~1 square, →0 elongated
    float plaus_size_scale        = 0.15f;   // size_ok  = exp(−((w−fp)²+(h−fp)²)/(2·scale²)); fp = AI2PriorFootprintM
    float plaus_height_min        = 1.20f;   // height_ok logistic centre (m): →1 tall, →0 below ~1 m ("70 cm improbable")
    float plaus_height_soft       = 0.15f;   // height_ok logistic softness (m)
    float plaus_fe_ref            = 2.0f;    // "healthy bed fit" FE reference — NEEDS LIVE TUNING (≈ a good bed's mean_energy)
    float plaus_fe_scale          = 1.0f;    // fit_ok = exp(−max(0, FE−FeRef)/FeScale)
    float plaus_height_prior_gain = 2000.0f; // short-height prior precision (1/m²) per (deficit/soft) below HeightPlausibleMin; 0 = OFF
    float cardinality_rate        = 0.0f;    // VO1: the class's count per room, zero-truncated Poisson(λ) (manifest [prior.cardinality]; 0 = none declared). Replaces SingletonInhibition.
    bool  countable_filter_log       = false;   // log per-instance plausibility / evidence / existence-delta each cycle

    // ── RT-edge covariance upload ─────────────────────────────────────────────────────────────────
    // Upload the bed pose covariance onto the room→bed RT edge (rt_covariance_att, 6×6 SE3), mapped from
    // the belief's full Σ over [cx,cy,H,w,h,yaw]: x←cx, y←cy, z←H/2, yaw←ψ; roll/pitch are unobservable (large).
    // rt_cov_scale calibrates the raw variance toward NEES≈1.
    float rt_cov_scale     = 1.0f;
    // Object-anchor observation: publish this frame's ROBOT-frame fit (z_o) so room_concept can use the
    // bed as an SE(2) pose landmark. OFF by default (consumer side is also flag-gated + defaults OFF).
    bool        publish_object_obs = false;      // Concept.PublishObjectObs
    std::string object_obs_frame   = "body";     // Concept.ObjectObsFrame (localizer base node)

    // ── Multi-instance birth/associate/death (shared rc::InstanceTracker) ─────────────────────────
    // "bed" masks are associated to instances by a covariance-gated global 1-to-1; an unexplained mask
    // spawns a new bed. There is NO death-by-occlusion: a bed is large static furniture, so a long
    // occlusion is not absence. An instance leaves only via the MERGE operator (two beds cannot share
    // space) or the existence-removal channel (countable_existence.cpp). Keep birth_min_sep large so no two
    // bed centres can sit that close.
    float tracker_gate_mahalanobis = 9.0f;    // χ²₂ gate (~3σ) for a mask↔instance match once it has a cov
    float tracker_gate_fallback_m  = 0.50f;   // metric XY gate (m) before an instance has a usable covariance
    // Detection-noise std R (m) added to the fit cov in the Mahalanobis gate (S = P + R²I). For a bed
    // the YOLO mask CENTROID sits well off the fitted geometric CENTRE under a partial view (~0.2–0.5 m),
    // so R must cover that offset or the overconfident fit (σ ~mm) rejects its own real detection.
    float tracker_detection_noise_m = 0.35f;
    float recall_pi_move = 0.05f;              // Tracker.RecallPiMove — class prior that a remembered bed was MOVED (guess; learned in step 4)
    float recall_log_prior_new = 0.0f;        // Tracker.RecallLogPriorNew — log prior of "new bed" vs one recalled candidate
    // ── The graph consumers' channels a class may publish beyond the common set (K2b: what the legacy chair agent published,
    //    so the chair keeps every consumer when it runs on this binary). Every one defaults to the pre-K2b behaviour. ──
    // Concept.MeshPath: the display mesh, relative to the meshes root as mesh_path_att wants it; empty = the class-folder convention
    // <cls>_concept/meshes/<cls>.obj. The chair needs its own: the legacy chair.obj has the backrest at −y, and every consumer
    // (viewer3d, language_agent's canvas) draws a unit mesh at the node's yaw, whose +y is the BACK on this binary.
    std::string mesh_path;
    std::string look_attrs = "table";   // Concept.LookAttrs: the typed attribute family of the controller's look contract (table | chair)
    bool  appearance_enabled = false;   // Concept.AppearanceEnabled: colour belief → mesh_color_rgb, color_name, color_prob
    bool  thumbnails_enabled = false;   // Concept.ThumbnailsEnabled: the best crop per viewing angle on "<class>_thumbs" (ltom)
    bool  approach_enabled = true;      // Concept.ApproachEnabled: the generic aff_<name>_approach (object_approach.h); every class offers it
    float approach_value = 0.3f;        // Concept.ApproachValue: what the consumer ranks the approach offer on before the robot arrives
    float approach_arrival_m = 0.25f;   // Concept.ApproachArrivalM: the controller's goal_threshold, where the offer's value halves
    float approach_sigma_k = 2.0f;      // Concept.ApproachSigmaK: stand-off margin in σ of position (2 = ~95 %, as residual_concept)
    bool  epistemic_offer_enabled = true;   // Concept.EpistemicOfferEnabled: false = no viewpoint offer (AuRo C3(b) comparison arm)
    bool  changed_object_enabled = false;   // Concept.ChangedObjectEnabled: ghosts at remembered spots + same_as identity links
    float link_pi_move = 0.10f;         // Tracker.LinkPiMove — per-visit P(a remembered object was moved)
    float link_pi_gone = 0.10f;         // Tracker.LinkPiGone — per-visit P(a remembered object left the room)
    float link_lambda_new = 0.10f;      // Tracker.LinkLambdaNew — per-visit rate of a NEW object arriving
    float ghost_evidence_gain = 0.15f;  // Tracker.GhostEvidenceGain — |ΔL| per look at a ghost's spot (the legacy chair's Existence.EvidenceGain, ported unchanged)
    // BIRTH A/B (Tracker.BirthModel, default "base"). base: the tracker's streak to tracker_birth_frames. pmb (countable_pmb.h): a
    // candidate's r from the undetected intensity (Tracker.LinkLambdaNew per visit, decayed by looking) against the MEASURED detector
    // (Model.MaskDetectionTable: the P_D-by-visibility table, ρ, the residual clutter and the class confusions; no default), node
    // at r > ½. Both rates are in-sample, flagged.
    std::string birth_model = "base";
    int   tracker_birth_frames      = 8;      // base: frames a mask must stay unexplained before spawning an instance
    std::string mask_pd_table_path;           // pmb: Model.MaskDetectionTable
    bool pmb_birth() const { return birth_model == "pmb"; }
    // FUSED BIRTH (EXPERIMENTAL, off by default): let residual-grid SURPRISE MASS under a detection accelerate its
    // birth. Per frame a detection contributes birth_evidence = 1 + gain·(m/(m+ref)) toward the birth_frames
    // boundary, where m = residual mass within radius of the detection (birth_surprise_probe.h). A CORROBORATED
    // detection (real object → high unexplained-occupancy) crosses in ~1-2 frames; an UN-corroborated / phantom
    // detection (m≈0 → evidence 1.0) still serves the full birth_frames debounce → phantoms are NOT made easier,
    // only real births faster. Birth = evidence-to-a-boundary (residual raises the prior), not a fixed counter.
    bool  birth_fusion          = false;
    float birth_fusion_gain     = 6.0f;   // max extra evidence/frame at full corroboration (0 ⇒ baseline)
    float birth_fusion_mass_ref = 8.0f;   // residual mass at which corroboration is half-saturated (m/(m+ref))
    float birth_fusion_radius_m = 0.50f;  // window (m) for the residual-mass sample under the detection
    float tracker_birth_min_sep_m   = 0.60f;  // a birth must be ≥ this (m) from every existing bed
    // SELF-BODY birth term (common/self_body/self_body.h): multiply a ZED detection's birth evidence by the fraction of its
    // points that lie outside the robot's own body (Φ(s/σ), σ = AI2SigmaBaseM). false only for A/B.
    bool  birth_self_body = true;
    // GF2 λ̂ (spec 2026-12-14): OWNER RULING 2026-12-14 — λ̂ is computed and LOGGED (track log lambda_hat) but NOT applied to R.
    // The replay on tourDV/DW/DX/DY put λ̂ < 1 on every class (chairs 0.37 … bed 0.92): innovations see frame-to-frame scatter,
    // while the error against GT is a persistent bias innovations cannot see, so λ̂·R would make σ more over-confident.
    bool  noise_scale_in_r = false;
    // Physical exclusion: collapse two instances whose oriented footprints overlap by ≥ this fraction of
    // the SMALLER footprint (two beds cannot share space). 0 disables the merge.
    bool  tracker_one_question = false;         // Tracker.OneQuestion (spec 2026-12-26 one-question §4.1): explain before birth; absent ⇒ off
    float tracker_merge_overlap = 0.05f;
    float tracker_merge_split_prob = 0.0178f;   // RO5 r2: Tracker.MergeSplitProb (⚑ flagged, see countable_merge_explain.h)
    float tracker_merge_log_prior_two = 0.0f;   // RO5 r2: Tracker.MergeLogPriorTwo
    float merge_clutter_rate = 0.0f;            // RO5 r1: the class's measured λ_fa (loaded and checked at config load)
    // Default geometry for a bed BORN from a mask, used only when no birth burst is available
    // (see birth_frag_* below); the belief refines from here.
    float tracker_birth_width_m  = 1.0f;
    float tracker_birth_depth_m  = 0.6f;
    float tracker_birth_height_m = 0.75f;
    // The LiDAR select-band TOP, a compute band (PR1c): it must not cut the body, so it sits at a chosen upper predictive
    // quantile of H, which is NOT the class height. <= 0 = absent: the band top is tracker_birth_height_m (every other class).
    // tracker_birth_height_m stays the class-mean birth height (PMB class box, exclusion band, published height_m, RT z).
    float lidar_select_top_m = -1.0f;

    // ── BIRTH FRAGMENT: keep the probation burst (common/birth_fragment/birth_fragment.h) ─────────────
    // A candidate matures over tracker_birth_frames observations; until now every mask cloud seen on the way
    // was discarded and the instance was seeded from ONE frame's centroid plus the constants above. Banking
    // the burst buys two things: geometry measured from the object (above all the HEIGHT — the constant
    // 0.75 m sits below plaus_height_min=1.20 and far from ai2_prior_height_m=1.90, so every real bed
    // was born implausible and had to climb out), and the right to REFUSE a birth before it reaches DSR.
    bool  birth_frag_enabled  = true;
    float birth_frag_cell_m  = 0.03f;    // dedup grid for the burst (finer than the bank: a burst is short)
    int   birth_frag_max_pts  = 20000;    // hard cap per candidate; a lingering blob cannot grow without bound
    // LOCAL CONSISTENCY δ (ms), the Khronos fragment criterion: observations may only be fused as one view of
    // one object if they are close enough in time that neither localization error nor scene change matters.
    // A candidate whose burst spans longer (a blob flickering in and out across a room traverse) still births
    // on its streak, but its cloud is discarded and the constants above are used. 0 disables the test.
    std::uint64_t birth_frag_delta_ms = 4000;
    // ADMISSION on the accumulated burst. CountableBelief::candidate_plausibility is already applied
    // per-frame as a birth-evidence multiplier, but there it sees ONE partial view whose z-range understates
    // the height — biasing it against genuine beds. Re-run on the union it measures the real extent, and
    // becomes a decision rather than a weight: below this, the birth is refused outright instead of being
    // created and later retracted by the plausibility→existence channel. 0 disables the refusal.
    float birth_admit_plausibility = 0.35f;

    // ── Ricoh-360 attention gate ──────────────────────────────────────────────────────────────────
    // A ricoh (depth_var>0) 360-RGB YOLO detection is bearing-only: it never births or fits, it only raises
    // attention (process_ricoh_bearings) so the robot seeks a good ZED view.
    float ricoh_attention_conf = 0.60f;   // min YOLO confidence for a ricoh detection to raise attention
    // Ricoh attention association gates (process_ricoh_bearings): small margins on the physical angular size /
    // range roughness when deciding whether an unassigned ricoh bearing already matches a known bed.
    float ricoh_attention_angle_margin_rad = 0.05f;  // extra angular tolerance on the bed's angular half-size
    float ricoh_attention_range_band_m     = 1.0f;   // extra range band (ricoh range is rough/indicative)

    // ── PERIPHERAL (ricoh-360) EXISTENCE CONFIRMATION — CONFIRM-ONLY, never absence ────────────────
    // A depth-filled ricoh slice that MATCHES a live instance is evidence the object is still there,
    // and until now it was DISCARDED: process_ricoh_bearings set `assigned = true` and moved on, so the
    // whole peripheral channel only ever surfaced UNassigned detections as attention targets. A 360°
    // camera seeing a known object is real persistence evidence; throwing it away is not conservative,
    // it just means the object is kept alive solely by the front camera it may not be facing.
    // ★CONFIRM-ONLY IS THE INVARIANT, not a simplification. e_free is always 0 here: a ricoh MISS must
    // never charge absence, because the 360 detector's p_detect for a given object at a given range is
    // uncharacterised, and absence weighted by an unknown p_detect is exactly the ratchet that has bitten
    // this fleet repeatedly (phantom-stale-gate-verdict, lidar-absence-outvotes-camera). Positive-only
    // evidence cannot delete anything; the worst it can do is keep a real object alive longer.
    // ★OFF BY DEFAULT. It moves the existence channel, so it ships dark and gets turned on per agent
    // after an A/B on that agent's own log.
    bool  ricoh_confirm_enabled        = false;   // Concept.RicohConfirmEnabled
    // Detector rates for the RICOH, deliberately NOT the ZED's: a 360 panorama at a fraction of the
    // angular resolution has both a lower hit rate and a higher false-positive rate. Conservative
    // defaults — a confirmation is worth clearly less than a foveal one (log(0.6/0.15) = 1.39 nats vs
    // the ZED's log(0.85/0.05) = 2.83). Fit them from the agent's own log before trusting them.
    float ricoh_confirm_detection_prob = 0.60f;   // Concept.RicohConfirmDetectionProb
    float ricoh_confirm_clutter_prob   = 0.15f;   // Concept.RicohConfirmClutterProb

};

// Fill a CountableConfig from a RoboComp ConfigLoader (all keys optional, defaults above — except
// Concept.Class, which is required: loading exits with an error when it is missing or empty).
CountableConfig load_countable_config(const ConfigLoader& cfg);

// The class's concept manifest, relative to the agent's CWD (<class>_concept/), not to src/.
inline std::string countable_manifest_path(const std::string& concept_class)
{ return "../common/concept_manifest/" + concept_class + ".concept.toml"; }

// Cross-check common/concept_manifest/<class>.concept.toml against the priors etc/config.toml actually
// produced. Read-only, startup-only: the manifest is NOT authoritative yet — this measures whether it could be.
bool verify_countable_manifest(const CountableConfig& out, const std::string& path);

// PR1c: the size prior's single source, as a CHECK. Compares the config's footprint / depth / height priors and the three Tracker.Birth*
// defaults (the width and depth ARE the footprint prior, the height is the select band's top, manifest [prior.height] band_top_m) with the
// manifest. Returns the number of keys that DIFFER or are MISSING (0 = in step); each is printed. countable_manifest_drift_test fails on != 0.
int countable_size_prior_drift(const CountableConfig& out, const std::string& path);
// K2c: a class whose manifest declares [shape] symmetry = "c2v" must run only model terms invariant under that group, or the sheets
// it identifies stop being one body (the plain chart then needs the quotient chart). Returns the first offending key ("" = none):
// the w/h size priors must be one distribution (AI2PriorDepthM / AI2PriorDepthStd unset or equal to the footprint's; the class
// box-fit errors fit_error_w_m = fit_error_h_m), and no channel may read a front or a back: the wall terms of the back face
// (WallFlushPrior, AI2WallPrecision, WallNoCrossPrecision, a [prior.attachment] stand-off), the front cue
// (FrontDetectEnabled), the fronted approach (ApproachEnabled) and the yaw-binned thumbnails (ThumbnailsEnabled). The flush reach
// (AI2WallReachM) is inert once those are off (and flush_posterior is 0 for a symmetric belief), so it is not refused.
std::string symmetric_config_violation(const CountableConfig& c);

/// The sides a class offers its approach from. A class with a front (its −y face)
/// is approached from its own front/left/back/right; a c2v-symmetric class has no front, so from its four box faces named
/// by room axis (xp, yp, xn, yn) — invariant under its symmetry, which is why the approach is NOT refused for it.
///
/// ★[prior.clearance]'s face (AP1 round 2): the manifest names WHICH face is the clearance face (face = "front", gain_nats), the
/// belief's yaw says WHERE it points (front = the −y face). The two combine as a probability, not a switch: under the yaw
/// posterior each of the four sides is the front with P_k (approach::front_probabilities), and the side leading the offer is the
/// one of highest expected value, P_k plus robot-nearness weighted by the doubt (object_approach_options.h). A class with no
/// clearance face (c2v: table, hood) is Frontless and never uses these probabilities.
[[nodiscard]] inline rc::pragmatic::ApproachSides approach_sides(const CountableConfig& c)
{
    return c.shape_symmetric ? rc::pragmatic::ApproachSides::Frontless : rc::pragmatic::ApproachSides::Fronted;
}
// F1 round 9 (a): does the birth seed this class's back face on the nearest wall (CountableFitter::birth_on_priors)? Only a class
// that DECLARES a back-face attachment — a flush prior (Model.WallFlushPrior > 0) or a stand-off ([prior.attachment]
// standoff_std_m > 0) — and never a c2v class (it has no back face: the seed would distinguish its yaw sheets). Every other class
// is seeded from its cold-start footprint (the cloud's centre and extents). k2c_table: the wall seed moved every table 1.0–1.3 m
// off its detection cloud, and the first update froze it there.
inline bool birth_on_wall(const CountableConfig& c)
{
    return (c.ai2_wall_flush_prior > 0.0f or c.wall_standoff_std_m > 0.0f) and not c.shape_symmetric;
}
// TB1 round 1 (I1): the class size prior as components over (H, w, h) for the birth seed's conditional extent
// (rc::manifest::conditional_unseen_extent): the manifest's mixture, or the single Gaussian of the AI2Prior* keys.
inline std::vector<rc::manifest::SizeComponent> seed_size_components(const CountableConfig& c)
{
    if (not c.size_mixture.empty()) return c.size_mixture;
    const double dm = c.ai2_prior_depth_m > 0.0f ? c.ai2_prior_depth_m : c.ai2_prior_footprint_m;
    const double ds = c.ai2_prior_depth_std > 0.0f ? c.ai2_prior_depth_std : c.ai2_prior_footprint_std;
    return {{1.0, {c.ai2_prior_height_m, c.ai2_prior_footprint_m, dm}, {c.ai2_prior_height_std, c.ai2_prior_footprint_std, ds}}};
}

}  // namespace rc
