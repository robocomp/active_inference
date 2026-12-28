/*
 * countable_fitter.h — the active-inference fit core of countable_concept (mirrors bottle_concept/bottle_fitter.h).
 *
 * Owns the per-bed instance map and runs the AI2 full-covariance belief update for each "countable_*" node:
 * instance lifecycle (ensure_instance + the CountableModel factory), observation (split the selected mask's
 * support points into on-surface vs off-surface sets), inference (support-bank ingest + one recursive CountableBelief
 * update with the mask-motion channel as the observation precision R / bias gate, written back into inst.model),
 * and the bed-owned support-point memory (ownership gate + FNV cell keys). Collaborates with MaskIngestor (masks),
 * CountableSceneGraph (robot covariance), CountableProjection (camera projection), and CountableLidarRangeChannel;
 * SpecificWorker keeps the orchestration (process_countable_node), the DSR write-back, and the post-fit
 * epistemic / affordance / Qt-diagnostics steps. Plain class (no Q_OBJECT).
 */

#pragma once

#include "../../common/exclusion/exclusion.h"   // rc::exclusion::Claim (SHARED)
#include "../../common/capture_clock/capture_clock.h"   // rc::capture::SceneClock (ET1: one capture time base)

#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include <functional>
#include <optional>
#include <filesystem>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Eigen/Dense>
#include <opencv2/core.hpp>                    // ZED RGB frame for appearance-based FRONT (door) detection
#include <dsr/api/dsr_api.h>
#include <dsr/api/dsr_inner_eigen_api.h>
#include "countable_support_stager.h"   // OF1 Task 8: support candidates + staging
#include <dsr/api/dsr_inner_gaussian_api.h>   // Part B: chain covariance propagation
#include <dsr/api/dsr_camera_api.h>

#include "countable_config.h"        // rc::CountableConfig
#include "countable_latent_inputs.h" // rc::LatentInputs, persistent_latent_inputs
#include "countable_visible_part.h"    // rc::vis::Opening (the working room's doors, set_room_openings)
#include "../../common/instance_tracker/instance_tracker.h"   // rc::PredictedDetection (step 3d)
#include "../../common/track_log/track_log.h"   // rc::tracklog::RobotPose
#include "countable_motion.h"        // rc::motion_cm — the fresh ego-motion common-mode (BB2)
#include "countable_instance.h"      // rc::CountableInstance, CountableState
#include "countable_model.h"         // CountableModel / CountableModelParams
#include "countable_mask_membership.h"   // rc::MembershipComponents
#include "countable_projection.h"    // rc::CountableProjection, rc::SilhouetteExistence
#include "countable_lidar_range_channel.h"   // rc::CountableLidarRangeChannel
#include "countable_beam_config.h"   // rc::make_beam_config, kHeliosRangeSigmaM (lidar-measures §7c.8)
#include "../../common/mask_ingestor/mask_ingestor.h"
#include "countable_scene_graph.h"
#include "../../common/rt_twist/rt_twist.h"   // rc::rt::robot_body_twist, SimClockRate
#include "tick_timing.h"   // rc::TickTiming (per-stage tick timing)

namespace rc {

class CountableFitter
{
public:
    // The other concepts' standing claims on space (common/exclusion). Set once per cycle by the
    // worker, alongside the existence channel's copy, so the FIT and the EXISTENCE belief judge the
    // same geometry. Null ⇒ the rule is inert and the fitter behaves exactly as before.
    void set_foreign_claims(const std::vector<rc::exclusion::Claim>* c) { foreign_claims_ = c; }

    // G3 (spec 2026-11-23 shared-engine, mask error): read the other objects' published beliefs — every object/box node with
    // an RT edge from the current room (any class, any agent), its box from width_m / depth_m / height_m and the RT pose, its
    // std from the RT edge's rt_covariance — once per cycle, before the instance loop. Each instance's persistent update then
    // takes every neighbour but itself as a fixed foreign density. Nothing is read with the flag off (no persistent path).
    void refresh_neighbours();
    // NI1 v2 (ruling R12): this cycle's PUBLISHED state of one instance — the estimate projection of its data-only belief against its
    // neighbours' published solids, held fixed (CountableBelief::project_published) — into inst.pub_state, once per cycle before the
    // publish. NonInterpenetration off / flag-off path / unseeded ⇒ pub_projected = false (the data-only state is published, BASE).
    // Logs, at most once every 10 s, the projection's cost per call (mean, max) and the penetrating pairs it met (no config).
    void project_published(CountableInstance& inst);
    // Then, while the robot moves, the shape as it was given out at the last standstill (owner's rule 12-28, countable_given_shape.h):
    // inst.pub_state takes it, place and heading stay the estimate's. Call after project_published, before the publish.
    void keep_shape_on_the_move(CountableInstance& inst);

    // OF1 Task 8 (a rests_on class only; a no-op otherwise): read the support candidates of the current room once per cycle, before
    // the instance loop (countable_support_stager.h collect_support_candidates — floor, unmodelled surface, every `on` node), and the
    // room's area the floor/unmodelled footprints use (the outline's, else the manifest's room-area prior, logged when defaulted).
    void refresh_support_candidates();
    // This cycle's candidates (empty for a floor-anchored or hanging class) and A_room (m²; 0 when not refreshed).
    const std::vector<rc::countable::support::Candidate>& support_candidates() const { return support_cands_; }
    double support_room_area_m2() const { return support_area_.m2; }
    // The candidates and room area a rests_on instance is weighed against this cycle: the refreshed set, or — before the first refresh
    // (no graph yet) — the two everywhere-surfaces on the outline's area, built into `local`. The one source for the support hypotheses (birth, update_guarded, each_belief),
    // the occupancy weight's support hypotheses and the class factor's prior-only readout (review I1, I2).
    std::span<const rc::countable::support::Candidate> weighing_candidates(std::vector<rc::countable::support::Candidate>& local,
                                                                           rc::countable::support::RoomArea& area) const;

    /// Borrowed per-tick timing record (worker-owned, same thread). Null ⇒ no timing. Diagnostic only.
    void set_timing(TickTiming* t) { timing_ = t; }
    bool has_lidar_sweep() const { return lidar_channel_.has_sweep(); }

    struct CountableObservation
    {
        bool has_fresh_data = false;
        std::vector<Eigen::Vector3f> candidate_pts;
        std::vector<Eigen::Vector3f> residual_pts;
        // Ricoh slices are bearing-only and never fitted (see observe_slice / process_ricoh_bearings): a
        // peripheral 360 detection has a reliable DIRECTION but a biased centroid/extent, so it only drives
        // the attention path and never contributes candidate/residual points to a belief update.
        // The ZED slice this observation came from (index into the current MasksPacket); −1 = none (observe(), ricoh).
        // run_inference reads its pixels to attribute LiDAR returns (Model.LidarMeasuresOnGated, spec lidar-measures G2).
        int slice_index = -1;
    };

    CountableFitter(std::shared_ptr<DSR::DSRGraph> graph,
                DSR::InnerEigenAPI* inner_eigen,
                CountableConfig& cfg,
                MaskIngestor* mask_ingestor,
                CountableSceneGraph* scene_graph);

    // Create the instance for a "countable_*" node if absent (from prior/RT). Returns true the
    // first time it is created (so the worker can register Qt series / canvas pos). Latches room_id.
    bool ensure_instance(const DSR::Node& node, std::uint64_t room_id);

    // Build an observation from ONE assigned mask slice (index into the current packet): candidate/residual
    // split against the current SDF + this slice's R inputs (motion_var/depth_var/range) latched on the
    // instance. Called once per slice in the same cycle for multi-sensor fusion (ZED + ricoh). Sets
    // frames_since_detection=0 (a detection is alive). Does NOT gate on frame_id — the caller owns freshness.
    CountableObservation observe_slice(CountableInstance& inst, int slice_index);
    // Fallback path when the tracker assigned NO mask slice this cycle: candidate/residual point attributes
    // written directly on the node (legacy), else a stale observation (has_fresh_data=false → age the belief).
    CountableObservation observe(CountableInstance& inst, const DSR::Node& node);
    // One recursive full-covariance belief update (CountableBelief) on this frame's mask points, with the
    // mask-motion channel as the observation precision R / bias gate. Writes the result into inst.model
    // so all downstream publish/viewer code is unchanged. Returns the update free energy.
    float run_inference(CountableInstance& inst, const CountableObservation& observation);
    // GF1: the free energy's two cases (see countable_instance.h): the last update's Laplace F, and the information an unmeasured
    // belief has lost. run_inference RETURNS the published geometry free energy in nats (not the per-point mean).
    void  record_free_energy(CountableInstance& inst, const std::optional<rc::ai::engine::FreeEnergy>* mixture = nullptr) const;
    float unmeasured_free_energy(CountableInstance& inst) const;

    // Robot/camera ego-motion (room frame), from the transform chain — producer-INDEPENDENT. Call once per compute
    // cycle (before the instance loop); run_inference then gates the geometry update to STILLNESS ("be-still-to-
    // update"). Ported 1:1 from chair_concept. Uses the SAME room_T_zed extrinsic (CountableProjection) the fit uses.
    void  update_ego_motion();
    // ET1 fix round 1 (one clock): the agent's capture-time "now" (the latest capture stamp of any stream), set once per tick
    // BEFORE update_ego_motion and the instance loop. Stale aging and the ego-motion speeds run on it, never on the steady clock.
    void  set_scene_clock(const rc::capture::SceneTime& s) { scene_ = s; }
    float ego_lin_mps() const   { return ego_lin_mps_; }
    float ego_ang_radps() const { return ego_ang_radps_; }
    // BASE (902a59a4), restored in BB2 round 4 for the DEFAULT update path (Model.BB2ContinuousUpdate = false):
    // robust combined ego-motion speed (m/s): max(|motion_dotd|, ego_lin + ai2_ang_lever_m·ego_ang), and the off-axis
    // penalty ∈ [0,1] (0 on the optical axis, → 1 at ai2_periph_ref). They scale the tuned MotionCm common-mode.
    float motion_magnitude(const CountableInstance& inst) const;
    float periphery_penalty(const CountableInstance& inst) const;
    // BB2 round 1: the camera's planar twist in the room frame (origin velocity, signed yaw rate) and its position, from the same
    // pose deltas as the speeds above. The timing model (countable_motion.h) reads them.
    const rc::motion_cm::Twist& ego_twist() const { return ego_twist_; }
    // The robot's pose in the room frame, as of this cycle's update_ego_motion (the track log's viewpoint column; not ok = no chain).
    const rc::tracklog::RobotPose& robot_pose() const { return robot_pose_; }
    // Test / replay hook: set the camera twist and position directly (what update_ego_motion measures from the chain).
    void set_ego_motion(const rc::motion_cm::Twist& t, const Eigen::Vector3f& cam_pos)
    { ego_twist_ = t; ego_cam_pos_ = cam_pos; ego_lin_mps_ = t.v.norm(); ego_ang_radps_ = std::abs(t.wz); }
    // The fresh timing common-mode of a frame whose object centre is at `centre_room` (countable_motion.h): measured jitter τ,
    // the camera twist, the centre relative to the camera; `blur_var` the retina's per-mask exposure blur (extent only).
    // tau_s: the per-frame marginal τ_eff by default (the birth weight); the update passes the jitter τ alone (round 3, I-C)
    rc::motion_cm::Vars motion_vars(const Eigen::Vector3f& centre_room, float blur_var,
                                    float tau_s = rc::motion_cm::kZedMaskTimingStdS) const;
    // the run-persistent lag share at the object centre (round 3, I-C; countable_motion.h run_share_vars)
    rc::motion_cm::RunVars run_vars(const Eigen::Vector3f& centre_room) const;
    // BB2: the share of a still frame's information this raw mask slice carries ∈ [0, 1] — 1 when still, smoothly less while
    // moving (the update's own fresh timing common-mode, s/(s + σ²_mot) per axis). Weighs BIRTH (GF1: no zero for a truncated mask).
    float frame_weight(const rc::MaskIngestor::MaskSlice& sl) const;
    // The slice centroid in the room frame (BB2 r2, M-e: a point-free slice carries a camera-frame one).
    Eigen::Vector3f centroid_room(const rc::MaskIngestor::MaskSlice& sl) const;
    // GF1: no update gate (neither be-still nor truncation). The ego-motion smear is the fresh variances below; a clipped mask
    // censors the observed top (top_censor, CountableFrame::top_censor).
    struct EgoMotionVars
    {
        float pos_x = 0.0f, pos_y = 0.0f, pos_xy = 0.0f;   // m² on (cx, cy) and their covariance
        float size = 0.0f;                                 // m² on (w, h, H)
        float yaw = 0.0f;                                  // rad²
        float membership = 0.0f;                           // m²: the camera membership's per-frame motion blur
        rc::motion_cm::RunVars run{};
    };
    EgoMotionVars ego_motion_variances(const CountableInstance& inst) const;
    static float top_censor(float trunc_frac);
    // 12-28: one look at the own height of a hanging object (countable_own_height.h), staged on `span`. False: nothing learned (always, for a
    // class that states no spread).
    bool observe_height(CountableInstance& inst, rc::countable::VerticalSpan& span, const std::vector<Eigen::Vector3f>& points, float rho) const;

    // One-shot unit self-check (the timing model's physics, the continuous frame weight, the update gate, the predict-only
    // mean-hold). Pure — builds a fitter with a local config and null graph (no DSR needed). Returns true on all-PASS.
    // fitter_self_test (ctest) runs it.
    static bool self_test();

    std::unordered_map<std::uint64_t, CountableInstance>& instances() { return instances_; }
    void forget_node(std::uint64_t id) { instances_.erase(id); }

    // Room geometry for the wall-flush factor (ported from cabinet_concept, simplified — a bed is a SINGLE
    // box, so no run / wall-id / segment machinery). Pushed each cycle by the worker from the room polygon +
    // its interior centroid. nearest_wall(p) returns the nearest polygon edge as a WallRef {foot, inward normal}.
    // How much of the room's INTERIOR is available to hold an object centred at q, ∈ [0,1]. 1 well inside;
    // decays over one bed half-depth as q approaches a wall; 0 at or beyond it. This is the room model
    // stating where an object CAN be, so a detection outside the layout accrues no birth evidence — the
    // continuous counterpart of residual_concept's point_in_polygon reject, and the birth-side twin of the
    // belief's one-sided wall mixture component. 1.0 when no room polygon is known (nothing to say).
    float interior_support(const Eigen::Vector2f& q) const;

    void set_room_geometry(const Eigen::Vector2f& interior, std::vector<Eigen::Vector2f> polygon, std::uint64_t room_id = 0)
    { room_interior_ = interior; room_polygon_ = std::move(polygon); have_room_geometry_ = not room_polygon_.empty();
      room_id_ = room_id;   // a staged wall's identity is (room, edge index of the outline), F1.4
      // The beam's foreign density (spec 7c.8 rev 3.3.7/3.3.8): the polygon's walls are known surfaces with the WallRef σ
      // (room_concept publishes no layout σ; the same 0.02 m the wall factors use).
      lidar_channel_.set_room_walls(room_polygon_, WallRef{}.sigma_m);
      // The projection unit needs the same walls: a silhouette sample behind one is NOT "predicted visible".
      if (projection_) projection_->set_room_polygon(room_polygon_); }
    // The REACHABLE region, for the NBV. A bed stands against a wall, so two of its four faces have
    // their viewpoints outside the room; without this the planner cannot tell, because the raw information
    // term is direction-blind and `is_reachable` imposes no constraint on an empty polygon. See the call in
    // step_epistemic() and rc::nbv::is_reachable.
    bool has_room_polygon() const { return room_polygon_.size() >= 3; }
    std::optional<float> room_axis() const;   // the room's principal axis (rad, mod 90°)
    const std::vector<Eigen::Vector2f>& room_polygon() const { return room_polygon_; }
    // The doors of the working room (door_concept's nodes), each on the outline edge it stands in: the visibility renderer's wall
    // openings (countable_visible_part.h). Staged with set_room_geometry by the worker; empty ⇒ every wall is solid.
    void set_room_openings(std::vector<rc::vis::Opening> o) { room_openings_ = std::move(o); }
    // Step 3d: where instance `inst` would put the current packet's slice `slice_index` — the centroid (room XY) of the part of its
    // box the slice's view shows (the visibility renderer at the mask stamp, cut on the borders the slice's mask touches) and that
    // prediction's variance. nullopt when the visibility layer is off (Model.FaceObservations), the instance is not fitted, or any
    // input is missing (no slice, image, camera, extrinsic) — the tracker then compares the box centre, as before.
    std::optional<rc::PredictedDetection> predicted_detection(const CountableInstance& inst, int slice_index) const;
    // the same before any mask is known (existence's association, PH1): the view at `stamp`, every image border able to cut
    std::optional<rc::PredictedDetection> predicted_detection_frame(const CountableInstance& inst, std::uint64_t stamp) const;
    // the share of `inst`'s visible surface inside the frame at `stamp` (every border cuts; no occlusion — existence has its own):
    // P_D's field-of-view share under Model.FaceObservations. nullopt ⇒ the angular fov_share, as before.
    std::optional<float> frame_share(const CountableInstance& inst, std::uint64_t stamp) const;
    WallRef nearest_wall(const Eigen::Vector2f& q) const;
    float   room_span(const WallRef& w) const;   // CB1: the room's extent along w's inward normal (0 = unknown)
    // Part B (chain covariance): enable adding the localization/chain term J·Σ_chain·Jᵀ (measurement
    // frame → room, capture-stamp pinned) to each instance, read by the scene-graph's RT-cov write.
    void set_chain_cov_source(DSR::InnerGaussianAPI* gaussian, std::string source_frame);
    // Object-anchor observation: publish this frame's ROBOT-frame fit (z_o) so the room localizer can
    // use the bed as an SE(2) pose landmark. robot_frame = the localizer's base node ("body"). OFF unless enabled.
    void set_object_observation(bool enabled, std::string robot_frame);
    // Room-frame XY a NEWLY born instance's model should start at (from the tracker's detection). The
    // room→bed RT edge written at birth is NOT reliably queryable in the same cycle, so ensure_instance
    // would read the 0,0 default and the model would freeze there. Consumed once by ensure_instance.
    //
    // XY only, on purpose. Cold-start GEOMETRY belongs to run_inference's lazy snap (centre + 95th-percentile
    // height + footprint moment, depth left at the prior until the cloud spans it, yaw committed only on a
    // clearly anisotropic footprint), which overwrites whatever is set here on the first frame with points.
    // A candidate's probation burst was tried as a richer seed and measurably hurt — see the ★ note in
    // run_inference. The burst is still collected, but it is used only to REFUSE implausible births
    // (specificworker_lifecycle.cpp), never to seed geometry.
    // BM1: also the occupancy existence log-odds the candidate is published with (PMB1: logit r of the promoted candidate, countable_pmb.h); ensure_instance
    // starts inst.existence there instead of at 0.
    void note_birth(std::uint64_t id, const Eigen::Vector2f& xy) { birth_seeds_[id] = xy; }
    void note_birth(std::uint64_t id, const Eigen::Vector2f& xy, float L_birth)
    { birth_seeds_[id] = xy; birth_logodds_[id] = L_birth; }
    bool should_log(const CountableInstance& inst) const;

    // Emit a CSV row for an OUT-OF-VIEW instance whose EXISTENCE evidence integrated this cycle (LiDAR/silhouette
    // carve) but which the fitter did NOT fit (no fresh mask) — so the existence log-odds trajectory that drives a
    // removal is captured even across the silent out-of-FoV stretch where no fit row is written. Fit fields are the
    // last converged values (held); the existence columns are FRESH (integrated just before this call). Called from
    // CountableExistence::update_and_remove for non-observed instances only, so it never double-logs a fit row.
    void log_existence_cycle(const CountableInstance& inst)
    { log_ai2_csv(inst, 0, inst.dbg_R, /*gated=*/true, inst.dbg_energy); }

    // The promise/delivery log (spec shared-engine G5; persistent path, Model.LidarMeasuresOnGated, and an AI2CsvPath): one
    // offers.csv row per published offer — the standpoint and the nats it promises — and one delivered.csv row per accepted
    // persistent update (log_delivered) — the θ-marginal entropy drop of the published Σ, the same quantity. Both beside the
    // ai2 log; concept_agents.sh harvest copies them as <class>_offers.csv / <class>_delivered.csv. Classic locale.
    void log_offer(const CountableInstance& inst, float x, float y, float yaw, float promised_nats, float p_stand);
    // The answer to one external gain query (countable_gain_query.h; P1 A/B/A visit): gain_query.csv beside offers.csv, one row per
    // (request, instance) — the engine's gain at the requested standpoint, the instance's update serial, and, when the offer cache
    // holds a proposal of this same serial, that proposal's promised_nats beside the gain recomputed at its standpoint (a live
    // bit-for-bit check that the query is the offer's computation). Classic locale.
    struct OfferCheck { long serial = 0; float x = 0.0f, y = 0.0f, yaw = 0.0f, promised = 0.0f, recomputed = 0.0f; };
    void log_gain_query(const CountableInstance& inst, long request_id, float x, float y, float yaw, float gain_nats,
                        const std::optional<OfferCheck>& offer);
    // Where gain_query.txt is read from (the G5 logs' folder); empty when the G5 logs are off.
    std::filesystem::path gain_query_request_path() const;

    // The LiDAR an offer from this instance puts to work (shared-engine G5), staged as feed_beam stages a sweep: the Helios
    // origin relative to the camera from this cycle's RT chain (room←helios vs room_T_zed), its rings' room-frame
    // elevations (the SensorModel's device-frame table through the room←helios rotation), its azimuth step, ρ_max, the model
    // σ, ε_px, the room's known surfaces with the neighbours, and the beam density. nullopt (⇒ a camera-only offer) on the
    // flag-off path or while any of these is not available yet.
    std::optional<rc::ai::offer::OfferLidar> offer_lidar(const CountableInstance& inst) const;
    // The Helios SensorModel as a frame carries it: ring elevations asin(R22 sin e) in the ROOM frame (room←helios), azimuth step,
    // range σ floor and per-metre factor. nullopt while the pattern, the room frame or the transform is absent; the optional can be
    // present with ok() false (no range σ floor advertised yet).
    std::optional<LidarSensor> lidar_sensor_now() const;

    // YOLO-independent LiDAR range channel: stage this cycle's sweep (room frame) + sensor origin for the
    // range factor. clear_lidar_sweep() each cycle first so a stale sweep never leaks into a frame with no
    // fresh LiDAR. Set/cleared from the compute() main thread by SpecificWorker (fed by ConceptLidarIngestor).
    // stamp_ms (FX2): the sweep's capture stamp (raw producer wall ms; 0 = unstamped), for the beam channel's look weight
    void set_lidar_sweep(const std::vector<Eigen::Vector3f>& sweep_room, const Eigen::Vector3f& origin_room, std::uint64_t stamp_ms = 0)
    { lidar_channel_.set_sweep(sweep_room, origin_room); lidar_sweep_stamp_ms_ = stamp_ms; }
    void set_lidar_sweep_bpearl(const std::vector<Eigen::Vector3f>& sweep_room, const Eigen::Vector3f& origin_room)
    { lidar_channel_.set_sweep_bpearl(sweep_room, origin_room); }
    void clear_lidar_sweep() { lidar_channel_.clear(); lidar_sweep_stamp_ms_ = 0; }
    // FX2: this cycle's Helios sweep's weight for the instance's beam channel (rc::FitLook on fit_lidar_looks, the LiDAR's own ACF)
    float lidar_look_weight(CountableInstance& inst)
    { return inst.fit_lidar_w.weigh(inst.fit_lidar_looks, lidar_sweep_stamp_ms_, scene_, cfg_.lidar_look_acf); }

    // ZED RGB frame for appearance-based FRONT (door) detection. The worker pushes the newest decoded BGR frame
    // (rc::RgbIngestor, shared) each cycle a NEW one arrived; run_inference then projects the fitted box into it
    // (CountableProjection::detect_front) and folds the door-ness cue into the belief (resolve_front). Cleared
    // at cycle start so a stalled stream never re-integrates a stale appearance. Deep-copied (thread-boundary-safe).
    void set_rgb_frame(const cv::Mat& bgr, std::uint64_t stamp_ms)
    { rgb_frame_ = bgr.clone(); rgb_stamp_ms_ = stamp_ms; rgb_fresh_ = not rgb_frame_.empty(); }
    void clear_rgb_frame() { rgb_fresh_ = false; }

    // PIXEL-LEVEL silhouette existence evidence (EXISTENCE_BELIEF_PLAN.md, mask channel). Delegates to
    // CountableProjection; see rc::SilhouetteExistence in countable_projection.h. Called from update_existence.
    SilhouetteExistence compute_silhouette_existence(const CountableInstance& inst)
    { return projection_->compute_silhouette_existence(inst); }
    // K2b: where an object of this size is seen best (the approach's stand-off floor), and P(a ZED look would resolve a
    // prior-sized object standing at xy) for a changed-object ghost — P(detect) × central, the silhouette's own frustum + occlusion
    // (YOLO occluders and the room walls). 0 when out of view. *cam_xy (optional) receives the robot's xy for the viewpoint note.
    std::optional<float> best_view_distance(float width_m, float height_m)
    { return projection_->best_view_distance(width_m, height_m, cfg_.detect_min_fill, cfg_.detect_max_fill, cfg_.detect_soft); }
    float ghost_p_vis(const Eigen::Vector2f& xy);

    // The classifier-free contour channel's geometry (shared construction; see countable_projection.h).
    rc::edges::ContourSet compute_contour_set(const CountableInstance& inst, std::uint64_t stamp_ms,
                                              int frame_cols, int frame_rows)
    { return projection_->compute_contour_set(inst, stamp_ms, frame_cols, frame_rows); }

    // Unassigned peripheral detections this cycle, for the ai2 log. Set by the worker after
    // process_ricoh_bearings; the fitter owns the CSV, so the count has to reach it.
    // ★TWO COUNTS, NOT ONE. ricoh_attn alone cannot answer "is the peripheral channel producing
    // anything?": it counts UNASSIGNED detections, so a channel working perfectly — every detection
    // matching the live instance — reads exactly the same zero as a channel receiving nothing at all.
    // ricoh_det is the raw gather() count, which separates "no detections" from "all of them matched".
    void set_ricoh_counts(int dets, int attn) { ricoh_dets_ = dets; ricoh_attention_ = attn; }

private:
    const std::vector<rc::exclusion::Claim>* foreign_claims_ = nullptr;
    // refresh_neighbours' result: (node id, its box); and the nodes whose belief was skipped, logged once each.
    std::uint64_t room_id_ = 0;                          // the room whose outline room_polygon_ is (wall identity, F1.4)
    // R16: each neighbour twice — as PUBLISHED (the RT + extents: the projected solid, which the NI projection reads, R13) and as
    // the RECURSION reads it (its data_solid attribute when it publishes one, countable_data_solid.h; else the published box)
    struct Neighbour { std::uint64_t id; rc::ai::beam::ForeignBox published, data; };
    std::vector<Neighbour> neighbours_;
    std::unordered_set<std::string> neighbour_skip_logged_;
    struct NiCost { int calls = 0, projected = 0, pen_pairs = 0, memo_hits = 0; double sum_ms = 0.0, max_ms = 0.0;
                    std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now(); } ni_cost_;   // NI1 v2: the 10 s log
    std::unordered_map<std::string, rc::ai::beam::NeighbourSolid> neighbour_solid_;   // per neighbour class: its solid table (NI1)
    std::unordered_map<std::string, std::array<float, 2>> neighbour_size_std_;   // per neighbour class: Δ_w/√12, Δ_h/√12 (F1.7)
    // This cycle's neighbours of one instance (all but itself), as its RECURSION reads them (R16: the data-only solids: G3, the
    // LiDAR offer) — and as PUBLISHED, which only the NI projection reads (R13).
    std::vector<rc::ai::beam::ForeignBox> neighbours_of(std::uint64_t self_id) const;
    std::vector<rc::ai::beam::ForeignBox> published_neighbours_of(std::uint64_t self_id) const;
    mutable std::size_t n_explained_away_ = 0;   // points dropped this cycle (diagnostic)
    int ricoh_attention_ = 0;
    int ricoh_dets_ = 0;
    // Compute the localization/chain covariance term (J·Σ_chain·Jᵀ) at the bed centre by transforming
    // it from the measurement frame back to room with ZERO input cov; stored on the instance for the
    // RT-cov write. No-op unless set_chain_cov_source enabled it.
    void compute_chain_cov(CountableInstance& inst);
    // OF1 per-support engines (countable_support_engines.h, spec 2026-12-10): apply f to the instance's one belief, or — a resting body —
    // to every support hypothesis's posterior, then re-read r and re-publish the mixture into ai2_belief. Every change of a belief
    // between updates (a predict, the age inflation, the staged room interior, a front cue) goes through it.
    void each_belief(CountableInstance& inst, const std::function<void(CountableBelief&)>& f);
    std::vector<rc::countable::support::Candidate> support_cands_;
    rc::countable::support::RoomArea support_area_;
    bool support_area_default_logged_ = false;
    // Periodic round-vs-square shape model-selection on the accumulated support bank → inst.subtype
    // (bounded log-Bayes-factor, no threshold). Runs every cfg_.shape_eval_period cycles.
    void evaluate_shape(CountableInstance& inst);

    CountableModelParams  make_model_params() const;
    TickTiming* timing_ = nullptr;

    // Append one AI2 belief row (state + Σ diag std + mask R/bias/trunc + gate flag) to cfg_.ai2_csv_path.
    void log_ai2_csv(const CountableInstance& inst, int point_count, float R, bool gated, float energy);

    std::shared_ptr<DSR::DSRGraph> G_;
    DSR::InnerEigenAPI*            inner_eigen_ = nullptr;
    DSR::InnerGaussianAPI*         gaussian_    = nullptr;   // Part B: chain covariance (set_chain_cov_source)
    std::string                    chain_src_frame_;          // measurement frame the chain cov is computed from
    bool                           chain_cov_enabled_ = false;
    bool                           obs_enabled_ = false;       // publish z_o (object-anchor observation)?
    std::string                    obs_robot_frame_ = "body";  // localizer base frame z_o is expressed in
    std::string                    obs_cam_frame_ = "zed";     // camera frame the raw mask cloud lives in
    void compute_object_observation(CountableInstance& inst);      // fill inst.obs_robot (gated)
    CountableConfig&                   cfg_;
    MaskIngestor*                  mask_ingestor_ = nullptr;
    CountableSceneGraph*               scene_graph_   = nullptr;
    std::unique_ptr<CountableProjection> projection_;   // camera-projection unit (owns the ZED CameraAPI)

    Eigen::Vector2f                room_interior_ = Eigen::Vector2f::Zero();   // vertex mean: logged to the replay only (WF1: no longer picks the back face or a normal)
    std::vector<Eigen::Vector2f>   room_polygon_;                              // room walls: wall-flush factor
    std::vector<rc::vis::Opening>  room_openings_;                             // doors in those walls (set_room_openings)
    bool                           have_room_geometry_ = false;

    // ── Camera attributes, LiDAR measures (Model.LidarMeasuresOnGated; spec 2026-11-15 lidar-measures §7c) ──────────
    // Read once per cycle in update_ego_motion() (flag on only): the robot node's odometry (typed speed attributes) and
    // the current robot pose in the room (from the same room_T_zed the fit uses; the body centre follows from the ZED mount
    // of ROBOT_GEOMETRY.md) and the Helios position (the LiDAR channel's staged sweep origin).
    std::uint64_t   robot_node_id_ = 0;              // cached id of the "robot" node (Shadow)
    float           odo_adv_ = 0.0f, odo_side_ = 0.0f, odo_omega_ = 0.0f;   // m/s (per PRODUCER second), robot frame, via rc::rt::robot_body_twist
    std::uint64_t   odo_ts_  = 0;                    // robot_current_speed_timestamp (wall epoch ms); 0 ⇒ no odometry
    rc::rt::SimClockRate sim_clock_;                 // wall → producer (sim) clock; identity on real hardware
    bool            have_helios_ = false;            // helios_now_ holds a staged sweep origin (this or an earlier cycle)
    bool            rgb_absent_logged_ = false;      // "no RGB frame ⇒ no membership" printed once
    bool            have_pose_now_ = false;
    Eigen::Vector2f robot_xy_now_  = Eigen::Vector2f::Zero();   // body centre, room frame
    float           robot_yaw_now_ = 0.0f;           // room yaw of the robot's +y (forward) axis, CCW
    Eigen::Vector2f zed_xy_now_    = Eigen::Vector2f::Zero();
    Eigen::Vector3f helios_now_    = Eigen::Vector3f::Zero();
    float           helios_ring_gap_rad_ = 0.0f;     // max_ring_gap_rad of the Helios SensorModel; ≤ 0 ⇒ absent ⇒ ρ_L = 1
    std::vector<float> helios_ring_elev_dev_deg_;     // its per-ring elevations, DEVICE frame (the offer's ray pattern, G5)
    float           helios_az_step_rad_ = 0.0f;      // its azimuth step; ≤ 0 ⇒ absent ⇒ the offer is camera-only
    float           helios_range_sigma_floor_m_ = 0.0f;   // its range σ floor (SensorModel); ≤ 0 ⇒ absent
    float           helios_range_k_rel_ = 0.0f;      // its range σ per metre; absent ⇒ 0
    float           helios_range_max_m_ = 0.0f;      // its range; ≤ 0 ⇒ absent ⇒ ρ_max (the staging's)
    void read_odometry_and_pose(const std::optional<Eigen::Matrix4d>& room_T_zed);   // fills the members above
    // Per instance, every run_inference call (stale ones included): integrate the odometry since inst.last_odo_ts into
    // the camera and LiDAR viewpoint paths and into the chain's odometry displacement.
    void integrate_odometry(CountableInstance& inst);
    // The persistent-path inputs of a frame (ρ per channel from the paths, latent marginals, fresh ego-motion variances).
    using LatentInputs = rc::LatentInputs;   // countable_latent_inputs.h
    void stage_persistent(CountableInstance& inst, CountableFrame& frame, const LatentInputs& li) const;
    // The robot's pose in the room at a capture stamp, from the robot→room RT edge (the robot is the RT root): the history
    // slot whose rt_timestamps entry is NEAREST the stamp (TimeQuery::Nearest; untimestamped ⇒ the single block), its pose
    // T(robot←room) inverted for the robot's room position, and its rt_covariance block pushed into the room frame by
    // pose_cov_in_room (double). ok = false (Σ = 0) when the edge, a written slot, or a 36-multiple covariance with a block
    // for that slot is missing.
    struct PoseAtStamp { bool ok = false; Eigen::Matrix3d sigma = Eigen::Matrix3d::Zero(); Eigen::Vector2f robot_xy = Eigen::Vector2f::Zero(); };
    PoseAtStamp pose_at_stamp(std::uint64_t ts_ms) const;
    // After an ACCEPTED persistent update: log the ρ it used, reset the path of each channel that measured, rebase the chain.
    void consume_paths(CountableInstance& inst, const CountableFrame& frame, bool camera, bool lidar);
    // The camera's membership m(p) for this cycle's slice (empty ⇒ unavailable: no slice, no camera, no delivered size).
    // Flag on, `persistent_label` (if non-null) receives the persistent label of the same slice (make_persistent_label with
    // Model.MaskPixelErrorRate, spec 7c.8 a0), empty exactly when the membership is.
    std::function<float(const Eigen::Vector3f&)> build_membership(const CountableInstance& inst, int slice_index,
                                                                   const Eigen::Matrix4f& zed_T_room, bool have_cam,
                                                                   float mot_pos_var,
                                                                   rc::BeamLabel* persistent_label = nullptr);
    // Dining free space (owner 12-13): this slice's mask COMPLEMENT for the camera free-space term (countable_mask_complement.h) — the
    // same slice pixels, extrinsic at the mask stamp and projection σ as build_membership; walls + the neighbours as occluders.
    // nullopt when any input is missing (no slice, no delivered size, no camera): no term this update.
    // Step 3c: P(the cloud is CUT at room point p) — p's pixel past a border the slice's mask touches (soft by the projection σ at
    // p's depth), 1 off the image. 0 when no image/mask is staged (nothing says cut: the cloud's extent, as before).
    double birth_end_cut(int slice_index, const Eigen::Matrix4f& zed_T_room, const Eigen::Vector3f& p) const;
    // step 3d: the visibility renderer for `inst` seen at `stamp` (nullopt: off, unfitted, or an input missing); its predicted mask
    // centroid (room XY) and that centroid's variance
    std::optional<rc::vis::VisiblePart> render_visible(const CountableInstance& inst, std::uint64_t stamp,
                                                       const std::array<bool, 4>& touch, float stride) const;
    std::optional<rc::PredictedDetection> render_detection(const CountableInstance& inst, std::uint64_t stamp,
                                                           const std::array<bool, 4>& touch, float stride) const;
    std::optional<rc::complement::MaskComplement> build_complement(const CountableInstance& inst, int slice_index,
                                                                   const Eigen::Matrix4f& zed_T_room, const Eigen::Vector3f& cam_origin,
                                                                   float mot_pos_var,
                                                                   const std::vector<rc::ai::beam::ForeignBox>& neighbours) const;
    // The persistent path's beam model (spec 7c.8 a, b), built ONCE in the constructor through rc::make_beam_config at the
    // Helios σ_sensor (kHeliosRangeSigmaM) and handed to every belief (CountableBeliefParams::beam) and to the LiDAR channel
    // (its Student-t, for p_f). Default (no quantile levels) with the flag off — then nothing reads it.
    rc::ai::beam::BeamConfig beam_config_;
    bool lidar_sensor_logged_ = false;   // "[lidar-measures] sensor-model-file: …" printed once
    bool helios_sigma_logged_ = false;   // "Helios SensorModel range sigma floor" printed once
    // Measurement only (spec 7c.8 a0): set by build_membership when cfg_.label_dump_enabled, the components behind m(p).
    std::function<rc::MembershipComponents(const Eigen::Vector3f&)> label_components_;
    std::ofstream label_csv_;
    bool          label_csv_failed_ = false;
    void dump_labels(const CountableInstance& inst, std::span<const Eigen::Vector3f> anchor_cloud, bool gated);

    // Ego-motion state (camera pose deltas → robot speed), updated once per cycle in update_ego_motion().
    // (Ported 1:1 from chair_concept — the "be-still-to-update" signal source.)
    float           ego_lin_mps_   = 0.0f;
    float           ego_ang_radps_ = 0.0f;
    rc::motion_cm::Twist ego_twist_;                               // BB2 round 1: signed planar twist (room frame)
    bool robot_moving_ = true;                                    // not known to be still until two poses say so (motion_cm::at_rest)
    rc::tracklog::RobotPose robot_pose_;                            // track log: the robot in the room frame, this cycle
    Eigen::Vector3f ego_cam_pos_   = Eigen::Vector3f::Zero();      // ... and the camera origin it was measured at
    Eigen::Vector3f prev_cam_pos_  = Eigen::Vector3f::Zero();
    Eigen::Vector3f prev_cam_fwd_  = Eigen::Vector3f::UnitY();
    bool            have_prev_cam_ = false;
    std::uint64_t   prev_cam_ms_ = 0;          // ET1: the RAW stamp (scene's newest) of the previous ego-motion sample
    std::uint32_t   prev_cam_epoch_ = 0;       // ... and its scene-time epoch
    std::uint64_t   prev_cam_room_id_ = 0;     // ... and the room frame it was expressed in (BB2 r2, M-a)
    std::uint64_t lidar_sweep_stamp_ms_ = 0;   // FX2: the staged Helios sweep's capture stamp (0 = none / unstamped)
    rc::capture::SceneTime scene_;             // ET1: scene time (the producer's sim rate + the scene's "now"; set_scene_clock)

    std::unordered_map<std::uint64_t, CountableInstance> instances_;
    std::unordered_map<std::uint64_t, float> birth_logodds_;   // BM1: tracker-provided birth existence log-odds (see note_birth)
    std::unordered_map<std::uint64_t, Eigen::Vector2f> birth_seeds_;   // tracker-provided birth XY (see note_birth)
    std::uint64_t                  room_node_id_ = 0;   // latched per ensure_instance call
    std::ofstream                  ai2_csv_;            // per-cycle AI2 belief log (optional)
    std::ofstream                  gn_steps_csv_, gn_fd_csv_;   // Model.GnTrace (diagnostic)
    void log_gn_trace(const CountableInstance& inst);
    std::ofstream                  offers_csv_, delivered_csv_;   // the G5 promise/delivery log (log_offer, log_delivered)
    std::ofstream                  gain_query_csv_;     // answers to external gain queries (log_gain_query)
    void log_delivered(const CountableInstance& inst);
    bool open_g5_csv(std::ofstream& out, std::string_view name, std::string_view header);
    std::unordered_map<std::string, long> gn_trace_serial_;   // last update written per node
    // Model.ReplayDump (countable_replay.h): open inst.replay at a persistent belief's birth and write its seed.
    void open_replay(CountableInstance& inst, const CountableBeliefState& s0, const CountableBeliefParams& p,
                     const std::optional<Eigen::Matrix2f>& birth_pos_cov);
    long long replay_run_    = 0;   // the run's start (unix seconds), in every dump name of this run
    int       replay_serial_ = 0;   // births dumped so far this run

    // YOLO-independent LiDAR range channel: owns the staged per-cycle sweep + return selection (feed).
    CountableLidarRangeChannel         lidar_channel_{cfg_};

    // Newest ZED RGB frame for appearance-based FRONT (door) detection (see set_rgb_frame). Deep-copied BGR.
    cv::Mat        rgb_frame_;
    std::uint64_t  rgb_stamp_ms_ = 0;
    bool           rgb_fresh_    = false;   // a new frame arrived this cycle (cleared at cycle start)

    // Appearance FRONT (door) resolver: project the fitted box into rgb_frame_ and fold the door-ness cue into
    // the belief. No-op unless cfg_.front_detect_enabled and a fresh RGB frame is staged. Called from run_inference
    // after the accepted belief update. mode_evidence_weight down-weights the cue while the robot moves (a smeared
    // door face must barely vote on the discrete orientation), mirroring the w↔h mode weight.
    void resolve_front_from_rgb(CountableInstance& inst, float mode_evidence_weight);
};

}  // namespace rc
