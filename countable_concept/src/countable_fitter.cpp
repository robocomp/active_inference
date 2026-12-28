/*
 * countable_fitter.cpp — the active-inference fit core for countable_concept (see countable_fitter.h).
 *
 * Implements the per-"countable_*" instance lifecycle and the AI2 full-covariance belief update: ensure_instance
 * (birth-seed + RT/prior warm-start + NaN sanitize), observe_slice (mask-cloud → candidate/residual SDF split
 * + per-slice R inputs), and run_inference (lazy footprint-moment birth, support-bank ingest, one CountableBelief
 * update with range/motion covariance, the step-bound divergence net, FE-surprise attention, orientation-mode
 * resolution, and write-back into the legacy CountableState). Collaborates with MaskIngestor, CountableSceneGraph,
 * CountableProjection, CountableLidarRangeChannel, and the header-only support bank; SpecificWorker owns orchestration.
 */

#include "countable_data_solid.h"   // NI1 v3 R16: the neighbours' data-only solids for the recursion
#include "countable_fitter.h"
#include "countable_birth_seed.h"
#include "countable_birth_censored.h"   // step 3c: the free seed's censored extent
#include "countable_face_obs.h"         // rc::face::border_touch (the mask's border contact)
#include "countable_room_walls.h"   // WF1: a polygon edge as a wall (orientation normal)
#include "../../common/detectability/detectability.h"   // rc::detect::p_detect (K2b ghost_p_vis)

#include "../../common/exclusion/exclusion.h"   // rc::exclusion — the SHARED no-two-objects rule

#include "../../common/diag_log/rotating_csv.h"   // keep the previous run instead of wiping it
#include "countable_support_bank.h"
#include "../../common/object_anchor/object_anchor_contract.h"
#include "../../common/object_anchor/ray_anisotropic_cov.h"
#include "../../common/media_transport/media_transport.h"   // rc::media::sensor_model_from_graph, max_ring_gap_rad
#include "countable_birth_footprint.h"   // rc::birth_footprint (spec 7c.8 rev 3.3.14)
#include "countable_mask_membership.h"   // rc::MaskMembership, make_membership (lidar-measures G2)
#include "countable_viewpoint.h"         // ρ from odometry (lidar-measures §7c.2)
#include "countable_config_error.h"     // rc::CountableConfigError (beam config refusal)
#include "countable_neighbour_size.h"
#include "countable_interpenetration.h"   // NI1: load_neighbour_solid
#include "countable_size_std.h"   // rc::neighbour_footprint_std (S1)
#include "../../common/support_parent/support_parent.h"   // rc::support::published_size_var
#include "countable_belief_params.h"   // rc::countable_belief_params — the ONE builder of the belief parameters (UB1)
#include "countable_replay.h"           // Model.ReplayDump (shared-engine plan rev 2, Task R1)
#include "countable_frame_fe.h"         // GF1: the innovation likelihood and the free energy's pieces
#include "../../common/self_body/self_body.h"            // SELF-BODY in updates (spec 2026-12-14 rev 1)
#include "../../common/robot_footprint/robot_footprint.h"  // rc::RobotFootprint::shadow()
#include "../../common/place_memory/place_map.h"   // rc::place::inv_se2 (the robot in the room from T(robot←room))

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <format>
#include <cstdint>
#include "tick_timing.h"
#include "rt_memo.h"
#include <limits>
#include <locale>
#include <print>
#include <random>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include "../../common/room_resolve/room_resolve.h"   // rc::room::current_room_frame — the room is room_1/room_2/…, never the literal "room"

namespace rc {

// ─── Construction & chain covariance ──────────────────────────────────────────────────────────────

CountableFitter::CountableFitter(std::shared_ptr<DSR::DSRGraph> graph,
                         DSR::InnerEigenAPI* inner_eigen,
                         CountableConfig& cfg,
                         MaskIngestor* mask_ingestor,
                         CountableSceneGraph* scene_graph)
    : G_(graph), inner_eigen_(inner_eigen), cfg_(cfg),
      mask_ingestor_(mask_ingestor), scene_graph_(scene_graph),
      projection_(std::make_unique<CountableProjection>(graph, inner_eigen, mask_ingestor, cfg.concept_class))
{
    CountableBeliefState::use_quotient = cfg.quotient_chart;   // C2v symmetry-quotient optimisation chart (global mode)
    projection_->set_central_region_frac(cfg.central_region_frac);
    projection_->set_front_params(cfg.front_min_face_area_px, cfg.front_min_confidence);
    // lidar-measures §7c.8: the beam model's config, at the sensor's precision (1/p0 = 1/LidarPrecision + σ_sensor², σ_sensor =
    // the Helios range σ). The loader already refused a config for which this fails (refuse_bad_beam_config, same σ), so the
    // throw below is unreachable from a loaded config; it stays so the agent never runs the beam on a default BeamConfig{}.
    if (cfg.lidar_measures_on_gated)
    {
        if (const auto why = rc::model_sigma_problem(cfg.model_sigma_m))   // same check as the loader's refuse_bad_beam_config
        {
            std::print(stderr, "[lidar-measures] {} — refusing to start\n", *why);
            throw rc::CountableConfigError(std::format("config: {} — refusing to start\n", *why));
        }
        auto bc = rc::make_beam_config(cfg.mask_pixel_error_rate, cfg.lidar_precision, cfg.lidar_robust_c_m,
                                       rc::kHeliosRangeSigmaM);
        if (not bc)
        {
            std::print(stderr, "[lidar-measures] {} (Helios sigma_sensor {} m) — refusing to start\n", bc.error(), rc::kHeliosRangeSigmaM);
            throw rc::CountableConfigError(std::format("config: {} — refusing to start\n", bc.error()));
        }
        beam_config_ = std::move(*bc);
        lidar_channel_.set_beam_density(beam_config_.st);
        std::print("[lidar-measures] beam model: p0 {:.1f} (LidarPrecision {} with Helios sigma_sensor {} m), c {} m, nu {:.3f}, eps_px {}, "
                   "FloorSigmaM {} m, rho_max {} m, sigma_s {} m\n", beam_config_.st.p0, cfg.lidar_precision, rc::kHeliosRangeSigmaM,
                   cfg.lidar_robust_c_m, beam_config_.st.nu, cfg.mask_pixel_error_rate, cfg.floor_sigma_m,
                   rc::ai::LidarRays{}.max_range_m, cfg.model_sigma_m);
    }
}

// The ZED mount on the body frame and the body→room rotation (see read_odometry_and_pose's comment below).
namespace {
constexpr float kZedMountY      = -0.075f;
Eigen::Vector2f rotate_yaw(float yaw, const Eigen::Vector2f& v)
{
    const float c = std::cos(yaw), s = std::sin(yaw);
    return {c * v.x() - s * v.y(), s * v.x() + c * v.y()};
}
}  // namespace

// ─── Ego-motion "be-still-to-update" (ported 1:1 from chair_concept) ─────────────────────────────────

// Robot/camera speed in the room frame from the transform chain (producer-independent). Uses the SAME room_T_zed
// extrinsic the fit uses (CountableProjection), pinned to the CURRENT pose (ts=0). Call once per compute cycle.
void CountableFitter::update_ego_motion()
{
    const auto M = projection_->room_T_zed_matrix(0);   // camera→room (ts=0 = current robot pose)
    // ET1 (one clock): the speeds are per SCENE second (sim time under Webots) — the motion smear they feed is the scene's. Raw stamps,
    // intervals through the current mapping (fix round 3); a new scene-time epoch drops the baseline.
    const std::uint64_t now_ms = scene_.now_wall;
    if (have_prev_cam_ and prev_cam_epoch_ != scene_.epoch) { have_prev_cam_ = false; robot_moving_ = true; }
    // BB2 round 2 (review M-a): a new room frame makes the two poses incomparable — their difference is the change of frame, not
    // the camera's motion. Round 4: only the TWIST the timing model reads (birth weight; the flagged update) skips that one sample;
    // the gate's speeds below are BASE's, bit for bit (the default path is BASE + the birth weight, nothing else).
    const bool same_room = prev_cam_room_id_ == room_id_;
    robot_pose_ = M.has_value() ? rc::tracklog::robot_pose_from_zed(*M) : rc::tracklog::RobotPose{};   // track log viewpoint
    if (cfg_.lidar_measures_on_gated) read_odometry_and_pose(M);   // lidar-measures §7c.2: odometry + pose for ρ
    if (not M.has_value())
    {
        have_prev_cam_ = false;   // pose chain unavailable → can't judge motion; reset the baseline
        robot_moving_ = true;
        return;
    }
    const Eigen::Vector3f pos(static_cast<float>(M->coeff(0, 3)),
                              static_cast<float>(M->coeff(1, 3)),
                              static_cast<float>(M->coeff(2, 3)));
    const Eigen::Vector3f fwd(static_cast<float>(M->coeff(0, 1)),   // zed +y is the depth/forward axis
                              static_cast<float>(M->coeff(1, 1)),
                              static_cast<float>(M->coeff(2, 1)));
    // No capture time elapsed since the last sample (no new frame on any stream): hold the speeds and the baseline.
    if (not scene_.known() or now_ms == 0 or (have_prev_cam_ and now_ms <= prev_cam_ms_))
        return;
    if (have_prev_cam_)
    {
        const float dt = float(scene_.interval_s(prev_cam_ms_, now_ms));
        ego_lin_mps_ = (pos - prev_cam_pos_).norm() / dt;
        const float fa = prev_cam_fwd_.norm(), fb = fwd.norm();
        const float cang = (fa > 1e-6f and fb > 1e-6f)
            ? std::clamp(prev_cam_fwd_.dot(fwd) / (fa * fb), -1.0f, 1.0f) : 1.0f;
        ego_ang_radps_ = std::acos(cang) / dt;
        // BB2 round 1: the SIGNED planar twist the timing model needs (countable_motion.h) — the origin's velocity vector and
        // the yaw rate about room z (the turn of the forward axis's horizontal part). Not across a room change (held instead).
        if (same_room)
        {
            ego_twist_.v  = (pos - prev_cam_pos_) / dt;
            const float cz = prev_cam_fwd_.x() * fwd.y() - prev_cam_fwd_.y() * fwd.x();
            const float dz = prev_cam_fwd_.x() * fwd.x() + prev_cam_fwd_.y() * fwd.y();
            ego_twist_.wz = std::atan2(cz, dz) / dt;
        }
    }
    // BB2 round 2 (review M-a): where the robot's measured odometry twist is read (the persistent path), the timing model takes
    // ITS twist, not the difference of localised poses: a relocalisation jump inside one room frame moves the pose without the
    // camera moving, and only the odometry is blind to it. The camera origin's velocity is the body's, rotated into the room,
    // plus ω ẑ × (camera − body centre).
    // Re-review 2 (m7): only a LIVE twist — the producer's "a stamp frozen for ≥ 1 s ⇒ unknown" rule, as integrate_odometry reads
    // it (robot_concept's convention, not a new constant). A stopped producer's last non-zero twist would otherwise keep shifting
    // still frames by δ̄·u; a stale twist falls back to the pose difference above.
    const bool odo_live = odo_ts_ != 0 and [&]
    {
        const auto wall_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::system_clock::now().time_since_epoch()).count();
        return sim_clock_.interval_s(static_cast<std::int64_t>(odo_ts_), wall_ms) < 1.0;
    }();
    if (cfg_.lidar_measures_on_gated and odo_live and have_pose_now_)
    {
        const Eigen::Vector2f vb = rotate_yaw(robot_yaw_now_, {odo_side_, odo_adv_});
        const Eigen::Vector2f lever = zed_xy_now_ - robot_xy_now_;
        ego_twist_.v  = Eigen::Vector3f(vb.x() - odo_omega_ * lever.y(), vb.y() + odo_omega_ * lever.x(), 0.0f);
        ego_twist_.wz = odo_omega_;
    }
    robot_moving_ = not (have_prev_cam_ and rc::motion_cm::at_rest(ego_lin_mps_, ego_ang_radps_));   // one pose says nothing of the speed
    ego_cam_pos_ = pos;
    prev_cam_pos_ = pos; prev_cam_fwd_ = fwd; prev_cam_ms_ = now_ms; prev_cam_epoch_ = scene_.epoch; have_prev_cam_ = true;
    prev_cam_room_id_ = room_id_;
}

// ─── Camera attributes, LiDAR measures (Model.LidarMeasuresOnGated; spec 2026-11-15 lidar-measures §7c) ────────────

// The ZED mount on the body frame (ROBOT_GEOMETRY.md, from robot_concept/shadow.json; body x-right, y-forward, z-up):
// zed T[0, −0.075, +0.945]. Used ONLY to recover the body centre from room_T_zed (the chain's reference pose); the Helios
// position is the LiDAR channel's staged sweep origin, measured through the RT chain, not a mount constant.
// (kZedMountY and rotate_yaw: defined above update_ego_motion, which reads them too.)

// Once per cycle (main/compute thread): the robot's odometry from the robot node's TYPED speed attributes, the current
// robot pose (room frame) from the same room_T_zed the fit uses, and the Helios ring gap from its media descriptor.
void CountableFitter::read_odometry_and_pose(const std::optional<Eigen::Matrix4d>& M)
{
    have_pose_now_ = false;
    odo_ts_ = 0;
    if (not G_) return;
    if (M.has_value())
    {
        const Eigen::Vector3f zed(static_cast<float>(M->coeff(0, 3)), static_cast<float>(M->coeff(1, 3)),
                                  static_cast<float>(M->coeff(2, 3)));
        // zed +y is the forward axis and the zed mount has no rotation (ROBOT_GEOMETRY.md), so it is the robot's +y.
        const float fx = static_cast<float>(M->coeff(0, 1)), fy = static_cast<float>(M->coeff(1, 1));
        robot_yaw_now_ = std::atan2(-fx, fy);   // R(yaw)·(0, 1) = (−sin yaw, cos yaw) = forward
        zed_xy_now_    = zed.head<2>();
        robot_xy_now_  = zed_xy_now_ - rotate_yaw(robot_yaw_now_, {0.0f, kZedMountY});
        have_pose_now_ = true;
    }
    // The Helios position: this cycle's staged sweep origin (the worker stages the sweep before update_ego_motion); on a
    // cycle without a fresh sweep the last staged origin is kept.
    if (const auto o = lidar_channel_.helios_origin(); o.has_value()) { helios_now_ = *o; have_helios_ = true; }
    // The robot node (Shadow, type "robot"): found once by type (id only), then its twist attributes are read BY ID —
    // no per-cycle copy of the node. If the id yields no twist (node gone / producer absent) it is looked up again.
    std::optional<rc::rt::Twist> tw;
    {
        const auto t_rn = rc::sub_stage(&rc::TickTiming::ego_robot_node);   // [timing] robot node lookup
        if (robot_node_id_ != 0) tw = rc::rt::robot_body_twist(*G_, robot_node_id_);
        if (not tw.has_value())
        {
            const auto robots = G_->get_nodes_by_type("robot");
            if (not robots.empty()) { robot_node_id_ = robots.front().id(); tw = rc::rt::robot_body_twist(*G_, robot_node_id_); }
        }
    }
    if (robot_node_id_ != 0)
    {
        const auto t_tw = rc::sub_stage(&rc::TickTiming::ego_twist);   // [timing] both twist reads
        // The shared reader (one place for the advance/side axis convention): linear = [side (x), advance (y), 0].
        if (tw.has_value() and tw->stamp_ms != 0)
        { odo_adv_ = tw->linear.y(); odo_side_ = tw->linear.x(); odo_omega_ = tw->angular.z(); odo_ts_ = tw->stamp_ms; }
        // The twist is per SIMULATION second on a simulator: feed the wall→sim clock (identity on real hardware).
        if (const auto st = rc::rt::robot_twist_sim_stamps(*G_, robot_node_id_); st.has_value())
            sim_clock_.observe(st->first, st->second);
    }
    // The Helios beam pattern (spec §7c.2: g = max_ring_gap_rad of its SensorModel). It can be advertised late, so it is
    // looked up every cycle until found; absent ⇒ ρ_L = 1 (logged per instance in stage_persistent).
    const auto t_sm = rc::sub_stage(&rc::TickTiming::ego_sensor_model);   // [timing] helios SensorModel lookup
    if (helios_ring_gap_rad_ <= 0.0f or not helios_sigma_logged_)
        if (const auto sm = rc::media::sensor_model_from_graph(*G_, "helios"); sm.has_value())
        {
            if (helios_ring_gap_rad_ <= 0.0f)
                if (const auto g = rc::media::max_ring_gap_rad(*sm); g.has_value())
                {
                    helios_ring_gap_rad_ = *g;
                    helios_ring_elev_dev_deg_ = sm->ring_elev_deg;                    // the offer's ray pattern (G5)
                    if (sm->azimuth_step_deg.has_value()) helios_az_step_rad_ = *sm->azimuth_step_deg * float(M_PI / 180.0);
                    if (sm->range_max_m.has_value()) helios_range_max_m_ = *sm->range_max_m;
                    std::print("[lidar-measures] Helios SensorModel: max ring gap {:.4f} rad\n", *g);
                }
            // The beam density was built with kHeliosRangeSigmaM at start (spec 7c.8); the advertised value is logged beside it.
            // Once per run (the lookup stops when both are done, as before for the ring gap alone).
            if (not helios_sigma_logged_)
            {
                if (sm->range_sigma_floor_m.has_value()) helios_range_sigma_floor_m_ = *sm->range_sigma_floor_m;
                if (sm->range_k_rel.has_value()) helios_range_k_rel_ = *sm->range_k_rel;
                if (sm->range_sigma_floor_m.has_value())
                    std::print("[lidar-measures] Helios SensorModel: range sigma floor {} m (the beam density uses {} m)\n",
                               *sm->range_sigma_floor_m, rc::kHeliosRangeSigmaM);
                else
                    std::print("[lidar-measures] Helios SensorModel carries no range sigma floor (the beam density uses {} m)\n",
                               rc::kHeliosRangeSigmaM);
                helios_sigma_logged_ = true;
            }
        }
}

// Integrate the odometry since this instance's last sample into the two viewpoint paths and the chain's odometry
// displacement. dt is the PRODUCER-clock interval between the two speed stamps (rc::rt::SimClockRate::interval_s, as
// door_concept's anchor does): the twist is per simulation second on a simulator, and a paused simulator integrates
// nothing. A stale or absent speed gives no step (fails closed, ρ → 1).
void CountableFitter::integrate_odometry(CountableInstance& inst)
{
    if (not have_pose_now_) return;   // no pose: nothing is consumed; the next interval covers this one
    // Three outcomes for the interval since this instance's last odometry sample:
    //  - integrable (stamp advanced, producer interval < 1 s): the step goes into both paths and the chain's odometry;
    //  - unknown (no speed/stamp, first sample, interval ≥ 1 s, or a stamp frozen for ≥ 1 s of producer time): no step
    //    (Δ = 0, ρ_cam/ρ_L fail closed), and the chain absorbs the stretch's pose increment — it is not a localiser
    //    correction (final review I1: fail closed, like the paths);
    //  - pending (stamp not advanced yet, < 1 s old): nothing is consumed, so the next sample's interval covers it.
    // "1 s ⇒ unknown" is the producer's convention (robot_concept specificworker.cpp ~2288:
    // `period_ms = … own_ms - prev < 1000 ? … : 0`, "0 (unknown) on the first or after a gap"), not a new constant.
    std::optional<Eigen::Vector3f> step3;   // (dx, dy, dpsi) room frame
    bool pending = false;
    if (odo_ts_ != 0 and inst.last_odo_ts != 0)
    {
        if (odo_ts_ > inst.last_odo_ts)
        {
            // dt is PRODUCER-clock time (rc::rt::SimClockRate, as door_concept's anchor): the twist is per simulation
            // second on a simulator, and a paused simulator integrates nothing. Identity on real hardware.
            const double dt = sim_clock_.interval_s(static_cast<std::int64_t>(inst.last_odo_ts),
                                                    static_cast<std::int64_t>(odo_ts_));
            if (dt < 1.0)
                step3 = rc::odometry_step_room_se2(odo_adv_, odo_side_, odo_omega_, robot_yaw_now_, static_cast<float>(dt));
        }
        else
        {
            const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::system_clock::now().time_since_epoch()).count();
            pending = sim_clock_.interval_s(static_cast<std::int64_t>(odo_ts_), now_ms) < 1.0;
        }
    }
    if (pending) return;
    // e's displacement (spec 7c.7 b): the odometry step; over a stretch the odometry cannot integrate, the pose increment
    // (the robot did move; the localiser's share of it is what ρ_chain already reads as a correction).
    if (step3.has_value())         inst.chain_dr += step3->head<2>();
    else if (inst.chain.have)      inst.chain_dr += robot_xy_now_ - inst.chain.prev.head<2>();
    // The viewpoints' odometry (F1): integrable steps only, signed; stage_persistent applies them at the sensors' positions.
    if (step3.has_value()) inst.view_dr += step3->head<2>();
    rc::chain_observe(inst.chain, Eigen::Vector3f(robot_xy_now_.x(), robot_xy_now_.y(), robot_yaw_now_), step3);
    if (odo_ts_ > inst.last_odo_ts) inst.last_odo_ts = odo_ts_;
}

// Stage the persistent-path inputs on a frame: ρ of each latent from the SEPARATION of this frame's viewpoint from the latent's
// anchor (§7c.2; F1, rc::ai::view::anchor_separation — the kernels unchanged, only their argument), the latents' marginals and
// the fresh ego-motion variances. Pure function of the instance + this cycle's pose.
void CountableFitter::stage_persistent(CountableInstance& inst, CountableFrame& frame, const LatentInputs& li) const
{
    const auto& s = inst.ai2_belief.state();
    const Eigen::Vector2f c(s.cx, s.cy);
    // This frame's viewpoints: the last accepted update's, advanced by the odometry since (at the sensors' current positions).
    frame.view = rc::view_stage(inst.view, have_pose_now_ ? std::optional<Eigen::Vector2f>(zed_xy_now_) : std::nullopt,
                                have_helios_ ? std::optional<Eigen::Vector2f>(helios_now_.head<2>()) : std::nullopt,
                                inst.view_dr, c);
    const rc::ViewpointPath sep_cam = rc::anchor_separation(frame.view.a_cam, frame.view.cam);
    const rc::ViewpointPath sep_lat = rc::anchor_separation(frame.view.a_lat, frame.view.L);
    const rc::ViewpointPath sep_H   = rc::anchor_separation(frame.view.a_H,   frame.view.L);
    // Camera: ρ_cam = exp(−|Δφ|/atan(w⊥/2z) − |Δz|/z), w⊥ = the box's extent across the line of sight.
    float rho_cam = 1.0f;
    if (have_pose_now_)
    {
        const Eigen::Vector2f r = zed_xy_now_ - c;
        const float z = r.norm();
        if (z > 0.0f)
        {
            const Eigen::Vector2f t(-r.y() / z, r.x() / z);
            const Eigen::Vector2f ux(std::cos(s.yaw), std::sin(s.yaw)), uy(-std::sin(s.yaw), std::cos(s.yaw));
            const float w_perp = s.w * std::abs(ux.dot(t)) + s.h * std::abs(uy.dot(t));
            if (w_perp > 0.0f) rho_cam = rc::rho_camera(sep_cam, z, w_perp);   // degenerate geometry ⇒ parked
        }
    }
    // LiDAR: lateral DOFs and yaw by the ring gap; H by the ring ε that grazes the edge which tells H, moving over it with
    // range. A floor-anchored box: its top (z = H). A hanging one (hood): the rings strike its UNDERSIDE from below, and with
    // the extent a class parameter the underside z = H − e is what places H (box_engine_model.h's kHeight note).
    float rho_lat = 1.0f, rho_H = 1.0f;
    if (helios_ring_gap_rad_ > 0.0f and have_helios_)
    {
        const float zl = (helios_now_.head<2>() - c).norm();
        rho_lat = rc::rho_lidar_lateral(sep_lat, helios_ring_gap_rad_);
        const auto span = inst.ai2_belief.params().span();
        const float z_edge = span.hangs() ? span.z0(s.H) : s.H;
        if (zl > 0.0f)
            rho_H = rc::rho_lidar_height(sep_H, zl, std::atan2(z_edge - helios_now_.z(), zl), helios_ring_gap_rad_);
    }
    else if (helios_ring_gap_rad_ <= 0.0f and not inst.dbg_rhoL_absent_logged)
    {
        std::print("[{}] [lidar-measures] no Helios SensorModel on the graph ⇒ ρ_L = 1\n", inst.node_name);
        inst.dbg_rhoL_absent_logged = true;
    }
    // e, the robot's pose error (spec 7c.7 b): Σ_pose and the robot's room position at the mask's capture stamp, from the
    // robot→room edge; ρ_chain = exp(−½cᵀΣ_pose⁻¹c), c = the localiser's SE(2) correction (pose increment ⊖ odometry
    // increment, ψ included) since e's last update — a relocalisation jump gives ρ ≈ 0 by the formula itself. No pose
    // covariance on the edge ⇒ Σ_pose = 0 (e a zero-variance latent), logged once per instance.
    const PoseAtStamp ps = pose_at_stamp(inst.last_mask_timestamp_ms);
    if (not ps.ok and not inst.dbg_pose_cov_absent_logged)
    {
        std::print("[{}] [lidar-measures] no robot pose covariance on the robot→room edge at the capture stamp ⇒ Σ_pose = 0 "
                   "(e is a zero-variance latent)\n", inst.node_name);
        inst.dbg_pose_cov_absent_logged = true;
    }
    const Eigen::Vector3f cc = inst.chain.have ? rc::chain_correction(inst.chain) : Eigen::Vector3f::Zero();
    const float rho_ch = static_cast<float>(rc::rho_chain(cc.cast<double>(), ps.sigma));
    inst.dbg_chain_c  = cc;
    inst.dbg_spose_sd = ps.sigma.diagonal().cwiseMax(0.0).cwiseSqrt();
    frame.rho_cam.fill(rho_cam);
    frame.rho_L   = {rho_lat, rho_lat, rho_H, rho_lat, rho_lat, rho_lat};
    frame.rho_chain  = rho_ch;
    frame.sigma_pose = ps.sigma;
    frame.chain_dr   = inst.chain_dr;
    frame.robot_xy   = ps.ok ? ps.robot_xy : robot_xy_now_;
    if (have_pose_now_) frame.camera_xy = zed_xy_now_;   // the camera ρ_cam's path is measured from (G5: the offer's start)
    frame.sig2_cam   = li.sig2_cam;
    frame.sig2_L     = li.sig2_L;
    frame.fresh_cam  = li.fresh;
    frame.fresh_cam_xy = li.fresh_xy;
    // The LiDAR's fresh block. DEFAULT path: BASE's — the same MotionCm variances as the camera (li.fresh), which is what makes
    // the LiDAR-only update a gated moving frame becomes nearly inert (BB2 round 4, re-review 3 I-1: BASE's wrong-sensor
    // variance stays, ledgered). FLAGGED path: 0 — the LiDAR's own timing is unmeasured and the ZED's is the wrong sensor's
    // (round 3, I-D; ⚠ an omission until measured).
    frame.fresh_L    = cfg_.bb2_continuous_update ? li.fresh_L : li.fresh;
    frame.run_cam    = li.run_cam;   // the camera lag's run share, non-averaging on b_cam (round 3, I-C); 0 on the default path
}

// After an ACCEPTED persistent update: the viewpoints become this frame's and the measuring channels' anchors move (F1), and
// the chain's reference pose moves here.
void CountableFitter::consume_paths(CountableInstance& inst, const CountableFrame& frame, bool camera, bool lidar)
{
    // The log records the ρ THIS accepted update used, per channel that measured (neutral 1 / 0 otherwise, see run_inference);
    // Δφ/Δz = the camera's separation beyond its anchor's frontier that ρ_cam read.
    if (camera)
    {
        inst.dbg_rho_cam  = frame.rho_cam[0];
        const rc::ViewpointPath sep = rc::anchor_separation(frame.view.a_cam, frame.view.cam);
        inst.dbg_dphi_cam = sep.dphi_rad; inst.dbg_dz_cam = sep.dz_m;
    }
    if (lidar) inst.dbg_rho_L = frame.rho_L[0];
    if (camera or lidar)
    {
        inst.view    = rc::view_commit(frame.view, camera, lidar, frame.rho_cam[0], frame.rho_L[0], frame.rho_L[2]);
        inst.view_dr.setZero();
        inst.dbg_rho_chain = frame.rho_chain;
        rc::chain_rebase(inst.chain);
        inst.chain_dr.setZero();                   // e's lever and transport have consumed this displacement
    }
}

// ─── G3: the neighbours' published beliefs (spec 2026-11-23 shared-engine; controller ruling T6-4) ───────────────
// Pure graph reads (get_nodes_by_type / get_edge / typed attributes; the graph's mutex serialises them) — no transform API, so
// no ts==0 cache and nothing to pin: the RT edge's own newest slot IS the neighbour's last publish. Per node:
//   box  = width_m (local x) × depth_m (local y) × height_m, the RT translation (x, y; z = the base, fleet convention) and
//          the RT yaw (rt_rotation_euler_xyz z), at the edge's newest slot (rt_timestamps; the last block without them);
//   std  = from the edge's rt_covariance (rc::rtcov layout, 6×6 over x y z roll pitch yaw): σ_cx = √C[0][0], σ_cy = √C[1][1],
//          σ_yaw = √C[5][5], σ_H = 2√C[2][2] (the fleet publishes z = H/2 ⇒ var_z = var_H/4: countable, table, refrigerator,
//          hood; chair publishes its floor std there and cabinet (z0 + z1)/2, so for those σ_H is that quantity, not var_H).
//          σ_w, σ_h = the neighbour's published size_std_m (S1) on its width_m / depth_m axes; a legacy agent that does not publish
//          it keeps the manifest interim (countable_neighbour_size.h).
// Skipped (logged once per node): no RT edge from the current room, no size attributes, no rt_covariance, or a position /
// yaw variance that is missing, zero or not finite (Review Focus 5: an unseeded belief is not a zero-width surface).
void CountableFitter::refresh_neighbours()
{
    neighbours_.clear();
    if (not G_ or not cfg_.lidar_measures_on_gated) return;
    const auto room_id = rc::room::current_room(*G_);
    if (not room_id.has_value()) return;
    const auto skip = [&](const std::string& name, const char* why)
    {
        if (neighbour_skip_logged_.insert(name).second)
            std::print("[{}] [neighbours] {} skipped as a foreign density: {}\n", cfg_.concept_class, name, why);
    };
    for (const char* type : {"object", "box"})
        for (const auto& n : G_->get_nodes_by_type(type))
        {
            if (rc::interaction::is_anchor(*G_, n)) continue;           // a robot-relative copy of an object, not an object
            const auto e = G_->get_edge(*room_id, n.id(), "RT");
            if (not e.has_value()) continue;                             // not in this room (or hung from another parent)
            const auto w = G_->get_attrib_by_name<width_m_att>(n);
            const auto d = G_->get_attrib_by_name<depth_m_att>(n);
            const auto H = G_->get_attrib_by_name<height_m_att>(n);
            if (not (w.has_value() and d.has_value() and H.has_value())) { skip(n.name(), "no width_m/depth_m/height_m"); continue; }
            const auto tr  = G_->get_attrib_by_name<rt_translation_att>(e.value());
            const auto rot = G_->get_attrib_by_name<rt_rotation_euler_xyz_att>(e.value());
            const auto cv  = G_->get_attrib_by_name<rt_covariance_att>(e.value());
            if (not (tr.has_value() and rot.has_value())) { skip(n.name(), "no RT pose"); continue; }
            if (not cv.has_value()) { skip(n.name(), "no rt_covariance (std missing)"); continue; }
            const std::vector<float>& t = tr->get();
            const std::vector<float>& r = rot->get();
            const std::vector<float>& c = cv->get();
            if (t.empty() or t.size() % 3 != 0 or r.size() != t.size() or c.empty() or c.size() % 36 != 0)
            { skip(n.name(), "malformed RT / rt_covariance"); continue; }
            const std::size_t nb = t.size() / 3;
            std::size_t newest = nb - 1;
            if (const auto st = G_->get_attrib_by_name<rt_timestamps_att>(e.value()); st.has_value() and st->get().size() == nb)
            {
                std::uint64_t best = 0;
                for (std::size_t b = 0; b < nb; ++b)
                    if (st->get()[b] >= best) { best = st->get()[b]; newest = b; }
            }
            std::span<const float> C;
            if (c.size() == 36 * nb) C = std::span<const float>(c).subspan(36 * newest, 36);
            else if (c.size() == 36) C = std::span<const float>(c).first(36);
            else { skip(n.name(), "rt_covariance does not match the RT slots"); continue; }
            const float vx = C[0], vy = C[7], vz = C[14], vyaw = C[35];
            const auto pos = [](float v) { return std::isfinite(v) and v > 0.0f; };
            if (not (pos(vx) and pos(vy) and pos(vyaw) and std::isfinite(vz) and vz >= 0.0f))
            { skip(n.name(), "zero / missing / non-finite position or yaw std"); continue; }
            rc::ai::beam::ForeignBox b;
            b.c   = {t[3 * newest], t[3 * newest + 1]};
            b.z0  = t[3 * newest + 2];
            b.yaw = r[3 * newest + 2];
            b.w = w.value(); b.h = d.value(); b.H = H.value();
            b.cls = rc::node_class(n.name());
            b.id  = n.id();   // NI1: its support test (rc::interp::ni_pair)
            // Size std (S1): the neighbour's PUBLISHED size_std_m on its footprint axes (width_m, depth_m). A legacy agent that
            // does not publish it keeps the interim: the class's manifest layer spread Δ/√12 (countable_neighbour_size.h), logged
            // once per class; 0 when the class declares none either.
            std::array<float, 2> sz{0.0f, 0.0f};
            const auto published = G_->get_attrib_by_name<size_std_m_att>(n);
            if (const auto fp = published.has_value() ? rc::neighbour_footprint_std(*published) : std::nullopt; fp.has_value())
                sz = *fp;
            else
            {
                const std::string cls = rc::node_class(n.name());
                auto it = neighbour_size_std_.find(cls);
                if (it == neighbour_size_std_.end())
                {
                    const auto sd = rc::neighbour_size_std(rc::countable_manifest_path(cls));
                    std::print("[{}] [neighbours] class '{}' publishes no size_std_m; {}\n", cfg_.concept_class, cls,
                               sd.has_value() ? "using its manifest layer spread" : "it declares no layer spread either: its size std stays 0");
                    it = neighbour_size_std_.emplace(cls, sd.value_or(std::array<float, 2>{0.0f, 0.0f})).first;
                }
                sz = it->second;
            }
            b.std << std::sqrt(vx), std::sqrt(vy),
                   rc::neighbour_height_std(vz, rc::support::published_size_var(*G_, n)), sz[0], sz[1], std::sqrt(vyaw);
            if (not rc::ai::beam::usable(b)) { skip(n.name(), "degenerate box or std"); continue; }
            {   // NI1: the class's solid table, loaded once per class
                auto it = neighbour_solid_.find(b.cls);
                if (it == neighbour_solid_.end())
                {
                    auto sol = rc::interp::load_neighbour_solid(rc::countable_manifest_path(b.cls));
                    std::print("[{}] [neighbours] class '{}': {}\n", cfg_.concept_class, b.cls,
                               sol.known ? std::format("solid table loaded ({} rows{})", sol.parts.size(), sol.panel_h_m > 0.0f ? ", back panel" : "")
                                         : "no loadable manifest: no object-object term against it");
                    it = neighbour_solid_.emplace(b.cls, std::move(sol)).first;
                }
                b.solid = it->second;
            }
            // R16: the recursion reads the neighbour's DATA-ONLY solid when it publishes one (countable_data_solid.h)
            std::optional<rc::DataSolid> ds;
            if (const auto a = G_->get_attrib_by_name<data_solid_att>(n); a.has_value()) ds = rc::parse_data_solid(a.value());
            if (ds) b.belief_size = {ds->z + ds->height, ds->w, ds->d};   // NI1 F1/F2: its outline variant at its data-only size
            neighbours_.push_back({n.id(), b, rc::recursion_view(b, ds)});
        }
}

// OF1 Task 8: the support candidates of the current room, once per cycle (a rests_on class only).
void CountableFitter::refresh_support_candidates()
{
    support_cands_.clear();
    if (not cfg_.support_block.has_value()) return;
    const auto& sb = *cfg_.support_block;
    const auto room_id = G_ ? rc::room::current_room(*G_) : std::nullopt;
    support_cands_ = G_ ? rc::countable::support::collect_support_candidates(*G_, inner_eigen_, room_id.value_or(0), sb)
                        : std::vector{rc::countable::support::floor_candidate(sb), rc::countable::support::unmodelled_candidate(sb)};
    support_area_ = rc::countable::support::room_area(room_polygon_, sb);
    // p(c | floor) = p(c | unmodelled) = 1/A_room: with no outline the manifest's documented room-area prior stands in (logged once
    // per change into that state, so a room that never gets an outline is visible in the log, not silently a prior).
    if (support_area_.defaulted and not support_area_default_logged_)
        std::print("[{}] [support] room {} has no outline area (≤ 0): A_room = the manifest's room-area prior {:.1f} m² for the floor / "
                   "unmodelled footprints\n", cfg_.concept_class, room_id.value_or(0), support_area_.m2);
    support_area_default_logged_ = support_area_.defaulted;
}

std::span<const rc::countable::support::Candidate> CountableFitter::weighing_candidates(std::vector<rc::countable::support::Candidate>& local,
                                                                                      rc::countable::support::RoomArea& area) const
{
    namespace sup = rc::countable::support;
    area = support_area_;
    if (not support_cands_.empty() or not cfg_.support_block.has_value())
        return support_cands_;
    // Before the first refresh of a cycle (or with no graph): the two everywhere-surfaces, on the outline's area.
    const auto& sb = *cfg_.support_block;
    local = {sup::floor_candidate(sb), sup::unmodelled_candidate(sb)};
    area = sup::room_area(room_polygon_, sb);
    return local;
}

// OF1 per-support engines: f on the one belief, or on every support hypothesis of a resting body and the published mixture rebuilt.
void CountableFitter::each_belief(CountableInstance& inst, const std::function<void(CountableBelief&)>& f)
{
    if (inst.support_bank.empty()) { f(inst.ai2_belief); return; }
    std::vector<rc::countable::support::Candidate> local;
    rc::countable::support::RoomArea area;
    const auto cands = weighing_candidates(local, area);
    inst.support_r = rc::countable::support::apply(inst.support_bank, cands, area.m2, f, inst.ai2_belief).r;
}

std::vector<rc::ai::beam::ForeignBox> CountableFitter::neighbours_of(std::uint64_t self_id) const
{
    std::vector<rc::ai::beam::ForeignBox> out;
    out.reserve(neighbours_.size());
    for (const auto& nb : neighbours_)
        if (nb.id != self_id) out.push_back(nb.data);
    return out;
}

std::vector<rc::ai::beam::ForeignBox> CountableFitter::published_neighbours_of(std::uint64_t self_id) const
{
    std::vector<rc::ai::beam::ForeignBox> out;
    out.reserve(neighbours_.size());
    for (const auto& nb : neighbours_)
        if (nb.id != self_id) out.push_back(nb.published);
    return out;
}

// NI1 v2 (ruling R12): see the header. Every cycle, not only on an update: the neighbours' published poses move with THEIR updates, and
// each of these solves is one block of the joint projection (countable_interpenetration.h), so a parked object keeps answering them.
void CountableFitter::project_published(CountableInstance& inst)
{
    inst.pub_projected = inst.pub_kept = false;
    inst.pub_eps = rc::kSolidPosEps;
    if (not cfg_.non_interpenetration or not cfg_.lidar_measures_on_gated or not inst.ai2_initialized) return;
    const auto t0 = std::chrono::steady_clock::now();
    const auto nbs = published_neighbours_of(inst.node_id);   // R13: the projection reads the neighbours' PUBLISHED solids
    std::vector<std::uint64_t> sup;
    // the neighbours it may rest on: contact, not a collision (rc::interp::ni_pair). Empty for a floor-anchored or hanging class.
    // ROOM-WIDE: every support candidate in the room, not only the ones under this instance, so the exemption is CONSERVATIVE — a
    // supporting-class neighbour elsewhere in the room is never pushed against (a missed push, never a false one).
    for (const auto& k : support_cands_)
        if (k.kind == rc::countable::support::Kind::node) sup.push_back(k.id);
    const rc::interp::Projection pr = inst.ai2_belief.project_published(nbs, sup, &inst.pub_memo);
    if (not pr.ok and should_log(inst))
        std::print("[{}] [NI] {}: covariance not positive definite — published unprojected this cycle\n", cfg_.concept_class, inst.node_name);
    CountableState ps = inst.model.state();
    ps.cx = float(pr.theta(0)); ps.cy = float(pr.theta(1)); ps.countable_height = float(pr.theta(2));
    ps.w = float(pr.theta(3)); ps.h = float(pr.theta(4)); ps.yaw = float(pr.theta(5));   // the yaw: the data-only one, bit for bit (R14)
    ps.leg_length = std::max(0.05f, ps.countable_height - CountableModel::TOP_THICKNESS);   // derived as the write-back derives it
    inst.pub_state = ps;
    inst.pub_projected = true;
    // R18: an active projection's solid is written at (1 − ρ)·3 mm, ρ = √s_o its contraction bound (countable_solid_write.h);
    // project() returns θ̂ bit for bit when no pair penetrates, so "active" is also θ_pub ≠ θ̂
    if (pr.pen_pairs > 0) inst.pub_eps = float(1.0 - pr.rho_bound) * rc::kSolidPosEps;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++ni_cost_.calls;
    ni_cost_.sum_ms += ms;
    ni_cost_.max_ms = std::max(ni_cost_.max_ms, ms);
    ni_cost_.pen_pairs += pr.pen_pairs;
    ni_cost_.memo_hits += pr.memo_hit ? 1 : 0;
    if (pr.pen_pairs > 0)
    {
        ++ni_cost_.projected;
        if (should_log(inst))
            std::print("[{}] [NI] {}: {} pairs penetrate (p̂ {:.4f} m) → published p {:.4f} m, moved ({:+.4f}, {:+.4f}, H {:+.4f}, w {:+.4f}, "
                       "h {:+.4f}) = {:.4f} m, sqrt(nᵀPn) {:.4f} m along it ⇒ {:.2f} σ, z ({:+.2f}, {:+.2f}, H {:+.2f}, w {:+.2f}, h {:+.2f}), "
                       "E {:.3f}, {} LM runs in {} rounds, {} neighbours in reach{}\n", cfg_.concept_class, inst.node_name,
                       pr.pen_pairs, pr.p_hat, pr.p_pub, ps.cx - inst.model.state().cx, ps.cy - inst.model.state().cy,
                       ps.countable_height - inst.model.state().countable_height, ps.w - inst.model.state().w,
                       ps.h - inst.model.state().h, pr.move_m, pr.move_sigma_along, pr.move_len_sigma, pr.move_z[0], pr.move_z[1],
                       pr.move_z[2], pr.move_z[3], pr.move_z[4], pr.E, pr.starts, pr.rounds, pr.reach_nbs, pr.memo_hit ? " (memo)" : "");
    }
    if (const auto now = std::chrono::steady_clock::now(); now - ni_cost_.since >= std::chrono::seconds(10))
    {
        std::print("[{}] [NI cost] {} projections in {:.1f} s: {:.3f} ms mean, {:.3f} ms max per call; {} with penetration, {} penetrating "
                   "pairs, {} memo hits\n", cfg_.concept_class, ni_cost_.calls, std::chrono::duration<double>(now - ni_cost_.since).count(),
                   ni_cost_.calls > 0 ? ni_cost_.sum_ms / ni_cost_.calls : 0.0, ni_cost_.max_ms, ni_cost_.projected, ni_cost_.pen_pairs,
                   ni_cost_.memo_hits);
        ni_cost_ = NiCost{};
        ni_cost_.since = now;
    }
}

// Owner's rule 12-28 (countable_given_shape.h). Nothing is given out before the first absorbed update (I7), so nothing is kept before it.
void CountableFitter::keep_shape_on_the_move(CountableInstance& inst)
{
    if (not inst.ai2_initialized or inst.ai2_belief.absorbed_updates() <= 0) return;
    const CountableState now = published_state(inst);
    const auto was = inst.given_shape;
    const CountableState out = give_out(now, inst.ai2_belief.params().span(), inst.ai2_belief.quarter_turns(), robot_moving_, inst.given_shape);
    const auto span = inst.ai2_belief.params().span();
    if (out.w != now.w or out.h != now.h or out.countable_height != now.countable_height or
        (span.hangs() and inst.given_shape.height != span.extent_m))   // a hanging body's own height (learned): the span given out keeps it
    {
        inst.pub_state = out;
        inst.pub_kept = true;
    }
    if (inst.shape_kept_last_cycle and not inst.pub_kept)   // the stop: say what the standstill changed
        std::print("[{}] shape given out at standstill: {:.3f} x {:.3f} x {:.3f} -> {:.3f} x {:.3f} x {:.3f}\n", inst.node_name,
                   was.w, was.depth, was.height, inst.given_shape.w, inst.given_shape.depth, inst.given_shape.height);
    inst.shape_kept_last_cycle = inst.pub_kept;
}

// The robot's pose in the room at a capture stamp (spec 7c.7 b, R4-C3), from the robot→room RT edge's history ring: the slot
// whose stamp is nearest ts (an untimestamped edge has one block), T(robot←room) at that slot inverted for the robot's room
// position, and that slot's rt_covariance block carried into the room frame (pose_cov_in_room, double). The covariance is
// one 36-block per slot, or a single block that belongs to the newest slot (room_concept proposal_adoption convention).
CountableFitter::PoseAtStamp CountableFitter::pose_at_stamp(std::uint64_t ts_ms) const
{
    PoseAtStamp out;
    if (not G_ or robot_node_id_ == 0) return out;
    const auto room_id = rc::room::current_room(*G_);                 // the id only: no copy of the room node
    if (not room_id.has_value()) return out;
    const auto e = G_->get_edge(robot_node_id_, *room_id, "RT");
    if (not e.has_value()) return out;
    const auto tr  = G_->get_attrib_by_name<rt_translation_att>(e.value());
    const auto rot = G_->get_attrib_by_name<rt_rotation_euler_xyz_att>(e.value());
    const auto cv  = G_->get_attrib_by_name<rt_covariance_att>(e.value());
    if (not tr.has_value() or not rot.has_value() or not cv.has_value()) return out;
    const std::vector<float>& t = tr->get();
    const std::vector<float>& r = rot->get();
    const std::vector<float>& c = cv->get();
    if (t.empty() or t.size() % 3 != 0 or r.size() != t.size() or c.empty() or c.size() % 36 != 0) return out;
    const std::size_t nb = t.size() / 3;
    std::size_t idx = nb - 1, newest = nb - 1;
    if (const auto st = G_->get_attrib_by_name<rt_timestamps_att>(e.value()); st.has_value() and st->get().size() == nb)
    {
        const std::vector<std::uint64_t>& stamps = st->get();
        bool any = false;
        std::uint64_t best_d = 0, best_t = 0;
        for (std::size_t b = 0; b < nb; ++b)
        {
            if (stamps[b] == 0) continue;                                  // a slot never written carries no pose
            const std::uint64_t d = stamps[b] > ts_ms ? stamps[b] - ts_ms : ts_ms - stamps[b];
            if (not any or d < best_d) { best_d = d; idx = b; }
            if (not any or stamps[b] >= best_t) { best_t = stamps[b]; newest = b; }
            any = true;
        }
        if (not any) return out;
    }
    std::span<const float> block;
    if (c.size() == 36 * nb)                   block = std::span<const float>(c).subspan(36 * idx, 36);
    else if (c.size() == 36 and idx == newest) block = std::span<const float>(c).first(36);
    else return out;                                                         // no covariance block for that slot
    const Eigen::Vector3f edge_pose(t[3 * idx], t[3 * idx + 1], r[3 * idx + 2]);    // T(robot←room): (x, y, ψ)
    const Eigen::Vector3f room_robot = rc::place::inv_se2(edge_pose);              // the robot in the room
    out.sigma    = rc::pose_cov_in_room(block, edge_pose);
    out.robot_xy = room_robot.head<2>();
    out.ok       = true;
    return out;
}

// The camera's membership m(p) for this cycle's assigned ZED slice (spec G2, §7b): the slice's pixels (delivered image),
// the return projected with the extrinsic at the MASK stamp (zed_T_room), σ_px from the projection's own uncertainty.
// Binds the CameraAPI explicitly (CountableProjection::ensure_camera) — project_to_zed / focal_px never bind. Any input
// missing ⇒ an empty function (no membership: predict on a gated cycle, unweighted rays on an admissible one).
std::function<float(const Eigen::Vector3f&)> CountableFitter::build_membership(const CountableInstance& inst,
                                                                                int slice_index,
                                                                                const Eigen::Matrix4f& zed_T_room,
                                                                                bool have_cam, float mot_pos_var,
                                                                                rc::BeamLabel* persistent_label)
{
    if (persistent_label) *persistent_label = {};
    if (rgb_frame_.empty() and not rgb_absent_logged_)
    {
        std::print("[lidar-measures] no RGB frame staged ⇒ no delivered image size ⇒ no membership: gated cycles "
                   "predict, admissible ones use unweighted rays\n");
        rgb_absent_logged_ = true;
    }
    label_components_ = {};
    if (slice_index < 0 or not have_cam or not mask_ingestor_ or rgb_frame_.empty())
        return {};
    const auto& pkt = mask_ingestor_->packet();
    if (not pkt.valid or slice_index >= static_cast<int>(pkt.slices.size()))
        return {};
    const auto& sl = pkt.slices[slice_index];
    const std::size_t b = std::min(sl.pixel_begin, pkt.mask_pixels.size());
    const std::size_t e = std::min(sl.pixel_end,   pkt.mask_pixels.size());
    if (e <= b or not projection_->ensure_camera())
        return {};
    const int cols = rgb_frame_.cols, rows = rgb_frame_.rows;   // the DELIVERED image size (mask pixels live there)
    const float f = projection_->focal_px(cols, rows);
    if (not (f > 0.0f))
        return {};
    const auto mm = rc::MaskMembership::build(std::span<const Eigen::Vector2f>(pkt.mask_pixels.data() + b, e - b));
    if (mm.empty())
        return {};
    const CountableProjection* proj = projection_.get();
    rc::Projector project = [proj, zed_T_room, cols, rows](const Eigen::Vector3f& p)
    { return proj->project_to_zed(zed_T_room, p, cols, rows); };
    // The robot pose error between the two legs of the membership: a Helios return goes into the room at the SWEEP's
    // capture stamp (lidar_plane_reader.cpp:181, room<-helios, Interpolated) and back into the ZED image with zed_T_room at
    // the MASK's capture stamp (countable_projection.cpp:136, room<-body, Interpolated) — the same robot→room ring, two
    // different stamps, so the error does not cancel exactly (ruling T13-6). Flag on: the in-image-relevant std of the
    // robot's pose error at the mask stamp, √(½(Σ_pose,xx + Σ_pose,yy)) (spec 7c.7 b); flag off: the chain cov at the
    // belief centre, as before (compute_chain_cov).
    float sigma_chain = std::sqrt(std::max(0.0f, 0.5f * (inst.chain_cov_xx + inst.chain_cov_yy)));
    if (cfg_.lidar_measures_on_gated)
    {
        const Eigen::Matrix3d Sp = pose_at_stamp(inst.last_mask_timestamp_ms).sigma;
        sigma_chain = static_cast<float>(std::sqrt(std::max(0.0, 0.5 * (Sp(0, 0) + Sp(1, 1)))));
    }
    if (cfg_.label_dump_enabled)
        label_components_ = rc::make_membership_components(project, mm, f, cfg_.existence_sensor_sigma_m, sigma_chain,
                                                           mot_pos_var, sl.confidence);
    // The persistent label (spec 7c.8 a0): the same components, floored into [ε_px, 1 − ε_px]; nullopt off the image.
    if (persistent_label and cfg_.lidar_measures_on_gated)
        *persistent_label = rc::beam_label(rc::make_persistent_label(project, mm, f, cfg_.existence_sensor_sigma_m, sigma_chain,
                                                                     mot_pos_var, sl.confidence, cfg_.mask_pixel_error_rate));
    return rc::make_membership(std::move(project), mm, f, cfg_.existence_sensor_sigma_m, sigma_chain, mot_pos_var,
                               sl.confidence);
}

double CountableFitter::birth_end_cut(int slice_index, const Eigen::Matrix4f& zed_T_room, const Eigen::Vector3f& p) const
{
    if (slice_index < 0 or not mask_ingestor_ or rgb_frame_.empty()) return 0.0;
    const auto& pkt = mask_ingestor_->packet();
    if (not pkt.valid or slice_index >= static_cast<int>(pkt.slices.size())) return 0.0;
    const auto& sl = pkt.slices[slice_index];
    const std::size_t b = std::min(sl.pixel_begin, pkt.mask_pixels.size()), e = std::min(sl.pixel_end, pkt.mask_pixels.size());
    if (e <= b or not projection_->ensure_camera()) return 0.0;
    const int cols = rgb_frame_.cols, rows = rgb_frame_.rows;
    const float f = projection_->focal_px(cols, rows);
    if (not (f > 0.0f)) return 0.0;
    const auto mm = rc::MaskMembership::build(std::span<const Eigen::Vector2f>(pkt.mask_pixels.data() + b, e - b));
    if (mm.empty()) return 0.0;
    const float stride = mm.stride_px();
    const std::vector<Eigen::Vector2f> px(pkt.mask_pixels.begin() + std::ptrdiff_t(b), pkt.mask_pixels.begin() + std::ptrdiff_t(e));
    const auto touch = rc::face::border_touch(px, cols, rows, stride);
    const auto uv = projection_->project_to_zed(zed_T_room, p, cols, rows);
    if (not uv) return 1.0;   // off the image: certainly cut
    const double spx = rc::projection_sigma_px(f, std::max(1e-3f, (*uv)(2)), cfg_.existence_sensor_sigma_m, 0.0f, 0.0f, stride);
    const double d[4] = {double((*uv)(0)), double(cols) - 1.0 - double((*uv)(0)), double((*uv)(1)), double(rows) - 1.0 - double((*uv)(1))};
    double keep = 1.0;
    for (int k = 0; k < 4; ++k)
        if (touch[std::size_t(k)]) keep *= 1.0 - rc::face::Phi((double(stride) - d[k]) / std::max(1e-3, spx));
    return 1.0 - keep;
}

std::optional<rc::vis::VisiblePart> CountableFitter::render_visible(const CountableInstance& inst, std::uint64_t stamp,
                                                                    const std::array<bool, 4>& touch, float stride) const
{
    if (not cfg_.face_observations or not inst.ai2_initialized) return std::nullopt;
    if (rgb_frame_.empty() or not projection_->ensure_camera()) return std::nullopt;
    const int cols = rgb_frame_.cols, rows = rgb_frame_.rows;
    const float f = projection_->focal_px(cols, rows);
    if (not (f > 0.0f)) return std::nullopt;
    const auto rTz = projection_->room_T_zed_matrix(stamp);   // the extrinsic at the MASK stamp
    if (not rTz) return std::nullopt;
    const Eigen::Matrix4f zTr = rTz->inverse().cast<float>();
    const Eigen::Matrix3d Sp = pose_at_stamp(stamp).sigma;
    const float sigma_chain = static_cast<float>(std::sqrt(std::max(0.0, 0.5 * (Sp(0, 0) + Sp(1, 1)))));
    const CountableProjection* proj = projection_.get();
    rc::vis::Camera vc;
    vc.origin = rTz->block<3, 1>(0, 3).cast<double>();
    vc.project = [proj, zTr, cols, rows](const Eigen::Vector3f& p) { return proj->project_to_zed(zTr, p, cols, rows); };
    vc.cols = cols; vc.rows = rows;
    vc.f_px = f; vc.stride_px = stride;
    vc.touch = touch;
    vc.sigma_px = [f, stride, sigma_chain, s_r = cfg_.existence_sensor_sigma_m](double depth)
    { return double(rc::projection_sigma_px(f, float(std::max(1e-3, depth)), s_r, sigma_chain, 0.0f, stride)); };
    // no occluders: the fit's own default (Model.FaceOcclusion off, countable_visible_part.h's stated limit)
    const auto& bel = inst.ai2_belief;
    const auto& s = bel.state();
    const auto& S = bel.covariance();
    const rc::vis::Uncertainty vu{std::sqrt(std::max(1e-8, double(S(5, 5)))), std::sqrt(std::max(1e-8, double(S(2, 2))))};
    const double z0 = bel.params().span().z0(double(s.H));
    return rc::vis::visible_part({s.cx, s.cy, z0, double(s.H) - z0, s.w, s.h, s.yaw}, vc, vu);
}

std::optional<rc::PredictedDetection> CountableFitter::render_detection(const CountableInstance& inst, std::uint64_t stamp,
                                                                        const std::array<bool, 4>& touch, float stride) const
{
    const auto vp = render_visible(inst, stamp, touch, stride);
    if (not vp or not (vp->area_px > 0.0)) return std::nullopt;   // nothing of it predicted in view: the centre, as before
    rc::PredictedDetection pd;
    pd.xy = vp->centroid_xy.cast<float>();
    pd.cov = vp->centroid_xy_var.cast<float>();
    if (not pd.xy.allFinite() or not pd.cov.allFinite()) return std::nullopt;
    return pd;
}

std::optional<rc::PredictedDetection> CountableFitter::predicted_detection(const CountableInstance& inst, int slice_index) const
{
    if (slice_index < 0 or not mask_ingestor_ or rgb_frame_.empty()) return std::nullopt;
    const auto& pkt = mask_ingestor_->packet();
    if (not pkt.valid or slice_index >= static_cast<int>(pkt.slices.size())) return std::nullopt;
    const auto& sl = pkt.slices[slice_index];
    if (not sl.may_fit_geometry()) return std::nullopt;   // the ZED's image only (the renderer projects through it)
    const std::size_t b = std::min(sl.pixel_begin, pkt.mask_pixels.size()), e = std::min(sl.pixel_end, pkt.mask_pixels.size());
    if (e <= b) return std::nullopt;
    const auto mm = rc::MaskMembership::build(std::span<const Eigen::Vector2f>(pkt.mask_pixels.data() + b, e - b));
    if (mm.empty()) return std::nullopt;
    const float stride = mm.stride_px();
    const std::vector<Eigen::Vector2f> px(pkt.mask_pixels.begin() + std::ptrdiff_t(b), pkt.mask_pixels.begin() + std::ptrdiff_t(e));
    return render_detection(inst, sl.timestamp_ms ? sl.timestamp_ms : pkt.timestamp_ms,
                            rc::face::border_touch(px, rgb_frame_.cols, rgb_frame_.rows, stride), stride);
}

std::optional<rc::PredictedDetection> CountableFitter::predicted_detection_frame(const CountableInstance& inst, std::uint64_t stamp) const
{
    // before any mask: every image border can cut the object (a mask the border cuts touches it), the pixel grid at 1 px
    return render_detection(inst, stamp, {true, true, true, true}, 1.0f);
}

std::optional<float> CountableFitter::frame_share(const CountableInstance& inst, std::uint64_t stamp) const
{
    const auto vp = render_visible(inst, stamp, {true, true, true, true}, 1.0f);
    if (not vp or not std::isfinite(vp->frame_share)) return std::nullopt;
    return static_cast<float>(vp->frame_share);
}

std::optional<rc::complement::MaskComplement> CountableFitter::build_complement(const CountableInstance& inst, int slice_index,
                                                                                const Eigen::Matrix4f& zed_T_room,
                                                                                const Eigen::Vector3f& cam_origin, float mot_pos_var,
                                                                                const std::vector<rc::ai::beam::ForeignBox>& neighbours) const
{
    if (slice_index < 0 or not mask_ingestor_ or rgb_frame_.empty()) return std::nullopt;
    const auto& pkt = mask_ingestor_->packet();
    if (not pkt.valid or slice_index >= static_cast<int>(pkt.slices.size())) return std::nullopt;
    const auto& sl = pkt.slices[slice_index];
    const std::size_t b = std::min(sl.pixel_begin, pkt.mask_pixels.size()), e = std::min(sl.pixel_end, pkt.mask_pixels.size());
    const std::size_t sb = std::min(sl.support_begin, pkt.support_points.size()), se = std::min(sl.support_end, pkt.support_points.size());
    if (e <= b or se <= sb or not projection_->ensure_camera()) return std::nullopt;
    const int cols = rgb_frame_.cols, rows = rgb_frame_.rows;   // the DELIVERED image size (mask pixels live there)
    const float f = projection_->focal_px(cols, rows);
    if (not (f > 0.0f)) return std::nullopt;
    auto mm = rc::MaskMembership::build(std::span<const Eigen::Vector2f>(pkt.mask_pixels.data() + b, e - b));
    if (mm.empty()) return std::nullopt;
    rc::complement::MaskComplement mc;
    mc.origin = cam_origin;
    const CountableProjection* proj = projection_.get();
    mc.project = [proj, zed_T_room, cols, rows](const Eigen::Vector3f& p) { return proj->project_to_zed(zed_T_room, p, cols, rows); };
    const float q = mm.stride_px();
    mc.signed_px = [mm = std::move(mm)](float c, float r) { return mm.signed_distance_px(c, r); };
    mc.f_px = f;
    mc.stride_px = q;
    mc.sigma_range_m = cfg_.existence_sensor_sigma_m;
    const Eigen::Matrix3d Sp = pose_at_stamp(inst.last_mask_timestamp_ms).sigma;   // as build_membership's persistent path
    mc.sigma_chain_m = static_cast<float>(std::sqrt(std::max(0.0, 0.5 * (Sp(0, 0) + Sp(1, 1)))));
    mc.mot_pos_var_m2 = mot_pos_var;
    mc.eps = cfg_.mask_pixel_error_rate;
    mc.px_per_point = static_cast<double>(e - b) * static_cast<double>(q) * static_cast<double>(q) / static_cast<double>(se - sb);
    mc.occluders.floor = false;   // a floor-standing object's own footprint is not hidden by the floor
    mc.occluders.walls = lidar_channel_.room_walls();
    mc.occluders.neighbours = neighbours;
    mc.openings = room_openings_;
    // The inputs of project and signed_px, for the replay dump (rc::replay::rebuild_complement rebuilds both from them), and the
    // probe guard on the replay's pinhole copy. Only when this belief writes a dump: the term never reads them, so the update is the
    // same with or without (the mask pixels are ~140 KB on a bed frame, copied again with every frame copy).
    if (inst.replay)
    {
        mc.source.zed_T_room = zed_T_room;
        mc.source.cols = cols;
        mc.source.rows = rows;
        mc.source.camera = projection_->intrinsics();
        mc.source.mask_pixels.assign(pkt.mask_pixels.begin() + std::ptrdiff_t(b), pkt.mask_pixels.begin() + std::ptrdiff_t(e));
        for (const auto& q : rc::image::kProbePoints)
        {
            const Eigen::Vector3d pc(q[0], q[1], q[2]);
            mc.source.probe_cam.push_back(pc);
            mc.source.probe_uv.push_back(projection_->camera_project(pc));
        }
    }
    if (not mc.ok()) return std::nullopt;
    return mc;
}

// Measurement only (spec 7c.8 a0, plan Task 15b): one row per Helios return in this instance's select box with the
// camera's label inputs; offline (tools/eps_px_measure.py) ground-truth part boxes decide if the return truly hit the object.
void CountableFitter::dump_labels(const CountableInstance& inst, std::span<const Eigen::Vector3f> anchor_cloud,
                                 bool gated)
{
    if (not label_components_ or label_csv_failed_)
        return;
    const auto returns = lidar_channel_.helios_returns_in_select_box(anchor_cloud, inst.ai2_belief.params().span(),
                                                                       cfg_.label_dump_margin_m);
    if (returns.empty())
        return;
    if (not label_csv_.is_open())
    {
        const std::filesystem::path ai2{cfg_.ai2_csv_path};
        const auto dir = ai2.has_parent_path() ? ai2.parent_path() : std::filesystem::path{"etc"};
        if (not rc::diag::open_rotating(label_csv_, (dir / "label_dump.csv").string(),
                                        "pkt_ts,node,cls,gated,ex,ey,ez,in_image,s_px,sigma_px,pi_mask,q,dist_box_m\n"))
        {
            label_csv_failed_ = true;
            return;
        }
        label_csv_.imbue(std::locale::classic());
    }
    for (const auto& [p, dist_box] : returns)
    {
        const auto c = label_components_(p);
        label_csv_ << inst.last_mask_timestamp_ms << ',' << inst.node_name << ',' << cfg_.concept_class << ','
                   << (gated ? 1 : 0) << ',' << p.x() << ',' << p.y() << ',' << p.z() << ','
                   << (c.in_image ? 1 : 0) << ',' << c.s_px << ',' << c.sigma_px << ',' << c.pi_mask << ',' << c.q << ',' << dist_box << '\n';
    }
    label_csv_.flush();
}

// ── BASE's ego-motion common-mode (902a59a4, restored verbatim in BB2 round 4): the DEFAULT update path's, flag off ──
// Robust combined ego-motion magnitude (m/s): the per-mask corruption speed OR'd with the robot's own measured
// speed (linear + a lever-arm conversion of angular), so it works whether or not the producer populated motion_dotd.
float CountableFitter::motion_magnitude(const CountableInstance& inst) const
{
    return std::max(std::abs(inst.last_motion_dotd),
                    ego_lin_mps_ + cfg_.ai2_ang_lever_m * ego_ang_radps_);
}

// Off-axis penalty ∈ [0,1]: 0 on the optical axis (a centred mask has no peripheral smear/distortion), → 1 at
// centroid radius ai2_periph_ref. This is the "well-centred masks stay trustworthy" lever, expressed continuously.
float CountableFitter::periphery_penalty(const CountableInstance& inst) const
{
    const float ref = std::max(1e-6f, cfg_.ai2_periph_ref);
    const float r = std::max(0.0f, inst.last_centroid_radius) / ref;
    return std::clamp(r * r, 0.0f, 1.0f);
}

// BB2 round 1: the fresh timing common-mode of a frame (countable_motion.h): the MEASURED jitter τ times the camera-attached
// velocity at the object centre, u = v + ω ẑ × (centre − camera); yaw τ|ω|; extent only exposure blur (blur_var).
rc::motion_cm::Vars CountableFitter::motion_vars(const Eigen::Vector3f& centre_room, float blur_var, float tau_s) const
{
    return rc::motion_cm::common_mode_vars(ego_twist_, centre_room - ego_cam_pos_, tau_s, blur_var);
}
rc::motion_cm::RunVars CountableFitter::run_vars(const Eigen::Vector3f& centre_room) const
{
    return rc::motion_cm::run_share_vars(ego_twist_, centre_room - ego_cam_pos_, rc::motion_cm::kZedMaskLagRunStdS);
}

// BB2 round 2 (review M-e): the slice centroid in the ROOM frame. A slice with no support points carries the producer's
// camera-frame centroid; the timing lever (centre − camera, room axes) needs it in the room, through the same room_T_zed the fit
// uses. No transform available (no chain, or a test fitter without a projection) ⇒ the camera position itself: a zero lever,
// i.e. the translation share of the timing only — the lever term is unknown, not invented.
Eigen::Vector3f CountableFitter::centroid_room(const rc::MaskIngestor::MaskSlice& sl) const
{
    if (sl.centroid_in_target) return sl.centroid;
    if (projection_)
        if (const auto M = projection_->room_T_zed_matrix(0); M)
            return (M->cast<float>() * sl.centroid.homogeneous()).head<3>();
    return ego_cam_pos_;
}

// GF1: there is no gate on the geometry update. The two it had were model terms in disguise:
//  · BE-STILL (moving AND off-centre ⇒ predict-only) discarded a frame whose ego-motion smear is ALREADY the interaction-matrix
//    variance staged as the fresh latents u_cam / u_L (ego_motion_variances below): the data thrown away and the same variance
//    inflated (959 of 1034 bed rows gated, review §1.8). A moving frame now updates, and its σ is inflated by what the motion costs.
//  · TRUNCATION (a mask cut by the image border ⇒ predict-only): a clipped silhouette bounds the extent from below, it does not
//    measure it. The point-to-surface likelihood already carries that (fewer, not biased, surface points); the one channel that
//    reads an extent off the cloud's edge is the observed top, which is censored on a clipped frame (CountableFrame::top_censor).

// The probability that this mask's TOP is censored by the image border. trunc_frac is the fraction of silhouette pixels ON the
// border, and the slice does not say which border, so any contact is read as "the top may be cut": the observation is then
// "H ≥ the visible top", not "H = the visible top". Contact itself is the fact (0 ⇒ none), not a tuned level.
bool CountableFitter::observe_height(CountableInstance& inst, rc::countable::VerticalSpan& span, const std::vector<Eigen::Vector3f>& points, float rho) const
{
    if (not rc::countable::learns_own_height(span)) return false;
    std::vector<float> zs;
    zs.reserve(points.size());
    for (const auto& p : points) zs.push_back(p.z());
    return rc::countable::observe_own_height(inst.own_height, span, std::move(zs), rc::kZedYoloBoundaryStdM, cfg_.ai2_sigma_base_m, rho,
                                             1.0f - top_censor(inst.last_trunc_frac), std::int64_t(inst.last_mask_timestamp_ms));
}

float CountableFitter::top_censor(const float trunc_frac) { return trunc_frac > 0.0f ? 1.0f : 0.0f; }

// The per-frame EGO-MOTION variances the update stages as fresh (ρ = 0) latents — the model of the smear (u_cam / u_L; chain_cov_*
// on the flag-off path), shared by the update, the membership and the tests. DEFAULT: BASE's tuned MotionCm gains on the robust
// speed, scaled by the off-axis periphery penalty. FLAGGED (Model.BB2ContinuousUpdate): the measured timing common-mode.
CountableFitter::EgoMotionVars CountableFitter::ego_motion_variances(const CountableInstance& inst) const
{
    EgoMotionVars v;
    if (cfg_.bb2_continuous_update)
    {
        const auto mot = motion_vars(inst.last_centroid_room, 0.0f, rc::motion_cm::kZedMaskJitterS);
        v.run = run_vars(inst.last_centroid_room);
        v.pos_x = mot.pos_x; v.pos_y = mot.pos_y; v.pos_xy = mot.pos_xy;
        v.size = mot.size; v.yaw = mot.yaw;
        v.membership = mot.pos_x + mot.pos_y;
    }
    else
    {
        const float mot_mag    = motion_magnitude(inst);
        const float mot_periph = periphery_penalty(inst);
        const float pos        = std::pow(cfg_.motion_cm_pos_gain * mot_mag, 2.0f) * mot_periph;   // m²  (cx,cy)
        v.size = std::pow(cfg_.motion_cm_size_gain * mot_mag, 2.0f) * mot_periph;                   // m²  (w,h,H)
        v.yaw  = std::pow(cfg_.motion_cm_yaw_gain  * mot_mag, 2.0f) * mot_periph;                   // rad² (yaw)
        v.pos_x = pos; v.pos_y = pos;
        v.membership = pos;
    }
    return v;
}

// BB2: how much of a still frame's information THIS raw mask carries — the birth-side twin of the update's fresh ego-motion
// common-mode. ★A frame is worth, toward CREATING a belief, what it is worth toward MOVING one: the share of its position
// information the motion variance leaves, s/(s + σ²_mot), with s the camera's static shared position variance the update stages
// (persistent path: the measured ZED boundary std kZedYoloBoundaryStdM; flag-off: AI2CommonModePosStd). Still ⇒ exactly 1 (the
// gate's still branch, bit for bit); moving ⇒ smoothly less, never exactly 0, no cliff at any radius (the binary
// AI2MovingUpdateCenterRadius = 0.35 cut-off this replaces zeroed a low bed seen from < 1.55 m: task-BB1-report.md).
// GF1: no zero left. A truncated mask used to weigh 0 here; the birth's extent from a clipped mask is a lower bound, which the
// persistent birth already enters as such (birth_on_priors' position covariance, countable_birth_footprint.h, plan rev 2 F1.3).
float CountableFitter::frame_weight(const rc::MaskIngestor::MaskSlice& sl) const
{
    const auto mv = motion_vars(centroid_room(sl), 0.0f);
    const float s = cfg_.lidar_measures_on_gated ? rc::kZedYoloBoundaryStdM * rc::kZedYoloBoundaryStdM
                                                 : cfg_.ai2_common_mode_pos_std * cfg_.ai2_common_mode_pos_std;
    return rc::motion_cm::frame_information_fraction(s, mv);
}

// ─── Appearance FRONT (door) resolver ───────────────────────────────────────────────────────────────

// Project the fitted box into the newest ZED RGB, score door-ness per visible face, and fold the winning cue
// into the belief's discrete door-mode resolver. No-op unless the feature is on and a FRESH RGB frame is staged;
// the per-instance capture-stamp gate stops a stalled/duplicated frame from re-integrating the same appearance.
void CountableFitter::resolve_front_from_rgb(CountableInstance& inst, float mode_evidence_weight)
{
    inst.last_front_conf = 0.0f;
    if (not cfg_.front_detect_enabled or not rgb_fresh_ or rgb_frame_.empty())
        return;
    // Freshness-as-precision: skip a frame we already folded in (same capture stamp). stamp==0 (unstamped
    // producer) falls back to the per-cycle rgb_fresh_ flag, which the worker only sets on a genuinely new frame.
    if (rgb_stamp_ms_ != 0 and rgb_stamp_ms_ == inst.last_front_stamp_ms)
        return;
    inst.last_front_stamp_ms = rgb_stamp_ms_;

    // Project the FRESHLY-UPDATED belief box (not the not-yet-written-back model state) into the RGB.
    const auto& bs = inst.ai2_belief.state();
    CountableState box = inst.model.state();
    box.cx = bs.cx; box.cy = bs.cy; box.countable_height = bs.H; box.w = bs.w; box.h = bs.h; box.yaw = bs.yaw;
    const auto cue = projection_->detect_front(box, inst.ai2_belief.params().span(), rgb_frame_, rgb_stamp_ms_);
    if (not cue.has_value())
        return;
    // Where this look came FROM, for the accumulator's novelty budget (see FrontCue::view_bearing_rad).
    // ★PINNED TO THE CAPTURE STAMP, not ts=0. Asking for the LATEST camera pose files a look under wherever
    // the camera is NOW, so while the robot moves the novelty bookkeeping mis-registers itself: it can credit
    // an exhausted viewpoint as fresh and charge a genuinely new one as spent. detect_front already pins its
    // own projection to this same stamp (countable_projection.cpp), so using ts=0 here also meant the cue
    // and its provenance disagreed about which camera pose produced them.
    if (const auto M = projection_->room_T_zed_matrix(rgb_stamp_ms_); M.has_value())
    {
        const float camx = static_cast<float>((*M)(0, 3)), camy = static_cast<float>((*M)(1, 3));
        const_cast<FrontCue&>(*cue).view_bearing_rad = std::atan2(camy - bs.cy, camx - bs.cx);
    }
    inst.last_front_conf    = cue->confidence;
    inst.last_front_bearing = cue->bearing_rad;
    // evidence_weight = ego-motion reliability (a moving frame's smeared door face barely votes on the discrete
    // orientation); the belief additionally weights by the cue confidence. Adopt-on-argmax is inside the belief.
    if (inst.replay) inst.replay->resolve_front(*cue, mode_evidence_weight);
    bool flipped = false;
    each_belief(inst, [&](CountableBelief& b) { flipped = b.resolve_front(*cue, mode_evidence_weight) or flipped; });
    if (cfg_.front_log and (flipped or should_log(inst)))
        std::print("[{}] FRONT cue bearing={:.3f} conf={:.2f} w={:.2f} → {} | door_mode={} p={:.2f} σyaw={:.2f}deg\n",
                   inst.node_name, cue->bearing_rad, cue->confidence, mode_evidence_weight,
                   flipped ? "ADOPTED door flip" : "held", inst.ai2_belief.front_mode(),
                   inst.ai2_belief.front_confidence(),
                   std::sqrt(inst.ai2_belief.yaw_marginal_var()) * 57.29578f);
}

// Enable Part-B chain-covariance propagation from source_frame (no-op unless a gaussian API + frame are given).
void CountableFitter::set_chain_cov_source(DSR::InnerGaussianAPI* gaussian, std::string source_frame)
{
    gaussian_          = gaussian;
    chain_src_frame_   = std::move(source_frame);
    chain_cov_enabled_ = (gaussian_ != nullptr) and not chain_src_frame_.empty();
}

void CountableFitter::set_object_observation(bool enabled, std::string robot_frame)
{
    obs_robot_frame_ = std::move(robot_frame);
    obs_enabled_     = enabled and (inner_eigen_ != nullptr) and not obs_robot_frame_.empty();
}

// Build the object-anchor observation z_o for room_concept's landmark factor.
//
// z_o MUST be independent of the robot pose the localizer is estimating, or the factor just
// re-anchors to the last pose (the residual is ~0 at the current estimate). So we take the bed's
// RAW camera-frame mask centroid (this frame's ZED measurement, no localization in it) and carry it
// to the robot base by the STATIC body←zed extrinsic (ts=0, a fixed calibrated mount). Position-only:
// a single view's yaw is biased (the grazing/obliquity problem), so we publish [x,y] and let the
// consumer treat it as a 2-DOF landmark. Gated OFF by default.
void CountableFitter::compute_object_observation(CountableInstance& inst)
{
    inst.obs_robot_valid = false;
    if (not obs_enabled_ or not inner_eigen_ or not mask_ingestor_)
        return;
    const auto& packet = mask_ingestor_->packet();
    if (packet.support_points_cam.empty())
        return;

    // This frame's ZED slice assigned to this bed (the pinhole camera cloud; skip ricoh depth_var>0).
    const MaskIngestor::MaskSlice* zed_slice = nullptr;
    for (const int idx : inst.assigned_mask_idxs)
    {
        if (idx < 0 or idx >= static_cast<int>(packet.slices.size())) continue;
        const auto& sl = packet.slices[idx];
        if (sl.depth_var > 0.0f) continue;                      // ricoh / lidar-depth mask, not the ZED frame
        if (sl.support_end > sl.support_begin) { zed_slice = &sl; break; }
    }
    if (zed_slice == nullptr)
        return;

    // Centroid of the RAW camera-frame support points — the pose-INDEPENDENT sensor measurement.
    const std::size_t b = std::min<std::size_t>(zed_slice->support_begin, packet.support_points_cam.size());
    const std::size_t e = std::min<std::size_t>(zed_slice->support_end,   packet.support_points_cam.size());
    if (e <= b)
        return;
    Eigen::Vector3d c_cam = Eigen::Vector3d::Zero();
    for (std::size_t k = b; k < e; ++k)
        c_cam += packet.support_points_cam[k].cast<double>();
    c_cam /= static_cast<double>(e - b);

    // STATIC camera→base extrinsic (ts=0, rigid mount) — carries NO localization pose ⇒ z_o ⟂ robot pose.
    const auto m = rc::cached_rt(inner_eigen_, obs_robot_frame_, obs_cam_frame_, 0);
    if (not m.has_value())
        return;
    const Mat::Vector3d p = m.value() * c_cam;
    inst.obs_robot       = {static_cast<float>(p.x()), static_cast<float>(p.y()), 0.0f};  // position-only

    // Anisotropic measurement covariance R_o (body frame): loose along the viewing ray (near-face/partial-
    // view depth bias), tight ⊥. Ray origin = camera optical centre in body = the extrinsic translation.
    // box_yaw in body = belief yaw (room) + yaw(body←room). See COUNTABLE_TRIANGULATION.md.
    {
        const Mat::Vector3d cam_o = m.value() * Mat::Vector3d(0, 0, 0);
        const Eigen::Vector2f cam_xy{static_cast<float>(cam_o.x()), static_cast<float>(cam_o.y())};
        const Eigen::Vector2f cen_xy{inst.obs_robot.x(), inst.obs_robot.y()};
        const auto bs = inst.ai2_belief.state();
        float box_yaw_body = bs.yaw;
        if (const auto br = rc::cached_rt(inner_eigen_, obs_robot_frame_, rc::room::current_room_frame(*G_), 0); br.has_value())
            box_yaw_body = bs.yaw + static_cast<float>(std::atan2(br.value().linear()(1, 0),
                                                                  br.value().linear()(0, 0)));
        inst.obs_robot_cov = rc::object_anchor::ray_anisotropic_cov(
            cen_xy, cam_xy, {0.5f * bs.w, 0.5f * bs.h}, box_yaw_body,
            std::max(0.1f, inst.last_range), std::clamp(inst.dbg_obliquity_cos, 0.f, 1.f),
            rc::object_anchor::RayCovParams{});
    }
    inst.obs_robot_valid = true;
}

// Compute the localization/chain covariance term (J·Σ_chain·Jᵀ) at the bed centre; store it on the instance.
//
// Transform the centre to the measurement frame and back to room with ZERO input cov, so InnerGaussianAPI
// returns exactly the chain contribution (Σ_chain from each RT edge's rt_covariance), pinned to the mask
// capture stamp. The bed is fit in room but its position stays conditional on the robot pose
// (camera→robot→room), so this per-frame SHARED localization error feeds the belief common-mode.
void CountableFitter::compute_chain_cov(CountableInstance& inst)
{
    inst.chain_cov_xx = 0.0f;
    inst.chain_cov_yy = 0.0f;
    if (not chain_cov_enabled_ or not gaussian_ or not inner_eigen_)
        return;
    // Localization/chain term J·Σ_chain·Jᵀ at the bed centre: transform it to the measurement frame,
    // then back to room with ZERO input cov — InnerGaussianAPI returns exactly the chain contribution
    // (Σ_chain from each RT edge's rt_covariance), pinned to the mask capture stamp. The bed is fit in
    // room but its position is still conditional on the robot pose (camera→robot→room), so this applies.
    const auto& s = inst.model.state();
    const Mat::Vector3d centre(s.cx, s.cy, 0.0);   // bed node origin = base on the floor (z=0)
    const auto c_src = inner_eigen_->transform(chain_src_frame_, centre, rc::room::current_room_frame(*G_), inst.last_mask_timestamp_ms);
    if (not c_src.has_value())
        return;
    DSR::GaussianPoint3D gp;
    gp.mean = c_src.value();
    gp.covariance = DSR::Cov3d::Zero();
    const auto g = gaussian_->transform_point(rc::room::current_room_frame(*G_), gp, chain_src_frame_, inst.last_mask_timestamp_ms);
    if (not g.has_value())
        return;
    inst.chain_cov_xx = static_cast<float>(g->covariance(0, 0));
    inst.chain_cov_yy = static_cast<float>(g->covariance(1, 1));
}

// ─── Instance lifecycle ───────────────────────────────────────────────────────────────────────────

// Create the instance for a "countable_*" node if absent; return true only the first time it is created.
//
// Warm-starts from the node's size attribs and the room→bed RT edge, then OVERRIDES with the tracker
// birth seed when present (the RT edge written at birth is not reliably queryable this same cycle — it reads
// 0,0 — which would freeze the model at the origin and cause endless re-births). Sanitizes any non-finite
// field before it can poison the SDF and lock the optimizer.
bool CountableFitter::ensure_instance(const DSR::Node& node, std::uint64_t room_id)
{
    room_node_id_ = room_id;
    if (instances_.count(node.id()))
        return false;

    CountableState init_state;
    init_state.cx  = 0.0f;
    init_state.cy  = 0.0f;
    init_state.yaw = 0.0f;

    if (auto v = G_->get_attrib_by_name<width_m_att> (node); v.has_value()) init_state.w            = v.value();
    if (auto v = G_->get_attrib_by_name<depth_m_att> (node); v.has_value()) init_state.h            = v.value();
    if (auto v = G_->get_attrib_by_name<height_m_att>(node); v.has_value()) init_state.countable_height = v.value();
    // A hanging class's height_m is its body's EXTENT, not its top: start from the class's top prior; the RT origin (the
    // underside) refines it below.
    float own_height = cfg_.birth_span().extent_m;                      // the class's; a class that learns it takes the node's own
    if (cfg_.birth_span().hangs())
    {
        if (rc::countable::learns_own_height(cfg_.birth_span()) and std::isfinite(init_state.countable_height) and init_state.countable_height > 0.0f)
            own_height = init_state.countable_height;
        init_state.countable_height = cfg_.ai2_prior_height_m;
    }

    std::pair<float, float> rests_base{0.0f, 0.0f};   // OF1: a resting node's base (mean, var) read off its RT edge, else the floor
    // Read RT pose from room→bed edge
    if (room_node_id_ != 0)
    {
        if (const auto edge = G_->get_edge(room_node_id_, node.id(), "RT"); edge.has_value())
        {
            if (const auto tr = G_->get_attrib_by_name<rt_translation_att>(edge.value()); tr.has_value())
            {
                const auto& tvec = tr.value().get();
                if (tvec.size() >= 2) { init_state.cx = tvec[0]; init_state.cy = tvec[1]; }
                // A hanging class's node carries its BODY: origin = the underside, height_m = the extent, so its top
                // H = z + height_m (floor-anchored: origin z = 0 and height_m IS H, unchanged).
                if (const auto span = cfg_.birth_span(); span.hangs())
                    init_state.countable_height = (tvec.size() >= 3 ? tvec[2] : 0.0f) + own_height;
                // OF1 Task 8: a RESTING node carries its body too: origin z = its base b̄ (the support top), height_m = H − b̄, so
                // H = z + height_m and the instance's base is seeded from that z (Task 6 review (b)), with the RT z variance the
                // edge publishes (rt_var_z = σ_b², scaled by rt_cov_scale on the way out) when it carries one. Restaged before the
                // belief is built (run_inference), so this seed only places the candidate/residual split of the first frame.
                else if (span.rests_on() and tvec.size() >= 3)
                {
                    init_state.countable_height = tvec[2] + init_state.countable_height;
                    rests_base = {tvec[2], 0.0f};
                    if (const auto cv = G_->get_attrib_by_name<rt_covariance_att>(edge.value()); cv.has_value() and cv->get().size() >= 36)
                        if (const float vz = cv->get()[2 * 6 + 2]; std::isfinite(vz) and vz >= 0.0f)
                            rests_base.second = vz / std::max(1e-6f, cfg_.rt_cov_scale);   // the publisher's own scale floor (numerical guard)
                }
            }
            if (const auto rot = G_->get_attrib_by_name<rt_rotation_euler_xyz_att>(edge.value()); rot.has_value())
            {
                const auto& rvec = rot.value().get();
                if (rvec.size() >= 3) init_state.yaw = rvec[2];
            }
        }
    }

    // M4 (final review v3.1): the RT carries the NI PROJECTION; an instance re-created over its own node (a restart, a
    // re-ensure) seeds its data-only belief from the data_solid it published, in the same room frame (the RT's parent, read above)
    if (room_node_id_ != 0 and G_->get_edge(room_node_id_, node.id(), "RT").has_value())
        if (const auto a = G_->get_attrib_by_name<data_solid_att>(node); a.has_value())
            if (const auto ds = rc::parse_data_solid(a.value()); ds.has_value())
            {
                rc::seed_from_data_solid(init_state, rests_base.first, cfg_.birth_span().rests_on(), ds);
                if (rc::countable::learns_own_height(cfg_.birth_span()) and ds->height > 0.0f) own_height = ds->height;
                std::print("[{}] seeded from its own data_solid (not the projected RT): cx={:.3f} cy={:.3f}\n", node.name(), init_state.cx,
                           init_state.cy);
            }

    // Tracker birth seed: authoritative for a freshly-born instance. The room→bed RT edge written at
    // birth is not reliably queryable this same cycle (it reads as 0,0), and the warm-start would then
    // freeze the model at the origin forever → the tracker never associates and re-births endlessly.
    // Only the XY is seeded here. All cold-start GEOMETRY (centre, height, footprint, yaw) is owned by
    // run_inference's lazy snap, which overwrites it from the observed cloud on the first frame with points —
    // anything set here beyond xy would simply be discarded one frame later.
    if (auto it = birth_seeds_.find(node.id()); it != birth_seeds_.end())
    {
        init_state.cx = it->second.x();
        init_state.cy = it->second.y();
        std::print("[{}] birth-seed applied → cx={:.2f} cy={:.2f}\n", node.name(), init_state.cx, init_state.cy);
        birth_seeds_.erase(it);
    }
    else
        std::print("[{}] NO birth-seed (id={}) → init cx={:.2f} cy={:.2f}\n",
                   node.name(), node.id(), init_state.cx, init_state.cy);

    init_state.leg_length = std::max(0.05f, init_state.countable_height - CountableModel::TOP_THICKNESS);

    // Sanitize: a NaN/Inf from a corrupted RT edge would poison the SDF and lock the
    // optimizer; replace any non-finite field with a safe default before it reaches the model.
    {
        const auto fix = [&](float& v, float fallback, const char* name)
        {
            if (!std::isfinite(v))
            {
                std::print("{}: WARNING non-finite {} for '{}' → reset to {:.3f}\n", cfg_.agent_name, name, node.name(), fallback);
                v = fallback;
            }
        };
        fix(init_state.cx, 0.0f, "cx");
        fix(init_state.cy, 0.0f, "cy");
        fix(init_state.yaw, 0.0f, "yaw");
        fix(init_state.w, 0.60f, "w");                          // standard bed footprint ≈ 0.60×0.60
        fix(init_state.h, 0.60f, "h");
        fix(init_state.countable_height, 1.70f, "countable_height");
        fix(init_state.leg_inset, CountableModel::LEG_RADIUS, "leg_inset");  // FROZEN at outer edge
        init_state.leg_length = std::max(0.05f, init_state.countable_height - CountableModel::TOP_THICKNESS);
    }

    CountableInstance inst;
    inst.node_id   = node.id();
    inst.node_name = node.name();

    inst.model = CountableModel(init_state, make_model_params());
    // OF1: the instance's vertical span is BORN here, seeded from the class (CountableConfig::birth_span) — the one place the
    // config's span enters an instance. From now on every z-band of this instance (the candidate/residual split below, the
    // birth band, the select box, the SDF, the carve, the silhouette, the published RT) reads inst.ai2_belief.params().span(),
    // and the full belief built at the first inference carries it forward.
    {
        CountableBeliefParams p0 = inst.ai2_belief.params();
        auto span0 = cfg_.birth_span();
        if (span0.rests_on()) { span0.base_m = rests_base.first; span0.base_var = rests_base.second; }   // OF1 Task 8 (see above)
        if (rc::countable::learns_own_height(span0)) span0.extent_m = own_height;   // 12-28: as this object was last written; the spread is the class's
        p0.set_span(span0);
        inst.ai2_belief.set_params(p0);
    }
    inst.affordance.init(G_, node.id(), node.name(), cfg_.concept_class);
    // The generic approach every class publishes (Concept.ApproachEnabled, default on; AP1 2026-12-08). The Schmitt band and
    // debounce are PragmaticAffordance's defaults; the sides are the class's own (rc::approach_sides).
    if (cfg_.approach_enabled)
        inst.approach.init(G_, node.id(), node.name(), rc::pragmatic::PragmaticAffordance::Policy{}, rc::approach_sides(cfg_));
    inst.subtype = cfg_.concept_class;
    inst.class_belief = rc::exist::ExistenceBelief(rc::countable::logit(cfg_.class_p_label_true), cfg_.existence_logodds_max);   // L_cls starts at logit(π_cls)
    inst.label_prior_L = rc::countable::logit(cfg_.class_p_label_true);
    // BM1: a tracker-born instance starts its occupancy existence at the log-odds it was published with (prior + first mask).
    // An instance not born by this tracker (restart, external) keeps the neutral 0.
    if (const auto it = birth_logodds_.find(node.id()); it != birth_logodds_.end())
    {
        inst.existence = rc::exist::ExistenceBelief(it->second, cfg_.existence_logodds_max);
        inst.label_in_occupancy = true;   // PMB1 round 2: r already holds the label confusion (countable_instance.h)
        birth_logodds_.erase(it);
    }

    instances_.emplace(node.id(), std::move(inst));
    std::print("{}: created instance for node '{}' id={}\n", cfg_.agent_name, node.name(), node.id());
    return true;
}

// ─── Observation ──────────────────────────────────────────────────────────────────────────────────

// Build an observation from ONE assigned mask slice: latch that slice's R inputs, then SDF-split its cloud.
//
// Classify-don't-destroy split into candidate (near the current surface) vs residual (off-surface) points.
// The caller (process_countable_node) invokes this once per assigned slice and runs a belief update for each —
// sequential fusion that keeps every sensor's R and common-mode separate. RICOH slices (depth_var>0) are
// BEARING-ONLY and return empty (never fitted); they drive only the attention path.
CountableFitter::CountableObservation CountableFitter::observe_slice(CountableInstance& inst, int slice_index)
{
    const rc::StageTimer t_obs(timing_ ? &timing_->observe : nullptr);
    CountableObservation observation;
    const auto& masks_packet = mask_ingestor_->packet();
    if (not masks_packet.valid or slice_index < 0
        or slice_index >= static_cast<int>(masks_packet.slices.size()))
        return observation;

    const auto& slice = masks_packet.slices[slice_index];
    // RICOH (depth_var>0) is BEARING-ONLY now: a peripheral 360 detection has a reliable DIRECTION but a biased
    // centroid/extent (partial oblique view), so it must NEVER touch pose/extent/birth — it drove duplicate
    // births + drift/inflation. It is handled entirely by the attention path (process_ricoh_bearings): an
    // unassigned ricoh bearing raises attention so the robot seeks a good ZED view. Return empty here (never
    // fitted). Defensive — run_instance_tracker also skips ricoh from assignment, so this normally isn't reached.
    if (slice.depth_var > 0.0f)
        return observation;   // has_fresh_data=false ⇒ no fit
    observation.slice_index = slice_index;   // its pixels attribute the LiDAR returns (lidar-measures G2)
    // A slice assigned to this bed ⇒ detection is alive; latch its per-slice R inputs.
    inst.frames_since_detection = 0;
    inst.last_detection_ms      = masks_packet.timestamp_ms;   // ET1: detection_alive is a time since this capture
    inst.last_detection_epoch   = scene_.epoch;                // FX1: ... in this scene-time epoch (a restart starts over)
    inst.last_mask_confidence   = slice.confidence;
    inst.dbg_pkt_frame_id       = masks_packet.frame_id;       // provenance of THIS fit (instrumentation)
    inst.dbg_pkt_ts_ms          = masks_packet.timestamp_ms;
    inst.last_mask_timestamp_ms = masks_packet.timestamp_ms;   // chain-cov pinning (Part B)
    // Ego-motion capture-corruption + depth uncertainty for THIS mask (AI2 obs precision / bias gate; 0 if the
    // producer predates the feature, or for a dense zed slice). See MASK_MOTION_CORRUPTION.md / depth_projection.
    inst.last_motion_var      = slice.motion_var;
    inst.last_motion_dotd     = slice.motion_dotd;
    inst.last_trunc_frac      = slice.trunc_frac;
    inst.last_centroid_radius = slice.centroid_radius;
    inst.last_centroid_room   = centroid_room(slice);
    inst.last_range           = slice.range;
    inst.last_depth_var       = slice.depth_var;   // mask depth uncertainty → R (ricoh lidar-depth masks)

    const std::size_t begin = std::min(slice.support_begin, masks_packet.support_points.size());
    const std::size_t end   = std::min(slice.support_end,   masks_packet.support_points.size());

    observation.candidate_pts.reserve(end > begin ? end - begin : 0);
    observation.residual_pts.reserve(end > begin ? end - begin : 0);
    for (std::size_t i = begin; i < end; ++i)
    {
        // BB2 round 1 (FLAGGED PATH ONLY since round 4, Model.BB2ContinuousUpdate): the measured MEAN timing lag is a bias,
        // compensated here, where the update's measurement enters: the point registered at the capture stamp is moved to where the
        // camera's own motion over δ̄ puts it (countable_motion.h). Default path: the point as registered (BASE).
        const Eigen::Vector3f p = cfg_.bb2_continuous_update
            ? Eigen::Vector3f(masks_packet.support_points[i]
                              + rc::motion_cm::lag_shift(ego_twist_, masks_packet.support_points[i] - ego_cam_pos_,
                                                         rc::motion_cm::kZedMaskLagS))
            : Eigen::Vector3f(masks_packet.support_points[i]);
        // ★A POINT ANOTHER OBJECT ALREADY EXPLAINS IS NOT EVIDENCE FOR THIS ONE (SHARED, common/exclusion).
        // Occam, stated locally: growing this object's extent to cover it buys no likelihood and costs
        // complexity, so the fit stops there of its own accord — no clamp, no arbitration, and an ABUTTING
        // neighbour pays nothing because it does not overlap. The point's z is part of the question: a claim
        // is a VOLUME, so a hood over a worktop shares its footprint without sharing its space.
        // Measured 2026-08-17: bottle_2 walked its radius to 4.51 m, converging on a flat disc at worktop
        // height — the worktop's own returns, admitted as evidence of bottle.
        if (foreign_claims_ and rc::exclusion::explained_by_other(p.x(), p.y(), p.z(), *foreign_claims_))
        {
            // NOT gated on a verbose flag: this is the one line that says whether the rule is running at
            // all, which is the first thing anyone asks. Throttled rather than silenced.
            if ((n_explained_away_++ % 200) == 0)
                std::print("[{}] [exclusion] point dropped — already explained by another object "
                           "({} so far this run)\n", inst.node_name, n_explained_away_);
            continue;
        }
        const float sdf = inst.model.sdf_point(p, inst.ai2_belief.params().span());
        if (std::abs(sdf) < cfg_.sdf_threshold_for_storage)
            observation.candidate_pts.push_back(p);
        else
            observation.residual_pts.push_back(p);
    }

    const float total = static_cast<float>(observation.candidate_pts.size() + observation.residual_pts.size());
    observation.has_fresh_data   = total > 0.0f;

    if (should_log(inst))
        std::print("[{}] masks={} slice={} label='{}' conf={:.2f} dvar={:.4f} support={} cand={} resid={} centroid=({:.2f},{:.2f},{:.2f})\n",
                   inst.node_name, masks_packet.frame_id, slice_index, slice.label, slice.confidence, slice.depth_var,
                   end - begin, observation.candidate_pts.size(), observation.residual_pts.size(),
                   slice.centroid.x(), slice.centroid.y(), slice.centroid.z());
    return observation;
}

// Fallback when the tracker assigned NO mask slice this cycle: always a stale observation (age the belief).
CountableFitter::CountableObservation CountableFitter::observe(CountableInstance& inst, const DSR::Node& node)
{
    const rc::StageTimer t_obs(timing_ ? &timing_->observe : nullptr);
    // No mask slice was assigned this cycle. There is no node-attrib sensing path (nothing writes
    // candidate/residual points onto the node), so this is always a stale observation: has_fresh_data=false
    // ⇒ run_inference ages the belief (predict-only) instead of fitting.
    (void)inst; (void)node;
    return CountableObservation{};
}

// True on the config-driven log period (one in countable_log_period_frames cycles).
bool CountableFitter::should_log(const CountableInstance& inst) const
{
    const int period = std::max(1, cfg_.countable_log_period_frames);
    return (inst.processed_cycles % period) == 0;
}

// ─── Room walls (wall-flush factor; simplified from cabinet_concept — no run/seg/collinear-merge) ─────

// Nearest room-polygon edge to a room-frame point q, as a WallRef {foot on the edge, UNIT normal pointing
// INTO the room, wall sigma}. Returns ok=false when no room polygon is known ⇒ the wall factor is inert
// (the bed is treated as free-standing). WF1: the inward normal is the polygon orientation's (countable_room_walls.h).
// The room's principal axis: the length-weighted circular mean of the edge directions on the 4-fold circle
// (4θ), so walls at 0°, 90°, 180°, 270° all vote for the same axis. nullopt without a polygon.
std::optional<float> CountableFitter::room_axis() const
{
    const std::size_t n = room_polygon_.size();
    if (not have_room_geometry_ or n < 3) return std::nullopt;
    double sx = 0.0, sy = 0.0;
    for (std::size_t i = 0; i < n; ++i)
    {
        const Eigen::Vector2f e = room_polygon_[(i + 1) % n] - room_polygon_[i];
        const double len = e.norm(), th = std::atan2(e.y(), e.x());
        sx += len * std::cos(4.0 * th); sy += len * std::sin(4.0 * th);
    }
    if (sx * sx + sy * sy < 1e-12) return std::nullopt;
    return static_cast<float>(0.25 * std::atan2(sy, sx));
}


// The room's extent along a wall's inward normal: from the wall's foot to the first OTHER polygon edge the ray p + t·n crosses
// (CB1: the support of a free-standing object's across-wall position). 0 when there is no polygon or no crossing.
float CountableFitter::room_span(const WallRef& w) const
{
    const std::size_t n = room_polygon_.size();
    if (not w.ok or n < 3) return 0.0f;
    float best = std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < n; ++i)
    {
        // the wall itself, and (review M5) its two neighbours: from a foot at or near a vertex they cross at t ≈ 0
        if (w.edge >= 0 and (i == std::size_t(w.edge) or i == (std::size_t(w.edge) + 1) % n or (i + 1) % n == std::size_t(w.edge))) continue;
        const Eigen::Vector2f a = room_polygon_[i], ab = room_polygon_[(i + 1) % n] - a;
        const float den = w.n.x() * ab.y() - w.n.y() * ab.x();   // cross(n, ab)
        if (den == 0.0f) continue;                                // parallel: never crossed
        const Eigen::Vector2f ap = a - w.p;
        const float t = (ap.x() * ab.y() - ap.y() * ab.x()) / den;   // along n
        const float u = (ap.x() * w.n.y() - ap.y() * w.n.x()) / den;   // along the edge
        if (t > 0.0f and u >= 0.0f and u <= 1.0f) best = std::min(best, t);
    }
    return std::isfinite(best) ? best : 0.0f;
}

WallRef CountableFitter::nearest_wall(const Eigen::Vector2f& q) const
{
    WallRef w;
    const std::size_t n = room_polygon_.size();
    if (not have_room_geometry_ or n < 2) return w;   // no model ⇒ inert ⇒ free-standing
    float best = std::numeric_limits<float>::max();
    std::size_t best_i = n;
    Eigen::Vector2f best_foot = Eigen::Vector2f::Zero();
    for (std::size_t i = 0; i < n; ++i)
    {
        const Eigen::Vector2f& a = room_polygon_[i];
        const Eigen::Vector2f  ab = room_polygon_[(i + 1) % n] - a;
        const float len2 = ab.squaredNorm();
        if (len2 < 1e-8f) continue;
        const float t = std::clamp((q - a).dot(ab) / len2, 0.0f, 1.0f);
        const Eigen::Vector2f foot = a + t * ab;
        const float dist2 = (q - foot).squaredNorm();
        if (dist2 < best) { best = dist2; best_i = i; best_foot = foot; }
    }
    if (best_i >= n) return w;
    // WF1: the edge as a wall by the shared rule (countable_room_walls.h): inward normal from the polygon's ORIENTATION (BASE
    // pointed it toward room_interior_, the vertex mean, which is outside an L-shaped room's body), σ_wall the corner stand-in, the
    // WD1 line prior (offset / direction at the midpoint), the edge's identity as room_concept publishes the outline (F1.4).
    if (n < 3) return w;
    return rc::polygon_edge_wall(room_polygon_, static_cast<int>(best_i), best_foot, room_id_);
}

// Continuous interior support at q (see the header). Even-odd containment test against the room polygon, then a
// smooth falloff over one bed half-depth measured from the boundary — so a bed legitimately pushed against
// a wall keeps most of its support, while a detection at or past the boundary has none. No hard cutoff.
float CountableFitter::interior_support(const Eigen::Vector2f& q) const
{
    const std::size_t n = room_polygon_.size();
    if (not have_room_geometry_ or n < 3) return 1.0f;   // no room model ⇒ the room asserts nothing
    bool inside = false;
    for (std::size_t i = 0, j = n - 1; i < n; j = i++)
    {
        const Eigen::Vector2f& a = room_polygon_[i];
        const Eigen::Vector2f& b = room_polygon_[j];
        if ((a.y() > q.y()) != (b.y() > q.y()) and
            q.x() < (b.x() - a.x()) * (q.y() - a.y()) / (b.y() - a.y() + 1e-12f) + a.x())
            inside = not inside;
    }
    if (not inside) return 0.0f;                          // outside the layout: the room explains it, not a bed
    const auto w = nearest_wall(q);
    if (not w.ok) return 1.0f;
    const float d = (q - w.p).norm();                     // distance in from the boundary
    // Reuse the flush factor's own scale: within AI2WallReachM of the boundary you are effectively AT the wall
    // (that is precisely what that constant means), so no new knob. A real bed's mask centroid sits well
    // beyond it — a front-only view is ~a depth in — and keeps ~full support.
    const float reach = std::max(1e-3f, cfg_.ai2_wall_reach_m);
    return 1.0f - std::exp(-(d * d) / (2.0f * reach * reach));
}

// ─── Inference ────────────────────────────────────────────────────────────────────────────────────

// One recursive full-covariance belief update (or age-only step) for this instance; returns the free energy.
//
// Lazy first-frame init (snap centre/height to the cloud, footprint-moment birth of w/h/yaw), support-bank
// ingest, then the range/motion covariance and the CountableBelief update guarded by a step-bound divergence net,
// FE-surprise attention baseline, and orientation-mode resolution. On a stale frame it ages the belief
// (Σ grows on the agent's clock) instead of freezing. Result is written back into the legacy CountableState.
float CountableFitter::run_inference(CountableInstance& inst, const CountableObservation& observation)
{
    const rc::StageTimer t_infer(timing_ ? &timing_->infer : nullptr);   // INCLUDES membership + lidar_feed below
    const int npts = static_cast<int>(observation.candidate_pts.size() + observation.residual_pts.size());

    // Lazy init: warm-start the belief from the model state, but on the FIRST frame snap the centre/height
    // to the observed cloud — a box far from the points would see them all as clutter (zero gradient) and
    // never converge (the AI2 analogue of the legacy cold-start snap).
    if (not inst.ai2_initialized)
    {
        const auto& m = inst.model.state();
        CountableBeliefState s0{m.cx, m.cy, m.countable_height, m.w, m.h, m.yaw};
        std::optional<Eigen::Matrix2f> birth_pos_cov;   // spec 7c.8 rev 3.3.14: the cloud's excess position covariance
        Eigen::Vector4f birth_mode_logodds = Eigen::Vector4f::Zero();   // WF1 r1: the first view's evidence on the four face modes

        // The cold-start cloud is THIS FRAME's mask only.
        //
        // ★Do not union the candidate's probation burst in here. It was tried (common/birth_fragment) and
        // measurably made birth WORSE: unioning ~8 frames of room-frame points spreads them by the robot-pose
        // error accumulated over the window, and the footprint moment reads that spread as extent. Live A/B on
        // the same bed — single frame born at w=0.669 h=0.600, already the converged values; burst union
        // born at w=0.915 (+37%) h=0.494, then ~255 cycles crawling back to w=0.673 h=0.626. The give-away is
        // that ext_MAJOR inflated too: a genuine second face lifts only ext_minor, blur stretches both. This is
        // Khronos's spatio-temporal local consistency (arXiv:2402.13817 eq. 8) failing over a birth window —
        // and at BirthFrames=8 / ~10 Hz the robot cannot reach a second face anyway, so the union can only ever
        // be the same face smeared. See [[bed-birth-burst-smear]].
        std::vector<Eigen::Vector3f> birth_cloud;   // F1 round 6.2: the seed H is re-derived from it once the belief knows its shape
        if (npts > 0)
        {
            birth_cloud.reserve(static_cast<std::size_t>(npts));
            birth_cloud.insert(birth_cloud.end(), observation.candidate_pts.begin(), observation.candidate_pts.end());
            birth_cloud.insert(birth_cloud.end(), observation.residual_pts.begin(), observation.residual_pts.end());
            Eigen::Vector3f sum = Eigen::Vector3f::Zero();
            std::vector<float> zs; zs.reserve(npts);
            const auto scan = [&](const std::vector<Eigen::Vector3f>& v)
            { for (const auto& p : v) { sum += p; zs.push_back(p.z()); } };
            scan(observation.candidate_pts); scan(observation.residual_pts);
            s0.cx = sum.x() / npts; s0.cy = sum.y() / npts;
            const std::size_t k = static_cast<std::size_t>(0.95f * (zs.size() - 1));
            std::nth_element(zs.begin(), zs.begin() + k, zs.end());
            s0.H = zs[k];   // observed top face

            // Birth seed (w, yaw) from the footprint second-moment of the BODY cloud: start the box near the
            // mask's real width and orientation so the per-point mixture associates immediately.
            //
            // ★The band is the whole box, NOT a top slab. The table-concept original sampled
            // [H − TOP_THICKNESS − 3σ, H + 3σ] — for a table that IS the tabletop (the full footprint), but for a
            // solid bed it is a ~9 cm sliver at 1.9 m seen grazing, so its minor extent collapsed and line
            // `h = max(0.10, ext_minor)` birthed EVERY bed as a 10 cm-deep slab (live: every birth in
            // etc/ai2_log.csv starts h=0.10). See [[bed-table-geometry-churn]].
            //
            // DEPTH (h) is not seeded from a single view at all: one camera pose sees ONE vertical face, whose
            // footprint projects to a line, so ext_minor measures mask noise rather than the bed's depth. Depth
            // is UNOBSERVED until the cloud spans it — exactly the condition the fit's depth-observability prior
            // already tests (ai2_depth_obs_band_m). Below that span h stays at the footprint prior mean and the
            // AI2DepthUnobsPrecision term holds it there; above it the view genuinely resolves depth, so use it.
            // Legacy path: skip on a TRIMMED mask (extent is only a lower bound → would birth too small); wait for a full mask.
            // Persistent path (plan rev 2 F1.3): no switch. The engine enters the class prior at the class mean, so the seed is
            // only the GN start, and a clipped mask enters as what it is — a seen extent shorter than the class's — through
            // birth_on_priors' position covariance, (class extent − seen extent)²/12 along the wall (countable_birth_footprint.h).
            // engine1's bed: trunc 0.23 % skipped the whole seed and GN started 0.8 m short of the bed's centre.
            if (cfg_.footprint_moment_precision > 0.0f and (cfg_.lidar_measures_on_gated or inst.last_trunc_frac <= 1e-3f))
            {
                std::vector<Eigen::Vector3f> pts;
                pts.reserve(static_cast<std::size_t>(npts));
                pts.insert(pts.end(), observation.candidate_pts.begin(), observation.candidate_pts.end());
                pts.insert(pts.end(), observation.residual_pts.begin(), observation.residual_pts.end());
                // Body band: the full observed height minus the floor-contact and above-top over-segmentation
                // tails, which are cloud ARTEFACTS (not bed surface) and would bias the footprint outward.
                // The band's base is the body's underside: the floor for a floor-anchored class, H − e for a hanging one (a
                // point under a hood is the hob or the worktop, not the hood).
                const float z_hi = s0.H + 3.0f * cfg_.ai2_sigma_base_m;
                const float z_lo = inst.ai2_belief.params().span().z0(s0.H) + 3.0f * cfg_.ai2_sigma_base_m;
                if (const auto mom = CountableBelief::footprint_moment(pts, z_lo, z_hi); mom.ok)
                {
                    s0.cx = mom.cx; s0.cy = mom.cy;
                    s0.w = std::max(0.10f, mom.ext_major);          // major axis = the seen face's width (reliable)
                    s0.h = (mom.ext_minor > cfg_.ai2_depth_obs_band_m) ? mom.ext_minor
                                                                       : (cfg_.ai2_prior_depth_m > 0.0f
                                                                              ? cfg_.ai2_prior_depth_m
                                                                              : cfg_.ai2_prior_footprint_m);
                    // TB1 round 1 (review I1): a class with no front (c2v, on the persistent path) seeds the extent the view did not
                    // span from its size prior CONDITIONED on the view: E[h | H, w, h ≥ ext_minor] (the strip is a lower bound, never
                    // the value). An end-on view of a long table otherwise seeded h at the 0.3 m strip and the first update locked it.
                    const bool conditional_seed = cfg_.shape_symmetric and cfg_.lidar_measures_on_gated;
                    if (conditional_seed)
                        s0.h = float(rc::manifest::conditional_unseen_extent(seed_size_components(cfg_), s0.H, s0.w, mom.ext_minor));
                    // Expected: "prior". From ONE camera pose the footprint is a line, so ext_minor is mask
                    // noise (live: ~0.03 against a 0.10 band) and depth correctly defers to the prior. A birth
                    // reporting DEPTH RESOLVED from a single frame means the cloud is not one face — check
                    // ext_major against the bed's real width before believing it.
                    std::print("[{}] cold-start footprint: {} pts → ext_major={:.3f} ext_minor={:.3f} "
                               "(band={:.3f}) → h={:.3f} [{}]\n",
                               inst.node_name, npts, mom.ext_major, mom.ext_minor,
                               cfg_.ai2_depth_obs_band_m, s0.h,
                               conditional_seed ? "prior | view (TB1 r1)" : mom.ext_minor > cfg_.ai2_depth_obs_band_m ? "DEPTH RESOLVED" : "prior");
                    // Only commit the orientation when the footprint is clearly anisotropic. A near-square
                    // footprint has an ill-defined principal axis (phi swings ±90° on noise), so birthing yaw
                    // from a single frame would seed a random ±90°; leave yaw at its RT/default seed and let
                    // resolve_orientation settle it once evidence accrues.
                    const float sum = mom.ext_major + mom.ext_minor;
                    if (sum > 1e-4f and (mom.ext_major - mom.ext_minor) / sum > 0.10f)
                        s0.yaw = mom.phi;
                    // TB1 r2/r3: the unseen part goes behind the seen near face, away from the camera, along the box's own depth
                    // axis at the yaw just settled (rc::seed_unseen_behind)
                    if (conditional_seed)
                        if (const auto rTz = projection_->room_T_zed_matrix(inst.last_mask_timestamp_ms); rTz)
                            rc::seed_unseen_behind(s0.cx, s0.cy, s0.h, s0.yaw, mom, rTz->block<2, 1>(0, 3).cast<float>());
                    // Step 3c (Model.FaceObservations): the width along the box axis is CENSORED by what the first view could see.
                    // Each end of the banded cloud is cut (the mask touches the image border there) or not; a cut end bounds the
                    // width instead of setting it (rc::censored_extent: the class prior given w ≥ the seen extent, anchored at the
                    // uncut end). Never the extent of a cut cloud (12-20 sofa_11 was born 0.8 m from a cut mask).
                    if (cfg_.face_observations)
                        if (const auto rTz = projection_->room_T_zed_matrix(inst.last_mask_timestamp_ms); rTz)
                        {
                            const Eigen::Matrix4f zTr = rTz->inverse().cast<float>();
                            const Eigen::Vector2f u(std::cos(s0.yaw), std::sin(s0.yaw)), c0(s0.cx, s0.cy);
                            std::vector<float> a;
                            for (const auto& q : pts)
                                if (q.z() >= z_lo and q.z() <= z_hi) a.push_back((q.head<2>() - c0).dot(u));
                            if (a.size() >= 10)
                            {
                                const auto ends = rc::censored_extent(a, 0.0, 0.0, cfg_.ai2_prior_footprint_m, cfg_.ai2_prior_footprint_std);
                                const float zm = 0.5f * (z_lo + z_hi);
                                const auto at = [&](double s) { const Eigen::Vector2f xy = c0 + float(s) * u; return Eigen::Vector3f(xy.x(), xy.y(), zm); };
                                const double pl = birth_end_cut(observation.slice_index, zTr, at(ends.lo));
                                const double ph = birth_end_cut(observation.slice_index, zTr, at(ends.hi));
                                const auto r = rc::censored_extent(a, pl, ph, cfg_.ai2_prior_footprint_m, cfg_.ai2_prior_footprint_std);
                                if (r.ok)
                                {
                                    std::print("[{}] birth censored width (3c): seen {:.2f} m [{:+.2f},{:+.2f}] P(cut) lo {:.2f} hi {:.2f} → w {:.2f} "
                                               "(prior | w≥seen {:.2f}), centre shift {:+.2f} along yaw {:.1f}°\n", inst.node_name,
                                               r.hi - r.lo, r.lo, r.hi, pl, ph, r.w, r.w_trunc, r.centre, s0.yaw * 57.29578f);
                                    s0.w = float(r.w);
                                    const Eigen::Vector2f c1 = c0 + float(r.centre) * u;
                                    s0.cx = c1.x(); s0.cy = c1.y();
                                }
                            }
                        }
                    // ★BORN ON THE FURNITURE PRIORS (owner 2026-11-14): room-axis yaw, back on the nearest wall — for a class that
                    // declares a back-face attachment only (F1 round 9 a, rc::birth_on_wall); any other keeps this cold-start seed.
                    // CB1: the first view — the camera origin and the robot's pose covariance at the mask's capture stamp, and
                    // the room's span along the nearest wall's normal — so a placement mixture can PREDICT the cloud it saw.
                    rc::BirthView view;
                    if (const auto rTz = projection_->room_T_zed_matrix(inst.last_mask_timestamp_ms); rTz)
                    { view.cam = rTz->block<3, 1>(0, 3).cast<float>(); view.have_cam = true; }
                    if (const PoseAtStamp ps = pose_at_stamp(inst.last_mask_timestamp_ms); ps.ok)
                    { view.sigma_pose = ps.sigma; view.robot_xy = ps.robot_xy; view.have_pose = true; }
                    view.room_span = [this](const WallRef& w) { return room_span(w); };
                    view.room_polygon = room_polygon_;   // WF1: every edge is an attachment hypothesis the first view scores
                    view.room_id = room_id_;
                    birth_pos_cov = rc::seed_birth(s0, pts, z_lo, z_hi, cfg_, have_room_geometry_,
                                                   [this](const Eigen::Vector2f& q) { return nearest_wall(q); }, inst.node_name,
                                                   &view, nullptr, &birth_mode_logodds);
                }
            }
        }
        // The class's belief parameters: ONE builder (countable_belief_params.h), shared with the tests (UB1). The vertical span is the
        // INSTANCE's (OF1): seeded at its birth (CountableConfig::birth_span) and carried forward, never re-read from the config.
        CountableBeliefParams p = rc::countable_belief_params(cfg_, have_room_geometry_, beam_config_);
        {
            auto span = inst.ai2_belief.params().span();
            observe_height(inst, span, birth_cloud, 1.0f);   // 12-28: the first look at a hanging object's own height, before its seed is placed
            p.set_span(span);
        }
        inst.ai2_belief = CountableBelief(s0, p);
        const bool mode_say = not birth_mode_logodds.isZero(0.0f);
        if (cfg_.support_block.has_value())
        {   // OF1 per-support engines (countable_support_engines.h, spec 2026-12-10): a resting body is born as ONE persistent belief per
            // support hypothesis (floor, unmodelled surface, each support node), each on its own support's top — the class recipe below
            // (seed, seed_height under THAT hypothesis's H prior, the birth covariances) applied per span. Each H prior enters once, at
            // that hypothesis's own first update. r_k at birth = the prior × the contact term (no evidence yet); ai2_belief is the
            // published mixture. Floor-anchored and hanging classes never enter this block.
            namespace sup = rc::countable::support;
            std::vector<sup::Candidate> local;
            sup::RoomArea area;
            const auto cands = weighing_candidates(local, area);
            const auto make = [&](const rc::countable::VerticalSpan& span)
            {
                CountableBeliefParams q = p;
                q.set_span(span);
                CountableBeliefState s = s0;
                CountableBelief b(s, q);
                if (q.persistent and not birth_cloud.empty())
                {
                    s.H = b.seed_height(birth_cloud, rc::kZedYoloBoundaryStdM);
                    b = CountableBelief(s, q);
                }
                if (birth_pos_cov) b.set_birth_position_cov(*birth_pos_cov);
                if (mode_say) b.set_birth_mode_logodds(birth_mode_logodds);
                return b;
            };
            sup::birth(inst.support_bank, cands, p.span(), make);
            const auto ro = sup::responsibilities(inst.support_bank, cands, area.m2);
            sup::publish(inst.support_bank, ro, inst.ai2_belief);
            inst.support_r = ro.r;
            for (std::size_t i = 0; i < inst.support_bank.hyps.size(); ++i)
            {
                const auto& h = inst.support_bank.hyps[i];
                std::print("[{}] [support] born hypothesis {} base {:.3f} ± {:.3f} m, seed H {:.3f}, r {:.4f} (prior × contact)\n", inst.node_name,
                           h.key == sup::kFloorKey ? std::string("floor") : h.key == sup::kUnmodelledKey ? std::string("unmodelled") : std::to_string(h.key),
                           h.belief.params().support_base_m, std::sqrt(h.belief.params().support_base_var), h.belief.state().H, ro.rd[i]);
            }
            s0 = inst.ai2_belief.state();
        }
        else
        {
            if (p.persistent and not birth_cloud.empty())
            {   // F1 round 6.2: the seed H from the model the update uses (class-prior MAP ⊕ the top of the points the BOX explains,
                // box-vs-headboard shares at the born pose), not the p95 of a cloud that holds the headboard (bed: 1.02 vs 0.65).
                const float H_p95 = s0.H;
                s0.H = inst.ai2_belief.seed_height(birth_cloud, rc::kZedYoloBoundaryStdM);
                inst.ai2_belief = CountableBelief(s0, p);
                std::print("[{}] birth seed H: p95 of the cloud {:.3f} → box-explained top ⊕ class prior {:.3f}\n", inst.node_name, H_p95, s0.H);
            }
            if (birth_pos_cov) inst.ai2_belief.set_birth_position_cov(*birth_pos_cov);   // spec 7c.8 rev 3.3.14
            if (mode_say) inst.ai2_belief.set_birth_mode_logodds(birth_mode_logodds);   // WF1 r1: the wall hypotheses' yaw rivals
        }
        inst.replay.reset();                                                           // a new birth starts a new stream
        inst.offer_cache.reset();                                                      // a new belief: its update serial restarts
        if (cfg_.replay_dump and p.persistent and not inst.support_bank.empty())
            std::print("[{}] Model.ReplayDump: a resting body runs one belief per support hypothesis; one stream cannot replay them — "
                       "no dump for this instance (parked, spec 2026-12-10-of1-per-support-engines.md)\n", inst.node_name);
        if (cfg_.replay_dump and p.persistent and inst.support_bank.empty())
        {
            open_replay(inst, s0, p, birth_pos_cov);
            if (mode_say and inst.replay) inst.replay->mode_prior(birth_mode_logodds);
        }
        inst.ai2_initialized = true;
        rc::countable::restate(inst);                                                  // answers that were waiting for a belief
        std::print("[{}] cold-start state: cx={:.2f} cy={:.2f} H={:.2f} w={:.2f} h={:.2f} yaw={:.2f}\n",
                   inst.node_name, s0.cx, s0.cy, s0.H, s0.w, s0.h, s0.yaw);
    }

    if (observation.has_fresh_data)
    {
        rc::support_bank::ingest(inst, observation.candidate_pts, observation.residual_pts, cfg_);
        // ★NOT for a viewer — nothing ever read the published attribute. The bank is how this agent
        // gathers 3D points from its own masks over many frames so evaluate_shape() can DISCRIMINATE
        // SHAPES (round vs square) from an accumulated cloud rather than one frame's partial view.
        inst.last_residual_pts = observation.residual_pts;   // model-unexplained points for the viewer layer
    }

    // lidar-measures (spec 2026-11-15 §7c.2): the odometry since this instance's last call goes into the viewpoint paths on
    // EVERY call, stale ones included (aged and predict-only cycles add up). Flag off: nothing read, nothing integrated.
    inst.dbg_lidar_only = 0;
    inst.dbg_lidar_msum = 0.0f;
    inst.beam_log.begin_cycle();   // spec 7c.8 a0: this cycle's beam staging log (the no-membership counter is cumulative)
    inst.dbg_rho_cam = 1.0f; inst.dbg_rho_L = 1.0f; inst.dbg_rho_chain = 1.0f;   // neutral: no update ⇒ no ρ applied
    inst.dbg_dphi_cam = 0.0f; inst.dbg_dz_cam = 0.0f;
    inst.dbg_ray_n = 0;
    inst.dbg_itr_cam = 0.0f; inst.dbg_itr_L = 0.0f;
    if (cfg_.lidar_measures_on_gated) integrate_odometry(inst);

    // Freeze-vs-age on stale: no fresh mask this cycle. Historically the belief just froze (Σ held —
    // information-filter axiom), so a dead mask/ZED feed read downstream as a confident-but-stale bed.
    // With AI2AgeNominalDtS>0 we instead AGE it: a predict-only step so Σ grows by Q·(dt/dt_nominal) for as long as the stream
    // is silent, and the propagated RT covariance reflects how old the evidence is. No gate, no emergency flag — the
    // generative-model form of a stale sensor. ET1 fix round 1 (one clock): dt is CAPTURE time — the scene's "now" (the latest
    // capture of any stream) minus the belief's clock, which then moves there, so the next fresh frame's predict spans only what
    // is left of its capture interval and no time is counted twice. A paused simulator (no capture anywhere) ages nothing.
    if (not observation.has_fresh_data)
    {
        if (cfg_.ai2_age_nominal_dt_s > 0.0f)
            if (const float dt = inst.belief_clock.on_stale(scene_); dt > 0.0f)
            {
                if (inst.replay) inst.replay->inflate(dt, cfg_.ai2_age_nominal_dt_s);
                each_belief(inst, [&](CountableBelief& b) { b.inflate_for_age(dt, cfg_.ai2_age_nominal_dt_s); });
            }
        inst.dbg_gate_fresh = false;   // no mask reached the fit ⇒ the gate verdict below is STALE this cycle
        projection_->compute_projected_roi(inst);
        inst.fe_measured_now = false;
        return unmeasured_free_energy(inst);   // GF1: an unmeasured cycle publishes the information the belief has lost, not a held value
    }
    // ET1: the capture time this frame's predict spans — this mask's capture stamp minus the belief's clock (the previous
    // capture, or as far as a stale cycle aged it). Unknown (first frame, unstamped producer) ⇒ −1, one nominal period.
    const float belief_dt_s = inst.belief_clock.on_capture(inst.last_mask_timestamp_ms, scene_);   // raw stamp; scene interval

    // Static range weighting (motion-free). Even at zero camera motion, deprojection noise grows with
    // distance AND a far mask subtends a tiny angle, so pose — orientation most of all — becomes
    // unobservable: a 7 m view should confirm existence but never rotate a converged bed. (The motion part is the
    // timing common-mode below; this is the static part.) Pure continuous covariance growth (no
    // gate): the per-frame information CAP (common-mode) rises with range, so the frame's yaw gain against a
    // converged prior shrinks smoothly toward zero. mask_range = mean camera→mask depth Z, from the producer.
    const float range         = std::max(0.0f, inst.last_range);
    const float lat_std       = cfg_.ai2_range_noise_lat_per_m * range;   // m   (lateral deprojection)
    const float yaw_std       = cfg_.ai2_range_noise_yaw_per_m * range;   // rad (orientation lever-arm ∝ 1/range)
    const float size_std      = cfg_.ai2_range_noise_size_per_m * range;  // m   (extent unresolved at range)
    const float range_lat_var = lat_std * lat_std;
    const float range_yaw_var = yaw_std * yaw_std;
    const float range_size_var = size_std * size_std;

    // DEFAULT (BASE): the retina's motion_var inflates per-point R. FLAGGED (Model.BB2ContinuousUpdate; BB2 round 1, review I2):
    // it does NOT — its timing part is the same per-frame timing error the continuous common-mode below carries (one δ shared by
    // every point, which per-point R averages away over N points: the wrong channel counted a second time), and its blur part is
    // not separable from it as published (countable_motion.h). A still frame has motion_var = 0, so both agree there.
    const float R = cfg_.bb2_continuous_update
        ? cfg_.ai2_sigma_base_m * cfg_.ai2_sigma_base_m
              + std::max(0.0f, inst.last_depth_var) + range_lat_var
        : cfg_.ai2_sigma_base_m * cfg_.ai2_sigma_base_m
              + std::max(0.0f, inst.last_motion_var) + std::max(0.0f, inst.last_depth_var) + range_lat_var;

    // ── Ego-motion → COMMON-MODE. TWO PATHS since BB2 round 4 (the split, task-BB2-report.md):
    // DEFAULT (Model.BB2ContinuousUpdate = false) — BASE (902a59a4), bit for bit: the "be still to UPDATE, else CONFIRM"
    // fixation term (like the VOR / an animal taking in detail only during fixations). A moving frame's mask is
    // smeared/displaced by ego-motion by ≈ effective-lag · motion-speed — a per-mask SHARED error that per-point R averages
    // away (N points collapse it). Route it into the per-frame COMMON-MODE instead: the engine's Woodbury marginalisation then
    // caps the frame's authority to move the GEOMETRY MEAN (size/pose/yaw). motion_magnitude = max(|motion_dotd|, ego_lin +
    // lever·ego_ang), scaled by the off-axis periphery penalty — the SAME signal the discrete confirm-only gate reads. The
    // LiDAR-only update a gated moving frame becomes stages the same variances (fresh_L = fresh, as in BASE; see
    // stage_persistent). ⚠ The MotionCm gains are tuned, not measured (an effective lag) — ledgered.
    // FLAGGED (BB2 rounds 1–3, countable_motion.h): the measured timing common-mode. The mask was exposed at t + δ but is
    // registered with the pose at t; the mean δ̄ was compensated on the points at ingest, the measured jitter τ remains: the
    // object centre is displaced by τ·(v + ω ẑ × c) and turned by τω — one error per frame, SHARED by all N points, staged as the
    // rank-one fresh block τ²u uᵀ; the run mean's share goes to b_cam as a non-averaging growth (run_cam); extent gets blur only
    // (passed as 0, flagged in countable_motion.h).
    // (GF1: the variances come from ego_motion_variances — the one place the smear is modelled; there is no gate beside it.)
    const EgoMotionVars emv = ego_motion_variances(inst);
    const float mot_pos_var_x = emv.pos_x, mot_pos_var_y = emv.pos_y, mot_pos_cov_xy = emv.pos_xy;   // m²  (cx, cy, their covariance)
    const float mot_size_var = emv.size;                                                           // m²  (w,h,H)
    const float mot_yaw_var = emv.yaw;                                                             // rad² (yaw)
    const float mot_membership_var = emv.membership;                                               // m²: the membership's per-frame motion blur
    const rc::motion_cm::RunVars run = emv.run;

    // GF1: NO GATE. (Was: a be-still / truncation confirm-only gate, update_gated. See the note above frame_weight.) The cycle's
    // `gated` column in the replay tape and the ai2 CSV is kept, always 0, so recorded streams keep their schema.
    constexpr bool gated = false;

    // Pose-chain covariance at the bed centre (cx,cy) — the per-frame SHARED localization error. Fed
    // into the belief as part of the common-mode so the frame's information saturates (calibrated σ).
    // Computed once here (before the update) and reused for the published RT cov below.
    compute_chain_cov(inst);

    // ── Rogue-mask yaw instrumentation (NO effect on the fit) ──────────────────────────────────────
    // Snapshot yaw at cycle entry and compute OBLIQUITY — the grazing-view covariate the truncation gate does
    // not measure. A near-horizontal camera→bedtop ray foreshortens the top face, so its 2D footprint (hence
    // yaw/extent) is biased even with a full in-frame mask. |cos(incidence)| = |ray·ẑ|/|ray|: 1 top-down, →0
    // grazing. Completeness + the per-channel yaw split are filled after the update. See the [yaw-jump] log.
    inst.dbg_yaw_pre = inst.ai2_belief.state().yaw;
    inst.dbg_dyaw_points = 0.0f; inst.dbg_dyaw_moment = 0.0f; inst.dbg_dyaw_flip = 0.0f; inst.dbg_completeness = 1.0f;
    Eigen::Vector3f cam_origin_room = Eigen::Vector3f::Zero();   // for the anisotropic per-point R (Stage 1)
    Eigen::Matrix4f zed_T_room = Eigen::Matrix4f::Identity();    // room→zed: transform points to the CAMERA frame
    bool have_cam = false;
    if (const auto rTz = projection_->room_T_zed_matrix(inst.last_mask_timestamp_ms); rTz)
    {
        const Eigen::Vector3d cam = rTz->block<3, 1>(0, 3);   // camera origin in the room frame
        cam_origin_room = cam.cast<float>(); have_cam = true;
        zed_T_room = rTz->inverse().cast<float>();            // for the camera-frame azimuth (tilt-state identifiability)
        const auto& s0b = inst.ai2_belief.state();
        const Eigen::Vector3d ray(s0b.cx - cam.x(), s0b.cy - cam.y(), s0b.H - cam.z());   // camera→bedtop centre
        const double rn = ray.norm();
        inst.dbg_obliquity_cos = (rn > 1e-6) ? static_cast<float>(std::abs(ray.z()) / rn) : 1.0f;
    }

    inst.fe_measured_now = false;     // set by record_free_energy on an update that measured
    float energy = inst.dbg_energy;   // the per-point diagnostic: HELD on a cycle that took no measurement (not the published FE)

    // ── Camera attributes, LiDAR measures (Model.LidarMeasuresOnGated; spec 2026-11-15 §7c). Flag off: membership stays
    //    empty, latent_inputs / stage_persistent are never called, and both branches below run exactly as before. ──
    // The camera's membership m(p) of THIS slice (extrinsic at the mask stamp); empty ⇒ unavailable.
    std::function<float(const Eigen::Vector3f&)> membership;
    // Flag on: the persistent label of the same slice (spec 7c.8 a0), empty exactly when `membership` is.
    rc::BeamLabel persistent_label;
    // Only with a staged sweep: the membership is consumed by the ray selection alone (final review M4; result-preserving).
    if (cfg_.lidar_measures_on_gated and lidar_channel_.has_sweep())
    {
        const rc::StageTimer t_mem(timing_ ? &timing_->membership : nullptr);
        membership = build_membership(inst, observation.slice_index, zed_T_room, have_cam, mot_membership_var, &persistent_label);
    }
    // The latents' marginals (§7c.2; shared-engine G1, controller ruling for Task 5): b_L = the constant metric common-mode stds
    // squared (AI2CommonMode{Pos,Size,Yaw}Std); b_cam = the measured ZED YOLO-seg boundary std on position and size (plan rev 2
    // F1.6, rc::kZedYoloBoundaryStdM) and the configured yaw std. The range growth (AI2RangeNoise{Yaw,Size}PerM, and the lat
    // term on b_cam) and the obliquity yaw term (kObliquityYawGain with its cos clamp) are NOT in them: the mask boundary
    // error is shape-dominated and neither pixel- nor metre-constant (step 0, docs/superpowers/results/2026-11-24-step0.md),
    // so no measured sensor row replaces them yet and they are dropped from the persistent path rather than kept as patch.
    // The pose-chain share is e (marginal Σ_pose, staged by stage_persistent, §7c.7), as before. The ego-motion terms
    // (default: BASE's MotionCm* · motion_magnitude · periphery; flagged: the measured timing common-mode, countable_motion.h)
    // are FRESH every frame (ρ = 0): u_cam / u_L (rev 3.3.13).
    // The computation is rc::persistent_latent_inputs (countable_latent_inputs.h), tested by latent_inputs_test.
    const auto latent_inputs = [&]
    {
        rc::LatentView v;
        v.range_m = range; v.obliquity_cos = inst.dbg_obliquity_cos;
        v.chain_var_xx = inst.chain_cov_xx; v.chain_var_yy = inst.chain_cov_yy;
        v.mot_pos_var_xx = mot_pos_var_x; v.mot_pos_var_yy = mot_pos_var_y; v.mot_pos_cov_xy = mot_pos_cov_xy;
        v.mot_size_var = mot_size_var; v.mot_yaw_var = mot_yaw_var;
        v.run_pos_var = run.pos; v.run_yaw_var = run.yaw;
        return rc::persistent_latent_inputs({cfg_.ai2_common_mode_pos_std, cfg_.ai2_common_mode_size_std,
                                             cfg_.ai2_common_mode_yaw_std}, v);
    };
    // "The LiDAR channel measured" (spec 7c.8 a0): the belief's rule — flag off, a ray-set with precision > 0 (unchanged); flag
    // on, the beam set staged non-empty with Σq > 0 (rev 3.3.11) (Task 20 stages frame.beam).
    const auto rays_usable = [&](const CountableFrame& f) { return inst.ai2_belief.lidar_measured(f); };
    // The rays of the updating frame: with the flag on, the beam's staged set (frame.beam, what the update consumes); flag off,
    // the endpoint-in-box set (frame.lidar + extras).
    const auto ray_count = [&](const CountableFrame& f)
    {
        if (cfg_.lidar_measures_on_gated) return static_cast<int>(f.beam.endpoints.size());
        int n = static_cast<int>(f.lidar.endpoints.size());
        for (const auto& r : f.lidar_extra) n += static_cast<int>(r.endpoints.size());
        return n;
    };
    // After an ACCEPTED flag-on update: the measuring channels' paths restart, and each channel's information is logged.
    const auto record_channels = [&](const CountableFrame& f, bool camera, bool lidar)
    {
        consume_paths(inst, f, camera, lidar);
        const auto itr = [](const Eigen::Matrix<float, 6, 6>& Id, const std::array<float, 6>& fresh)
        {
            Eigen::Matrix<float, 6, 6> Sf = Eigen::Matrix<float, 6, 6>::Zero();
            for (int i = 0; i < 6; ++i) Sf(i, i) = std::max(0.0f, fresh[i]);
            return static_cast<float>(rc::ai::persistent::marginalise_fresh<6>(Id, Eigen::Matrix<float, 6, 1>::Zero(), Sf)
                                          .I.trace());
        };
        inst.dbg_itr_cam = camera ? itr(inst.ai2_belief.dbg_Id_cam(), f.fresh_cam) : 0.0f;
        inst.dbg_itr_L   = lidar  ? itr(inst.ai2_belief.dbg_Id_L(),   f.fresh_L)   : 0.0f;
        log_delivered(inst);                       // G5: what this accepted update delivered
    };

    // WALL-FLUSH factor: give the interior (picks the BACK face) to the belief and stage the nearest room
    // wall to the bed's BACK-face centre. Inert (ok=false) unless a room polygon was pushed this session.
    const auto stage_room = [&](CountableFrame& frame)
    {
        if (have_room_geometry_)
        {
            if (inst.replay) inst.replay->room_interior(room_interior_);
            each_belief(inst, [&](CountableBelief& b) { b.set_room_interior(room_interior_); });
            const auto& bs_now = inst.ai2_belief.state();
            // K2c: a symmetric class has no back face, so its wall is the one nearest its CENTRE (invariant under the c2v group;
            // the back centre moves to another face in another sheet). The staged wall feeds the explain-away component and δ.
            frame.wall = nearest_wall(inst.ai2_belief.params().symmetric ? Eigen::Vector2f(bs_now.cx, bs_now.cy)
                                                                         : inst.ai2_belief.back_centre(bs_now));
            if (const auto ax = room_axis(); ax) { frame.room_axis_ok = true; frame.room_axis = *ax; }
            frame.room_polygon = room_polygon_;   // CW1: the region the persistent containment keeps the footprint in
        }
    };

    // GF1: the per-frame INNOVATION LIKELIHOOD, in place of the MaxStepM step guard (restore the belief if the state moved > 1 m).
    // That was an outlier test with a fixed bound in metres, blind to how much the frame was allowed to move this belief. The model
    // term: the update's step s = x* − x̄ is distributed under the frame's own noise as ν ~ N(0, S), S = P̄ + R, so its chi-square is
    // d² = sᵀ(P̄ − P)⁻¹s on the DOFs the frame measured (rc::fe::step_innovation: P̄ the engine's predicted covariance, P the
    // posterior — nothing else is needed). The frame is an inlier (ν ~ N(0, S)) or an outlier (N(0, S + σ_o²), rate π_o; σ_o the association gate's metric radius, π_o the detection table's false-mask share): its posterior
    // inlier weight w tempers the frame's likelihood (look_weight / lidar_look_weight, the FX1/FX2 powers) and the update is run
    // again from the saved belief. A gross outlier (d² ≫ k) has w → 0 and is ignored; a frame that fits its own S has w ≈ 1; a real
    // slow move is a sequence of small innovations (each w ≈ 1) and is followed. A non-finite state is a numerical failure, not a
    // measurement: restored as before. The FIRST measured update starts from the birth seed — its move is the class prior's
    // correction, not an innovation — so it is not weighed (T6c-1, TB1 r3 R2-2).
    // (the 1 % cost shortcut for the second run lives in rc::fe::weigh_frame, countable_frame_fe.h)
    // Shared by the admissible (camera + rays) update. Returns true ⇔ the update was accepted.
    // GF1 ∘ OF1: a resting body's per-update free energy is the support mixture's (support::mixture_free_energy), set by the bank path
    std::optional<rc::ai::engine::FreeEnergy> bank_fe;
    const auto update_guarded = [&](const CountableFrame& frame) -> bool
    {
        bank_fe.reset();
        // One belief's guarded update (GF1 ∘ OF1 per-support engines, merged in int10): snapshot, update, restore on a non-finite
        // state (a numerical failure), otherwise weigh the frame by its innovation likelihood (rc::fe::weigh_frame, re-run tempered
        // from the snapshot when it is probably an outlier). Run on the one belief, or on EVERY support hypothesis's own engine (the
        // fitter runs over the bank), each against its own predicted covariance — the gate removal holds inside every hypothesis.
        // Returns {accepted, the frame's log evidence under this belief's model, its energy, its base quadratic}. The evidence and the
        // base quadratic are read from the UNTEMPERED run, before any re-run or restore: the frame was observed in full, and its
        // marginal likelihood does not depend on which posterior is kept (OF1's rule for a refused update, kept). Under GF1's frame
        // model the frame is an inlier OR an outlier, so its likelihood is the two-component mixture, log[(1−π_o) + π_o·N_out/N_in]
        // added to the inlier branch's Laplace evidence (rc::fe::outlier_mixture_log_evidence; 0 on a first update, which is not
        // weighed). `record` drives the replay stream (the single-belief path only); `tw_out` receives the weighing (log columns).
        const auto guard_one = [&](CountableBelief& bel, bool record, std::string_view who, rc::fe::TemperOut& tw_out)
            -> rc::countable::support::GuardedResult
        {
            const CountableBelief pre_belief = bel;   // value copy (state + Σ + prior + flip_evidence)
            // T6c-1: an update with the class prior still PENDING (the first, and every capped one after it: N2) starts from the
            // class mean with the class P — its move is the class prior's correction, not an innovation — so it is not weighed (the
            // finite check stays). See CountableBelief::step_bound_exempt (the bed-prior-reset fix).
            const bool first_update = pre_belief.step_bound_exempt();
            if (record and inst.replay) inst.replay->update(inst.processed_cycles, gated, frame);
            float e = bel.update(frame);
            double ev = bel.last_log_evidence();
            const rc::BaseQuad bq = bel.last_base_quad();   // read before any re-run or restore, as ev
            if (record and inst.replay) inst.replay->result(bel, e);
            const auto& ns = bel.state();
            const bool bad = not (std::isfinite(ns.cx) and std::isfinite(ns.cy) and std::isfinite(ns.H)
                                  and std::isfinite(ns.w) and std::isfinite(ns.h) and std::isfinite(ns.yaw));
            if (bad)
            {
                std::print("[{}] AI2 update REJECT: non-finite state — frame dropped\n", who);
                if (record and inst.replay) { inst.replay->restore(); inst.replay->predict(belief_dt_s); }
                bel = pre_belief;                 // restore state + Σ
                bel.predict(belief_dt_s);         // widen Σ over the elapsed interval so the next good frame re-associates
                tw_out = {};
                return {false, ev, inst.dbg_energy, bq};   // HOLD last per-point energy — a non-finite update took no valid measurement
            }
            tw_out = rc::fe::weigh_frame(
                bel, pre_belief, frame, first_update, cfg_.frame_outlier_rate, cfg_.tracker_gate_fallback_m,
                [&](const CountableFrame& tempered)
                {
                    if (record and inst.replay) { inst.replay->restore(); inst.replay->update(inst.processed_cycles, gated, tempered); }
                    bel = pre_belief;
                    e = bel.update(tempered);
                    if (record and inst.replay) inst.replay->result(bel, e);
                });
            if (tw_out.retempered)
                std::print("[{}] AI2 frame down-weighted: innovation chi2={:.1f} on {} DOF → inlier weight {:.3g}\n",
                           who, tw_out.in.d2, tw_out.in.k, tw_out.w);
            if (not first_update) ev += rc::fe::outlier_mixture_log_evidence(tw_out.in, cfg_.frame_outlier_rate);
            return {true, ev, e, bq};
        };
        rc::fe::TemperOut tw;
        if (inst.support_bank.empty())
        {
            const auto g = guard_one(inst.ai2_belief, true, inst.node_name, tw);
            energy = g.energy;
            if (not g.accepted) { ++inst.frames_diverged; return false; }
        }
        else
        {   // OF1 per-support engines (countable_support_engines.h): every support hypothesis takes this frame on its own posterior, its
            // base on its own support's CURRENT top (a republished top moves it; the H prior that entered is not re-entered). A
            // candidate new since the last update is born from the published mean (a data seed; class prior at its own first update),
            // one that left the set is dropped. Then r_k = prior × contact × accumulated evidence, and ai2_belief is re-published.
            namespace sup = rc::countable::support;
            std::vector<sup::Candidate> local;
            sup::RoomArea area;
            const auto cands = weighing_candidates(local, area);
            const CountableBeliefState seed = inst.ai2_belief.state();
            sup::sync(inst.support_bank, cands, inst.ai2_belief.params().span(), [&](const rc::countable::VerticalSpan& span)
            {
                CountableBeliefParams q = rc::countable_belief_params(cfg_, have_room_geometry_, beam_config_);
                q.set_span(span);
                return CountableBelief(seed, q);
            });
            // GF1 ∘ OF1: the responsibilities this frame is predicted under (the readout before it), for the mixture's free energy
            const sup::Readout r_prev = sup::responsibilities(inst.support_bank, cands, area.m2);
            const CountableBeliefParams class_q = rc::countable_belief_params(cfg_, have_room_geometry_, beam_config_);
            const std::size_t nh = inst.support_bank.hyps.size();
            std::vector<float> energies(nh, inst.dbg_energy);
            std::vector<rc::fe::TemperOut> tws(nh);
            const auto ro = sup::update(inst.support_bank, cands, area.m2, sup::move_probability(class_q, frame.dt_s), [&](sup::Hypothesis& h)
            {
                rc::fe::TemperOut twh;
                const auto g = guard_one(h.belief, false, std::format("{} | support {}", inst.node_name, h.key), twh);
                for (std::size_t i = 0; i < nh; ++i)
                    if (&inst.support_bank.hyps[i] == &h) { energies[i] = g.energy; tws[i] = twh; }   // the incumbents' (a fresh branch is not in the bank)
                return g;
            }, [&](const rc::countable::VerticalSpan& span)
            { return sup::fresh_from_points(class_q, span, frame.points, seed, rc::kZedYoloBoundaryStdM); }, inst.ai2_belief);
            inst.support_r = ro.r;
            energy = energies[ro.map];
            tw = tws[ro.map];
            bank_fe = sup::mixture_free_energy(inst.support_bank, r_prev, ro);
            if (inst.support_bank.hyps[ro.map].rejected) { ++inst.frames_diverged; return false; }   // the published hypothesis's verdict
        }
        inst.dbg_innov_d2 = static_cast<float>(tw.in.d2); inst.dbg_innov_k = tw.in.k; inst.dbg_inlier_w = static_cast<float>(tw.w);
        // GF2 (spec 2026-12-14 rev 1): the update's evidence about the noise scale λ — only the share of the frame that is an inlier
        // of an object that stayed (TemperOut::r_noise, the three-way posterior's "noise"), worth its nominal looks (the camera's
        // tempering when the camera measured, else the LiDAR's), against the λ̂ it ran with.
        if (cfg_.lidar_measures_on_gated)
        {
            const double w_look = not frame.points.empty() ? double(frame.look_weight) : double(frame.lidar_look_weight);
            inst.noise_scale.observe(tw.noise, tw.r_noise, w_look, double(frame.noise_scale));
            inst.dbg_noise_q = static_cast<float>(tw.noise.q); inst.dbg_noise_r = static_cast<float>(tw.r_noise);
        }
        const double w_in = tw.w;
        inst.frames_diverged = w_in < 0.5 ? inst.frames_diverged + 1 : 0;   // consecutive frames judged outliers (a log counter)
        // Stated limit 1 (spec 7c.8): the rays the accepted θ refutes from behind (π > 0.99, e < −5c), a log only.
        if (inst.ai2_belief.params().persistent) inst.beam_log.gap_rays = inst.ai2_belief.last_gap_rays();
        return true;
    };

    {
        CountableFrame frame;
        frame.dt_s = belief_dt_s;
        // FX1: this capture's worth in nominal looks on the instance's camera history (added by the worker for THIS capture; every
        // slice of it shares the value). A frame whose capture the history did not count (unknown scene time, an unstamped producer)
        // keeps 1, one nominal look (BASE).
        // FX2 (M4): the span the history gave THIS capture (rc::FitLook), so an out-of-order capture keeps its own
        frame.look_weight = inst.fit_cam_w.of(inst.last_mask_timestamp_ms, scene_);
        frame.points.reserve(static_cast<std::size_t>(npts));
        frame.points.insert(frame.points.end(), observation.candidate_pts.begin(), observation.candidate_pts.end());
        frame.points.insert(frame.points.end(), observation.residual_pts.begin(), observation.residual_pts.end());
        frame.R.assign(frame.points.size(), R);
        // SELF-BODY in UPDATES (spec 2026-12-14 rev 1, bed fault b; the BirthSelfBody model, common/self_body/self_body.h). A point is
        // produced by the world or by the robot's own body (the top plate / tray the ZED's bottom rows graze). Its information is
        // the world share: R / P_world, P_world = Φ(s/σ), s its signed distance to the body's silhouette in the ROBOT frame, carried
        // there by the extrinsic at the mask stamp (room→zed) and the static body←zed mount (no rotation, ROBOT_GEOMETRY.md) — so
        // the robot's pose error never enters. σ = AI2SigmaBaseM, as at birth. A point whose world share underflows to exactly 0
        // carries no information and is dropped (that IS R = ∞, not a cut). Off with Tracker.BirthSelfBody (the one switch).
        if (cfg_.birth_self_body and have_cam and not frame.points.empty())
        {
            static const rc::RobotFootprint body = rc::RobotFootprint::shadow();
            const int on_body = rc::self_body::weigh_update_points(frame.points, frame.R, body.polygon(), cfg_.ai2_sigma_base_m,
                [&](const Eigen::Vector3f& p)
                {   // room → zed at the mask stamp, then body ← zed (the zed sits at body y = −0.075, no rotation)
                    const Eigen::Vector4f pz = zed_T_room * p.homogeneous();
                    return Eigen::Vector2f(pz.x(), pz.y() + rc::tracklog::kZedMountY);
                });
            inst.dbg_self_body_pts = static_cast<int>(on_body);
        }
        if (cfg_.lidar_measures_on_gated)
        {   // G3: the neighbours' previous-cycle beliefs, a fixed foreign density (before feed_beam stages p_f)
            frame.foreign_boxes   = neighbours_of(inst.node_id);
            frame.mask_error_rate = cfg_.mask_pixel_error_rate;
            if (const auto ls = lidar_sensor_now(); ls.has_value())
            {
                frame.lidar_sensor = *ls;
                if (not lidar_sensor_logged_ and ls->ok())
                {   // once: the numbers, in the format `replay --lidar-sensor-model FILE` reads (an old dump has none)
                    std::string rings;
                    for (const double e : ls->ring_elev_rad) rings += (rings.empty() ? "" : ",") + std::format("{}", e * 180.0 / M_PI);
                    std::print("[lidar-measures] sensor-model-file: azimuth_step_deg={}; range_sigma_floor_m={}; range_k_rel={}; "
                               "ring_elev_room_deg={}\n", ls->az_step_rad * 180.0 / M_PI, ls->range_sigma_floor_m, ls->range_k_rel, rings);
                    lidar_sensor_logged_ = true;
                }
            }
        }
        // Robust observed cloud TOP (z-p97): the top-no-float factor caps the box top here so a floor-anchored H
        // cannot ratchet ABOVE the mask. p97 (not max) ignores a handful of stray high points.
        if (not frame.points.empty())
        {
            std::vector<float> zt; zt.reserve(frame.points.size());
            // ★Only points the BOX explains better than the headboard: the p97 of a cloud that includes a 1.25 m
            // headboard IS the headboard, and the firm top anchor would pin the mattress height there.
            const auto& sb = inst.ai2_belief.state();
            for (const auto& p : frame.points)
                if (inst.ai2_belief.sdf_box(p, sb) <= inst.ai2_belief.sdf_headboard(p, sb)) zt.push_back(p.z());
            if (zt.empty()) for (const auto& p : frame.points) zt.push_back(p.z());
            const std::size_t kt = static_cast<std::size_t>(0.97f * (zt.size() - 1));
            std::nth_element(zt.begin(), zt.begin() + kt, zt.end());
            frame.z_top_obs = zt[kt];
            // Down-weight points ABOVE the robust top: they are almost surely mask OVER-SEGMENTATION (wall / cabinet
            // above the bed) and would otherwise ratchet the floor-anchored box top up to claim them (covering a
            // point is "free"). Grow their measurement variance with height above the top (R += (σ_per_m·above)²) so
            // they fade from the fit — a covariance keyed on the covariate, not a hard z-clip. The two-sided
            // top-anchor then pins H to the real top unopposed.
            if (cfg_.ai2_top_overseg_sigma_per_m > 0.0f)
                for (std::size_t i = 0; i < frame.points.size(); ++i)
                {
                    const float above = frame.points[i].z() - frame.z_top_obs;
                    // a headboard point is not over-segmentation: the headboard explains it, keep its precision
                    if (above > 0.0f and inst.ai2_belief.sdf_box(frame.points[i], sb)
                                         <= inst.ai2_belief.sdf_headboard(frame.points[i], sb))
                    {
                        const float s = cfg_.ai2_top_overseg_sigma_per_m * above;
                        frame.R[i] += s * s;
                    }
                }
        }
        // GF1: a mask the image border cut censors the observed top (CountableFrame::top_censor); no truncation gate.
        frame.top_censor = top_censor(inst.last_trunc_frac);
        // Ray geometry (needed by the footprint residual + the anisotropic R later; TB1 r1: and by the camera's visible-surface SDF).
        if ((cfg_.footprint_residual or cfg_.camera_visibility) and have_cam)
        { frame.cam_origin = cam_origin_room; frame.has_rays = true; }
        // Camera-frame azimuth per point (about the optical axis; ZED frame x-right, y-depth) for the N=7 depth-
        // tilt STATE — computed from the TRUE extrinsic, NOT the belief's drifting bed-centre, so a persistent
        // tilt is coherent across viewpoints (the identifiability the tilt estimate needs). See PRECISION_AS_INFO.
        if (cfg_.footprint_residual and have_cam)
        {
            frame.point_azim.reserve(frame.points.size());
            for (const auto& p : frame.points)
            {
                const Eigen::Vector4f pc = zed_T_room * Eigen::Vector4f(p.x(), p.y(), p.z(), 1.0f);
                frame.point_azim.push_back(std::atan2(pc.x(), pc.y()));   // signed azimuth about the optical axis
            }
        }
        frame.chain_cov_xx  = inst.chain_cov_xx + range_lat_var + mot_pos_var_x;   // pose-chain + range + EGO-MOTION
        frame.chain_cov_yy  = inst.chain_cov_yy + range_lat_var + mot_pos_var_y;
        // Obliquity yaw cap: at an edge-on (grazing) view the bedtop cloud is ~1-D along the near edge, so yaw
        // is barely observable and the per-point GN snaps between the box's symmetric orientations (r_π / w↔h —
        // the CSV flips). Grow the SHARED yaw variance as the view grazes (|cos(incidence)|→0 ⇒ 1/cos→∞), so a
        // grazing frame confirms the bed but cannot rotate it — the same continuous-covariance form as the range
        // term, keyed on view angle instead of distance. Validated live 2026-07-11 → always on.
        //
        // FLAG-OFF (per-frame Woodbury) PATH ONLY since shared-engine Task 5: the persistent path's latents no longer read it
        // (latent_inputs above). It remains the yaw cap of the legacy chain_cov_yaw below.
        //
        // THIS IS THE LIVE YAW CAP on the shipped (FootprintResidual == false) branch below — a tuned coefficient,
        // deliberately kept. Its intended derived replacement, CountableBelief::tilt_yaw_common_mode() (a2′), is WIP and
        // NOT wired here: the fitter never calls it, and its self_test drift check is disabled. So on the
        // FootprintResidual == true branch there is currently NO obliquity/tilt yaw cap wired in (chain_cov_yaw
        // carries only the white range term) — that branch is experimental. Do not delete kObliquityYawGain until
        // tilt_yaw_common_mode is called here and validated. See countable_belief.cpp::tilt_yaw_common_mode.
        constexpr float kObliquityYawGain = 0.05f;   // ~30° σ_yaw at cos=0.09 → per-point GN holds yaw at grazing
        const float oblq_cos          = std::clamp(inst.dbg_obliquity_cos, 0.05f, 1.0f);
        const float obliquity_yaw_std = kObliquityYawGain * (1.0f / oblq_cos - 1.0f);   // 0 at top-down
        // FootprintResidual on ⇒ the depth tilt is an ESTIMATED N=7 state (no per-frame yaw cap — that ratcheted
        // and needed a fragile sweet-spot); chain_cov_yaw carries only the WHITE range term. Else the legacy tuned
        // obliquity+range form. (The tilt STATE replaces both the cap and the obliquity/range yaw gains.)
        frame.chain_cov_yaw = mot_yaw_var + (cfg_.footprint_residual
            ? range_yaw_var
            : range_yaw_var + obliquity_yaw_std * obliquity_yaw_std);   // range + grazing-view cap + EGO-MOTION
        frame.chain_cov_size = range_size_var + mot_size_var;      // range freezes afar + EGO-MOTION freezes while moving
        // Footprint-moment SHARED per-frame variance: ego-motion mask corruption + a GENTLE range term (a global
        // footprint fit is far more range-robust than a single boundary point, so a coefficient << the per-point
        // AI2RangeNoiseSizePerM). This makes the moment ACCUMULATE across frames and back off when the robot is
        // moving, instead of snapping the belief to each frame's noisy/corrupted footprint (the live wander).
        // The ego-motion term uses motion_dotd (camera→mask relative motion): a "going-away/rotation" frame yields
        // a degraded/split mask, and this inflates the moment variance so it CANNOT reshape the established fit
        // (the observed reshape/rotate came in exactly on those frames). motion_var (interaction-matrix) is often
        // under-reported for split masks, so motion_dotd is the load-bearing signal here.
        const float moment_range_std  = cfg_.footprint_moment_range_per_m * range;
        const float moment_motion_std = cfg_.footprint_moment_motion_gain * std::abs(inst.last_motion_dotd);
        // Obliquity → moment variance: a grazing/foreshortened view biases the 2D inertia tensor (the SAME cause
        // that spoils the per-point yaw, but on the moment channel — where the CSV rogue rotations actually came
        // in). Mirror the per-point obliquity cap onto moment_extra_var so an edge-on frame confirms the bed but
        // cannot rotate/reshape it via the moment. Reuses oblq_cos computed above for chain_cov_yaw. 0 = OFF.
        const float moment_oblq_std   = cfg_.obliquity_moment_gain * (1.0f / oblq_cos - 1.0f);
        frame.moment_extra_var = std::max(0.0f, inst.last_motion_var)
                               + moment_range_std * moment_range_std
                               + moment_motion_std * moment_motion_std
                               + moment_oblq_std * moment_oblq_std;
        // YOLO-independent LiDAR range channel: stage returns landing on the legs/rim. No-op if precision==0
        // or no fresh sweep. The shared factor (accumulate_lidar_rays<6> in CountableBelief::accumulate_extra)
        // sphere-traces this belief's own SDF, so the same call the bottle uses drops in unchanged.
        // Flag on: the persistent latents' inputs (ρ from the odometry paths, marginals, fresh ego-motion) and the camera's
        // membership on the rays (empty ⇒ today's unweighted selection, bit for bit).
        if (cfg_.lidar_measures_on_gated)
            stage_persistent(inst, frame, latent_inputs());
        // WALL-FLUSH factor (see stage_room above). Staged BEFORE the beam: its foreign density reads the staged wall shifted by
        // the wall latent's mean (F1.4); stage_room depends only on the belief's state, so the move changes no value.
        stage_room(frame);
        {
            const rc::StageTimer t_feed(timing_ ? &timing_->lidar_feed : nullptr);
            if (cfg_.label_dump_enabled and membership) dump_labels(inst, frame.points, false);
            lidar_channel_.feed(inst, frame, frame.points, membership);
            // Flag on (spec 7c.8 a0): the beam set by ray geometry; without membership nothing is staged (counted) and the
            // camera update below runs as usual.
            if (cfg_.lidar_measures_on_gated) lidar_channel_.feed_beam(inst, frame, frame.points, persistent_label);
        }
        // Dining free space (owner 12-13): the points' camera origin (per-pixel neighbour ownership, FrameLatents::camera_origin) and
        // the slice's mask complement (the camera free-space term). Persistent path only; without a camera, neither (the old terms).
        if (cfg_.lidar_measures_on_gated and have_cam)
        {
            frame.view_cam = cam_origin_room;
            if (cfg_.mask_complement)   // Model.MaskComplement (12-23): false drops the camera free-space term (replay's --no-complement, live)
                frame.complement = build_complement(inst, observation.slice_index, zed_T_room, cam_origin_room, mot_membership_var,
                                                    frame.foreign_boxes);
        }
        frame.lidar_look_weight = lidar_look_weight(inst);   // FX2: the sweep's nominal looks (its own ACF)
        inst.dbg_ray_n = ray_count(frame);

        // Stage 1 (PRECISION_AS_INFORMATION.md): replace the scalar per-point R with the anisotropic deprojection
        // noise projected on the SDF normal. Ego-motion variance is preserved as an isotropic floor (Stage 2 will
        // subsume it into the nuisance Jacobian). No-op unless the flag is on and we know the camera origin — then
        // a grazing view's yaw-carrying points get huge R → the per-point GN cannot rotate a converged bed,
        // WITHOUT the obliquity/range yaw gains above (which this is designed to make redundant).
        // (the footprint residual runs inside ai2_belief.update via accumulate_footprint; its tilt→yaw common-mode
        //  was folded into frame.chain_cov_yaw above so the engine Woodbury caps the total yaw information)

        // GF2 (spec 2026-12-14 rev 1): the learned measurement-noise scale λ̂ (rc::fe::NoiseScale). Its class hyperprior's mean is the
        // pooled scale of the class's OTHER instances (an instance never forgets toward itself); its data part forgets by this
        // frame's ρ (the camera shared error's view kernel, or the LiDAR's on a LiDAR-only frame). LOGGED ONLY by default: the update
        // runs at λ̂·R only with Concept.NoiseScaleInR (owner ruling 2026-12-14, spec rev 3); at base R the statistic is base-R's.
        if (cfg_.lidar_measures_on_gated)
        {
            std::vector<std::pair<double, double>> others;
            for (const auto& [oid, o] : instances_)
                if (&o != &inst) others.emplace_back(o.noise_scale.a, o.noise_scale.b);
            inst.noise_scale.set_prior_mean(rc::fe::class_hyperprior_mean(others));
            inst.noise_scale.forget(double(not frame.points.empty() ? frame.rho_cam[0] : frame.rho_L[0]));
            frame.noise_scale = cfg_.noise_scale_in_r ? static_cast<float>(inst.noise_scale.lambda()) : 1.0f;
        }
        // 12-28: a hanging object's own height, learned from the same look and staged before the update that reads it (one picture, one look:
        // the picture the object was born from is already in).
        if (auto span = inst.ai2_belief.params().span(); observe_height(inst, span, frame.points, frame.rho_cam[2]))
        {
            if (inst.replay) inst.replay->own_height(span.extent_m, span.extent_var);
            inst.ai2_belief.set_own_height(span.extent_m, span.extent_var);
        }
        // Divergence safety net: see update_guarded above (snapshot, update, step-bound reject).
        if (update_guarded(frame))
        {
            if (cfg_.lidar_measures_on_gated) record_channels(frame, not frame.points.empty(), rays_usable(frame));
            // The per-point mean −log mixture likelihood, clutter included, at the converged state: a DIAGNOSTIC (fit_nll_per_point,
            // dbg_energy; the attention baseline/surprise below read it). It is NOT the published free energy (GF1, free_energy_nats).
            energy = inst.ai2_belief.mean_energy(frame.points, inst.ai2_belief.state(), R);
            record_free_energy(inst, inst.support_bank.empty() ? nullptr : &bank_fe);
            // FE SURPRISE (attention trigger): baseline tracks DOWN fast (consolidate a better fit) / UP slow (a
            // sustained rise = the bed moved shows as surprise before the baseline accepts it); surprise = the
            // smoothed positive gap FE−baseline. Updated only on a genuine measurement (this accepted branch).
            if (inst.fe_baseline < 0.0f)
                inst.fe_baseline = energy;
            else
            {
                const float a = (energy < inst.fe_baseline) ? cfg_.fe_baseline_adapt_down
                                                            : cfg_.fe_baseline_adapt_up;
                inst.fe_baseline += a * (energy - inst.fe_baseline);
            }
            const float gap = std::max(0.0f, energy - inst.fe_baseline);
            inst.fe_surprise += cfg_.fe_surprise_smooth * (gap - inst.fe_surprise);

            // "IS THIS REALLY A COUNTABLE?" plausibility is now judged EVERY cycle from the CURRENT fitted shape in
            // the worker's singleton/existence step (specificworker_lifecycle.cpp), NOT only here on an accepted
            // mask-update. Reason: a mis-detection that has diverged to a cabinet shape (w≫h, short) then coasts
            // out-of-FoV would otherwise FREEZE its birth-time positive evidence and stay immortal. Judging the
            // shape per-cycle lets it keep losing plausibility so the singleton decays it. (countable_plausibility is
            // shape-only — aspect·size·height, FE unused — so it needs no fresh mask.)
        }
        // Near-square yaw disambiguation: sequential Bayesian comparison of the two orientation modes
        // (current vs the w↔h swap ≡ 90° rotation). Owns the GENUINE mode flip so the per-frame MAP no
        // longer SNAPS 90° on extent noise; the reported yaw uncertainty (yaw_marginal_var) stays honest
        // until an orbit resolves it. See COUNTABLE.md.
        // Ego-motion reliability: a moving frame's mask must barely vote on the discrete w↔h mode (split/degraded
        // masks during motion were flipping it). Continuous down-weight, not a gate. Static (dotd≈0) → weight 1.
        const float mref = std::max(1e-3f, cfg_.orientation_motion_ref);
        const float dotd = std::abs(inst.last_motion_dotd);
        const float mode_evidence_weight = 1.0f / (1.0f + (dotd / mref) * (dotd / mref));
        // The quotient chart makes the w↔h mode a continuous, single-valued coordinate — the discrete flip
        // accumulator is unrepresentable and unnecessary (skipped). Legacy path keeps resolve_orientation.
        if (not rc::CountableBeliefState::use_quotient
            and inst.ai2_belief.resolve_orientation(frame.points, R, mode_evidence_weight) and should_log(inst))
            std::print("[{}] orientation mode FLIP (w↔h) | flip_ev={:.3f} p_alt={:.2f}\n",
                       inst.node_name, inst.ai2_belief.flip_evidence(), inst.ai2_belief.mode_posterior());

        // ── Rogue-mask yaw attribution (instrumentation) ──────────────────────────────────────────
        // Split this cycle's yaw move across the three channels (per-point GN / footprint-moment / 90° flip)
        // and, on a jump beyond kYawJumpLogRad (LOG-ONLY diagnostic trigger — NOT a control gate), dump the
        // covariate vector so we can see WHICH frame geometry drove it: obliquity + completeness (the gate's
        // blind spots) alongside anisotropy / motion / trunc / range. This is how we CATCH the rogue frames.
        {
            const auto  wrap    = [](float a) { return std::remainder(a, 2.0f * static_cast<float>(M_PI)); };
            const auto& st      = inst.ai2_belief.state();
            const float yaw_now = st.yaw;
            const float y_pts   = inst.ai2_belief.dbg_yaw_after_points();
            const float y_mom   = inst.ai2_belief.dbg_yaw_after_moment();
            inst.dbg_dyaw_points = wrap(y_pts - inst.dbg_yaw_pre);
            inst.dbg_dyaw_moment = wrap(y_mom - y_pts);
            inst.dbg_dyaw_flip   = wrap(yaw_now - y_mom);
            const float d_total  = wrap(yaw_now - inst.dbg_yaw_pre);
            const float em = inst.ai2_belief.dbg_moment_ext_major(), en = inst.ai2_belief.dbg_moment_ext_minor();
            inst.dbg_completeness = (st.w * st.h > 1e-4f and em > 0.0f) ? (em * en) / (st.w * st.h) : 1.0f;
            constexpr float kYawJumpLogRad = 0.087f;   // ≈5°: diagnostic PRINT trigger only (no fit effect)
            constexpr float kRad2Deg       = 57.29578f;
            if (std::abs(d_total) > kYawJumpLogRad)
                std::print("[yaw-jump] {} dpsi={:.1f}deg (pts={:.1f} mom={:.1f} flip={:.1f}) | oblq_cos={:.2f} compl={:.2f} "
                           "aniso={:.2f} r_yaw={:.3f} | trunc={:.2f} mvar={:.4f} dotd={:.2f} range={:.2f} npts={}\n",
                           inst.node_name, d_total * kRad2Deg, inst.dbg_dyaw_points * kRad2Deg,
                           inst.dbg_dyaw_moment * kRad2Deg, inst.dbg_dyaw_flip * kRad2Deg,
                           inst.dbg_obliquity_cos, inst.dbg_completeness,
                           inst.ai2_belief.dbg_moment_aniso(), inst.ai2_belief.dbg_moment_r_yaw(),
                           inst.last_trunc_frac, inst.last_motion_var, inst.last_motion_dotd, inst.last_range, npts);
        }

        // Appearance FRONT (door) resolver: project the freshly-updated box into the live ZED RGB and fold the
        // door-ness cue into the belief's discrete door-mode accumulator. Runs on an ACCEPTED update only (the
        // belief yaw/w/h it may adopt is propagated by the model write-back below). Reuses the ego-motion weight.
        resolve_front_from_rgb(inst, mode_evidence_weight);
    }

    // Write the belief back into the legacy CountableState so all downstream publish/viewer/RT code is
    // unchanged. Legs are derived: leg_length = H − TOP_THICKNESS, inset frozen at the outer edge.
    const auto& bs = inst.ai2_belief.state();
    CountableState ms = inst.model.state();
    ms.cx = bs.cx; ms.cy = bs.cy; ms.countable_height = bs.H; ms.w = bs.w; ms.h = bs.h; ms.yaw = bs.yaw;
    ms.leg_length = std::max(0.05f, bs.H - CountableModel::TOP_THICKNESS);
    ms.leg_inset  = CountableModel::LEG_RADIUS;
    inst.model.set_state(ms);

    ++inst.matched_frames;
    // ET1: the same, in nominal looks (Σ of the fresh captures' look spans) — ONCE per capture: a second slice of the same frame
    // is not another look (review M3; matched_frames keeps its per-slice count, as before)
    if (inst.last_mask_timestamp_ms != inst.matched_looks_stamp_ms)
    {
        inst.matched_looks += inst.fit_looks.span;   // nominal looks (≡ N_eff* of MatchedFramesBeforeAging at unit weight)
        inst.matched_looks_stamp_ms = inst.last_mask_timestamp_ms;
    }
    // FX1: detection_alive is no longer written here (it latched: written only on a fresh update, where the time since detection is
    // 0). The worker evaluates it EVERY tick on the scene clock (rc::detection_alive_at, countable_elapsed.h).

    projection_->compute_projected_roi(inst);
    // (chain cov already computed above, before the belief update)

    // Object-anchor observation z_o: settled fit expressed in the localizer's base frame (gated OFF).
    compute_object_observation(inst);

    if (should_log(inst))
        std::print("[{}] AI2 npts={} R={:.4f} dotd={:.2f} trunc={:.2f}{} mom={} | FE={:.2f} base={:.2f} surprise={:.2f} | cx={:.3f} cy={:.3f} H={:.3f} w={:.3f} h={:.3f} ψ={:.3f} | σ(w,h,H)mm=({:.0f},{:.0f},{:.0f}) | lidar {}/{} bp{} resid={:.3f}m topz={:.3f}(H={:.3f}) floorz={:.3f} covA={:.2f} div={}\n",
                   inst.node_name, npts, R, inst.last_motion_dotd, inst.last_trunc_frac,
                   std::string(gated ? " GATED" : "") + (inst.dbg_lidar_only ? " LIDAR-ONLY" : ""),
                   inst.ai2_belief.last_moment_pts(),
                   energy, inst.fe_baseline, inst.fe_surprise,
                   bs.cx, bs.cy, bs.H, bs.w, bs.h, bs.yaw,
                   1000.f * std::sqrt(std::max(0.f, inst.ai2_belief.covariance()(3, 3))),
                   1000.f * std::sqrt(std::max(0.f, inst.ai2_belief.covariance()(4, 4))),
                   1000.f * std::sqrt(std::max(0.f, inst.ai2_belief.covariance()(2, 2))),
                   inst.dbg_lidar_rays, inst.dbg_lidar_raw, inst.dbg_lidar_bpearl_rays, inst.dbg_lidar_resid_m,
                   inst.dbg_lidar_topz_m, bs.H, inst.dbg_lidar_floorz_m, inst.dbg_lidar_cov_ang, inst.frames_diverged);

    // EvidenceMonitor snapshot: persist this frame's fit evidence (else it dies with the local observation).
    inst.dbg_cand_pts  = static_cast<int>(observation.candidate_pts.size());
    inst.dbg_resid_pts = static_cast<int>(observation.residual_pts.size());
    inst.dbg_energy    = energy;
    inst.dbg_R         = R;
    inst.dbg_gated     = gated;
    inst.dbg_gate_fresh = true;   // computed from THIS frame's mask — see countable_instance.h

    log_ai2_csv(inst, npts, R, gated, energy);

    // Periodic shape model-selection (round vs square) on the accumulated cloud → inst.subtype.
    evaluate_shape(inst);
    return inst.fe_measured_now ? static_cast<float>(inst.fe_total_nats) : unmeasured_free_energy(inst);
}

// GF1: the published free energy of ONE object for this cycle, in nats, WITHOUT the existence term (the existence step runs on
// its own cadence and adds fe_exist_nats in the worker, SpecificWorker::free_energy_nats). A cycle whose update measured:
// F = data + prior + complexity of the engine's Laplace step (rc::ai::engine::FreeEnergy). Remembered for the unmeasured cycles.
// GF1 ∘ OF1: a resting body passes its support mixture's free energy (`mixture`; nullopt = unmeasured), every other body nullptr.
void CountableFitter::record_free_energy(CountableInstance& inst, const std::optional<rc::ai::engine::FreeEnergy>* mixture) const
{
    if (mixture != nullptr and not mixture->has_value()) { inst.fe_measured_now = false; return; }
    const rc::ai::engine::FreeEnergy fe = mixture != nullptr ? **mixture : inst.ai2_belief.last_free_energy();
    const double ref = inst.ai2_belief.half_logdet_posterior();
    if (not fe.finite() or not std::isfinite(ref))
    {   // a covariance without a positive pivot, or no measurement: no number, never 0 — the cycle counts as unmeasured
        inst.fe_measured_now = false;
        return;
    }
    inst.fe_data = fe.data; inst.fe_prior = fe.prior; inst.fe_complexity = fe.complexity;
    inst.fe_ref_half_logdet = ref;
    inst.fe_measured_now = true;
    inst.fe_total_nats = fe.total();
}

// A cycle that took no measurement: ½log|Σθθ| now against its value at the last measured update — the nats a perfect look would
// have to win back (≥ 0 while the predict only inflates). Before the first measurement there is no reference, and the belief is
// still the class prior: 0 (the object is unexplained, which the existence term and "STABLE" report, not this one).
float CountableFitter::unmeasured_free_energy(CountableInstance& inst) const
{
    if (not inst.ai2_initialized or not std::isfinite(inst.fe_ref_half_logdet)) { inst.fe_total_nats = 0.0; return 0.0f; }
    const double now = inst.ai2_belief.half_logdet_posterior();
    inst.fe_total_nats = std::isfinite(now) ? rc::fe::information_loss_nats(now, inst.fe_ref_half_logdet) : 0.0;
    return static_cast<float>(inst.fe_total_nats);
}

// STRIPPED for countable_concept: a bed has a single fixed CLASS (a solid box) — there is no
// round/square shape hypothesis to select. The subtype is the constant class discriminator "bed"
// (set once at birth + republished by the scene-graph). Kept as a no-op so the call site / header are
// unchanged. (table_concept's round-vs-square model-evidence test lived here; not applicable to one box.)
void CountableFitter::evaluate_shape(CountableInstance& inst)
{
    inst.subtype = cfg_.concept_class;
}

// Append one AI2 belief row (state + Σ-diag std + mask R/bias/trunc + mode evidence + LiDAR diag) to the CSV.
void CountableFitter::log_ai2_csv(const CountableInstance& inst, int npts, float R, bool gated, float energy)
{
    if (cfg_.ai2_csv_path.empty())
        return;
    if (not ai2_csv_.is_open())
    {
        rc::diag::open_rotating(ai2_csv_, cfg_.ai2_csv_path);
        ai2_csv_.imbue(std::locale::classic());   // ★Qt imbues the global locale, which inserts THOUSANDS SEPARATORS
                                            // into integers (pkt_ts 1785763853131 -> "1,785,763,853,131"), splitting
                                            // one CSV field into five and making the whole log unparseable by column.
                                            // Pin "C" so the log is machine-readable regardless of the UI locale.
        if (not ai2_csv_.is_open()) { cfg_.ai2_csv_path.clear(); return; }
        ai2_csv_ << "cycle,node,pkt_fid,pkt_ts,npts,gated,energy,fe_baseline,fe_surprise,R,motion_var,depth_var,motion_dotd,trunc_frac,range,"
                 << "cx,cy,H,w,h,yaw,std_cx,std_cy,std_H,std_w,std_h,std_yaw,"
                 // door-mode resolver state. These REPLACE flip_ev/p_alt, which were flip_evidence() /
                 // mode_posterior() — hardcoded `return 0.0f` stubs left from table_concept's w↔h mode machinery
                 // that this asymmetric-box model does not use. They logged 0 for every row of every run, so the
                 // ONE thing that can resolve yaw on a square footprint was completely uninstrumented.
                 << "std_yaw_within,front_mode,front_conf,cue_conf,cue_bearing,wall_resp,"
                 << "lidar_rays,lidar_raw,lidar_bpearl,lidar_resid_m,lidar_meanz,lidar_topz,lidar_floorz,lidar_cov_ang,"
                 << "dyaw_points,dyaw_moment,dyaw_flip,obliquity_cos,completeness,moment_aniso,moment_r_yaw,"
                 << "mom_major,mom_minor,mom_phi,mom_pts,"   // RAW footprint statistic (basin diagnosis)   // rogue-mask diag
                 << "ex_L,ex_p,ex_locc,ex_lfree,ex_lfree_eff,ex_ln,ex_socc,ex_sfree,ex_sfree_eff,ex_sndet,ex_streak,"
                 // Classifier-free contour channel (common/contour_edge). ★A COUNT OF 0 MEANS NOT
                 // MEASURED, which is a different state from a verdict of 0, and only these columns can
                 // tell them apart: ct_en==0 = no RGB/no surviving control, ct_dn==0 = no depth read.
                 // ct_bias is SIGNED (observed − predicted depth, m) — a low verdict with a large bias
                 // is a FIT error, not an absence, and that distinction is the whole reason it is logged.
                 // ORDER MATTERS: these sit here because the row below emits them here.
                 << "ct_exc,ct_en,ct_v,ct_bias,ct_dn,ct_dL,"
                 << "ex_pdetect,ex_central,nbv_exist_nats,nbv_exist_p,"   // EG1: replaced ex_verify,ex_wantsverify (same positions)
                 << "omega_w,omega_yaw,tau_w,tau_yaw,"   // HISTORY: inferred log-volatility + retention (frames)   // existence-removal + verification-gate diag
                 // DETECTOR-ENVELOPE CALIBRATION. min_fill/max_fill/soft are an admitted PRIOR, never measured,
                 // and every stand-off in the fleet now inherits them. These are the columns the offline fit
                 // needs: (roi_fill, det_alive) is the (framing, hit) pair, ex_p above weights the trial so a
                 // miss caused by the object not being there is not charged to the envelope, and the two axes
                 // let the fit control for grazing views — see roi_fill_h/roi_fill_v in countable_instance.h
                 // for why the max alone biases the result.
                 << "roi_fill,roi_fill_h,roi_fill_v,roi_valid,det_alive,frames_since_det,"
                 // What the NBV actually proposed (lags the state columns by one cycle; see the instance).
                 // nbv_vfov=0 ⇒ the sensor model was incomplete and NO proposal was made that cycle.
                 << "nbv_standoff,nbv_tx,nbv_ty,nbv_pdetect,nbv_vfov,nbv_gain_raw,nbv_gain_pub,ricoh_det,ricoh_attn,p_occ,p_cls,"
                 // the likelihood-only (H, w, h) size summary the class factor scores (final review m3): its mean, its
                 // per-variable std 1/sqrt(info diag) (inf when the data inform that variable not at all), and Λ (nats,
                 // the last class_log_evidence; it may lag this row by one cycle)
                 << "lik_H,lik_w,lik_h,lik_sd_H,lik_sd_w,lik_sd_h,lam,"
                 // Camera attributes, LiDAR measures (Model.LidarMeasuresOnGated; spec 2026-11-15 §7c.2 "Log per cycle").
                 // lidar_only = this cycle's update was a LiDAR-only frame; lidar_msum = Σ membership of the staged rays
                 // (0 = no membership); rho_* = the lag-1 correlation THIS cycle's accepted update used, per channel that measured (cx
                 // component; 1 when none was applied: no update, a rejected one, or the channel did not measure); dphi_cam/dz_cam = the camera path
                 // that ρ_cam consumed; b* / sb* = latent means / stds (cam and LiDAR on H); ray_n = rays in
                 // the updating frame; Itr_* = trace of each channel's information after its fresh marginalisation.
                 // §7c.7 (e = the robot's pose error): e_* / se_* = its mean / √diag Σ_e, lever_* = ℓ, spose_* = √diag Σ_pose
                 // at the capture stamp (also reported while parked), c_* = the localiser correction ρ_chain used.
                 // All zero / ρ = 1 with the flag off.
                 << "lidar_only,lidar_msum,rho_cam,rho_L,rho_chain,dphi_cam,dz_cam,bcam_H,bL_H,"
                 << "sbcam_H,sbL_H,ray_n,Itr_cam,Itr_L,"
                 << "e_x,e_y,e_psi,se_x,se_y,se_psi,lever_x,lever_y,spose_x,spose_y,spose_psi,c_x,c_y,c_psi,"
                 // §7c.7 d: the damped GN of the belief's last persistent update — steps taken (accepted + rejected; 0 = no
                 // measured update), converged (1: an accepted θ step below the tolerance, or a rejected one whose undamped
                 // proposal is below it, ruling T14-4) or the cap ended it (0; with rays usually θ on a ray edge), the final λ.
                 << "gn_it,gn_conv,gn_lambda,"
                 // §7c.8 a0 (Task 20): the persistent path's beam staging THIS cycle — beam_staged = rays staged by ray geometry,
                 // beam_nolabel = rays crossing the select box left out for lack of camera information, beam_kappa = the OLD
                 // sweep weight coverage·ca (an instrument since rev 3.3.11: it multiplies nothing); nomem_cycle = 0 membership (or no mask cloud), 1 a sweep but no membership (rays skipped, counted),
                 // 2 no fresh Helios sweep; gap_rays = rays with π > 0.99 and e < −5c after this cycle's accepted update (stated
                 // limit 1); beam_qsum = Σ q over the staged rays (rev 3.3.11: the LiDAR channel measured ⇔ staged and
                 // beam_qsum > 0). All 0 with the flag off.
                 << "beam_staged,beam_nolabel,beam_kappa,nomem_cycle,gap_rays,beam_qsum,"
                 // FX1: the LiDAR existence channel's own verdict per fresh sweep (ex_lidar_dL: its log_odds_delta, 0 = HOLD;
                 // ex_lidar_int: e_interior before the observed-guard) and that sweep's capture stamp (sweep_stamp_ms; a new value =
                 // a new sweep) — what the LiDAR ACF measurement lacked (2026-12-05-lidar-rgb-acf.md, "Missing")
                 << "ex_lidar_dL,ex_lidar_int,sweep_stamp_ms,"
                 // K2b: the wall clock (epoch ms) last, as the legacy chair's log had it (AuRo C3 tooling, c3b_timeline.py)
                 << "t_ms\n";
    }
    const auto& s = inst.ai2_belief.state();
    const auto& S = inst.ai2_belief.covariance();
    const auto sd = [&](int i) { return std::sqrt(std::max(0.0f, S(i, i))); };   // posterior std (m / rad)
    // std_yaw is now the MARGINAL (mode-entropy-inflated) yaw std; std_yaw_within is the within-mode Σ(5,5).
    ai2_csv_ << inst.processed_cycles << ',' << inst.node_name << ','
             << inst.dbg_pkt_frame_id << ',' << inst.dbg_pkt_ts_ms << ','
             << npts << ',' << (gated ? 1 : 0) << ','
             << energy << ',' << inst.fe_baseline << ',' << inst.fe_surprise << ','
             << R << ',' << inst.last_motion_var << ',' << inst.last_depth_var << ',' << inst.last_motion_dotd << ','
             << inst.last_trunc_frac << ',' << inst.last_range << ','
             << s.cx << ',' << s.cy << ',' << s.H << ',' << s.w << ',' << s.h << ',' << s.yaw << ','
             << sd(0) << ',' << sd(1) << ',' << sd(2) << ',' << sd(3) << ',' << sd(4) << ','
             << std::sqrt(std::max(0.0f, inst.ai2_belief.yaw_marginal_var())) << ','
             << sd(5) << ','
             // front_mode/front_conf = the belief's adopted door quarter-turn + its posterior peakedness;
             // cue_conf/cue_bearing = what detect_front actually returned THIS frame (0 ⇒ no cue was emitted:
             // no RGB frame, <2 faces qualified, or the margin fell under FrontMinConfidence).
             << inst.ai2_belief.front_mode() << ',' << inst.ai2_belief.front_confidence() << ','
             << inst.last_front_conf << ',' << inst.last_front_bearing << ','
             << inst.ai2_belief.last_wall_resp() << ','   // mean per-point WALL responsibility (→1 ⇒ it IS a wall)
             << inst.dbg_lidar_rays << ',' << inst.dbg_lidar_raw << ',' << inst.dbg_lidar_bpearl_rays << ',' << inst.dbg_lidar_resid_m << ','
             << inst.dbg_lidar_meanz_m << ',' << inst.dbg_lidar_topz_m << ',' << inst.dbg_lidar_floorz_m << ','
             << inst.dbg_lidar_cov_ang << ','
             << inst.dbg_dyaw_points << ',' << inst.dbg_dyaw_moment << ',' << inst.dbg_dyaw_flip << ','
             << inst.dbg_obliquity_cos << ',' << inst.dbg_completeness << ','
             << inst.ai2_belief.dbg_moment_aniso() << ',' << inst.ai2_belief.dbg_moment_r_yaw() << ','   // rogue-mask diag
             << inst.ai2_belief.dbg_moment_ext_major() << ',' << inst.ai2_belief.dbg_moment_ext_minor() << ','
             << inst.ai2_belief.dbg_moment_phi() << ',' << inst.ai2_belief.dbg_moment_pts() << ','
             << inst.existence.logodds() << ',' << inst.p_exists() << ','   // p_exists = the PRODUCT; p_occ, p_cls at the end
             << inst.dbg_ex_lidar_occ << ',' << inst.dbg_ex_lidar_free << ',' << inst.dbg_ex_lidar_free_eff << ',' << inst.dbg_ex_lidar_n << ','
             << inst.dbg_ex_sil_occ << ',' << inst.dbg_ex_sil_free << ',' << inst.dbg_ex_sil_free_eff << ',' << inst.dbg_ex_sil_ndet << ','
             << inst.existence_debounce.streak << ','
             << inst.dbg_ex_edge_excess << ',' << inst.dbg_ex_edge_n << ','
             << inst.dbg_ex_depth_verdict << ',' << inst.dbg_ex_depth_bias_m << ','
             << inst.dbg_ex_depth_n << ',' << inst.dbg_ex_contour_dL << ','
             << inst.dbg_ex_pdetect << ',' << inst.dbg_ex_central << ','
             << inst.dbg_nbv_exist_nats << ',' << inst.dbg_nbv_exist_p << ','
             << inst.ai2_belief.log_volatility()(3) << ',' << inst.ai2_belief.log_volatility()(5) << ','
             << inst.ai2_belief.retention_frames()(3) << ',' << inst.ai2_belief.retention_frames()(5) << ','   // existence-removal + verification-gate diag
             << inst.roi_fill << ',' << inst.roi_fill_h << ',' << inst.roi_fill_v << ','
             << (inst.roi_valid ? 1 : 0) << ',' << (inst.detection_alive ? 1 : 0) << ','
             << inst.frames_since_detection << ','
             << inst.dbg_nbv_standoff << ',' << inst.dbg_nbv_target_x << ',' << inst.dbg_nbv_target_y << ','
             << inst.dbg_nbv_pdetect << ',' << inst.dbg_nbv_vfov << ','
             << inst.dbg_nbv_gain_raw << ',' << inst.dbg_nbv_gain_pub
             // Peripheral (ricoh-360) attention: unassigned 360 detections of this label this
             // cycle. It was computed and shown nowhere — the whole peripheral channel was
             // invisible in every agent's log, which is why 'is it producing anything?' could
             // not be answered offline for cabinet/hood, the two it exists for.
             << ',' << ricoh_dets_ << ',' << ricoh_attention_
             << ',' << inst.existence.p_exists() << ',' << inst.class_belief.p_exists();
    {
        const auto& lik = inst.ai2_belief.size_likelihood();
        const auto lsd = [&](int i)
        { return lik.info(i, i) > 0.0f ? 1.0f / std::sqrt(lik.info(i, i)) : std::numeric_limits<float>::infinity(); };
        ai2_csv_ << ',' << lik.mean(0) << ',' << lik.mean(1) << ',' << lik.mean(2)
                 << ',' << lsd(0) << ',' << lsd(1) << ',' << lsd(2) << ',' << inst.class_lambda;
    }
    {
        using B = CountableBelief;
        const auto& b  = inst.ai2_belief.latent_mean();
        const auto  sb = inst.ai2_belief.latent_std();
        ai2_csv_ << ',' << inst.dbg_lidar_only << ',' << inst.dbg_lidar_msum
                 << ',' << inst.dbg_rho_cam << ',' << inst.dbg_rho_L << ',' << inst.dbg_rho_chain
                 << ',' << inst.dbg_dphi_cam << ',' << inst.dbg_dz_cam
                 << ',' << b(B::kCam + 2) << ',' << b(B::kL + 2)
                 << ',' << sb(B::kCam + 2) << ',' << sb(B::kL + 2)
                 << ',' << inst.dbg_ray_n << ',' << inst.dbg_itr_cam << ',' << inst.dbg_itr_L
                 << ',' << b(B::kChain) << ',' << b(B::kChain + 1) << ',' << b(B::kChain + 2)
                 << ',' << sb(B::kChain) << ',' << sb(B::kChain + 1) << ',' << sb(B::kChain + 2)
                 << ',' << inst.ai2_belief.chain_lever().l.x() << ',' << inst.ai2_belief.chain_lever().l.y()
                 << ',' << inst.dbg_spose_sd(0) << ',' << inst.dbg_spose_sd(1) << ',' << inst.dbg_spose_sd(2)
                 << ',' << inst.dbg_chain_c(0) << ',' << inst.dbg_chain_c(1) << ',' << inst.dbg_chain_c(2)
                 << ',' << inst.ai2_belief.last_gn_iters() << ',' << (inst.ai2_belief.last_gn_converged() ? 1 : 0)
                 << ',' << inst.ai2_belief.last_lambda()
                 << ',' << inst.beam_log.staged << ',' << inst.beam_log.nolabel << ',' << inst.beam_log.kappa
                 << ',' << inst.beam_log.nomem_cycle << ',' << inst.beam_log.gap_rays << ',' << inst.beam_log.qsum
                 << ',' << inst.dbg_ex_lidar_dL << ',' << inst.dbg_ex_lidar_interior << ',' << inst.dbg_ex_lidar_sweep_ms
                 << ',' << std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count()
                 << '\n';
    }
    ai2_csv_.flush();
    if (cfg_.gn_trace > 0) log_gn_trace(inst);
}

// Model.ReplayDump (diagnostic; shared-engine plan rev 2, Task R1): one stream per persistent belief birth,
// etc/replay/<node>_<run>_<serial>.bin (<run> = this run's start in unix seconds, <serial> = births dumped so far), opened
// here with the seed; run_inference writes every later call that changes the belief (countable_replay.h).
void CountableFitter::open_replay(CountableInstance& inst, const CountableBeliefState& s0, const CountableBeliefParams& p,
                                  const std::optional<Eigen::Matrix2f>& birth_pos_cov)
{
    if (replay_run_ == 0)
        replay_run_ = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::error_code ec;
    std::filesystem::create_directories("etc/replay", ec);
    const std::string path = std::format("etc/replay/{}_{}_{:04d}.bin", inst.node_name, replay_run_, ++replay_serial_);
    inst.replay = rc::replay::Writer::open(path);
    if (not inst.replay)
    {
        std::print("[{}] Model.ReplayDump: cannot create {} — this belief runs without a dump\n", inst.node_name, path);
        return;
    }
    inst.replay->seed(inst.node_name, s0, p);
    if (birth_pos_cov) inst.replay->birth_pos_cov(*birth_pos_cov);
    // A write failure is logged by the writer itself (once, with errno), which then goes inert: the dump is truncated there.
    if (not inst.replay->dead()) std::print("[{}] Model.ReplayDump: writing {}\n", inst.node_name, path);
}

// Model.GnTrace (diagnostic): the last persistent update's GN steps and finite-difference check, beside the ai2 log.
// ─── The promise/delivery log (spec shared-engine G5) ─────────────────────────────────────────────────────────────────
// Wall-clock epoch ms, the clock the ai2 log's pkt_ts and the tour's gt_pose.tsv share (promise_delivery.py joins on it).
namespace {
long long wall_ms()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}
}  // namespace

bool CountableFitter::open_g5_csv(std::ofstream& out, std::string_view name, std::string_view header)
{
    if (out.is_open()) return true;
    if (cfg_.ai2_csv_path.empty() or not cfg_.lidar_measures_on_gated) return false;
    const std::filesystem::path p = std::filesystem::path(cfg_.ai2_csv_path).parent_path() / std::string(name);
    rc::diag::open_rotating(out, p.string());
    out.imbue(std::locale::classic());             // data file: a point decimal separator whatever the global locale
    if (not out.is_open()) return false;
    out << header << '\n';
    out << std::setprecision(10);
    return true;
}

// p_stand (final fix wave F7, appended LAST so positional readers keep their columns): P(stand and turn) at the offered standpoint
// from the shared standpoint oracle (K3) — the factor the step multiplies the published gain by, so soft-cell suppression can be
// read off the log.
void CountableFitter::log_offer(const CountableInstance& inst, float x, float y, float yaw, float promised_nats, float p_stand)
{
    if (not open_g5_csv(offers_csv_, "offers.csv", "t_ms,node,standpoint_x,standpoint_y,standpoint_yaw,promised_nats,p_stand")) return;
    offers_csv_ << wall_ms() << ',' << inst.node_name << ',' << x << ',' << y << ',' << yaw << ',' << promised_nats << ',' << p_stand
                << '\n';
    offers_csv_.flush();
}

std::filesystem::path CountableFitter::gain_query_request_path() const
{
    if (cfg_.ai2_csv_path.empty() or not cfg_.lidar_measures_on_gated) return {};
    return std::filesystem::path(cfg_.ai2_csv_path).parent_path() / "gain_query.txt";
}

void CountableFitter::log_gain_query(const CountableInstance& inst, long request_id, float x, float y, float yaw, float gain_nats,
                                     const std::optional<OfferCheck>& offer)
{
    if (not open_g5_csv(gain_query_csv_, "gain_query.csv",
                        "t_ms,request_id,node,update_serial,x,y,yaw,gain_nats,"
                        "offer_serial,offer_x,offer_y,offer_yaw,offer_promised_nats,offer_recomputed_nats")) return;
    gain_query_csv_ << wall_ms() << ',' << request_id << ',' << inst.node_name << ',' << inst.ai2_belief.gn_update_serial() << ','
                    << x << ',' << y << ',' << yaw << ',' << gain_nats << ',';
    if (offer)
        gain_query_csv_ << offer->serial << ',' << offer->x << ',' << offer->y << ',' << offer->yaw << ','
                        << offer->promised << ',' << offer->recomputed << '\n';
    else
        gain_query_csv_ << ",,,,,\n";
    gain_query_csv_.flush();
}

void CountableFitter::log_delivered(const CountableInstance& inst)
{
    const double d = inst.ai2_belief.last_delivered_nats();
    if (not std::isfinite(d)) return;              // the update measured nothing (predict-only): no delivery to log
    if (not open_g5_csv(delivered_csv_, "delivered.csv", "t_ms,node,delivered_nats")) return;
    delivered_csv_ << wall_ms() << ',' << inst.node_name << ',' << d << '\n';
    delivered_csv_.flush();
}

std::optional<LidarSensor> CountableFitter::lidar_sensor_now() const
{
    if (not G_ or not inner_eigen_ or helios_ring_elev_dev_deg_.empty() or not (helios_az_step_rad_ > 0.0f)) return std::nullopt;
    // room←helios: its rotation carries the device-frame ring table into the room. The mount is level up to its 180° flip
    // (ROBOT_GEOMETRY.md: body←helios = Ry(π)), so a ring's room elevation is asin(R₂₂ sin e) — the R₂₀/R₂₁ tilt terms,
    // which would make it depend on azimuth, are dropped (they vanish on this mount).
    const auto rth = rc::cached_rt(inner_eigen_, rc::room::current_room_frame(*G_), "helios", 0);
    if (not rth.has_value()) return std::nullopt;
    const double r22 = rth->linear()(2, 2);
    LidarSensor s;
    for (const float e : helios_ring_elev_dev_deg_)
        s.ring_elev_rad.push_back(std::asin(std::clamp(r22 * std::sin(double(e) * M_PI / 180.0), -1.0, 1.0)));
    s.az_step_rad          = helios_az_step_rad_;
    s.range_sigma_floor_m  = helios_range_sigma_floor_m_;
    s.range_k_rel          = helios_range_k_rel_;
    return s;
}

std::optional<rc::ai::offer::OfferLidar> CountableFitter::offer_lidar(const CountableInstance& inst) const
{
    if (not cfg_.lidar_measures_on_gated or not have_pose_now_ or not G_ or not inner_eigen_
        or helios_ring_elev_dev_deg_.empty() or not (helios_az_step_rad_ > 0.0f))
        return std::nullopt;
    auto L = lidar_channel_.offer_lidar_base(neighbours_of(inst.node_id), inst.ai2_belief.params().span());
    if (not L) return std::nullopt;
    // room←helios: its rotation carries the device-frame ring table into the room. The mount is level up to its 180° flip
    // (ROBOT_GEOMETRY.md: body←helios = Ry(π)), so a ring's room elevation is asin(R₂₂ sin e) — the R₂₀/R₂₁ tilt terms,
    // which would make it depend on azimuth, are dropped (they vanish on this mount).
    const auto rth = rc::cached_rt(inner_eigen_, rc::room::current_room_frame(*G_), "helios", 0);
    if (not rth.has_value()) return std::nullopt;
    const auto sensor = lidar_sensor_now();   // the room-frame ring table (the R22 rule lives there)
    if (not sensor.has_value()) return std::nullopt;
    L->ring_elev_rad = sensor->ring_elev_rad;
    L->azimuth_step_rad = helios_az_step_rad_;
    L->eps_px = cfg_.mask_pixel_error_rate;
    if (helios_range_max_m_ > 0.0f) L->range_max = helios_range_max_m_;
    // the Helios origin relative to the camera, in the heading frame (x right, y forward; robot forward = R(yaw)·(0, 1)), from
    // THIS cycle's room←helios translation and room_T_zed (not the last staged sweep's origin, which may be cycles old)
    const Eigen::Vector3f h = rth->translation().cast<float>();
    const Eigen::Vector2f fwd(-std::sin(robot_yaw_now_), std::cos(robot_yaw_now_)), right(fwd.y(), -fwd.x());
    const Eigen::Vector2f d = h.head<2>() - zed_xy_now_;
    L->offset = {d.dot(right), d.dot(fwd), h.z()};
    return L;
}

void CountableFitter::log_gn_trace(const CountableInstance& inst)
{
    const auto& steps = inst.ai2_belief.dbg_gn_steps();
    const auto& fd    = inst.ai2_belief.dbg_gn_fd();
    if (steps.empty() and fd.empty()) return;
    long& seen = gn_trace_serial_[inst.node_name];
    if (seen == inst.ai2_belief.gn_update_serial()) return;   // no new persistent update since the last write
    seen = inst.ai2_belief.gn_update_serial();
    const auto sibling = [&](std::string_view suffix)
    {
        std::filesystem::path p(cfg_.ai2_csv_path);
        return (p.parent_path() / (p.stem().string() + std::string(suffix))).string();
    };
    if (not gn_steps_csv_.is_open())
    {
        rc::diag::open_rotating(gn_steps_csv_, sibling("_gn_steps.csv"));
        gn_steps_csv_.imbue(std::locale::classic());
        gn_steps_csv_ << "cycle,node,gn_conv,step,lambda,rho,pred,J_before,J_after,accepted,"
                         "d_cx,d_cy,d_H,d_w,d_h,d_yaw,d0s_cx,d0s_cy,d0s_H,d0s_w,d0s_h,d0s_yaw\n";
        rc::diag::open_rotating(gn_fd_csv_, sibling("_gn_fd.csv"));
        gn_fd_csv_.imbue(std::locale::classic());
        gn_fd_csv_ << "cycle,node,gn_conv,at,channel,k,grad_an,grad_marg,grad_fd3,grad_fd4,curv_an,curv_fd\n";
    }
    const int conv = inst.ai2_belief.last_gn_converged() ? 1 : 0;
    gn_steps_csv_ << std::setprecision(10);
    for (const auto& r : steps)
    {
        gn_steps_csv_ << inst.processed_cycles << ',' << inst.node_name << ',' << conv << ',' << r.step << ',' << r.lambda
                      << ',' << r.rho << ',' << r.pred << ',' << r.J_before << ',' << r.J_after << ',' << r.accepted;
        for (int k = 0; k < 6; ++k) gn_steps_csv_ << ',' << r.d(k);
        for (int k = 0; k < 6; ++k) gn_steps_csv_ << ',' << r.d0_sigma(k);
        gn_steps_csv_ << '\n';
    }
    gn_fd_csv_ << std::setprecision(10);
    for (const auto& r : fd)
        gn_fd_csv_ << inst.processed_cycles << ',' << inst.node_name << ',' << conv << ',' << r.at << ',' << r.channel << ','
                   << r.k << ',' << r.grad_an << ',' << r.grad_marg << ',' << r.grad_fd3 << ',' << r.grad_fd4 << ','
                   << r.curv_an << ',' << r.curv_fd << '\n';
    gn_steps_csv_.flush(); gn_fd_csv_.flush();
}

// ─── Factory helpers ──────────────────────────────────────────────────────────────────────────────

// Build the CountableModel params from config (the SDF split band for candidate/residual classification).
CountableModelParams CountableFitter::make_model_params() const
{
    CountableModelParams p;
    p.headboard_h_m = cfg_.ai2_headboard_h_m;
    p.headboard_t_m = cfg_.ai2_headboard_t_m;
    p.sigma_obs = cfg_.sigma_obs;   // top/leg SDF split band for the candidate/residual classification
    return p;
}

// ─── One-shot fitter self-check: the timing model's physics + the continuous frame weight + the update gate (BB2) ─────
// Pure: builds a fitter with a LOCAL default config and a null graph (update_ego_motion is not called, so no DSR is needed) and
// sets the camera twist through set_ego_motion. fitter_self_test (ctest) runs it; the agent runs it at startup.
bool CountableFitter::self_test()
{
    bool all = true;
    CountableConfig cfg;
    CountableFitter f(nullptr, nullptr, cfg, nullptr, nullptr);
    namespace mc = rc::motion_cm;
    const float tau = mc::kZedMaskTimingStdS;
    const Eigen::Vector3f cam(0.0f, 0.0f, 0.945f);

    // (0) BASE's motion_magnitude (restored in BB2 round 4 for the default update path; BASE's self-test, verbatim): the
    //     ROBOT-TWIST term when the producer never populated motion_dotd (=0), the |motion_dotd| term when THAT dominates.
    {
        CountableInstance inst;
        inst.last_motion_dotd = 0.0f;                                  // producer gave nothing
        f.ego_lin_mps_ = 0.30f; f.ego_ang_radps_ = 0.0f;
        const float mm_lin = f.motion_magnitude(inst);                 // = ego_lin
        f.ego_lin_mps_ = 0.0f;  f.ego_ang_radps_ = 0.10f;
        const float mm_ang = f.motion_magnitude(inst);                 // = ang_lever · ego_ang
        f.ego_lin_mps_ = 0.0f;  f.ego_ang_radps_ = 0.0f; inst.last_motion_dotd = 0.50f;
        const float mm_dotd = f.motion_magnitude(inst);                // = |motion_dotd|
        const bool ok_mm = std::abs(mm_lin  - 0.30f) < 1e-4f
                       and std::abs(mm_ang  - cfg.ai2_ang_lever_m * 0.10f) < 1e-4f
                       and std::abs(mm_dotd - 0.50f) < 1e-4f;
        std::print("CountableFitter::self_test [motion_magnitude]   {}  lin={:.3f} ang={:.3f} dotd={:.3f}\n",
                   ok_mm ? "PASS" : "FAIL", mm_lin, mm_ang, mm_dotd);
        all = all and ok_mm;
    }

    // (1) The timing common-mode is the physics (countable_motion.h): still ⇒ 0 on every channel; a pure turn ω with the object
    //     ON THE OPTICAL AXIS at range Z still displaces it by τωZ (the periphery factor this replaces zeroed it); yaw is τ|ω| at
    //     any range; timing never resizes (size = the blur passed in, nothing else); a forward drive moves the centre by τ|v|.
    const Eigen::Vector3f ahead = cam + Eigen::Vector3f(0.0f, 2.0f, -0.4f);   // 2 m straight ahead (zed y = depth)
    f.set_ego_motion({}, cam);
    const auto v_still = f.motion_vars(ahead, 0.0f);
    f.set_ego_motion({Eigen::Vector3f::Zero(), 0.8f}, cam);
    const auto v_turn = f.motion_vars(ahead, 0.0f);
    f.set_ego_motion({Eigen::Vector3f(0.0f, 0.5f, 0.0f), 0.0f}, cam);
    const auto v_fwd = f.motion_vars(ahead, 3e-4f);
    const bool ok_phys = v_still.pos_x == 0.0f and v_still.pos_y == 0.0f and v_still.size == 0.0f and v_still.yaw == 0.0f
                     and std::abs(std::sqrt(v_turn.pos_x) - tau * 0.8f * 2.0f) < 1e-6f and v_turn.pos_y == 0.0f
                     and std::abs(std::sqrt(v_turn.yaw) - tau * 0.8f) < 1e-7f and v_turn.size == 0.0f
                     and std::abs(std::sqrt(v_fwd.pos_y) - tau * 0.5f) < 1e-7f and v_fwd.size == 3e-4f and v_fwd.yaw == 0.0f;
    std::print("CountableFitter::self_test [timing physics]     {}  turn-on-axis σ={:.4f} m (τωZ {:.4f}) yaw σ={:.4f} fwd σ={:.4f}\n",
               ok_phys ? "PASS" : "FAIL", std::sqrt(v_turn.pos_x), tau * 0.8f * 2.0f, std::sqrt(v_turn.yaw), std::sqrt(v_fwd.pos_y));
    all = all and ok_phys;

    // (2) BB2 frame_weight (the continuous replacement of the confirm_only / frame_admissible pair): STILL ⇒ exactly 1;
    //     MOVING ⇒ in [½, 1), falling with speed and with the lever; CONTINUOUS in the lever across where the retired 0.35 radius
    //     cut (review M-f: the old check toggled centroid_radius, which nothing reads any more — vacuous); the SAME weight when
    //     the whole scene (twist and lever) is turned about z (review N2: the per-axis form was not); truncated ⇒ 0; and the gate
    //     on the update is truncation alone, never motion.
    rc::MaskIngestor::MaskSlice sl;
    sl.trunc_frac = 0.0f; sl.motion_var = 0.0f;
    sl.centroid = ahead; sl.centroid_in_target = true;
    f.set_ego_motion({}, cam);
    const float w_still = f.frame_weight(sl);
    f.set_ego_motion({Eigen::Vector3f::Zero(), 0.9f}, cam);
    const float w_near = f.frame_weight(sl);
    sl.centroid = cam + Eigen::Vector3f(0.0f, 6.0f, -0.4f);
    const float w_far = f.frame_weight(sl);
    f.set_ego_motion({Eigen::Vector3f::Zero(), 2.0f}, cam);
    const float w_fast = f.frame_weight(sl);
    // continuity: the centroid 0.35 of the range off the optical axis (where the retired cut sat), moved by ±1e-4 m across it. The
    // weight ½(1 + s/(s + k r²)), k = τ²ω², has |dw/dr| ≤ (3√3/16)·(k/s)^½ — the maximum of its slope, at r² = s/(3k); the ½ halves
    // the 3√3/8 of s/(s + k r²) alone (re-review 2, m1) — so the step can be no larger than that slope times the 2e-4 m moved —
    // analytic, no tolerance chosen.
    const float s_w = cfg.lidar_measures_on_gated ? rc::kZedYoloBoundaryStdM * rc::kZedYoloBoundaryStdM
                                                  : cfg.ai2_common_mode_pos_std * cfg.ai2_common_mode_pos_std;   // frame_weight's s
    const float k_w = tau * tau * 2.0f * 2.0f;
    sl.centroid = cam + Eigen::Vector3f(0.35f * 6.0f - 1e-4f, 6.0f, -0.4f); const float w_below = f.frame_weight(sl);
    sl.centroid = cam + Eigen::Vector3f(0.35f * 6.0f + 1e-4f, 6.0f, -0.4f); const float w_above = f.frame_weight(sl);
    const bool continuous = std::abs(w_above - w_below) <= (3.0f * std::sqrt(3.0f) / 16.0f) * std::sqrt(k_w / s_w) * 2e-4f
                            and std::abs(w_above - w_below) > 0.0f;
    // rotation invariance: twist and lever turned by 45° about z
    const float c45 = std::sqrt(0.5f);
    f.set_ego_motion({Eigen::Vector3f(0.3f, 0.4f, 0.0f), 0.6f}, cam);
    sl.centroid = cam + Eigen::Vector3f(1.0f, 2.0f, -0.4f); const float w_rot0 = f.frame_weight(sl);
    f.set_ego_motion({Eigen::Vector3f(c45 * (0.3f - 0.4f), c45 * (0.3f + 0.4f), 0.0f), 0.6f}, cam);
    sl.centroid = cam + Eigen::Vector3f(c45 * (1.0f - 2.0f), c45 * (1.0f + 2.0f), -0.4f); const float w_rot45 = f.frame_weight(sl);
    const bool invariant = std::abs(w_rot45 - w_rot0) <= 8.0f * std::numeric_limits<float>::epsilon();
    f.set_ego_motion({Eigen::Vector3f::Zero(), 2.0f}, cam);
    sl.trunc_frac = 1.0f;
    const float w_trunc = f.frame_weight(sl);            // GF1: a clipped mask births exactly as an unclipped one at its motion
    sl.trunc_frac = 0.0f;
    const float w_untrunc = f.frame_weight(sl);
    const bool no_trunc_zero = w_trunc == w_untrunc and w_trunc > 0.0f;
    // GF1: no update gate at all — a fast, far off-centre frame has MORE motion variance than a still, centred one (not no update)
    CountableInstance gi;
    gi.last_trunc_frac = 0.0f; gi.last_centroid_radius = 0.8f; gi.last_motion_dotd = 2.0f;   // fast, far off-centre, untruncated
    CountableInstance gc = gi; gc.last_centroid_radius = 0.0f; gc.last_motion_dotd = 0.0f;
    f.set_ego_motion({Eigen::Vector3f::Zero(), 0.0f}, cam);
    const auto ev_still = f.ego_motion_variances(gc);
    f.set_ego_motion({Eigen::Vector3f(0.5f, 0.0f, 0.0f), 0.0f}, cam);
    const auto ev_move = f.ego_motion_variances(gi);
    const bool moving_inflates = ev_still.pos_x == 0.0f and ev_move.pos_x > 0.0f and ev_move.size > 0.0f and ev_move.yaw > 0.0f;
    const bool ok_co = w_still == 1.0f and w_near < 1.0f and w_near > w_far and w_far > w_fast and w_fast >= 0.5f
                   and continuous and invariant and no_trunc_zero and moving_inflates
                   and CountableFitter::top_censor(0.0f) == 0.0f and CountableFitter::top_censor(0.02f) == 1.0f;
    const bool moving_updates = moving_inflates, centred_updates = true, trunc_gated = no_trunc_zero;
    std::print("CountableFitter::self_test [frame_weight+no gate]  {}  still={:.3f} near={:.3f} far={:.3f} fast={:.3f} trunc={:.3f} "
               "continuous={} (Δw {:.2e}) rot-invariant={} ({:.6f}/{:.6f}) moving-inflates={} centred-updates={} trunc-births={}\n",
               ok_co ? "PASS" : "FAIL", w_still, w_near, w_far, w_fast, w_trunc, continuous, w_above - w_below, invariant, w_rot0,
               w_rot45, moving_updates, centred_updates, trunc_gated);
    all = all and ok_co;

    // (2b) What stage_persistent hands the engine while MOVING, per path (BB2 round 4, re-review 3 I-1).
    //      DEFAULT: BASE — the LiDAR's fresh block IS the camera's (the MotionCm variances), so the LiDAR-only update a gated
    //      moving frame becomes is as nearly inert as in BASE; no run share, no cross term.
    //      FLAGGED: I-D, the LiDAR's fresh block is 0 (its timing unmeasured; the ZED mask timing is the wrong sensor's) while the
    //      camera's carries the jitter; I-C, the camera lag's run share goes to run_cam, isotropic on the centre.
    {
        const Eigen::Vector3f obj = cam + Eigen::Vector3f(0.5f, 2.0f, -0.4f);
        // default: BASE's variances, as run_inference computes them for a fast, off-centre frame
        f.set_ego_motion({Eigen::Vector3f(0.4f, 0.1f, 0.0f), 0.9f}, cam);
        CountableInstance di; di.last_motion_dotd = 0.3f; di.last_centroid_radius = 0.6f;
        const float mag = f.motion_magnitude(di), per = f.periphery_penalty(di);
        LatentView dv;
        dv.mot_pos_var_xx = dv.mot_pos_var_yy = std::pow(cfg.motion_cm_pos_gain * mag, 2.0f) * per;
        dv.mot_size_var = std::pow(cfg.motion_cm_size_gain * mag, 2.0f) * per;
        dv.mot_yaw_var  = std::pow(cfg.motion_cm_yaw_gain * mag, 2.0f) * per;
        const LatentInputs dli = persistent_latent_inputs({0.03f, 0.02f, 0.03f}, dv);
        CountableInstance dsi;
        CountableFrame dsf;
        f.stage_persistent(dsi, dsf, dli);
        const bool base_ok = dsf.fresh_L == dli.fresh and dsf.fresh_cam == dli.fresh and dsf.fresh_cam[0] > 0.0f
                         and dsf.fresh_cam_xy == 0.0f and std::ranges::all_of(dsf.run_cam, [](float x) { return x == 0.0f; });
        // flagged: the timing model
        CountableConfig cfg_f = cfg;
        cfg_f.bb2_continuous_update = true;
        CountableFitter ff(nullptr, nullptr, cfg_f, nullptr, nullptr);
        ff.set_ego_motion({Eigen::Vector3f(0.4f, 0.1f, 0.0f), 0.9f}, cam);
        const auto mv = ff.motion_vars(obj, 0.0f, mc::kZedMaskJitterS);
        const auto rv = ff.run_vars(obj);
        LatentView lv;
        lv.mot_pos_var_xx = mv.pos_x; lv.mot_pos_var_yy = mv.pos_y; lv.mot_pos_cov_xy = mv.pos_xy;
        lv.mot_size_var = mv.size; lv.mot_yaw_var = mv.yaw; lv.run_pos_var = rv.pos; lv.run_yaw_var = rv.yaw;
        const LatentInputs li = persistent_latent_inputs({0.03f, 0.02f, 0.03f}, lv);
        CountableInstance si;
        CountableFrame sf;
        ff.stage_persistent(si, sf, li);
        const bool lidar_zero = std::ranges::all_of(sf.fresh_L, [](float x) { return x == 0.0f; });
        const bool cam_moving = sf.fresh_cam[0] + sf.fresh_cam[1] > 0.0f and sf.fresh_cam == li.fresh;
        const bool run_ok = sf.run_cam == li.run_cam and sf.run_cam[0] > 0.0f and sf.run_cam[0] == sf.run_cam[1]
                        and sf.run_cam[5] > 0.0f and sf.run_cam[2] == 0.0f;
        const bool ok_ch = base_ok and lidar_zero and cam_moving and run_ok;
        std::print("CountableFitter::self_test [channels moving]   {}  default: fresh_L = fresh (BASE)={} | flagged: fresh_L zero={} "
                   "fresh_cam moving={} run_cam=({:.3g}, {:.3g}, yaw {:.3g})\n",
                   ok_ch ? "PASS" : "FAIL", base_ok, lidar_zero, cam_moving, sf.run_cam[0], sf.run_cam[1], sf.run_cam[5]);
        all = all and ok_ch;
    }

    // (3) The truncation gate's EFFECT: gated ⇒ predict-only ⇒ the geometry MEAN is HELD, whereas a still frame's
    //     update MOVES it toward the cloud. This is exactly run_inference's branch: if (gate) predict(); else update().
    CountableBeliefParams P;
    const CountableBeliefState s0{0.0f, 0.0f, 1.70f, 0.60f, 0.60f, 0.0f};
    std::mt19937 rng(777); std::normal_distribution<float> nz(0.0f, 0.01f);
    CountableFrame fr;                                          // a box cloud offset from the seed by (0.15,-0.10)
    for (int i = 0; i < 1200; ++i)
    {
        const int fc = i & 3; const float u = (i % 60) / 60.0f - 0.5f, z = (i % 100) / 100.0f * 1.7f;
        float lx, ly;
        if      (fc == 0) { lx =  0.30f; ly = u * 0.60f; }
        else if (fc == 1) { lx = -0.30f; ly = u * 0.60f; }
        else if (fc == 2) { ly =  0.30f; lx = u * 0.60f; }
        else              { ly = -0.30f; lx = u * 0.60f; }
        fr.points.push_back({0.15f + lx + nz(rng), -0.10f + ly + nz(rng), z + nz(rng)});
    }
    fr.R.assign(fr.points.size(), P.sigma_base_m * P.sigma_base_m);
    CountableBelief bpred(s0, P);
    bpred.predict();                                              // gated (truncated) branch → mean unchanged
    const auto mp = bpred.state();
    const float d_pred = std::hypot(mp.cx - s0.cx, mp.cy - s0.cy);
    CountableBelief bupd(s0, P);
    for (int it = 0; it < 12; ++it) bupd.update(fr);              // still branch → mean tracks the cloud
    const auto mu = bupd.state();
    const float d_upd = std::hypot(mu.cx - s0.cx, mu.cy - s0.cy);
    const bool ok_branch = d_pred < 1e-4f and d_upd > 0.05f;
    std::print("CountableFitter::self_test [gated hold]         {}  |dPredict|={:.4f} |dUpdate|={:.4f}\n",
               ok_branch ? "PASS" : "FAIL", d_pred, d_upd);
    all = all and ok_branch;

    // (4) Depth observability, the assumption the cold-start snap rests on: a footprint moment from ONE
    //     viewpoint CANNOT resolve depth. One camera pose sees a single vertical face, whose footprint
    //     projects to a line, so ext_minor measures mask noise (~0.03) and stays under the band — which is why
    //     run_inference does h = (ext_minor > depth_obs_band) ? ext_minor : prior and lands on the prior.
    //     The union of two perpendicular faces is what it would take to clear the band. This is also why the
    //     probation burst is NOT unioned in: it never contains a second face at BirthFrames=8, so anything
    //     that clears the band there is pose-error blur, not depth (see the ★ note in run_inference).
    {
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> U01(0.0f, 1.0f);
        std::normal_distribution<float> jitter(0.0f, 0.01f);            // mask/de-projection noise
        const float H_gt = 1.85f, W_gt = 0.70f, D_gt = 0.60f, yaw_gt = 0.40f;
        const float cg = std::cos(yaw_gt), sg = std::sin(yaw_gt);
        const auto to_room = [&](float lx, float ly, float z) -> Eigen::Vector3f
        { return {0.20f + cg * lx - sg * ly, -0.30f + sg * lx + cg * ly, z}; };
        // The +y face: a line in footprint, spanning the WIDTH only.
        std::vector<Eigen::Vector3f> face_y, face_x;
        for (int i = 0; i < 600; ++i)
            face_y.push_back(to_room((U01(rng) - 0.5f) * W_gt + jitter(rng),
                                     0.5f * D_gt + jitter(rng), U01(rng) * H_gt));
        // The +x face: perpendicular, spanning the DEPTH — only a second viewpoint ever sees this.
        for (int i = 0; i < 600; ++i)
            face_x.push_back(to_room(0.5f * W_gt + jitter(rng),
                                     (U01(rng) - 0.5f) * D_gt + jitter(rng), U01(rng) * H_gt));

        const float z_lo = 0.03f, z_hi = H_gt + 0.03f;
        const auto m_single = CountableBelief::footprint_moment(face_y, z_lo, z_hi);
        std::vector<Eigen::Vector3f> both = face_y;
        both.insert(both.end(), face_x.begin(), face_x.end());
        const auto m_union = CountableBelief::footprint_moment(both, z_lo, z_hi);

        const float band = cfg.ai2_depth_obs_band_m;
        const bool ok_depth = m_single.ok and m_union.ok
                          and m_single.ext_minor < band       // one face   → depth UNRESOLVED, h stays at prior
                          and m_union.ext_minor  > band       // two faces  → only then is depth observable
                          and std::abs(m_union.ext_major - m_single.ext_major) < 0.30f;  // width must AGREE:
                          // a true second face lifts only the minor axis. Blur stretches BOTH — that is how
                          // the live burst gave itself away (ext_major 0.669 -> 0.915 while claiming depth).
        std::print("CountableFitter::self_test [depth observ.]     {}  ext_minor: single={:.3f} union={:.3f}"
                   "  (band={:.3f})  ext_major: single={:.3f} union={:.3f}\n",
                   ok_depth ? "PASS" : "FAIL", m_single.ext_minor, m_union.ext_minor, band,
                   m_single.ext_major, m_union.ext_major);
        all = all and ok_depth;
    }

    return all;
}

}  // namespace rc

namespace rc {
// K2b (the legacy chair's ChairFitter::ghost_p_vis on this binary's silhouette): a prior-sized box of this class at xy, yaw 0
// (the remembered spot carries no yaw; the silhouette's fill and frustum barely depend on it at the prior's near-square
// footprint), projected exactly as a live instance's silhouette is. P(detect) from the shared detector envelope over the
// projected fill and the in-view fraction (frustum + YOLO occluders + room walls), times the central fraction — the same
// p_detect the existence channel weighs a live instance's absence by. Not in view ⇒ 0 (the ghost HOLDs).
float CountableFitter::ghost_p_vis(const Eigen::Vector2f& xy)
{
    CountableBeliefParams p;
    p.set_span(cfg_.birth_span());   // a hypothetical prior-sized box: the class's birth span
    p.prior_footprint_m = cfg_.ai2_prior_footprint_m;
    p.prior_depth_m     = cfg_.ai2_prior_depth_m;
    p.prior_height_m    = cfg_.ai2_prior_height_m;
    const float depth = cfg_.ai2_prior_depth_m > 0.0f ? cfg_.ai2_prior_depth_m : cfg_.ai2_prior_footprint_m;
    CountableInstance g;
    g.ai2_belief = CountableBelief(CountableBeliefState{xy.x(), xy.y(), cfg_.ai2_prior_height_m, cfg_.ai2_prior_footprint_m, depth, 0.0f}, p);
    g.ai2_initialized = true;
    const auto sil = projection_->compute_silhouette_existence(g);
    if (sil.n_total <= 0) return 0.0f;
    return rc::detect::p_detect(sil.fill, sil.in_fov_frac(), rc::detect::DetectorEnvelope{cfg_.detect_min_fill, cfg_.detect_max_fill, cfg_.detect_soft})
         * sil.central_frac();   // both factors are probabilities in [0, 1]
}
}  // namespace rc
