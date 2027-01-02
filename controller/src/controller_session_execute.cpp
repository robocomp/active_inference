// controller execution: the plan execution loop, speed limits, base kinematics, live tracking metrics, and stall detection.
#include "controller_session.h"
#include "local_policy/contact.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <format>
#include <limits>
#include <locale>
#include <print>

namespace
{
// Short CSV tag for the obstacle layer that owns a polygon.
const char *obstacle_kind_tag(ControllerObstacleKind kind)
{
    switch (kind)
    {
        case ControllerObstacleKind::Object:        return "object";    // a concept agent's box
        case ControllerObstacleKind::Obstacle:      return "obstacle";  // a graph "obstacle" node
        case ControllerObstacleKind::Temporary:     return "temp";      // controller-born (LiDAR or escape disc)
        case ControllerObstacleKind::GridOccupancy: return "grid";      // residual_concept occupancy hull
    }
    return "?";
}
}   // namespace
std::optional<float> ControllerSession::clearance_speed_limit(const DrivenCurve &curve,
                                                              const ControllerRobotPose &robot_pose,
                                                              const rc::TrajectoryController &path_controller) const
{
    if (not curve.valid() or params_ == nullptr or not path_controller.is_active()) return std::nullopt;
    const rc::RouteSpline &sp = *curve.spline;
    if (not sp.valid() or sp.spacing() <= 1e-4f or sp.length() <= 0.f) return std::nullopt;
    const float v_cap = params_->max_adv_speed_mps;
    // The braking model the tracker's own end-of-route taper uses, never more than the base delivers
    // (the start-up [policy] report already flags cbf_max_decel 3.0 against a capability of 1.0).
    float a_dec = std::max(0.05f, path_controller.params.cbf_max_decel);
    if (base_capability_.max_linear_decel_mps2.has_value())
        a_dec = std::min(a_dec, std::max(0.05f, *base_capability_.max_linear_decel_mps2));
    // Worst-case reach: the field carries no bearing, and the planner's exact-footprint certificate is
    // about the ROUTE it drew, not about what the LiDAR sees beside it now.
    const float support = path_controller.body_extent_max();
    // Where the robot is along the curve: the mission tracks it; a plan is projected FORWARD-ONLY from
    // the last known progress, for the same reason the follower and the band do.
    const float s_now = sp.project(robot_pose.pos, plan_progress_s_, 3.0f);
    const float horizon = v_cap * v_cap / (2.f * a_dec) + support;
    const Eigen::Affine2f pose = robot_pose.as_transform();
    const Eigen::Matrix2f Rt = pose.linear().transpose();
    const Eigen::Vector2f t = pose.translation();
    float v = v_cap;
    for (float ds = 0.f; ds <= horizon; ds += sp.spacing())
    {
        const float s = s_now + ds;
        const Eigen::Vector2f r = Rt * (sp.position_at(std::min(s, sp.length())) - t);
        const float c = path_controller.clearance_at(r.x(), r.y());
        // Arc length left before the body can touch: along the route to this sample, plus the sample's
        // own slack. Negative slack means the route is already inside something at that sample, and
        // the stopping distance is shortened by exactly that much.
        const float d_stop = std::max(0.f, ds + (c - support));
        v = std::min(v, std::sqrt(2.f * a_dec * d_stop));
        if (s >= sp.length()) break;
    }
    return v;
}
// The body's circumscribed radius (bare hull, no safety margin): preference distances are from the outline, not the centre.
float ControllerSession::motion_body_radius() const
{
    rc::RobotFootprint bare = approach_body_;
    bare.set_safety_margin(0.f);
    return bare.circumscribed_radius();
}
// The speed ceiling the motion preferences put on the tracker: v* = preferred_speed(v_pref) (the minimiser of the speed cost against the
// progress credit), and, along a driven curve, the slow_near profile at the robot's arc length (position_speed_profile: the braking pass
// starts the slowdown before the object). nullopt when no preference applies.
std::optional<float> ControllerSession::motion_speed_limit(const DrivenCurve &curve, const ControllerRobotPose &robot_pose,
                                                           const rc::TrajectoryController &path_controller) const
{
    if (params_ == nullptr) return std::nullopt;
    const float v_machine = params_->max_adv_speed_mps;
    const float br = motion_body_radius();
    std::optional<float> lim;
    if (motion_prefs_.v_pref) lim = rc::pref::preferred_speed(*motion_prefs_.v_pref, motion_prefs_.v_level, v_machine);
    if (not motion_slow_.empty())
    {
        float v = rc::policy::slow_near_limit_at(motion_slow_, robot_pose.pos, v_machine, br);   // at the robot, whatever drives it
        if (curve.valid() and path_controller.is_active())
        {
            const rc::RouteSpline &sp = *curve.spline;
            if (sp.valid() and sp.spacing() > 1e-4f and sp.length() > 0.f)
            {
                float a_dec = std::max(0.05f, path_controller.params.cbf_max_decel);
                if (base_capability_.max_linear_decel_mps2.has_value()) a_dec = std::min(a_dec, std::max(0.05f, *base_capability_.max_linear_decel_mps2));
                const auto prof = rc::position_speed_profile(sp, v_machine, a_dec,
                    [this, v_machine, br](const Eigen::Vector2f &q) { return rc::policy::slow_near_limit_at(motion_slow_, q, v_machine, br); });
                if (not prof.empty())
                {
                    const float step = std::max(0.02f, sp.spacing());
                    const float s_now = sp.project(robot_pose.pos, plan_progress_s_, 3.0f);
                    const std::size_t i = std::min(prof.size() - 1, static_cast<std::size_t>(std::max(0.f, std::round(s_now / step))));
                    v = std::min(v, prof[i]);
                }
            }
        }
        lim = lim.has_value() ? std::min(*lim, v) : v;
    }
    return lim;
}
void ControllerSession::execute_plan(const ControllerRobotPose &robot_pose,
                                     rc::TrajectoryController &path_controller,
                                     ControllerObstacleTracker &obstacle_tracker,
                                     ControllerMotionCommander &motion_commander,
                                     ControllerDisplay &display,
                                     rc::AffordanceManager &affordance_manager,
                                     const TimeSource &time_source)
{
    log_focus(robot_pose, obstacle_tracker, path_controller);   // shadow log only: reads, never writes control state
    report_unreachable_if_no_route(affordance_manager, time_source);
    // Stop the follower and drop the plan when a standpoint is handed back so the robot does not keep
    // driving along the withdrawn route.
    if (route_dropped_)
    {
        route_dropped_ = false;
        path_controller.stop();
        motion_commander.stop_robot();
        current_plan_.reset();
        plan_spline_valid_ = false;
    }
    // Unmodelled obstacles are residual_concept's: they arrive through the graph (read_obstacle_polygons). The controller
    // creates none of its own.

    // Refresh and push affordance_view_ and the orient overlay before any early return (policy-owned
    // or no-plan states). A zeroed ControlOutput omits navigation fields when no curve is tracked while
    // keeping the active affordance identity visible on the panel.
    const auto refresh_view_only = [&]
    {
        const rc::TrajectoryController::ControlOutput idle{};
        update_affordance_view(robot_pose, idle, motion_commander.output_enabled(),
                               path_controller.params.align_yaw_tol_rad, overlay_now_ms_);
        affordance_view_.dwell_left_s = dwell_left_s(overlay_now_ms_);
        affordance_view_.dwell_mask_hits = dwell_mask_hits_;
        affordance_view_.suppressed = suppressed_affordance_;
        display.set_affordance_execution(affordance_view_);
        display.set_orient_overlay(robot_pose.pos.x(), robot_pose.pos.y(), orient_overlay_yaw_,
                                   robot_pose.theta, orient_overlay_visible_);
    };

    // ── THE LOCAL POLICY IS ASKED FIRST, every cycle. It owns the cycle (returns false) for a cross, a door route, a lock-on,
    //    an orient, a mission tour, an episode and a WAIT; for a HYBRID plain PLACE with a fitted route it returns true and
    //    the spline chain's tracker path below runs (band, clearance ceiling, tracker, live-returns net, stall judge).
    {
        // Returns true when hybrid mode delegates a plain Place to the spline chain below.
        const bool chain_drives = drive_with_policy(robot_pose, path_controller, obstacle_tracker, motion_commander, display,
                                                    affordance_manager, time_source);
        if (not chain_drives)
        {
            if (chain_wait_)
                note_mode("wait", [&]{ return std::format("no route on map + {} marks, one on the map alone", chain_marks_.marks.size()); });
            else if (chain_ep_.active)
                note_mode("policy", [&]{ return std::format("episode: {}", chain_ep_.why); });
            else if (drive_mode_ != "recover" or current_plan_.has_value())   // a re-plan in progress stays "recover" until a plan exists
                note_mode("policy", [&]{ return chain_hybrid_on() and chain_hybrid_place_ ? std::string("no fitted chain route for this goal yet")
                                                                                         : std::string("this goal is the policy's (cross / door route / lock-on / orient / tour)"); });
            refresh_view_only();
            return;
        }
        note_mode("spline", [&]{ return std::format("a fitted route of {:.2f} m, the chain's window passes", plan_spline_.length()); });
    }


    if (!current_plan_.has_value())
    {
        // During a chain wait, keep observing marks so a clearing ends the wait.
        if (chain_wait_) chain_observe(rc::policy::to_policy_pose(robot_pose), obstacle_tracker);
        display.clear_robot_trajectory();
        clear_tracking_state();
        path_controller.stop();
        note_no_command(); motion_commander.stop_robot();
        refresh_view_only();
        return;
    }

    // Pass the true room boundary (minus active door passages); body extent is applied per pose and
    // bearing in the obstacle terms rather than by shrinking the room polygon.
    if (room_polygon_.size() >= 3)
        path_controller.set_room_boundary(room_polygon_, door_passages_);   // minus the doorway being crossed

    // LOCAL ELASTIC BAND: let the route absorb what the live field says, before the follower measures
    // itself against it. Runs on the ESDF built by the PREVIOUS compute — one cycle old, which is the
    // same age as everything else here and self-guarding on cycle 1, where the field is empty and every
    // query returns esdf_unknown_distance ⇒ no deficit ⇒ no force ⇒ the polygon does not move.
    step_route_band(driven_curve(), robot_pose, path_controller);

    // ── SESSION ODOMETER ────────────────────────────────────────────────────────────────────────
    // Metres actually driven since the agent started — every mission, target and affordance, not per
    // run. MissionRunner integrates the same quantity but only while a mission is RUNNING, so nothing
    // counted a click target or the drive back to a start point.
    // The step is rejected when it implies a speed the base cannot produce: a localization jump is not
    // travel, and one 2 m re-anchor would silently add 2 m to the odometer. The bound is the machine's
    // own envelope, not a tuned number.
    {
        if (session_start_ms_ == 0) session_start_ms_ = overlay_now_ms_;
        const Eigen::Vector2f &pos = robot_pose.pos;
        if (odo_last_pos_.has_value() and overlay_now_ms_ > odo_last_ms_)
        {
            const float step = (pos - *odo_last_pos_).norm();
            const float dt = static_cast<float>(overlay_now_ms_ - odo_last_ms_) * 1e-3f;
            if (step <= (params_ ? params_->max_adv_speed_mps : 0.7f) * dt * 2.f)
                session_distance_m_ += step;
        }
        odo_last_pos_ = pos;
        odo_last_ms_ = overlay_now_ms_;
    }

    // Clearance speed limit for every driven curve. set_speed_limit keeps a 0.05 m/s floor so a blocked
    // approach still opens a stall window (0 m/s would never trigger a wedge verdict).
    std::optional<float> v_limit = clearance_speed_limit(driven_curve(), robot_pose,
                                                         path_controller);
    // Motion preferences: cap tracker speed and turn rate to the preferred limits so tracker and policy agree.
    if (const auto vp = motion_speed_limit(driven_curve(), robot_pose, path_controller); vp.has_value())
        v_limit = v_limit.has_value() ? std::min(*v_limit, *vp) : *vp;
    path_controller.set_speed_limit(v_limit);
    if (params_ != nullptr)
    {
        const float w_cfg = params_->max_rot_speed_rps;
        path_controller.params.max_rot = motion_prefs_.w_pref ? rc::pref::preferred_speed(*motion_prefs_.w_pref, motion_prefs_.w_level, w_cfg) : w_cfg;
        const std::string line = std::format("v* {} w* {:.2f}", motion_prefs_.v_pref ? std::format("{:.2f}", rc::pref::preferred_speed(*motion_prefs_.v_pref, motion_prefs_.v_level, params_->max_adv_speed_mps)) : std::string("-"),
                                             path_controller.params.max_rot);
        if (line != motion_tracker_logged_ and (motion_prefs_.v_pref or motion_prefs_.w_pref or not motion_tracker_logged_.empty()))
        {
            motion_tracker_logged_ = line;
            std::println("[motion-pref] tracker {}", line);
        }
    }

    // Per-cycle plan/track log (plan_track.csv): room-frame robot pose, target, plan length and ends,
    // forward-only arc length, cross-track (+ = robot left of curve), heading error against tangent,
    // follower state, and clearance speed limit (-1 = none).
    {
        if (not plan_track_csv_.is_open())
        {
            plan_track_csv_.open("plan_track.csv", std::ios::out | std::ios::trunc);
            plan_track_csv_.imbue(std::locale::classic());
            if (plan_track_csv_.is_open())
                plan_track_csv_ << "t_ms,rob_x,rob_y,rob_th,tgt_x,tgt_y,has_target,plan_valid,plan_len,"
                                   "plan_x0,plan_y0,plan_x1,plan_y1,progress_s,proj_s,cross_m,head_err_rad,"
                                   "d_target,path_active,v_limit\n";
        }
        if (plan_track_csv_.is_open())
        {
            const Eigen::Affine2f T = robot_pose.as_transform();
            const Eigen::Vector2f p = T.translation();
            const float th = std::atan2(T.linear()(1, 0), T.linear()(0, 0));
            const bool has_t = last_target_info_.has_value();
            const Eigen::Vector2f tg = has_t ? last_target_info_->room_pos : Eigen::Vector2f::Zero();
            const bool pv = plan_spline_.valid();
            const float L = pv ? plan_spline_.length() : 0.f;
            Eigen::Vector2f a = Eigen::Vector2f::Zero(), b = Eigen::Vector2f::Zero();
            float s = -1.f, cross = 0.f, herr = 0.f;
            if (pv)
            {
                a = plan_spline_.position_at(0.f); b = plan_spline_.position_at(L);
                s = plan_spline_.project(p, plan_progress_s_, 3.0f);
                const Eigen::Vector2f q = plan_spline_.position_at(s);
                const float hd = plan_spline_.heading_at(s);
                const Eigen::Vector2f tan(std::cos(hd), std::sin(hd));
                const Eigen::Vector2f d = p - q;
                cross = tan.x() * d.y() - tan.y() * d.x();
                herr = std::remainder(th - hd, 2.f * static_cast<float>(M_PI));
            }
            plan_track_csv_ << static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::system_clock::now().time_since_epoch()).count()) << ','
                            << p.x() << ',' << p.y() << ',' << th << ',' << tg.x() << ',' << tg.y() << ','
                            << (has_t ? 1 : 0) << ',' << (pv ? 1 : 0) << ',' << L << ','
                            << a.x() << ',' << a.y() << ',' << b.x() << ',' << b.y() << ','
                            << plan_progress_s_ << ',' << s << ',' << cross << ',' << herr << ','
                            << (has_t ? (tg - p).norm() : -1.f) << ',' << (path_controller.is_active() ? 1 : 0) << ','
                            << v_limit.value_or(-1.f) << '\n';
            plan_track_csv_.flush();
        }
    }

    // ★THE ONE CONSUMER THAT GETS THE FRESH POSE. compute() serves the control law AND expresses the
    // room-frame cloud in the robot frame for the ESDF, and BOTH want "where the robot is now": the
    // cloud is a map registered at its own per-plane stamps, so bringing it into the robot frame with a
    // stale pose displaces every obstacle by the robot's motion since the scan — pushing them behind
    // where they really are relative to the body, which is the unsafe direction. So the freshest pose is
    // the right argument for the whole call, not merely tolerable for half of it.
    // Everything else in this function keeps `robot_pose`, the scan-aligned one.
    const auto &control_pose = tracker_pose_.has_value() ? *tracker_pose_ : robot_pose;
    // At afford_room within arrival distance, set terminal facing to the held room-look gaze step (nullopt = no facing).
    if (last_target_info_.has_value() and is_room_place(*last_target_info_))
        path_controller.set_goal_facing_yaw(room_look_for(*last_target_info_, control_pose.pos, path_controller.goal_threshold(),
                                                          path_controller.params.align_yaw_tol_rad));
    const auto control_output = path_controller.compute(control_pose.as_transform());
    // Chain monitors: Replan drops the plan for a map+marks replan next cycle without stopping the base
    // this cycle; Episode holds the base so drive_with_policy starts a policy episode next cycle.
    if (const auto act = step_chain_monitor(robot_pose, control_output, obstacle_tracker, path_controller); act == ChainAction::Replan)
    {
        current_plan_.reset();
        plan_spline_valid_ = false;
        std::println("[chain] re-plan on map + {} marks (plan-first)", chain_marks_.marks.size());
        note_mode("recover", [&]{ return std::format("plan-first: the window ahead fails on unmapped returns, re-plan on map + {} marks", chain_marks_.marks.size()); });
    }
    else if (act == ChainAction::Episode)
    {
        note_why(rc::why::Cause::PolicyHold, std::format("hand-off to the policy ({})", chain_ep_request_ ? chain_ep_request_ : "?"));
        note_no_command(); motion_commander.stop_robot();
        refresh_view_only();
        return;
    }
    // Surface what the ARRIVAL test is waiting on, every cycle, before any of the branches below can return
    // early — otherwise the readout would freeze exactly in the states worth watching (aligning, blocked).
    // The affordance program, rebuilt from state that already exists. Runs EVERY cycle an affordance is
    // live, not only while the window is open: these runs last seconds, and a view you must open in time
    // to catch a failure is one that never catches it.
    update_affordance_view(robot_pose, control_output, motion_commander.output_enabled(),
                           path_controller.params.align_yaw_tol_rad, overlay_now_ms_);
    // What the camera/masks view should highlight. During the DWELL the affordance is already retired,
    // so it is the object of the one that just finished — which is the whole point of dwelling: the
    // acquisition being inspected belongs to an action that has ended.
    attention_object_ = affordance_view_.active ? affordance_view_.object
                      : (overlay_now_ms_ < affordance_dwell_until_ms_ ? dwell_object_ : std::string{});
    attention_standpoint_ = attention_object_.empty() ? std::nullopt : current_standpoint();
    affordance_view_.dwell_left_s = dwell_left_s(overlay_now_ms_);
    affordance_view_.dwell_mask_hits = dwell_mask_hits_;
    affordance_view_.suppressed = suppressed_affordance_;
    display.set_affordance_execution(affordance_view_);
    display.set_orient_overlay(robot_pose.pos.x(), robot_pose.pos.y(), orient_overlay_yaw_,
                               robot_pose.theta, orient_overlay_visible_);
    display.set_session_totals(session_distance_m_, session_elapsed_s());
    display.set_goal_distance(control_output.dist_to_goal, control_output.goal_yaw_err_rad,
                              control_output.aligning);
    last_display_wp_index_ = std::max(0, control_output.current_wp_index);

    // Mission instrumentation. Sampled from the SAME control output the robot is about to execute, so the
    // metrics describe what happened rather than what was planned. The clearance recorded is the gap between
    // the BODY and the nearest obstacle — the ESDF measures from the rotation centre, and reporting that
    // would flatter every run by one body radius.
    // The L-adaptation panel's objective, on the SAME gate as the CSV below and for the same reason:
    // the deviation a click target or an affordance is driving with is the deviation L is adapted on.
    sample_live_tracking(path_controller.is_active(), robot_pose, control_output.cross_track_m,
                         control_output.rot, overlay_now_ms_);
    // Log one diagnostics row per cycle while path_controller.is_active() (mission, affordance, or click target).
    if (path_controller.is_active())
    {
        // Signed curvature at the robot's own projection on the route. -999 marks "no continuous
        // route" rather than 0, which is a real curvature (a straight) — an absent value and a
        // meaningful one must not share an encoding.
        // ★Same quantity the mission sampler already derives below (ref_kappa); computed here rather
        // than hoisted because that block sits inside a different guard. If these ever disagree, one of
        // them is wrong — they read the same spline at the same arc length.
        const float kappa_here = -999.f;   // a mission route's curvature; there is none on the tracker any more (column kept)
        // Localisation sigma (one cycle old, since apply_uncertainty_speed_limit runs later in this function).
        const auto ud = motion_commander.last_uncertainty_diag();
        // Tracker's own arc length (-1 if unavailable), distinct from profile.csv's route_s_m.
        const float track_s = path_controller.tracker_arc_length().value_or(-1.f);
        log_approach_diagnostics(overlay_now_ms_, control_output, robot_pose, path_controller);
        log_tracker_diagnostics(overlay_now_ms_, control_output, control_output.adv, base_speed_lin_,
                             kappa_here, track_s, room_vel_.omega, ud.xy_std_m, ud.theta_std_rad, robot_pose,
                             motion_commander.last_output_rate_stats(),
                             world_model_pose_stamp_age_ms_);
        // Track rotation-command sign with the same 0.05 rad/s deadband as TrajectoryStats::rot_reversals.
        // Any future diagnostic capture should select minimum-clearance cycles rather than open floor.
        constexpr float kRotDeadband = 0.05f;
        const int rot_sign = control_output.rot > kRotDeadband ? 1
                           : (control_output.rot < -kRotDeadband ? -1 : 0);
        if (rot_sign != 0)
            prev_cmd_rot_sign_ = rot_sign;
    }

    if (mission_.running())
    {
        const float esdf_here = path_controller.clearance_at(0.f, 0.f);
        // Subtract directional body_extent_here() (not circumscribed radius) for the true body-to-obstacle gap.
        const float body_clearance = esdf_here - path_controller.body_extent_here();
        // Track closest actual body clearance (not predicted-horizon min_esdf).
        if (mission_.running() and body_clearance < tightest_cycle_clearance_)
            tightest_cycle_clearance_ = body_clearance;
        // Deviation from the reference curve — the continuous tracking signal. NaN when there is no
        // reference (a click target has no route), and the stats skip it rather than inventing a zero.
        float cross_track = std::numeric_limits<float>::quiet_NaN();
        float heading_err = 0.f, ref_kappa = 0.f;
        mission_.sample(robot_pose.pos, control_output.rot, std::abs(control_output.adv),
                        body_clearance, control_output.safety_guard_triggered,
                        cross_track, heading_err, ref_kappa, time_source());
    }

    // ── Near-obstacle black box. Fires BEFORE any branch below, so it captures the cycle whether the
    //    controller reacts (blocked/stalled) or keeps driving. It gates on the RAW lidar cloud (the
    //    thing that's "perfectly visible"), NOT on the tracked obstacles/ESDF — those are exactly what
    //    fails, so gating on them would miss the episode. The smoking gun for a missed reaction is a
    //    small nearest_lidar_m (something IS there) paired with a large nearest_obst_m (never tracked)
    //    and/or a large min_esdf (ESDF never saw it). cmd_* are the pre-limit MPPI velocities (rot sign
    //    is flipped before sending). Off unless enabled. ──
    if (params_ && params_->proximity_log_enabled)
    {
        const Eigen::Vector2f rp = robot_pose.pos;
        const float gate = params_->proximity_log_distance_m;

        // (a) Nearest raw LiDAR return (room frame), ignoring hits closer than kSelfR (0.40 m) to skip
        //     robot body returns.
        constexpr float kSelfR = 0.40f;
        // NEAR-SHELL CHARACTERISATION (which self-return escapes the source footprint disc?). The 0.55 m
        // population that dominates this log is a FIXED RADIUS travelling with the robot, i.e. the cut edge
        // of lidar3d_dds's [Footprint] radius=0.55, not an obstacle. These columns say WHICH body part it is
        // and therefore WHICH knob fixes it, without guessing a new radius:
        //   shell_sectors ≈ 12 (returns all around)  ⇒ 360° body/base ring   ⇒ widen [Footprint] radius
        //   shell_sectors small + bearing clustered  ⇒ arm/protrusion        ⇒ targeted envelope, not a disc
        //   near_lidar_z  in [0.11,0.35]/[0.35,0.60] ⇒ raise the [Skirt] z_max (bpearl / helios band)
        //   near_lidar_z  in [0.60,1.35]             ⇒ mid-band disc between [Skirt] and [Footprint]
        //   near_lidar_z  > 1.35                     ⇒ ABOVE [Footprint] z_max: the disc never applied
        // min_lidar_all_m drops the kSelfR cut entirely: it says whether anything at all survives inside
        // 0.40 m (if it pins at 0.55 too, the source disc — not the controller — is what sets the floor).
        constexpr float kShellOuterM = 0.70f;   // outer edge of the near shell we characterise
        constexpr int   kShellSectors = 12;     // 30° azimuth bins → sector coverage = "is it a full ring?"
        float nearest_lidar = std::numeric_limits<float>::infinity();
        float nearest_lidar_bearing_deg = 0.f;   // robot frame, 0 = straight ahead (+y), + = to the right (+x)
        float nearest_lidar_z = 0.f;             // room-frame z of that return ≈ height above the floor
        float min_lidar_all = std::numeric_limits<float>::infinity();
        int shell_points = 0;
        std::uint16_t shell_sector_mask = 0;
        // Near-body census: signed clearance to the body surface in the robot frame (negative = inside
        // the footprint column) plus counts inside the 2-D footprint, at body height, inside the
        // height-banded hull, and below floor height.
        float body_clear_min = std::numeric_limits<float>::infinity();
        float body_clear_z = 0.f, body_clear_bearing = 0.f;
        int n_in_footprint = 0;      // inside the silhouette, any height
        int n_in_body = 0;           // ...and at body height ⇒ a self-return that got through
        int n_under_floor = 0;       // ...and below the body ⇒ floor seen under the robot (expected)
        constexpr float kBodyZLo = 0.05f;   // above this is the body, below it is the floor beneath us
        constexpr float kBodyZHi = 1.45f;   // the mesh tops out at 1.42 m
        int n_in_hull = 0;           // ...and inside the body's radius AT ITS OWN HEIGHT — the honest count
        // Diagnostic height-banded hull radius per 0.1 m z-band from shadow.obj recentred by +0.0534 m
        // (regenerate if that mesh changes), since the 2-D footprint over-reports radius at the waist.
        static constexpr float kHullR[15] = {0.311f, 0.309f, 0.304f, 0.269f, 0.205f, 0.150f, 0.129f, 0.178f,
                                             0.255f, 0.174f, 0.170f, 0.168f, 0.174f, 0.168f, 0.134f};
        const auto hull_radius_at = [](float z)
        {
            const int i = std::clamp(static_cast<int>(std::floor(z / 0.1f)), 0, 14);
            return kHullR[i];
        };
        if (auto *lb = obstacle_tracker.lidar_buffer())
        {
            const auto [cloud_opt] = lb->read_last();
            if (cloud_opt.has_value())
            {
                const auto &[lxs, lys, lzs] = cloud_opt.value();
                const Eigen::Affine2f robot_from_room = robot_pose.as_transform().inverse();
                const std::size_t nn = std::min({lxs.size(), lys.size(), lzs.size()});
                for (std::size_t i = 0; i < nn; ++i)
                {
                    const float d = std::hypot(lxs[i] - rp.x(), lys[i] - rp.y());
                    min_lidar_all = std::min(min_lidar_all, d);

                    // Census FIRST: it must see the returns the kSelfR gate below discards, since those are
                    // precisely the ones in question.
                    {
                        const Eigen::Vector2f q = robot_from_room * Eigen::Vector2f(lxs[i], lys[i]);
                        if (d < 1.0f)   // cheap reject; the body reaches 0.325 m
                        {
                            const auto &fp = path_controller.footprint();
                            const Eigen::Vector2f dir = d > 1e-6f ? Eigen::Vector2f(q.x() / d, q.y() / d)
                                                                 : Eigen::Vector2f(0.f, 1.f);
                            // theta = 0: q is already in the robot frame, so the footprint needs no rotation.
                            const float reach = fp.support_radius(0.f, dir);
                            if (const float clear = d - reach; clear < body_clear_min)
                            {
                                body_clear_min = clear;
                                body_clear_z = lzs[i];
                                body_clear_bearing = std::atan2(q.x(), q.y()) * 180.f / static_cast<float>(M_PI);
                            }
                            if (fp.contains(q))
                            {
                                ++n_in_footprint;
                                if (lzs[i] >= kBodyZLo and lzs[i] <= kBodyZHi)
                                {
                                    ++n_in_body;
                                    if (d < hull_radius_at(lzs[i])) ++n_in_hull;   // genuinely inside the body
                                }
                                else if (lzs[i] < kBodyZLo)                        ++n_under_floor;
                            }
                        }
                    }

                    if (d < kSelfR) continue;
                    const Eigen::Vector2f p_robot = robot_from_room * Eigen::Vector2f(lxs[i], lys[i]);
                    // Bearing in the ROBOT frame (x right, y forward — the convention the obstacle tracker
                    // uses): a body-fixed return keeps a CONSTANT bearing no matter where the robot drives
                    // or how it turns, which is exactly what separates a self-hit from a world obstacle.
                    const float bearing_deg = std::atan2(p_robot.x(), p_robot.y()) * 180.f / static_cast<float>(M_PI);
                    if (d < nearest_lidar)
                    {
                        nearest_lidar = d;
                        nearest_lidar_bearing_deg = bearing_deg;
                        nearest_lidar_z = lzs[i];
                    }
                    if (d <= kShellOuterM)
                    {
                        ++shell_points;
                        int sector = static_cast<int>(std::floor((bearing_deg + 180.f) * kShellSectors / 360.f));
                        shell_sector_mask |= static_cast<std::uint16_t>(1u << std::clamp(sector, 0, kShellSectors - 1));
                    }
                }
            }
        }
        const float nearest_lidar_out = std::isfinite(nearest_lidar) ? nearest_lidar : -1.f;
        const float min_lidar_all_out = std::isfinite(min_lidar_all) ? min_lidar_all : -1.f;
        const int shell_sectors_out = std::popcount(shell_sector_mask);
        const float body_clear_out = std::isfinite(body_clear_min) ? body_clear_min : 99.f;
        if (!std::isfinite(nearest_lidar)) { nearest_lidar_bearing_deg = 0.f; nearest_lidar_z = 0.f; }

        // (b) Nearest TRACKED obstacle polygon edge (what the controller actually reasons about).
        float nearest = std::numeric_limits<float>::infinity();
        const auto &polys = obstacle_tracker.obstacle_polygons();
        for (const auto &poly : polys)
        {
            const std::size_t n = poly.size();
            for (std::size_t i = 0; i < n; ++i)   // min point-to-edge distance robot→polygon
            {
                const Eigen::Vector2f &a = poly[i];
                const Eigen::Vector2f &b = poly[(i + 1) % n];
                const Eigen::Vector2f ab = b - a;
                const float len2 = ab.squaredNorm();
                const float t = len2 > 1e-9f ? std::clamp((rp - a).dot(ab) / len2, 0.f, 1.f) : 0.f;
                nearest = std::min(nearest, (rp - (a + t * ab)).norm());
            }
        }
        const float nearest_out = std::isfinite(nearest) ? nearest : -1.f;

        // Same nearest polygon, but ATTRIBUTED to the layer that owns it, plus the raw (pre-z-band)
        // cloud proximity. Together these answer the two questions the old columns could not: which
        // agent's geometry is squeezing the robot, and whether "no LiDAR support" just meant the
        // support was below the controller's own height band.
        const auto near_obst = obstacle_tracker.nearest_obstacle_info(rp, robot_pose.theta);
        const auto &raw_prox = obstacle_tracker.raw_cloud_proximity();

        // Gate on the RAW cloud first (fires even when nothing is tracked), plus the two model layers.
        const bool near = (nearest_lidar_out >= 0.f && nearest_lidar_out <= gate)
                       || (nearest_out >= 0.f && nearest_out <= gate)
                       || (control_output.min_esdf <= gate);
        const std::uint64_t t_ms = time_source();
        if (near && t_ms - proximity_csv_last_ms_ >= 100)
        {
            proximity_csv_last_ms_ = t_ms;
            if (!proximity_csv_open_)
            {
                proximity_csv_.open(params_->proximity_csv_path, std::ios::out | std::ios::trunc);
                proximity_csv_.imbue(std::locale::classic());  // decimal POINT regardless of LANG (CLAUDE.md)
                if (proximity_csv_.is_open())
                    proximity_csv_ << "t_ms,rx,ry,rtheta,vx,vy,omega,cmd_adv,cmd_side,cmd_rot,min_esdf,"
                                      "n_esdf_pts,nearest_esdf_pt_m,nearest_lidar_m,nearest_obst_m,n_obst,"
                                      "safety_guard,blockage_ahead,path_blocked,blk_x,blk_y,blk_r,dist_to_goal,"
                                      // Self-stuck diagnostics: split the nearest MODELLED obstacle by source
                                      // (temp-LiDAR vs virtual escape disc), plus the temp obstacle's health.
                                      // Signed distances (robot centre → edge): NEGATIVE ⇒ robot INSIDE it
                                      // (self-collision trap). near_temp with LOW log_odds / HIGH missed / HIGH
                                      // age + a large nearest_lidar_m = an unsupported phantom the robot is
                                      // stuck on. escape_active=1 ⇒ a recovery maneuver owns the base.
                                      "stuck_ms,escape_active,n_temp,n_virtual,near_temp_m,near_virtual_m,"
                                      // WEDGE signal = cmd_lin (commanded translation) vs meas_lin (measured
                                      // base speed): meas_lin < StuckSlipRatio×cmd_lin ⇒ wedged this cycle.
                                      // aligning=1 ⇒ arrived, rotating in place to face target (turn-around).
                                      "near_temp_logodds,near_temp_missed,near_temp_age_ms,cmd_lin,meas_lin,aligning,"
                                      // SELF-RETURN characterisation (see the block that computes these).
                                      // near_lidar_bearing_deg: robot frame, 0 = ahead, + = right. CONSTANT
                                      // across the room ⇒ body-fixed ⇒ self-hit. near_lidar_z: room-frame z
                                      // ≈ height above floor → picks which lidar3d_dds z-band knob applies.
                                      // shell_sectors: of 12 30°-bins in [0.40,0.70] m, how many hold a
                                      // return — 12 ⇒ full 360° ring (base/tray), few ⇒ a local protrusion.
                                      "near_lidar_bearing_deg,near_lidar_z,min_lidar_all_m,n_shell_pts,shell_sectors,"
                                      "body_clear_m,body_clear_z,body_clear_bearing_deg,n_in_footprint,n_in_body,n_in_hull,n_under_floor,"
                                      // ATTRIBUTION: which of the four obstacle layers owns the nearest
                                      // polygon (object = concept agent, grid = residual_concept hull,
                                      // temp/virtual = ours), its label, bearing, and whether the robot
                                      // centre is INSIDE it. nearest_obst_m alone could never say this.
                                      "near_obst_kind,near_obst_label,near_obst_bearing_deg,near_obst_inside,"
                                      // RAW cloud, measured BEFORE the [0.20,1.8] z-band cut: everything
                                      // else on this row reads the filtered buffer, so "no LiDAR support"
                                      // has meant "none in-band". raw_below_band_n counts returns under the
                                      // band within 1 m — evidence residual sees and this side discards.
                                      "raw_nearest_m,raw_nearest_z,raw_nearest_bearing_deg,raw_below_band_n\n";
                proximity_csv_open_ = true;
            }
            if (proximity_csv_.is_open())
            {
                const auto od = obstacle_tracker.obstacle_proximity_diag(rp, t_ms);
                proximity_csv_ << t_ms << ',' << rp.x() << ',' << rp.y() << ',' << robot_pose.theta << ','
                               << room_vel_.vx << ',' << room_vel_.vy << ',' << room_vel_.omega << ','
                               << control_output.adv << ',' << control_output.side << ',' << control_output.rot << ','
                               << control_output.min_esdf << ','
                               << control_output.n_esdf_points << ',' << control_output.nearest_esdf_point_m << ','
                               << nearest_lidar_out << ',' << nearest_out << ',' << polys.size() << ','
                               << (control_output.safety_guard_triggered ? 1 : 0) << ','
                               << (control_output.blockage_detected_ahead ? 1 : 0) << ','
                               << (control_output.path_blocked ? 1 : 0) << ','
                               << control_output.blockage_center_room.x() << ','
                               << control_output.blockage_center_room.y() << ','
                               << control_output.blockage_radius << ',' << control_output.dist_to_goal << ','
                               // No-progress clock (ms): 0 = fresh/moving, climbs toward stuck_confirm_ms.
                               // The escape fires when this crosses the threshold — the last row before the
                               // "[recovery] STUCK -> escape" line is the smoking gun (cmd_* ~0, this ~confirm_ms).
                               << (stall_judge_.since_ms() != 0 ? t_ms - stall_judge_.since_ms() : 0) << ','
                               << 0 << ',' << od.n_temp << ',' << od.n_virtual << ','
                               << od.near_temp_m << ',' << od.near_virtual_m << ','
                               << od.near_temp_log_odds << ',' << od.near_temp_missed << ','
                               << od.near_temp_age_ms << ','
                               << std::hypot(control_output.adv, control_output.side) << ','
                               << base_speed_lin_ << ','
                               << (control_output.aligning ? 1 : 0) << ','
                               << nearest_lidar_bearing_deg << ',' << nearest_lidar_z << ','
                               << min_lidar_all_out << ',' << shell_points << ',' << shell_sectors_out << ','
                               << body_clear_out << ',' << body_clear_z << ',' << body_clear_bearing << ','
                               << n_in_footprint << ',' << n_in_body << ',' << n_in_hull << ',' << n_under_floor << ','
                               << obstacle_kind_tag(near_obst.kind) << ','
                               << (near_obst.label.empty() ? "-" : near_obst.label) << ','
                               << near_obst.bearing_deg << ',' << (near_obst.inside ? 1 : 0) << ','
                               << raw_prox.distance_m << ',' << raw_prox.z_m << ','
                               << raw_prox.bearing_deg << ',' << raw_prox.below_band_within_1m << '\n';
                proximity_csv_.flush();
            }
        }
    }

    if (control_output.path_blocked)
    {   // the chain's own confirmed blockage = "the chain cannot drive this stretch": the policy judges it on the LiDAR
        chain_ep_request_ = "blocked"; chain_ep_first_bad_ = 0;
        note_no_command(); motion_commander.stop_robot();
        refresh_view_only();
        return;
    }

    if (consume_goal_reached(control_output.goal_reached, robot_pose, path_controller, obstacle_tracker, motion_commander,
                             display, affordance_manager, time_source))
        return;
    if (not path_controller.is_active())
    {   // Tracker stopped short of the standpoint: hand off to the policy to finish the approach.
        chain_ep_request_ = "finish"; chain_ep_first_bad_ = 0;
        note_no_command(); motion_commander.stop_robot();
        refresh_view_only();
        return;
    }

    // Do not hard-gate commands on short carrot distance: pose disagreement belongs in the continuous
    // pose uncertainty consumed by the speed limiter rather than a binary cutoff.
    float adv_mps = control_output.adv;
    float side_mps = control_output.side;
    float rot_rps = -control_output.rot;
    // ★WHAT THE TRACKER ASKED FOR, CAPTURED BEFORE THE LIMITER OVERWRITES IT. The stall judge needs both
    // sides of this line: the ask expresses INTENT (and so decides whether anything is being predicted at
    // all), the post-limiter value is what the base was actually told. Reading only the second is what
    // made a robot frozen by its own speed limit indistinguishable from a robot with nowhere to go —
    // see stall_judge.h.
    const float asked_lin_mps = std::hypot(adv_mps, side_mps);
    motion_commander.apply_uncertainty_speed_limit(adv_mps, side_mps, rot_rps, time_source());
    // Apply the unfloored live-returns safety net to the tracker's command (side_mps is robot-frame +x right).
    bool returns_hold = false;
    std::string returns_cap_text;   // motion_verdict.h — observability only
    {
        const auto &pose = tracker_pose_.has_value() ? *tracker_pose_ : robot_pose;
        // Let lidar_guard_command make room (backing arc) when a live return blocks an in-place turn
        // before applying speed caps, avoiding a hold/re-ask limit cycle against a wall.
        const auto lr = live_returns(pose, obstacle_tracker, path_controller);
        rc::LidarCapResult cap{.v_lim = lr.v_max, .w_lim = lr.w_max};
        if (lr.valid)
        {
            const auto g = rc::lidar_guard_command(lr.r.obstacles, returns_body(), lr.margin, lr.a_dec, lr.v_max, lr.w_max,
                                                   base_capability_.holonomic.value_or(false),
                                                   rc::AnchorCommand{adv_mps, side_mps, rot_rps, false});
            if (g.turn_room != tracker_turn_room_logged_)
            {
                tracker_turn_room_logged_ = g.turn_room;
                if (g.turn_room)
                    std::println("[controller] the tracker's turn ({:+.2f} rad/s asked) is refused by {} live return(s) its sweep "
                                 "reaches — MAKING ROOM for it: adv {:+.3f} (asked {:+.3f})", rot_rps, g.turn_blockers, g.cmd.adv,
                                 adv_mps);
                else
                    std::println("[controller] the tracker's turn has its room — its own translation resumes");
            }
            adv_mps = g.cmd.adv;
            side_mps = g.cmd.side;
            rot_rps = g.cmd.rot;
            cap = g.cap;
        }
        returns_hold = cap.bound_lin or cap.bound_rot;
        if (returns_hold)
            returns_cap_text = std::format("v <= {:.3f} m/s{}, |w| <= {:.3f} rad/s{}", cap.v_lim, cap.bound_lin ? " (binding)" : "",
                                           cap.w_lim, cap.bound_rot ? " (binding)" : "");
        if (returns_hold != anchor_returns_binding_logged_)
        {
            anchor_returns_binding_logged_ = returns_hold;
            if (returns_hold)
                std::println("[controller] a LIVE RETURN caps the tracker's command: v <= {:.3f} m/s{}, |w| <= {:.3f} rad/s{}",
                             cap.v_lim, cap.bound_lin ? " (binding)" : "", cap.w_lim, cap.bound_rot ? " (binding)" : "");
            else
                std::println("[controller] the live returns no longer bind the tracker's command");
        }
    }
    // When live returns hold the entire command to zero, StallJudge opens no window; after one
    // stuck_confirm_ms window (or returns_block_pending_), hand off to a policy episode.
    {
        const bool held_now = returns_hold and adv_mps == 0.f and side_mps == 0.f and rot_rps == 0.f;
        const std::uint64_t now = time_source();
        if (not held_now) returns_held_since_ms_ = 0;
        else if (returns_held_since_ms_ == 0) returns_held_since_ms_ = now;
        const float window_ms = params_ != nullptr ? params_->stuck_confirm_ms : 1500.f;
        const bool held_window = held_now and double(now - returns_held_since_ms_) >= double(window_ms);
        if (held_window or returns_block_pending_)
        {
            returns_block_pending_ = false;
            if (held_window)
                std::println("[controller] BLOCKED BY A REAL RETURN — the live-returns net has held the tracker's whole command "
                             "for {:.1f} s", (now - returns_held_since_ms_) * 1e-3);
            returns_held_since_ms_ = 0;
            chain_ep_request_ = "backoff"; chain_ep_first_bad_ = 0; note_no_command(); motion_commander.stop_robot();
            return;
        }
    }
    // Publish what the limiter did into the actuation stream. It sits between the MPPI's command and the
    // wheels, and until now a lap could show a 17% gap between the two with no way to say whether this
    // was the cause or whether it was inert for want of a covariance on the RT edge.
    {
        const auto ud = motion_commander.last_uncertainty_diag();
        mission_.note_uncertainty_limit(ud.valid, ud.xy_std_m, ud.theta_std_rad, ud.adv_scale, ud.rot_scale);
        // ── AND ONTO THE VELOCITY PLOT, SO THE CAUSE SITS BESIDE THE EFFECT ──────────────────────
        // Mapped HERE because this is where the knees are: sigma is scaled so PoseXYStdStop lands at
        // max_adv, i.e. the line touching the top of the velocity band reads "at or past the stop knee,
        // throttle floored". Clamped there so it can never blow the plot's auto-scale and squash the adv
        // and rot traces it is meant to be compared against. Negative when no covariance reached the
        // limiter — the plot breaks the line rather than drawing a confident zero.
        const float v_max = params_ != nullptr ? params_->max_adv_speed_mps : 0.7f;
        const float stop = params_ != nullptr ? params_->pose_xy_std_stop_m : 0.12f;
        display.set_uncertainty_trace_value(
            ud.valid and stop > 1e-6f ? std::min(v_max, ud.xy_std_m * v_max / stop) : -1.f);
    }

    // Arrival rotation: position reached, rotating in place to target yaw (adv=side=0). Pass
    // asked_lin_mps = 0 so it never trips the translation wedge test, while still letting StallJudge
    // detect a non-converging spin and hand off to a policy episode (no fixed timeout).
    if (control_output.aligning)
    {
        if (detect_stuck(/*pursuing=*/true, /*asked_lin_mps=*/0.f, /*cmd_lin_mps=*/0.f,
                         motion_commander.last_uncertainty_diag().valid
                             ? motion_commander.last_uncertainty_diag().xy_std_m : 0.f,
                         robot_pose.pos, robot_pose.theta, rot_rps, time_source(),
                         /*spin_is_not_a_wedge=*/false, /*returns_hold=*/returns_hold))
        {
            // Non-converging spin: hand off to a policy episode.
            chain_ep_request_ = "spin"; chain_ep_first_bad_ = 0; note_no_command(); motion_commander.stop_robot();
            return;
        }
        if (adv_mps == 0.f and side_mps == 0.f and rot_rps == 0.f and returns_hold)
            note_why(rc::why::Cause::ReturnsHold, std::format("arrival rotation at '{}' held by a live return: {}",
                                                              why_target_name(), returns_cap_text));
        why_.set_driving_detail(std::format("arrival rotation at '{}': rot {:+.2f} rad/s{}", why_target_name(), rot_rps,
                                            returns_hold ? " — capped by live returns" : ""));
        motion_commander.send_speed_command(adv_mps, side_mps, rot_rps);
        return;
    }

    // Physical-WEDGE check. We are PURSUING an active, unreached target (goal_reached, no-plan, lock-on,
    // orient, path_blocked and arrival-rotation all returned earlier). A wedge is a PREDICTION ERROR: the
    // robot commands translation but the base doesn't achieve a healthy fraction of it. This is the ONLY
    // thing that is really "stuck" — a robot moving as commanded (detour, slow nav, a still-sliding
    // creep) is fine, and a VISIBLE blockage was already modelled + replanned by the path_blocked branch
    // above; this catches the INVISIBLE wedge the planner can't see. Sustained → escape: reverse+turn out
    // and drop a marker so the next plan routes around. base_speed_lin_ is the EMA measured base speed.
    const float cmd_lin = std::hypot(adv_mps, side_mps);
    // The sigma the limiter ITSELF used this cycle, not a second reading of the graph — so the judge and
    // the throttle can never disagree about how well the robot is localised. `valid` false means no
    // covariance reached the limiter, so it did not throttle; 0 then makes the sigma clause a no-op,
    // which is right because the branch that consults it is unreachable when nothing was throttled.
    const auto unc = motion_commander.last_uncertainty_diag();
    const float pose_sigma_m = unc.valid ? unc.xy_std_m : 0.f;
    // ★ Heading and COMMANDED rotation, so the judge can see a robot that obeys every order and still
    // arrives nowhere: adv 0, rot at its cap, heading sweeping. Passing zeros here would compile and
    // silently leave the Spinning verdict unreachable — the detector would exist and never fire.
    if (detect_stuck(/*pursuing=*/true, asked_lin_mps, cmd_lin, pose_sigma_m,
                     robot_pose.pos, robot_pose.theta, rot_rps, time_source(),
                     /*spin_is_not_a_wedge=*/false, /*returns_hold=*/returns_hold))
    {
        // Confirmed wedge: hand off to a policy episode.
        chain_ep_request_ = "wedge"; chain_ep_first_bad_ = 0; note_no_command(); motion_commander.stop_robot();
        return;
    }


    // Near-zero output: stop the path controller and hold the base. StallJudge resets when both linear
    // and rotational commands are zero, so keeping path_controller.stop() here prevents locking in a
    // zero-command state (do not remove without a bounded quiet-cycle retirement).
    if (std::abs(adv_mps) < 5e-4f && std::abs(side_mps) < 5e-4f && std::abs(rot_rps) < 1e-3f)
    {
        path_controller.stop();
        // WHY (observability only): the returns took the whole command, or the tracker itself asked for nothing.
        if (returns_hold)
            note_why(rc::why::Cause::ReturnsHold,
                     std::format("to '{}' ({:.2f} m left): a live return holds the whole command — {}{}", why_target_name(),
                                 control_output.dist_to_goal, returns_cap_text,
                                 returns_held_since_ms_ != 0
                                     ? std::format(", held {:.1f} s (backoff after one judge window)",
                                                   (time_source() - returns_held_since_ms_) * 1e-3)
                                     : std::string{}));
        else
            note_why(rc::why::Cause::TrackerZero,
                     std::format("the tracker asked for zero toward '{}' ({:.2f} m left, asked {:.3f} m/s){}{}", why_target_name(),
                                 control_output.dist_to_goal, asked_lin_mps,
                                 control_output.gate_hard_stop ? "; the safety gate hard-stopped it" : "",
                                 control_output.safety_guard_triggered ? "; safety guard triggered" : ""));
        note_no_command(); motion_commander.stop_robot();
        return;
    }

    why_.set_driving_detail(std::format("to '{}' ({:.2f} m left): adv {:+.2f} m/s rot {:+.2f} rad/s{}", why_target_name(),
                                        control_output.dist_to_goal, adv_mps, rot_rps,
                                        returns_hold ? " — capped by live returns" : ""));
    motion_commander.send_speed_command(adv_mps, side_mps, rot_rps);
}
// ─── Live tracking error ──────────────────────────────────────────────────────
// One cumulative RMS of the TRACKER's own cross-track error, plus the rotation effort per metre it
// spent holding it. Accumulated whenever the controller is driving, so the L-adaptation panel reads
// the same objective under a mission, a clicked target and an affordance — the deviation is a
// property of following a curve, and every one of those hands the tracker a curve.
void ControllerSession::sample_live_tracking(bool driving, const ControllerRobotPose &robot_pose,
                                             float cross_track_m, float rot_rps, std::uint64_t now_ms)
{
    if (not driving)                     // idle: keep the last curve on screen, arm the next reset
    {
        live_active_ = false;
        return;
    }
    if (not live_active_)                // rising edge — a new target is a new curve, not a continuation
    {
        live_active_ = true;
        live_ct_sq_sum_ = live_rot_effort_rad_ = live_dist_m_ = 0.0;
        live_ct_n_ = 0;
        live_ct_max_m_ = 0.f;
        live_last_pos_.reset();
        live_last_ms_ = now_ms;
    }

    // Same integration guard as MissionRunner::sample: after a stall, integrating a stale omega over a
    // large dt fabricates turning that never happened.
    const float dt = std::clamp(static_cast<float>(now_ms - live_last_ms_) / 1000.f, 0.f, 0.5f);
    live_last_ms_ = now_ms;
    if (live_last_pos_.has_value()) live_dist_m_ += (robot_pose.pos - *live_last_pos_).norm();
    live_last_pos_ = robot_pose.pos;
    live_rot_effort_rad_ += std::abs(rot_rps) * dt;

    // NaN is "no projection this cycle", not "no error" — skipped, never counted as a zero.
    if (std::isfinite(cross_track_m))
    {
        const float e = std::abs(cross_track_m);
        live_ct_sq_sum_ += static_cast<double>(e) * e;
        ++live_ct_n_;
        live_ct_max_m_ = std::max(live_ct_max_m_, e);
    }
}
ControllerSession::TrackingLive ControllerSession::live_tracking() const
{
    TrackingLive t;
    // While a mission runs, report the GRADED accumulator: the live curve and the number the run is
    // scored with at STOP then cannot disagree, which is the whole point of plotting it live.
    if (mission_.running())
    {
        const auto js = mission_.summary();
        t.cross_rms_m = js.cross_track_rms_m;
        t.cross_max_m = js.cross_track_max_m;
        t.rot_per_m   = js.distance_m > 1.f ? js.rot_effort_rad / js.distance_m : 0.f;
        t.on_mission  = true;
        return t;
    }
    if (live_ct_n_ > 0)
        t.cross_rms_m = static_cast<float>(std::sqrt(live_ct_sq_sum_ / static_cast<double>(live_ct_n_)));
    t.cross_max_m = live_ct_max_m_;
    // Same 1 m floor as the mission's: below it the ratio is dominated by the first few centimetres of
    // a start-up pivot and reads as a spike that means nothing.
    t.rot_per_m = live_dist_m_ > 1.0 ? static_cast<float>(live_rot_effort_rad_ / live_dist_m_) : 0.f;
    return t;
}
void ControllerSession::update_base_speed(const ControllerRobotPose &pose, std::uint64_t timestamp_ms)
{
    constexpr float kTwoPi = 6.28318530718f;
    constexpr float kPosEps = 1e-3f;            // 1 mm — below this the pose value is "unchanged"
    constexpr float kThetaEps = 1e-3f;          // ~0.06°
    constexpr std::uint64_t kStaleMs = 400;     // no change for this long ⇒ treat the robot as stopped

    if (!prev_robot_pose_.has_value())
    {
        prev_robot_pose_  = pose;
        prev_robot_ts_ms_ = timestamp_ms;
        last_pose_change_ms_ = timestamp_ms;
        return;
    }

    const Eigen::Vector2f dpos = pose.pos - prev_robot_pose_->pos;
    const float dtheta = std::remainder(pose.theta - prev_robot_pose_->theta, kTwoPi);
    const bool changed = dpos.norm() > kPosEps || std::abs(dtheta) > kThetaEps;

    if (changed && timestamp_ms > prev_robot_ts_ms_)
    {
        // Velocity over the actual pose-CHANGE interval. The room←robot feed updates coarser than the
        // control loop, so per-cycle differencing would alternate real steps with zeros (bursty); we
        // only difference when the value moves, over the real elapsed time.
        const float dt = static_cast<float>(timestamp_ms - prev_robot_ts_ms_) * 1e-3f;
        if (dt > 1e-3f)
        {
            const Eigen::Vector2f v = dpos / dt;   // room-frame m/s
            const float w = dtheta / dt;
            // EMA so a single jittery sample doesn't spuriously trip the stillness gate / overlay.
            base_speed_lin_ = 0.5f * base_speed_lin_ + 0.5f * v.norm();
            base_speed_ang_ = 0.5f * base_speed_ang_ + 0.5f * std::abs(w);
            room_vel_.vx    = 0.5f * room_vel_.vx + 0.5f * v.x();
            room_vel_.vy    = 0.5f * room_vel_.vy + 0.5f * v.y();
            room_vel_.omega = 0.5f * room_vel_.omega + 0.5f * w;
        }
        prev_robot_pose_  = pose;
        prev_robot_ts_ms_ = timestamp_ms;
        last_pose_change_ms_ = timestamp_ms;
    }
    else if (timestamp_ms - last_pose_change_ms_ > kStaleMs)
    {
        // Pose value hasn't moved for a while ⇒ robot stopped: zero the velocity so the overlay
        // settles (and the pose-age clock restarts here, so a fresh pose isn't seen as ancient).
        base_speed_lin_ = 0.f;
        base_speed_ang_ = 0.f;
        room_vel_ = ControllerRoomVelocity{};
        prev_robot_pose_  = pose;
        prev_robot_ts_ms_ = timestamp_ms;
        last_pose_change_ms_ = timestamp_ms;
    }
}
bool ControllerSession::robot_still() const
{
    return rc::affordance::stillness_ok(base_speed_lin_, base_speed_ang_, active_contract_);
}
void ControllerSession::reset_stuck_state()
{
    reset_stuck_window();   // the anchor and the commanded-travel accumulator go with the clock
    returns_held_since_ms_ = 0;   // reset held-window clock with the stuck window
}
bool ControllerSession::detect_stuck(bool pursuing, float asked_lin_mps, float cmd_lin_mps,
                                    float pose_sigma_m, const Eigen::Vector2f &pos_room,
                                    float heading_rad, float commanded_rot_rps,
                                    std::uint64_t now_ms, bool spin_is_not_a_wedge, bool returns_hold)
{
    if (!params_ || !params_->stuck_recovery_enabled) { reset_stuck_window(); return false; }

    // Open the stall window on the pre-throttle ask and judge wedge evidence against the policy's
    // base model, pose-drift variogram, and slip scatter (see stall_judge.h).
    static_assert(rc::StallJudge::kPriorWedged == rc::policy::UnseenContact::kPriorBlocked,
                  "one stated base rate for 'commanded motion blocked by something unseen'");
    const rc::policy::BaseLimits bl = base_limits_now();
    const rc::StallJudge::Params jp{.slip_ratio = params_->stuck_slip_ratio,
                                    .confirm_ms = params_->stuck_confirm_ms,
                                    .base_accel_mps2 = bl.a_lin,
                                    .base_decel_mps2 = bl.d_lin,
                                    .base_min_speed_mps = bl.v_min_eff,
                                    .command_latency_s = params_->policy_command_latency_s,
                                    .pose_drift_sigma_m = params_->policy_pose_drift_sigma_m,
                                    .pose_drift_time_s = params_->policy_pose_drift_time_s,
                                    .slip_sigma_per_m = params_->chain_slip_sigma};
    const auto r = stall_judge_.note(pursuing, asked_lin_mps, cmd_lin_mps, base_speed_lin_, pose_sigma_m,
                                     pos_room, heading_rad, commanded_rot_rps, now_ms, jp);
    // Track whether live returns capped the command during this window.
    returns_hold_in_window_ = returns_hold_in_window_ or returns_hold;
    const bool held_by_returns = returns_hold_in_window_;
    if (r.window_s > 0.f or not stall_judge_.armed()) returns_hold_in_window_ = false;   // a window closed, or none open
    if (r.window_s > 0.f) last_judged_verdict_ = r.verdict;   // a window closed: its verdict (None = it moved as told)
    if (r.verdict == rc::StallVerdict::None) return false;
    // Blocked by a real return: ThrottleStall or Spinning while held by live returns flags
    // returns_block_pending_ and logs obstacle_hold instead of escaping or counting as a throttle stall.
    if (held_by_returns and (r.verdict == rc::StallVerdict::ThrottleStall or r.verdict == rc::StallVerdict::Spinning))
    {
        returns_block_pending_ = true;
        std::println("[controller] BLOCKED BY A REAL RETURN — asked {:.2f} m over {:.1f} s, the live-returns net let through "
                     "{:.3f} m (a measured obstacle on the body's path), moved {:.3f} m. Not escaping.",
                     r.asked_m, r.window_s, r.commanded_m, r.achieved_m);
        log_stall_event("obstacle_hold", r, pos_room, pose_sigma_m, now_ms);
        return false;
    }

    if (r.verdict == rc::StallVerdict::Wedge)
    {
        std::println("[controller] WEDGE — commanded {:.2f} m of travel over {:.1f} s; a free base would have covered "
                     "{:.3f} m, the body moved {:.3f} m net (pose noise over the window {:.3f} m): evidence {:+.1f} nats "
                     "for 'did not move', P(wedged) {:.3f}. Escaping.",
                     r.commanded_m, r.window_s, r.predicted_m, r.achieved_m, r.sigma_rel_m, r.evidence_nats, r.p_wedged);
        log_stall_event("wedge", r, pos_room, pose_sigma_m, now_ms);
        // Wedged on the way to a Reach standpoint: the escape below frees the body ONCE, and the standpoint is
        // handed back instead of being retried until three escapes have pushed the robot into something else.
        flag_reach_unreachable("wedged on the approach");
        return true;
    }

    // Spinning: swept radians without netting heading change. Handled explicitly so it does not fall
    // through to throttle_stall. When spin_is_not_a_wedge is true (rotation-dominant servo command),
    // log and return false; otherwise log spin, flag Reach unreachable, and return true.
    if (r.verdict == rc::StallVerdict::Spinning and spin_is_not_a_wedge)
    {
        cross_status_ += " | not advancing: SPINNING (turns asked, none delivered)";
        std::println("[anchor] cross: SPINNING verdict ({:.2f} rad commanded over {:.1f} s, {:.2f} netted, {:.3f} m moved) on "
                     "the servo's rotation-dominant command — not a wedge: no escape, the servo keeps the base",
                     r.asked_rot_rad, r.window_s, r.achieved_rot_rad, r.achieved_m);
        log_stall_event("spin_servo", r, pos_room, pose_sigma_m, now_ms);
        return false;
    }
    if (r.verdict == rc::StallVerdict::Spinning)
    {
        std::println("[controller] SPINNING — commanded {:.2f} rad of heading over {:.1f} s and netted "
                     "{:.2f} rad of it ({:.0f}%, floor {:.0f}%), while moving {:.3f} m. Obeying every "
                     "order and arriving nowhere: escaping.",
                     r.asked_rot_rad, r.window_s, r.achieved_rot_rad,
                     r.asked_rot_rad > 1e-6f ? 100.f * r.achieved_rot_rad / r.asked_rot_rad : 0.f,
                     100.f * params_->stuck_slip_ratio, r.achieved_m);
        log_stall_event("spin", r, pos_room, pose_sigma_m, now_ms);
        // StallJudge checks Spinning before Wedge, so flag a blocked Reach approach unreachable here too.
        flag_reach_unreachable("blocked on the approach (spinning verdict, translation asked)");
        return true;
    }

    // ── THROTTLE STALL: OUR OWN LIMITER STOPPED THE ROBOT ────────────────────────────────────────
    // Reported, never escaped. Reversing does not raise a speed limiter, so an escape here would fire,
    // end, find the limiter still floored and fire again — with a virtual obstacle dropped at every
    // round — which is the same closed loop "planner failure is not a wedge" exists to prevent.
    // It re-reports once per window on purpose: fifteen seconds of frozen must not read like one bad
    // window, and the accumulated total is what the end-of-run line quotes.
    stall_throttled_s_ += r.window_s;
    ++stall_throttled_windows_;
    std::println("[controller] ⚠STALLED BY OUR OWN SPEED LIMIT — the tracker asked for {:.2f} m over "
                 "{:.1f} s, the pose-covariance limiter let through {:.3f} m ({:.0f}% of it), and the robot "
                 "moved {:.3f} m net, which is inside its own position sigma of {:.3f} m. NOT escaping: "
                 "reversing cannot raise a speed limit. Total this run: {:.1f} s over {} window(s). "
                 "sigma is above PoseXYStdStop ⇒ look at the localiser, not at the controller.",
                 r.asked_m, r.window_s, r.commanded_m, 100.f * r.delivered, r.achieved_m, pose_sigma_m,
                 stall_throttled_s_, stall_throttled_windows_);
    log_stall_event("throttle_stall", r, pos_room, pose_sigma_m, now_ms);
    return false;
}
// One row per verdict. These are RARE events whose diagnosis previously existed only on stdout, where it
// scrolls away and cannot be compared between runs — the same reason route_events.csv exists. Archived
// with the run, so "how often did this happen, and where" becomes answerable across runs instead of
// requiring the afternoon it took the first time.
void ControllerSession::log_stall_event(const char *verdict, const rc::StallJudge::Report &r,
                                        const Eigen::Vector2f &pos, float sigma, std::uint64_t t_ms)
{
    if (not stall_events_csv_open_)
    {
        stall_events_csv_.open("stall_events.csv", std::ios::out | std::ios::trunc);
        // Locale-independent output: the C++ global locale is "C" today, but a single std::locale::global
        // anywhere in the process would start emitting decimal COMMAS into a file every reader parses as
        // points. Cheap insurance, applied to every data file this agent writes.
        stall_events_csv_.imbue(std::locale::classic());
        // Include asked_rot_rad and achieved_rot_rad so spin rows carry their rotation evidence.
        stall_events_csv_ << "t_ms,verdict,window_s,asked_m,commanded_m,achieved_m,delivered,"
                             "asked_rot_rad,achieved_rot_rad,pose_sigma_m,x,y,total_throttled_s,"
                             "predicted_m,sigma_rel_m,evidence_nats,p_wedged\n";
        stall_events_csv_open_ = true;
        mission_.archive_on_stop("stall_events.csv");
    }
    if (not stall_events_csv_.is_open()) return;
    stall_events_csv_ << t_ms << ',' << verdict << ',' << r.window_s << ',' << r.asked_m << ','
                      << r.commanded_m << ',' << r.achieved_m << ',' << r.delivered << ','
                      << r.asked_rot_rad << ',' << r.achieved_rot_rad << ','
                      << sigma << ',' << pos.x() << ',' << pos.y() << ',' << stall_throttled_s_ << ','
                      << r.predicted_m << ',' << r.sigma_rel_m << ',' << r.evidence_nats << ',' << r.p_wedged << '\n';
    stall_events_csv_.flush();
}
void ControllerSession::reset_stuck_window()
{
    returns_hold_in_window_ = false;
    stall_judge_.reset();
    // Clear the stored verdict with the window so a prior window's verdict is never reused.
    last_judged_verdict_ = rc::StallVerdict::None;
}
