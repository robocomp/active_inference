// controller route: route construction, spline smoothing, elastic band, and point-target driving.
#include "controller_session.h"
#include "corner_visibility.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <limits>
#include <locale>
#include <print>

namespace
{
// A room-frame snapshot of the controller's LIVE robot-frame ESDF, sampled at the ESDF's own resolution, so a stored
// RouteOptimizerConfig does not hold a pointer into the (mutating) controller. Outside the ESDF box: 1e6, no opinion.
struct LiveClearance
{
    Eigen::Vector2f origin = Eigen::Vector2f::Zero();   // room-frame corner of cell (0,0)
    float res = 0.05f;
    int n = 0;
    std::vector<float> data;

    static std::shared_ptr<const LiveClearance> snapshot(const rc::TrajectoryController &pc, const ControllerRobotPose &pose)
    {
        const float res = std::max(0.02f, pc.params.grid_resolution);
        const float half = pc.params.grid_half_size;
        const float unknown = pc.params.esdf_unknown_distance;
        const float reach = half * 1.4143f;               // the room-frame box covers the rotated ESDF square
        auto lf = std::make_shared<LiveClearance>();
        lf->res = res;
        lf->n = static_cast<int>(std::ceil(2.f * reach / res)) + 1;
        lf->origin = pose.pos - Eigen::Vector2f(reach, reach);
        lf->data.assign(static_cast<std::size_t>(lf->n) * lf->n, 1e6f);
        const Eigen::Matrix2f Rt = pose.as_transform().linear().transpose();
        for (int iy = 0; iy < lf->n; ++iy)
            for (int ix = 0; ix < lf->n; ++ix)
            {
                const Eigen::Vector2f r = Rt * (lf->origin + Eigen::Vector2f(ix * res, iy * res) - pose.pos);
                if (std::abs(r.x()) >= half or std::abs(r.y()) >= half) continue;
                const float d = pc.clearance_at(r.x(), r.y());
                if (d < unknown) lf->data[static_cast<std::size_t>(iy) * lf->n + ix] = d;
            }
        return lf;
    }
    float at(const Eigen::Vector2f &p) const
    {
        const float gx = (p.x() - origin.x()) / res, gy = (p.y() - origin.y()) / res;
        const int ix = static_cast<int>(std::floor(gx)), iy = static_cast<int>(std::floor(gy));
        if (ix < 0 or iy < 0 or ix >= n - 1 or iy >= n - 1) return 1e6f;
        const float fx = gx - ix, fy = gy - iy;
        const auto v = [&](int x, int y) { return data[static_cast<std::size_t>(y) * n + x]; };
        // a 1e6 neighbour means the ESDF had no opinion there: do not blend it into a finite value
        const float a = v(ix, iy), b = v(ix + 1, iy), c = v(ix, iy + 1), d = v(ix + 1, iy + 1);
        if (std::max({a, b, c, d}) >= 1e5f) return 1e6f;
        return (1.f - fx) * (1.f - fy) * a + fx * (1.f - fy) * b + (1.f - fx) * fy * c + fx * fy * d;
    }
    Eigen::Vector2f gradient(const Eigen::Vector2f &p) const
    {
        const float e = res;
        const Eigen::Vector2f g(at({p.x() + e, p.y()}) - at({p.x() - e, p.y()}), at({p.x(), p.y() + e}) - at({p.x(), p.y() - e}));
        const float m = g.norm();
        return (m > 1e-6f and m < 1e5f) ? Eigen::Vector2f(g / m) : Eigen::Vector2f(Eigen::Vector2f::Zero());
    }
};
}  // namespace
// The optimiser's configuration, in ONE place. Every constant here is read off a measured physical
// quantity of THIS robot, not tuned:
//   d_target = what the body actually occupies (worst-case reach, since the field carries no bearing)
//              plus the same comfort standoff the MPPI prefers,
//   rho      = v_max^2 / a_lat_max, the radius below which a turn stops being drivable at speed,
//   sigma_a  = a stated fidelity allowance — how far the route may drift from what was clicked — in
//              the same sense as carrot_max_route_cut_m, not a safety number.
// The distance field is EXACT (GridPlanner's EDT): an optimiser follows the gradient of whatever it is
// handed, so a chamfer's direction-dependent error would be baked into the route's SHAPE.
rc::RouteOptimizerConfig ControllerSession::make_route_optimizer_config(bool with_live) const
{
    rc::RouteOptimizerConfig opt;
    opt.enabled = params_ == nullptr or params_->route_optimize;
    // Distance field: min(static room EDT, snapshot of live robot-frame ESDF). Snapshotting avoids
    // holding a pointer to the mutating controller; outside the ESDF box the snapshot returns 1e6.
    std::shared_ptr<const LiveClearance> live;
    if (with_live and live_esdf_src_ != nullptr) live = LiveClearance::snapshot(*live_esdf_src_, live_esdf_pose_);
    opt.distance = [this, live](const Eigen::Vector2f &p)
    {
        const float d = grid_planner_.distance_at(p);
        return live ? std::min(d, live->at(p)) : d;
    };
    opt.distance_gradient = [this, live](const Eigen::Vector2f &p)
    {
        if (live and live->at(p) < grid_planner_.distance_at(p)) return live->gradient(p);
        return grid_planner_.distance_gradient_at(p);
    };
    opt.clearance_barrier = params_ ? params_->route_clearance_barrier : true;
    opt.clear_sigma_m = params_ ? params_->route_clear_sigma_m : 0.20f;
    opt.d_target = approach_body_.circumscribed_radius()
                 + (params_ ? params_->comfort_standoff_m : 0.35f);
    const float v_max = params_ ? params_->max_adv_speed_mps : 0.7f;
    opt.rho = v_max * v_max / std::max(0.05f, params_ ? params_->max_lateral_accel_mps2 : 1.0f);
    opt.sigma_a = 0.30f;
    // Support function at route heading: use support_radius_yaw (converts room yaw to body theta where +y is forward).
    // Capture approach_body_ by value because opt outlives this call (reused by the elastic band).
    opt.support_radius = [body = approach_body_](float heading_yaw, const Eigen::Vector2f &dir_world)
    { return body.support_radius_yaw(heading_yaw, dir_world); };
    // Only used if support_radius is ever unset. INSCRIBED, not circumscribed: below the inscribed
    // radius the body cannot fit at ANY heading, so it is a true bound; the circumscribed radius is the
    // worst case over all headings at once and sits above every clearance this apartment affords.
    opt.clearance_floor = approach_body_.inscribed_radius();
    opt.iterations = 30;
    opt.safety_bias = params_ ? params_->route_safety_bias : 0.5f;
    opt.safety_margin = params_ ? params_->route_safety_margin_m : 0.10f;   // safe, not comfortable: see safety_margin
    opt.w_jerk = params_ ? params_->route_jerk_weight : 0.f;
    // ★ motion preferences: a clearance preference is nats per metre of route; the config owns a COPY of the footprints (it outlives this call).
    //   The route is a CURVE the body passes within clear_sigma_m of, so the density is the person's tolerance convolved with that offset
    //   (route_optimizer.h, extra_density) — the same sigma the clearance barrier uses for the walls.
    if (not motion_clear_.empty())
        opt.extra_density = [cl = motion_clear_, br = motion_body_radius(), sd = opt.clear_sigma_m](const Eigen::Vector2f &p)
        { return rc::policy::clearance_density_at(cl, p, br, sd); };
    return opt;
}
ControllerPolygon ControllerSession::smooth_plan(const ControllerPolygon &poly, bool door_axis_anchors)
{
    plan_spline_valid_ = false;
    plan_progress_s_ = 0.f;
    // ★THE CURVE IS BUILT EVEN WHEN SMOOTHING IS OFF. PlainTracker steers at a curve, so plan_spline_
    // is what makes it able to drive a click target at all; SmoothPlannedPath governs only whether the
    // smoothed SAMPLES replace the polyline handed downstream. Conflating the two made a display-level
    // preference silently decide whether the robot moves.
    if (poly.size() < 2 or params_ == nullptr) return poly;
    const bool replace_samples = params_->smooth_planned_path;
    rc::RouteSpline &spline = plan_spline_;
    rc::RouteOptimizerConfig opt = make_route_optimizer_config();
    // Anchor cross-step curves onto the doorway centreline (sigma_a = 0.05 m) from 0.8 m before the door
    // to 0.4 m short of the standpoint so the route passes straight and centred through the aperture.
    if (door_axis_anchors and door_passage_.active() and last_target_info_.has_value() and last_target_info_->from_affordance
        and last_target_info_->node_name.ends_with("_cross") and poly.size() >= 2)
    {
        const Eigen::Vector2f goal = last_target_info_->room_pos;
        const Eigen::Vector2f d(std::cos(last_target_info_->yaw_rad), std::sin(last_target_info_->yaw_rad));
        // Door line along axis: from the door node when known, else 1.4 m before the standpoint.
        const float u_door = passage_door_centre_.has_value()
                           ? std::min(-0.4f, (*passage_door_centre_ - goal).dot(d)) : -1.4f;
        const float start_along = (poly.front() - goal).dot(d);
        std::vector<float> cum(poly.size(), 0.f);
        for (std::size_t i = 1; i < poly.size(); ++i) cum[i] = cum[i - 1] + (poly[i] - poly[i - 1]).norm();
        float last_s = 0.f;
        std::vector<float> us;   // from 0.8 m before the door line to 0.4 m short of the standpoint, every 0.4 m
        for (float u = u_door - 0.8f; u <= -0.4f + 1e-3f; u += 0.4f) us.push_back(u);
        for (const float u : us)   // metres before the standpoint, along the axis
        {
            if (u <= start_along + 0.3f) continue;                    // behind the robot: nothing to pull there
            const Eigen::Vector2f a = goal + u * d;
            // Bind by arc length of the nearest polyline point, forward-only so the order is kept.
            float best_d2 = std::numeric_limits<float>::max(), best_s = last_s;
            for (std::size_t i = 0; i + 1 < poly.size(); ++i)
            {
                const Eigen::Vector2f ab = poly[i + 1] - poly[i];
                const float L2 = ab.squaredNorm();
                const float t = L2 > 1e-12f ? std::clamp((a - poly[i]).dot(ab) / L2, 0.f, 1.f) : 0.f;
                const float s = cum[i] + t * std::sqrt(L2);
                if (s < last_s) continue;
                if (const float d2 = (poly[i] + t * ab - a).squaredNorm(); d2 < best_d2) { best_d2 = d2; best_s = s; }
            }
            opt.anchors.push_back(a);
            opt.anchor_s.push_back(best_s);
            last_s = best_s;
        }
        if (not opt.anchors.empty())
        {
            opt.sigma_a = 0.05f;
            std::println("[door-axis] {}: {} anchor(s) on the door centreline pull the route straight through",
                         last_target_info_->node_name, opt.anchors.size());
        }
    }
    if (not spline.build(poly, params_->route_spacing_m,
                         [this](const Eigen::Vector2f &p, float h) { return grid_planner_.pose_free(p, h); },
                         params_->route_smoothing_m, &opt))
        return poly;   // smoothing is an improvement, never a precondition: fall back to the polyline
    plan_spline_valid_ = true;
    ++plan_spline_gen_;   // a NEW curve in the same object: consumers holding &plan_spline_ cannot see the change by address
    return replace_samples ? spline.samples() : poly;
}
// Dispatcher between continuous-route missions, door routes, and point-target planning.
bool ControllerSession::ensure_current_plan(const ControllerPlanningStep &step,
                                            ControllerObstacleTracker &obstacle_tracker,
                                            rc::TrajectoryController &path_controller,
                                            ControllerMotionCommander &motion_commander,
                                            ControllerDisplay &display,
                                            const TimeSource &time_source)
{
    // An escape maneuver (physical-stuck recovery) owns the base and must run even when NO plan
    // exists — e.g. the robot is boxed in and plan_path keeps failing. Step it here, before any
    // (re)planning, so the reverse-out completes. begin_escape reset current_plan_, so once the
    // escape finishes the next plan_path routes around the temp obstacle dropped at the wedge spot.
    // Monitor footprint yaw-correction diffs across all drive modes (temporary; delete with pose_free_legacy).
    monitor_footprint_orientation(step, time_source());
    anchor_cross_.reset();   // a per-cycle reading: only drive_point_target's update_cross_anchor may set it
    anchor_drawn_.reset();   // likewise the drawn anchor: only step_anchor_cross sets it
    // Log one returns-net census once parked at start-up on the first non-empty cloud.
    if (not startup_census_done_ and body_loaded_ and robot_still())
    {
        const auto lr = live_returns(step.robot_pose, obstacle_tracker, path_controller);
        if (lr.valid and lr.r.n_read > 0)
        {
            startup_census_done_ = true;
            log_returns_census("parked at start-up, first non-empty cloud", lr);
        }
    }


    if (step.target_changed)
    {
        reset_stuck_state();   // a fresh target = fresh navigation; don't inherit a stale stuck clock
        chain_marks_off_ = false;   // a new target is planned with the marks again
        chain_wait_ = false;        // neither a wait nor an episode carries over to a new target
        chain_ep_ = {};
        chain_ep_request_ = nullptr;
    }

    // ── CONTINUOUS ROUTE ──
    // Built once, driven in arc-length coordinates. Nothing below this block runs in that mode: there is
    // no target to replan to, and re-issuing a path is exactly what destroys the follower's continuity.
    hold_reason_.clear();      // set again below by whichever branch refuses
    if (params_ and params_->route_continuous and mission_.running())
    {
        // Local policy drives tour waypoints as successive Place goals (drive_with_policy); no arc-length curve is built.
        return true;
    }
    if (door_route_leg_.has_value())
        return drive_door_route(step, path_controller, motion_commander, time_source);
    return drive_point_target(step, obstacle_tracker, path_controller, motion_commander,
                             display, time_source);
}
rc::RouteFollower::FreeFn ControllerSession::route_free_fn()
{
    return [this](const Eigen::Vector2f &p, float hdg) { return grid_planner_.pose_free(p, hdg); };
}
std::function<bool(const Eigen::Vector2f &)> ControllerSession::policy_free_fn() const
{
    rc::RobotFootprint bare = approach_body_;
    bare.set_safety_margin(0.f);
    const float r_ins = bare.inscribed_radius();
    const float cell = grid_planner_.cell_size();
    const Eigen::Vector2f lo = grid_planner_.grid_origin() - 0.5f * Eigen::Vector2f::Constant(cell);
    const rc::policy::PlannerExtent ext{lo, lo + cell * Eigen::Vector2f(float(grid_planner_.width()), float(grid_planner_.height()))};
    return [this, ext, r_ins, cell](const Eigen::Vector2f &p)
    {
        const float d = rc::policy::extended_distance(ext, p, [this](const Eigen::Vector2f &q) { return grid_planner_.distance_at(q); });
        return rc::policy::field_free_from_distance(d, cell, r_ins);
    };
}
// ── POINT TARGET ─────────────────────────────────────────────────────────────────────────────────
// A click target or an affordance standpoint: plan a path to a POINT, smooth it, install it, and
// hold with a reason if no path exists. Never touches route_ — a mission owns that.
bool ControllerSession::drive_point_target(const ControllerPlanningStep &step,
                                          ControllerObstacleTracker &obstacle_tracker,
                                          rc::TrajectoryController &path_controller,
                                          ControllerMotionCommander &motion_commander,
                                          ControllerDisplay &display,
                                          const TimeSource &time_source)
{
    // Assert endpoint arrival on entry before any early return (continuous routes disable it).
    path_controller.set_endpoint_arrival(true);

    if (mission_.running() and params_ and not params_->route_continuous and not waypoint_mode_logged_)
    {
        waypoint_mode_logged_ = true;
        std::println("[route] mission running in WAYPOINT mode — RouteContinuous is false.");
    }
    // Lasting Orient or anchored cross: no room-frame route needed (policy drives it in drive_with_policy).
    if (lasting_goal_.has_value() or update_cross_anchor(step))
    {
        if (current_plan_.has_value() or path_controller.is_active())
        {
            path_controller.stop();
            current_plan_.reset();
            plan_spline_valid_ = false;
        }
        no_route_since_ms_ = 0;          // not a planner failure: nothing was asked of the planner
        return true;
    }
    // Policy-driven target (not a hybrid chain Place): build display route only; driving is gated on the policy field.
    if (not (chain_hybrid_on() and chain_hybrid_place_))
    {
        if (step.target_changed or not current_plan_.has_value())
        {
            if (const auto route = grid_planner_.plan(step.plan_origin, step.target.room_pos); route.has_value())
                current_plan_ = ControllerPathPlan{.room_path = *route};
            else
                current_plan_ = ControllerPathPlan{.room_path = {step.robot_pose.pos, step.target.room_pos}};   // display stub
            plan_spline_valid_ = false;
            plan_is_policy_stub_ = true;
            if (step.target_changed) plan_stub_replaced_for_ = 0;   // a new or changed target may be planned onto the chain, once
        }
        return true;
    }
    // Replace an unsmoothed policy stub once per target when entering the hybrid chain Place path.
    const bool replace_stub = plan_is_policy_stub_ and plan_stub_replaced_for_ != active_target_id_;
    if (replace_stub) plan_stub_replaced_for_ = active_target_id_;
    plan_is_policy_stub_ = false;
    // Wait state: blocked by marks not on the map (route exists on map alone). Watch marks here since returning
    // false skips execute_plan. ★FLAGGED: no give-up time here; caller's contract timeout bounds the wait.
    if (chain_wait_)
    {
        if (not step.target_changed) chain_observe(rc::policy::to_policy_pose(step.robot_pose), obstacle_tracker);
        if (step.target_changed or not chain_wait_) chain_wait_ = false;
        else
        {
            current_plan_.reset();
            plan_spline_valid_ = false;
            no_route_since_ms_ = 0;   // waiting is not a planner failure: the no-route clock does not run
            note_hold(std::format("WAIT: the way to '{}' is blocked by what the map does not have ({} marks) — watching",
                                  step.target.node_name, chain_marks_.marks.size()));
            return false;
        }
    }
    // If a mark near the route cleared, replan only if the cleared world yields a shorter route.
    if (chain_clear_check_)
    {
        chain_clear_check_ = false;
        if (not step.target_changed and current_plan_.has_value() and plan_spline_valid_ and chain_have_s_
            and driven_curve().owner == DriveOwner::PointPlan)
            if (const auto cand = grid_planner_.plan(step.plan_origin, step.target.room_pos);
                cand.has_value() and rc::chain::shorter_route(*cand, plan_spline_.length() - chain_s_prog_, grid_planner_.params.cell_size_m))
            {
                std::println("[chain] a cleared mark opens a shorter route to '{}' ({:.2f} m < {:.2f} m left): re-plan",
                             step.target.node_name, rc::chain::polyline_length(*cand), plan_spline_.length() - chain_s_prog_);
                current_plan_.reset();
                plan_spline_valid_ = false;
            }
    }
    if (step.target_changed or not current_plan_.has_value() or replace_stub)
    {
        // FOOTPRINT PLANNER. The robot's real shape is tested against the grid; obstacles are NOT inflated.
        // Falls back to nothing — if this cannot find a route, the HOLD branch below reports precisely why.
        mission_.note_replan();   // counted whether or not it succeeds — a failed replan is the worse one
        const auto route = grid_planner_.plan(step.plan_origin, step.target.room_pos);
        // Marks blocked the route last cycle, map alone routes -> enter WAIT instead of driving into the mark.
        if (route.has_value() and chain_marks_off_ and chain_marks_drive())
        {
            chain_wait_ = true;
            chain_marks_off_ = false;   // the marks are back in the world; a clear ends the wait (chain_observe)
            note_mode("wait", [&]{ return std::format("no route on map + {} marks, one on the map alone", chain_marks_.marks.size()); });
            current_plan_.reset();
            plan_spline_valid_ = false;
            std::println("[chain] WAIT: no route to '{}' with {} marks, one on the map alone — stopped, watching the marks",
                         step.target.node_name, chain_marks_.marks.size());
        }
        else if (route.has_value())
        {
            ControllerPathPlan plan{.room_path = *route};
            // Smooth it the same way a mission route is smoothed. A click target should not get a
            // visibly worse path than a tour does, and the follower's steering command follows curvature
            // either way — a C1 polyline steps it at every turning point regardless of who asked.
            plan.room_path = smooth_plan(plan.room_path);
            current_plan_ = std::move(plan);
        }
        else if (chain_marks_in_world_)
        {
            // Marks left no route: retry on the map alone next cycle (chain_marks_off_) to decide WAIT vs no route.
            // Not a route failure of the target itself, so do not record in route_failure_.
            current_plan_.reset();
            plan_spline_valid_ = false;
            chain_marks_off_ = true;
            std::println("[chain] no route to '{}' with {} marks: is there one on the map alone? (WAIT if so)",
                         step.target.node_name, chain_marks_.marks.size());
        }
        else
        {
            // BRACES MATTER HERE: without them the invalidation below runs on the SUCCESS path too,
            // immediately undoing the smooth_plan() that just fitted the curve — and the band would
            // then never deform a plan, silently, while every flag said it was enabled.
            current_plan_.reset();
            plan_spline_valid_ = false;   // the fitted curve belongs to the plan being dropped
            // Tell the REPAIR stage that this exact target could not be routed. It cannot be discovered
            // there — reachability is global, and only the search knows it — so the next cycle's repair
            // asks for the nearest REACHABLE pose instead of merely the nearest free one.
            route_failure_.note_failure(step.target.node_name,
                                        last_raw_target_pos_.value_or(step.target.room_pos),
                                        step.robot_pose.pos.head<2>().cast<float>());
            // A held reachability fallback that no longer routes is stale (the map moved under it, and
            // fix_still_good only re-checks that the body FITS there). Drop it: the record above now
            // names THIS robot pose, so next cycle the flood fill re-solves from here.
            unroutable_fix_.reset();
        }
    }

    if (!current_plan_.has_value() || current_plan_->room_path.empty())
    {
        update_display(step.robot_pose,
                       display,
                       obstacle_tracker.display_obstacle_polygons(),
                       obstacle_tracker.temporary_obstacle_rfe_points(),
                       params_ ? params_->max_lidar_draw_points : 0);
        // Planner failure holds and reports instead of triggering stuck-escape (reversing cannot fix a planner).
        // Reset stuck state so a genuine wedge later starts from a clean window.
        reset_stuck_state();
        path_controller.stop();
        motion_commander.stop_robot();
        if (no_route_since_ms_ == 0) no_route_since_ms_ = time_source();   // reported Unreachable by execute_plan
        note_why(rc::why::Cause::NoRoute,
                 std::format("no route to '{}' at ({:.2f},{:.2f}) for {:.1f} s: {}{}", step.target.node_name,
                             step.target.room_pos.x(), step.target.room_pos.y(),
                             double(time_source() - no_route_since_ms_) * 1e-3, grid_planner_.last_failure(),
                             unroutable_fix_.has_value() ? " (a reachability fallback is held)" : ""));
        if (time_source() - last_no_route_log_ms_ >= 3000)
        {
            last_no_route_log_ms_ = time_source();
            std::println("[controller] HOLDING — no route to '{}': {}. Not escaping: the robot is not wedged, "
                         "the planner produced no path, and reversing cannot fix a planner.",
                         step.target.node_name, grid_planner_.last_failure());
            // Door passage diagnostic: dump corridor axis feasibility and blockers to door_passage_world.txt.
            if (not door_passages_.empty() and door_passages_.front().size() == 4)
            {
                const auto &c = door_passages_.front();
                const Eigen::Vector2f a = 0.5f * (c[0] + c[3]), b = 0.5f * (c[1] + c[2]);
                const Eigen::Vector2f d = (b - a).normalized();
                const float yaw = std::atan2(d.y(), d.x());
                std::ofstream f("door_passage_world.txt", std::ios::out | std::ios::trunc);
                f.imbue(std::locale::classic());
                f << "start " << step.robot_pose.pos.x() << ' ' << step.robot_pose.pos.y() << '\n';
                f << "goal " << step.target.room_pos.x() << ' ' << step.target.room_pos.y() << '\n';
                for (const auto &p : c) f << "corridor " << p.x() << ' ' << p.y() << '\n';
                for (const auto &p : room_polygon_) f << "room " << p.x() << ' ' << p.y() << '\n';
                std::string blocked;
                for (float s = 0.f; s <= (b - a).norm(); s += 0.1f)
                {
                    const Eigen::Vector2f q = a + s * d;
                    const bool fr = grid_planner_.pose_free(q, yaw);
                    f << "axis " << s << ' ' << q.x() << ' ' << q.y() << ' ' << (fr ? 1 : 0) << '\n';
                    if (not fr) blocked += std::format(" {:.1f}", s);
                }
                int n_res = 0;
                for (const auto &q : obstacle_tracker.residual_cells())
                    if (rc::corner_visibility::point_in_polygon(q, c)) { ++n_res; f << "residual " << q.x() << ' ' << q.y() << '\n'; }
                for (const auto &o : obstacle_tracker.display_obstacle_polygons())
                    for (const auto &p : o.polygon)
                        if (rc::corner_visibility::point_in_polygon(p, c))
                        { f << "obs " << (o.label.empty() ? "-" : o.label) << ' ' << (o.color_key.empty() ? "-" : o.color_key)
                            << ' ' << p.x() << ' ' << p.y() << '\n'; }
                f << "exempt";
                for (const auto &n : obstacle_tracker.exempt_names()) f << ' ' << n;
                f << '\n';
                std::println("[door-passage] no route through the corridor: body refused at axis metres [{} ] of {:.1f}; "
                             "{} residual cells inside it — see door_passage_world.txt",
                             blocked, (b - a).norm(), n_res);
            }
        }
        return false;
    }

    no_route_since_ms_ = 0;   // a route exists this cycle
    if (step.target_changed || !path_controller.is_active())
    {
        // Presmoothed: smooth_plan already fitted the C2 curve AND checked every sample against the
        // footprint, so set_path's elastic band and C1 spline would only undo both.
        ++path_generation_;      // a new curve: cross-track before and after are different questions
        if (params_ and params_->smooth_planned_path)
            path_controller.set_path_presmoothed(current_plan_->room_path);
        else
            path_controller.set_path(current_plan_->room_path);
        // Hand the point-target curve to PLAIN (force_reset because plan_spline_ is reused in place at the same address).
        path_controller.set_route(plan_spline_valid_ and plan_spline_.valid() ? &plan_spline_ : nullptr,
                                  /*force_reset=*/true);
        // Facing requirement comes from the contract's policy gated by GoalFacingYawEnabled (wants_final_facing).
        const bool want_facing = wants_final_facing(step.target);
        path_controller.set_goal_facing_yaw(want_facing
                                                ? std::optional<float>(step.target.yaw_rad)
                                                : std::nullopt);
    }

    return true;
}
ControllerSession::DrivenCurve ControllerSession::driven_curve() const
{
    // The one curve the tracker drives: the point plan (click or affordance) fitted in plan_spline_.
    if (plan_spline_valid_ and plan_spline_.valid())
        return {DriveOwner::PointPlan, &plan_spline_, &plan_spline_.samples(),
                plan_spline_.control_points().size()};
    return {};
}
void ControllerSession::step_route_band(const DrivenCurve &curve,
                                        const ControllerRobotPose &robot_pose,
                                        rc::TrajectoryController &path_controller)
{
    // Truncate band_diag.csv before any early return so a disabled run never archives a previous run's file.
    ensure_band_csv(params_ != nullptr and params_->band_enabled);
    if (params_ == nullptr or not params_->band_enabled) return;
    if (not path_controller.is_active()) return;
    if (not curve.valid()) return;
    const rc::RouteSpline &spline = *curve.spline;
    const std::size_t M = curve.control_count;
    // optimize_route requires M >= 4 (endpoints pinned, so at least 2 interior points); log refusal row before returning.
    if (M < 4) { log_band_diagnostics(overlay_now_ms_, rc::RouteOptimizerReport{}, 0, 0, M); return; }

    // Do not deform while pivoting in place (arc-length progress frozen): re-solving the same window against
    // a rotating robot-frame ESDF accumulates bending energy into loops. Log a no-op row and return.
    if (path_controller.tracker_pivoting())
    {
        log_band_diagnostics(overlay_now_ms_, rc::RouteOptimizerReport{}, 0, 0, M);
        return;
    }
    if (params_->band_period_cycles > 1 and (band_cycle_++ % params_->band_period_cycles) != 0) return;

    // Map arc-length progress proportionally to control-point indices (polyline vs spline arc lengths differ).
    const float len = std::max(0.01f, spline.length());
    // Forward-only projection prevents a self-crossing path from teleporting progress to the wrong branch.
    plan_progress_s_ = spline.project(robot_pose.pos, plan_progress_s_, 3.0f);
    const float progress = plan_progress_s_;
    const float frac = std::clamp(progress / len, 0.f, 1.f);
    const float h = std::max(0.05f, spline.control_spacing());
    const auto i_robot = static_cast<std::size_t>(frac * static_cast<float>(M));
    // Freeze control points whose cubic B-spline basis overlaps the tracker preview [s, s + v*T_lag + W/2]
    // (floor((s + preview)/h) + 3), floored by BandLead. When BandProximalSigmaM > 0, release the near support
    // points and bound per-solve motion with a proximal anchor prior instead.
    const float kBandProximalSigmaM = params_->band_proximal_sigma_m;   // Controller.BandProximalSigmaM
    const float preview_m = base_speed_lin_ * path_controller.params.plain_T_lag
                          + 0.5f * path_controller.params.plain_W;
    const auto lead_preview = static_cast<std::size_t>(std::floor(preview_m / h)) + 1;
    const auto lead_cfg = static_cast<std::size_t>(std::ceil(std::max(0.f, params_->band_lead_m) / h));
    const auto lead = kBandProximalSigmaM > 0.f ? lead_preview
                                                : std::max(lead_cfg, lead_preview + 2);
    const auto span = static_cast<std::size_t>(std::ceil(std::max(h, params_->band_window_m) / h));
    const std::size_t freeze_before = std::min(i_robot + lead, M);
    const std::size_t freeze_after  = std::min(freeze_before + span, M);
    if (freeze_after <= freeze_before + 1) return;    // window collapsed (route nearly finished)

    // ── The live field, room frame ──
    // The ESDF is robot-frame, so each query is transformed in and each gradient transformed back out.
    // Outside its 8x8 m box clearance_at returns 100 m: a one-sided clearance term sees no deficit there
    // and applies no force, so the band simply cannot be driven by geometry the field does not cover.
    const Eigen::Affine2f pose = robot_pose.as_transform();
    const Eigen::Matrix2f R = pose.linear();
    const Eigen::Matrix2f Rt = R.transpose();
    const Eigen::Vector2f t = pose.translation();
    std::function<float(const Eigen::Vector2f &)> distance = [&path_controller, Rt, t](const Eigen::Vector2f &p) -> float
    {
        const Eigen::Vector2f r = Rt * (p - t);
        return path_controller.clearance_at(r.x(), r.y());
    };
    std::function<Eigen::Vector2f(const Eigen::Vector2f &)> gradient = [&path_controller, Rt, t, R](const Eigen::Vector2f &p) -> Eigen::Vector2f
    {
        const Eigen::Vector2f r = Rt * (p - t);
        return R * path_controller.clearance_gradient_at(r.x(), r.y());
    };
    const auto band_t0 = std::chrono::steady_clock::now();

    rc::RouteOptimizerReport rep;
    {
        // A plan has no authored waypoints, so it carries NO anchor likelihood — and it does not need
        // one: optimize_route always pins the endpoints, which is exactly the requirement ("still start
        // where I am and still end at the target"). Everything between is free to answer to clearance
        // and bending alone, which is what makes this useful in a corner.
        rc::RouteOptimizerConfig cfg = make_route_optimizer_config(/*with_live=*/false);   // overridden by the band's own live field just below
        cfg.enabled = true;
        cfg.distance = distance;
        cfg.distance_gradient = gradient;
        cfg.freeze_before = freeze_before;
        cfg.freeze_after = freeze_after;
        cfg.iterations = std::max(1, params_->band_iterations);
        // Band uses its own clearance weight (leaving one-shot smoothing at 1.0) and contact-risk clearance
        // (-log P(no contact) under tracking + pose sigma) so free space does not pull the curve.
        cfg.w_clear = params_->band_clearance_weight;
        cfg.clearance_risk = true;
        cfg.clear_sigma_m = std::hypot(chain_sigma_track_now_, policy_pose_xy_std_);
        cfg.verbose = false;          // this runs at control rate; per-cycle logging is noise
        if (kBandProximalSigmaM > 0.f)
        {
            // PROXIMAL PRIOR: anchor every free knot to where the curve passes through it NOW, at the
            // optimiser's own anchor form (the B-spline evaluated at the knot: (P[i-1] + 4 P[i] + P[i+1])/6).
            // The clearance deficit then moves the route a bounded distance per solve and the tracker
            // sees a drift, not a step. Warm start is already the case: the polygon IS the state.
            const auto &P = plan_spline_.control_points();
            for (std::size_t i = std::max<std::size_t>(1, freeze_before); i + 1 < P.size() and i < freeze_after; ++i)
            {
                cfg.anchors.push_back((P[i - 1] + 4.f * P[i] + P[i + 1]) / 6.f);
                cfg.anchor_s.push_back(static_cast<float>(i) * h);
            }
            cfg.sigma_a = kBandProximalSigmaM;
        }
        rep = plan_spline_.deform(cfg);
    }
    // Logged BEFORE the early return, so a rejected or no-op solve leaves a row too. A band that is on
    // and doing nothing must be visible as such — "enabled" and "working" are different claims, and a
    // run where every solve moved 0.000 m would otherwise look exactly like a working one.
    band_solve_ms_ = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - band_t0).count();
    log_band_diagnostics(overlay_now_ms_, rep, freeze_before, freeze_after, M);
    band_solve_ms_ = 0.f;
    if (not rep.ran or rep.rejected) return;

    // Hand the follower the deformed geometry WITHOUT resetting it — see update_path_geometry. The
    // prefix is frozen, so arc length behind the robot is unchanged and progress()/waypoint arc lengths
    // still mean what they did.
    const auto &deformed = *curve.samples;
    // ★THE CURVE BEING DRIVEN, WHICH IS NOT ALWAYS THE MISSION'S. step_route_band serves BOTH a
    // mission route and a clicked/affordance point plan — `on_mission` above is exactly that
    // distinction — and `deformed` is whichever one this cycle actually deformed. Publishing
    // route_.path() here instead put the MISSION's route on the canvas while the robot drove to a
    // clicked target, so a far-away click showed the old tour rather than the route to the click.
    path_controller.update_path_geometry(deformed);
    current_plan_ = ControllerPathPlan{.room_path = deformed};
}
void ControllerSession::ensure_band_csv(bool band_enabled)
{
    if (band_csv_open_) return;
    band_csv_.open("band_diag.csv", std::ios::out | std::ios::trunc);
    band_csv_.imbue(std::locale::classic());  // decimal POINT regardless of LANG (CLAUDE.md)
    band_csv_open_ = true;
    if (!band_csv_.is_open()) return;
    if (not band_enabled)
    {
        // A file that says so, rather than no file — which archive_on_stop would fill with the last
        // run's contents. An absent measurement and a stale one are not the same thing.
        band_csv_ << "# BAND DISABLED for this run (BandEnabled=false) — no solves were attempted.\n"
                     "# This file is deliberately header-only: it records the ABSENCE of band activity,\n"
                     "# which is what a control arm of the A/B needs to be able to state.\n";
        band_csv_.flush();
        return;
    }
    band_csv_ << "# local elastic band — ONE ROW PER SOLVE ATTEMPT, including the ones that did\n"
                         "# nothing: ran=0 means the solve was refused (degenerate window / no field),\n"
                         "# rejected=1 means it solved and the acceptance test reverted it. A band that is\n"
                         "# enabled and inert must be readable as such.\n"
                         "# win_lo/win_hi = deformable control-point index range; ctrl_n = polygon size.\n"
                         "# solve_ms = this cycle's band wall time (the near field's build + the solve; 0 on a refusal);\n"
                         "#   near_elems = the near model's surfaces + model segments ([Route] NearFieldClearance; 0 off).\n"
                         "# clr_before/clr_after are the OPTIMISER's min clearance over the route, in the\n"
                         "#   LIVE robot-frame field — not comparable with the run JSON's body clearance.\n"
                         "t_ms,ran,rejected,uvd_violated,iterations,win_lo,win_hi,ctrl_n,"
                         "max_move_m,cost_before,cost_after,clr_before,clr_after,"
                 "e_kappa,e_clear,e_anchor,e_gauge,solve_ms,near_elems\n";
}
void ControllerSession::log_band_diagnostics(std::uint64_t t_ms, const rc::RouteOptimizerReport &rep,
                                             std::size_t freeze_before, std::size_t freeze_after,
                                             std::size_t ctrl_count)
{
    if (!band_csv_.is_open()) return;
    band_csv_ << t_ms << ',' << (rep.ran ? 1 : 0) << ',' << (rep.rejected ? 1 : 0) << ','
              << (rep.uvd_violated ? 1 : 0) << ',' << rep.iterations << ','
              << freeze_before << ',' << freeze_after << ',' << ctrl_count << ','
              << rep.max_move_m << ',' << rep.cost_before << ',' << rep.cost_after << ','
              << rep.min_clearance_before << ',' << rep.min_clearance_after << ','
              << rep.e_kappa << ',' << rep.e_clear << ',' << rep.e_anchor << ',' << rep.e_gauge << ','
              << band_solve_ms_ << "," << 0 << '\n';
}
