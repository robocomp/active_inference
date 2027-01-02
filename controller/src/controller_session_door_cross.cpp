// controller door crossing: door passage routes, the robot-frame cross anchor, live returns census, and the crossing protocol.
#include "controller_session.h"
#include "corner_visibility.h"
#include "door_route.h"
#include "../../common/graph_provenance/creation_stamp.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <print>
#include <ranges>

// ── DOOR ROUTE (controller_door_passage.h ROUTE MODE) ──────────────────────────────────────────────────────────────────
// The waypoints come from door_route.h (door_concept's two published targets + the aperture centre, slid ALONG THE AXIS only
// where the grid says the footprint is not free); RouteFollower::build plans every hop with the grid planner and fits ONE
// curve, exactly as a mission route is built. A build that fails is reported to the passage, which re-keys the leg once.
std::optional<ControllerSession::PerceivedDoor> ControllerSession::perceived_door(const std::string &door,
                                                                                 const ControllerRobotPose &robot_pose) const
{
    if (graph_ == nullptr) return std::nullopt;
    const std::string aff = "aff_" + door + "_cross";
    const auto n = graph_->get_node_info(aff);
    if (not n.has_value()) return std::nullopt;
    const auto a = read_cross_anchor(n->id(), aff, /*accept_stale=*/false);
    if (not a.has_value() or not a->fresh or a->width_m <= 0.f or not a->pose.x.allFinite()) return std::nullopt;
    const ControllerRobotPose &cpose = tracker_pose_.has_value() ? *tracker_pose_ : robot_pose;
    const auto g = rc::policy::gap_in_room(a->pose, a->width_m, cpose);
    // Anchor +y goes through the opening from the robot's side; route axis normal points into the current room.
    return PerceivedDoor{.axis = {g.centre, -g.normal.normalized()}, .gap = g, .anchor_id = a->anchor_id, .name = a->name};
}
bool ControllerSession::build_door_route(const ControllerRobotPose &robot_pose, std::uint64_t now_ms, float tol_xy)
{
    const auto &leg = *door_route_leg_;
    door_route_key_ = leg.key;
    door_route_vantage_.reset();   // this leg's route is not built yet
    at_vantage_logged_.reset();
    door_route_build_ms_ = now_ms;
    door_route_active_ = false;
    const rc::door_route::Target appr{leg.approach, leg.approach_yaw};
    const std::optional<rc::door_route::Target> cross =
        leg.cross.has_value() ? std::optional<rc::door_route::Target>(rc::door_route::Target{*leg.cross, leg.cross_yaw}) : std::nullopt;
    rc::door_route::Params prm;
    // The body's reach toward the door (its support along the body's forward +y — drive_with_policy's half_len), the grid's
    // cell, and the corridor's forward extent past the cross target (DoorPassage::corridor: 0.8 m) — the room P_post may
    // slide into.
    prm.body_reach_m = approach_body_.support_radius(0.f, Eigen::Vector2f(0.f, 1.f));
    prm.step_m = grid_planner_.cell_size();
    prm.post_slide_m = 0.8f;
    prm.lead_m = params_ ? params_->route_smoothing_m : 0.f;   // the last segment is the door's normal (door_route.h Params::lead_m)
    // Opening half-width: sideways vantage allowance when nothing on the axis is free (door_route.h Params::opening_half_m).
    if (graph_ != nullptr)
        if (const auto dn = graph_->get_node(leg.door); dn.has_value())
            if (const auto w = graph_->get_attrib_by_name<width_m_att>(dn.value()); w.has_value() and w.value() > 0.f)
                prm.opening_half_m = 0.5f * w.value();
    // Use the interaction anchor as the perceived axis when available (door_route.h).
    prm.standpoint_live = graph_ != nullptr and graph_->has_node("aff_" + leg.door + "_approach");
    // A shut door's approach finishes where door_concept's approach contract holds (door_route.h in_reach).
    // (the contract's own level, `pre:door_reach_prob` on aff_<door>_approach, read once for this leg; door_concept's verdict and its
    //  published band read now — door_reach_reading.h)
    if (graph_ != nullptr)
    {
        const auto rd = shut_approach_.at_build(*graph_, leg.key, leg.door, leg.through);
        prm.robot_in_reach = rd.in_reach;
        prm.band = rd.band;
        if (not leg.through)
            std::println("[door-route] {}: shut-door approach — contract level {}, door_concept's verdict {}, band {}", leg.door,
                         shut_approach_.level().has_value() ? std::format("{:.2f}", *shut_approach_.level()) : std::string("none"),
                         rd.in_reach.has_value() ? (*rd.in_reach ? "in reach" : "out of reach") : "none",
                         rd.band.has_value() ? std::format("[{:.2f}, {:.2f}] m", rd.band->first, rd.band->second)
                                             : std::string("not published (CD1's standpoint rule)"));
    }
    const auto seen = perceived_door(leg.door, robot_pose);
    door_route_anchor_id_ = seen.has_value() ? seen->anchor_id : 0;
    // A shut door's vantage must also be free in the local policy's own field.
    const auto policy_free = leg.through ? std::function<bool(const Eigen::Vector2f &)>{} : policy_free_fn();
    auto plan = rc::door_route::plan(appr, cross, passage_door_centre_, robot_pose.pos, leg.through, prm,
                                     [this, &policy_free](const Eigen::Vector2f &p, float h)
                                     { return grid_planner_.pose_free(p, h) and (not policy_free or policy_free(p)); },
                                     seen.has_value() ? std::optional<rc::door_route::Axis>(seen->axis) : std::nullopt);
    // ★ CHAINED END (chained_action.h): the route's post is the chosen standoff, never past door_concept's published cross target
    //   (the far room is not in this grid); the servo's drive-in goes on to the chosen standoff (cross_standoff_m).
    if (plan.through and plan.has_axis and chain_end_.has_value() and not plan.waypoints.empty())
    {
        const float s = std::min(chain_end_->s, plan.s_post);
        const Eigen::Vector2f n_in = (plan.post - plan.ap).norm() > 1e-4f ? (plan.ap - plan.post).normalized() : Eigen::Vector2f::UnitY();
        plan.s_post = s;
        plan.post = plan.ap - s * n_in;
        plan.post_yaw = chain_end_->yaw;
        plan.waypoints.back() = plan.post;
    }
    if (not plan.why.empty())
    {
        std::println("[door-route] {}: cannot place the route: {}", leg.door, plan.why);
        door_passage_.note_route(leg.key, rc::DoorPassage::RouteReport::Failed, plan.why);
        return false;
    }
    if (plan.in_reach)
    {
        // door_concept already rates the robot in reach: approach is done, advance to `open`.
        std::println("[door-route] {}: door_concept rates the robot in reach ({:.2f} m from the door) — the approach is done, no drive",
                     leg.door, plan.has_axis ? plan.s_pre : -1.f);
        door_passage_.note_route(leg.key, rc::DoorPassage::RouteReport::Arrived);
        return true;
    }
    if (plan.waypoints.empty() and plan.pre_omitted)
    {
        // An approach leg from the doorway: the robot is nearer the hole than any vantage the grid admits — the approach is
        // done. Reported as the route's arrival, so the passage goes on to `open` / `cross` as from the vantage itself.
        std::println("[door-route] {}: the robot stands in the doorway, nearer the hole than any vantage — the approach is done",
                     leg.door);
        door_passage_.note_route(leg.key, rc::DoorPassage::RouteReport::Arrived);
        return true;
    }
    if (rc::door_route::approach_already_done(plan, robot_pose.pos, tol_xy))
    {
        std::println("[door-route] {}: the robot is already at the vantage: the approach is done", leg.door);
        door_passage_.note_route(leg.key, rc::DoorPassage::RouteReport::Arrived);
        return true;
    }
    if (not plan.has_axis)
        std::println("[door-route] {}: no aperture centre in this frame — driving door_concept's targets as published", leg.door);
    last_plan_failure_.clear();
    door_route_.set_optimizer(make_route_optimizer_config());
    // Hops into and out of the aperture follow the straight door axis (only robot -> P_pre is grid-planned),
    // because the inflated planner footprint can refuse a narrow doorway with an open leaf.
    const Eigen::Vector2f ap_pt = plan.ap;
    const bool axis_known = plan.has_axis;
    auto door_plan = [this, ap_pt, axis_known](const Eigen::Vector2f &a, const Eigen::Vector2f &b)
        -> std::optional<std::vector<Eigen::Vector2f>>
    {
        if (axis_known and ((a - ap_pt).norm() < 1e-3f or (b - ap_pt).norm() < 1e-3f))
        {
            const int n = std::max(2, static_cast<int>(std::ceil((b - a).norm() / std::max(0.02f, grid_planner_.cell_size()))) + 1);
            std::vector<Eigen::Vector2f> line;
            for (int i = 0; i < n; ++i) line.push_back(a + (b - a) * (static_cast<float>(i) / static_cast<float>(n - 1)));
            return line;
        }
        auto r = grid_planner_.plan(a, b);
        if (not r.has_value()) last_plan_failure_ = grid_planner_.last_failure();
        return r;
    };
    bool ok = door_route_.build(robot_pose.pos, plan.waypoints, 1, door_plan, route_free_fn(),
                                params_ ? params_->route_spacing_m : 0.05f, params_ ? params_->route_smoothing_m : 0.40f);
    if ((not ok or not door_route_.valid()) and plan.has_lead)   // the lead-in is unreachable: the route without it
    {
        plan.waypoints.erase(plan.waypoints.begin());
        plan.has_lead = false;
        ok = door_route_.build(robot_pose.pos, plan.waypoints, 1, door_plan, route_free_fn(),
                               params_ ? params_->route_spacing_m : 0.05f, params_ ? params_->route_smoothing_m : 0.40f);
    }
    if (not ok or not door_route_.valid())
    {
        const std::string why = last_plan_failure_.empty() ? std::string("the planner refused a hop") : last_plan_failure_;
        std::println("[door-route] {}: RouteFollower::build failed ({})", leg.door, why);
        door_passage_.note_route(leg.key, rc::DoorPassage::RouteReport::Failed, why);
        return false;
    }
    std::println("[door-route] {}: pre ({:.2f},{:.2f}) s={:.2f}{} ap ({:.2f},{:.2f}) post {} — {} waypoint(s), {} pts, {:.2f} m{}",
                 leg.door, plan.pre.x(), plan.pre.y(), plan.s_pre, plan.pre_moved ? " (slid along the axis: footprint not free)" : "",
                 plan.ap.x(), plan.ap.y(),
                 plan.through ? std::format("({:.2f},{:.2f}) s={:.2f}{}", plan.post.x(), plan.post.y(), plan.s_post,
                                            plan.post_moved ? " (slid along the axis)" : "")
                              : std::string("— (the door reads shut: the route ends at the vantage)"),
                 plan.waypoints.size(), door_route_.path().size(), door_route_.length(),
                 std::string(seen.has_value() ? ", on the PERCEIVED opening of " + seen->name : ", on the room-frame door")
                     + (plan.pre_omitted ? " (no vantage: the robot stands in the doorway)" : ""));
    // V's arc length along the curve (the nearest curve point): the approach goals end there, a through leg's cross begins.
    door_vantage_s_ = door_route_.length();
    if (not plan.pre_omitted)
    {
        float best = std::numeric_limits<float>::infinity();
        for (float sa = 0.f; sa <= door_route_.length(); sa += 0.02f)
            if (const float dd = (door_route_.spline().position_at(sa) - plan.pre).norm(); dd < best) { best = dd; door_vantage_s_ = sa; }
    }
    // The policy's Place goals: the curve's points every 2·tol_xy of arc (consecutive arrival discs touch, never overlap),
    // the last one with the leg's final heading (facing the door at P_pre; the travel direction at P_post).
    door_route_goals_.clear();
    door_route_vantage_ = door_route_.spline().position_at(door_vantage_s_);
    door_route_no_vantage_ = plan.pre_omitted;
    const float L = door_route_.length();
    const float ds = std::max(2.f * tol_xy, grid_planner_.cell_size());
    // up to the vantage: the approach target (the last of them faces the door); past it, a through leg's cross goals
    for (float sa = ds; sa < door_vantage_s_ - 0.5f * ds; sa += ds) door_route_goals_.push_back({door_route_.spline().position_at(sa), std::nullopt});
    if (door_vantage_s_ < L - 1e-3f)
    {
        door_route_goals_.push_back({door_route_.spline().position_at(door_vantage_s_), plan.pre_yaw});
        door_route_vantage_goals_ = static_cast<int>(door_route_goals_.size());
        for (float sa = door_vantage_s_ + ds; sa < L; sa += ds) door_route_goals_.push_back({door_route_.spline().position_at(sa), std::nullopt});
        door_route_goals_.push_back({door_route_.spline().position_at(L), plan.through ? plan.post_yaw : plan.pre_yaw});
    }
    else
    {
        door_route_goals_.push_back({door_route_.spline().position_at(L), plan.through ? plan.post_yaw : plan.pre_yaw});
        door_route_vantage_goals_ = static_cast<int>(door_route_goals_.size());
    }
    door_route_goal_index_ = 0;
    door_route_active_ = true;
    return true;
}
// ── Chained cross end (chained_action.h) ──────────────────────────────────────────────────────────────────────
// Computed once per through-leg and next goal: pick the point on the door axis from past the leaf's swept arc
// to the standoff that minimises travel+turn time to leg.next (straight-line approximation in the unmapped far room).
void ControllerSession::update_chain_end(const ControllerPlanningStep &step)
{
    const auto &leg = *door_route_leg_;
    if (not leg.through or not leg.next.has_value()) { chain_end_.reset(); chain_end_key_.clear(); return; }
    const std::string key = std::format("{}|{:.2f},{:.2f}", leg.key, leg.next->p.x(), leg.next->p.y());
    if (key == chain_end_key_) return;
    chain_end_key_ = key;
    chain_end_.reset();
    std::optional<rc::door_route::Axis> axis;
    if (const auto seen = perceived_door(leg.door, step.robot_pose); seen.has_value()) axis = seen->axis;
    else axis = rc::door_route::axis_from({leg.approach, leg.approach_yaw}, passage_door_centre_);
    if (not axis.has_value() or not leg.cross.has_value())
    {
        std::println("[chain] {}: no door axis / cross target to place the end on — the end stays as published", leg.door);
        return;
    }
    const float half_w = std::max(approach_body_.support_radius(0.f, Eigen::Vector2f(1.f, 0.f)),
                                  approach_body_.support_radius(0.f, Eigen::Vector2f(-1.f, 0.f)));
    const float half_len = std::max(approach_body_.support_radius(0.f, Eigen::Vector2f(0.f, 1.f)),
                                    approach_body_.support_radius(0.f, Eigen::Vector2f(0.f, -1.f)));
    const float r_body = std::hypot(half_w, half_len);   // "wholly past" = beyond the circumscribed radius (drive_door_route)
    const float s_pub = (*leg.cross - axis->c).dot(-axis->n);
    // today's end: the servo drives in to its standoff past the plane when it takes the doorway, else the route ends at the cross target
    const float s_max = std::max(s_pub, params_ != nullptr ? params_->anchor_cross_standoff_m : 2.0f);
    std::optional<float> p_entered;   // P(the leaf sits on the side being ENTERED) = 1 - P(it swings into the room the door hangs from)
    float leaf_len = 0.f;
    if (graph_ != nullptr)
        if (const auto dn = graph_->get_node(leg.door); dn.has_value())
        {
            if (const auto pi = graph_->get_attrib_by_name<door_leaf_into_room_prob_att>(dn.value()); pi.has_value())
                p_entered = 1.f - *pi;
            if (const auto w = graph_->get_attrib_by_name<width_m_att>(dn.value()); w.has_value() and w.value() > 0.f) leaf_len = w.value();
        }
    if (leaf_len <= 0.f) p_entered.reset();   // no leaf length: no swept region to place the end beyond
    rc::chain::EndRegion reg;
    reg.centre = axis->c;
    reg.n = axis->n;
    reg.s_max = s_max;
    reg.s_min = rc::chain::swept_standoff(r_body, p_entered, leaf_len, s_max);
    reg.step_m = grid_planner_.cell_size();
    reg.v_max = params_ != nullptr ? params_->max_adv_speed_mps : 0.35f;
    reg.w_max = params_ != nullptr ? params_->max_rot_speed_rps : 1.0f;
    const auto c = rc::chain::choose_end(reg, *leg.next);
    if (not c.has_value()) return;
    chain_end_ = ChainEnd{.s = c->s, .yaw = c->yaw};
    std::println("[chain] step {}: end pose chosen ({:.2f},{:.2f},{:.0f} deg) for next goal {} at ({:.2f},{:.2f}) (cost-to-go {:.1f} s, turn {:.0f} deg) "
                 "— {:.2f} m past {} in [{:.2f}, {:.2f}] (leaf on the entered side: {})",
                 leg.next->label.empty() ? leg.door : leg.next->label, c->p.x(), c->p.y(), c->yaw * 57.2958f,
                 leg.next->door.empty() ? std::string("?") : leg.next->door, leg.next->p.x(), leg.next->p.y(), c->cost_s, c->turn_deg,
                 c->s, leg.door, reg.s_min, reg.s_max,
                 p_entered.has_value() ? std::format("P {:.2f}", *p_entered) : std::string("unknown"));
}
bool ControllerSession::drive_door_route(const ControllerPlanningStep &step, rc::TrajectoryController &path_controller,
                                         ControllerMotionCommander &motion_commander, const TimeSource &time_source)
{
    const auto &leg = *door_route_leg_;
    const std::uint64_t now = time_source();
    // A shut door's approach ends as soon as door_concept's approach contract holds on the way to the vantage.
    if (graph_ != nullptr
        and shut_approach_.done_this_cycle(*graph_, leg.key, leg.door, leg.through, door_route_active_ and door_route_key_ == leg.key))
    {
        std::println("[door-route] {}: door_concept rates the robot in reach on the way to the vantage — the approach is done here",
                     leg.door);
        door_route_active_ = false;
        door_route_installed_ = false;
        door_passage_.note_route(leg.key, rc::DoorPassage::RouteReport::Arrived);
        path_controller.stop();
        motion_commander.stop_robot();
        return false;
    }
    update_chain_end(step);
    door_face_yaw_.reset();
    door_reaim_goal_.reset();   // set afresh each cycle while re-aim applies
    // THROUGH on the perceived opening: latch the anchor's +y normal on first reading in this room (kept across
    // retries, reset on room change) and require the body to pass through the opening segment (|e| <= width/2
    // while straddling the plane) before s > r_body triggers THROUGH.
    door_route_body_in_opening_ = false;
    if (leg.through)
        if (const auto seen = perceived_door(leg.door, step.robot_pose); seen.has_value())
        {
            const std::string room = leg.key.substr(leg.key.rfind('|') + 1);
            if (door_route_latch_room_ != room) { door_route_latch_room_ = room; door_route_n0_key_.clear(); door_route_through_key_.clear(); door_route_opening_key_.clear(); door_route_last_s_body_ = -1e9f; }
            const std::string latch = leg.door + "|" + room;
            const float half_w = std::max(approach_body_.support_radius(0.f, Eigen::Vector2f(1.f, 0.f)),
                                          approach_body_.support_radius(0.f, Eigen::Vector2f(-1.f, 0.f)));
            const float half_len = std::max(approach_body_.support_radius(0.f, Eigen::Vector2f(0.f, 1.f)),
                                            approach_body_.support_radius(0.f, Eigen::Vector2f(0.f, -1.f)));
            const float r_body = std::hypot(half_w, half_len);
            Eigen::Vector2f n = seen->gap.normal.normalized();
            if (door_route_n0_key_ != latch) { door_route_n0_ = n; door_route_n0_key_ = latch; }
            if (n.dot(door_route_n0_) < 0.f) n = -n;
            // Use the same pose (tracker_pose_) that perceived_door used to map the anchor into the room.
            const ControllerRobotPose &cpose = tracker_pose_.has_value() ? *tracker_pose_ : step.robot_pose;
            const float s_body = (cpose.pos - seen->gap.centre).dot(n);
            // Once any part of the body is in the opening the route is not rebuilt on it (a route from the doorway failed).
            door_route_body_in_opening_ = s_body > -r_body;
            door_passage_.note_in_opening(door_route_body_in_opening_);
            door_route_last_s_body_ = s_body;
            door_route_last_r_body_ = r_body;
            // Require the body to straddle the opening segment (not just cross the infinite wall line) before THROUGH.
            const float e_side = (cpose.pos - seen->gap.centre).dot(Eigen::Vector2f(-n.y(), n.x()));
            // Unknown opening width (0) falls back to the plane test.
            if (std::abs(s_body) < r_body and (seen->gap.width <= 0.f or std::abs(e_side) <= 0.5f * seen->gap.width))
                door_route_opening_key_ = latch;
            const bool through_now = s_body > r_body and door_route_opening_key_ == latch;
            if (door_route_through_key_ != latch and through_now)
            {
                door_route_through_key_ = latch;
                std::println("[door-route] {}: the body is {} past {} (s {:.2f} m; e {:+.2f} m of the opening's ±{:.2f}; body radius {:.2f} m) — THROUGH",
                             leg.door, "wholly", seen->name, s_body, e_side, 0.5f * seen->gap.width, r_body);
                door_passage_.note_route(leg.key, rc::DoorPassage::RouteReport::Arrived);
            }
        }
    // Hand over to the robot-frame doorway policy once at the vantage with a fresh anchor and open-door checks passing.
    // Rewind the route goal if the body leaves the vantage after arriving (vantage_held).
    const bool leg_has_route = door_route_key_ == leg.key and door_route_vantage_.has_value();
    const Eigen::Vector2f vantage = leg_has_route ? *door_route_vantage_ : leg.approach;
    if (leg_has_route and door_route_active_ and door_route_leg_->through and not door_passage_.servo() and passage_door_centre_.has_value())
    {
        // the pose the policy judges Arrived on (tracker_pose_), the same goal_threshold as the arrival: see vantage_rewind_index
        const ControllerRobotPose &cp = tracker_pose_.has_value() ? *tracker_pose_ : step.robot_pose;
        const bool held = rc::vantage_held(cp.pos, *passage_door_centre_, vantage, path_controller.goal_threshold());
        const int idx = rc::vantage_rewind_index(door_route_goal_index_, door_route_vantage_goals_, door_route_no_vantage_, held);
        if (idx != door_route_goal_index_)
        {
            door_route_goal_index_ = idx;
            door_face_turning_key_.clear();
            std::println("[door-route] {}: the body left the vantage it had reached ({:.2f} m from the door, the vantage {:.2f} m) — driving back to it",
                         leg.door, (cp.pos - *passage_door_centre_).norm(), (vantage - *passage_door_centre_).norm());
        }
    }
    const bool at_vantage = leg_has_route
                            ? rc::route_reached_vantage(door_route_goal_index_, door_route_vantage_goals_, door_route_no_vantage_)
                            : (not passage_door_centre_.has_value()
                               or rc::passage_at_vantage(step.robot_pose.pos, *passage_door_centre_, vantage, path_controller.goal_threshold()));
    if (passage_door_centre_.has_value() and at_vantage_logged_ != at_vantage)
    {
        at_vantage_logged_ = at_vantage;
        std::println("[door-route] {}: at_vantage {} ({}): goal {}/{}, body {:.2f} m from the door, vantage {:.2f} m, door_concept's approach {:.2f} m",
                     leg.door, at_vantage, leg_has_route ? "route" : "distance", door_route_goal_index_, door_route_vantage_goals_,
                     (step.robot_pose.pos - *passage_door_centre_).norm(), (vantage - *passage_door_centre_).norm(),
                     (leg.approach - *passage_door_centre_).norm());
    }
    // Once engaged, the servo continues on the latched anchor even after door_concept withdraws the cross affordance.
    const auto aff = graph_ != nullptr ? graph_->get_node("aff_" + leg.door + "_cross") : std::nullopt;
    if (leg.through and graph_ != nullptr
        and (door_passage_.servo() or (at_vantage and aff.has_value())))
        {
            ControllerPlanningStep on_anchor = step;
            on_anchor.target.node_id = aff.has_value() ? aff->id() : 0;
            on_anchor.target.node_name = "aff_" + leg.door + "_cross";
            on_anchor.target.from_affordance = true;
            // Start the anchor cross only when in front of an open door:
            //   (1) door_open_prob >= 0.5, (2) anchor fresh, (3) s < 0 (near side),
            //   (4) |e| < width/2, (5) |heading_err| < 90 deg, (6) at_vantage.
            bool front_of_open = false;
            std::string why_not;
            anchor_cross_last_mouth_missing_ = false;
            if (update_cross_anchor(on_anchor) and anchor_cross_.has_value())
            {
                const auto g = rc::anchor_cross_geometry(anchor_cross_->pose);
                const auto dn = graph_->get_node(leg.door);
                const float p_open = dn.has_value() ? graph_->get_attrib_by_name<door_open_prob_att>(dn.value()).value_or(-1.f) : -1.f;
                const bool open_belief = p_open >= 0.5f;
                const bool open_seen = anchor_cross_->fresh;
                const bool near_side = g.s < 0.f;
                const bool within = std::abs(g.e) < 0.5f * anchor_cross_->width_m;
                const bool facing = std::abs(g.heading_err) < 0.5f * static_cast<float>(M_PI);
                // the checks gate the START: once engaged on this crossing the servo keeps the hole (past the plane s > 0)
                front_of_open = door_passage_.servo() or (open_belief and open_seen and near_side and within and facing);
                // If arrived at vantage but off-axis/misfaced with a fresh anchor, re-aim on the perceived opening.
                const bool route_arrived = door_route_goal_index_ >= door_route_vantage_goals_;
                const auto vact = rc::vantage_action(door_passage_.servo(), open_belief, open_seen, near_side, within, facing, route_arrived,
                                                     anchor_cross_->fresh);
                if (vact == rc::VantageAction::ReAim)
                {
                    const ControllerRobotPose &rp = tracker_pose_.has_value() ? *tracker_pose_ : step.robot_pose;
                    const auto ra = rc::reaim_on_anchor(g);
                    // the room-frame goal, yaw = the policy's FORWARD heading (goal_adapter.h, the one pose conversion)
                    const auto gs = rc::policy::reaim_place_goal(rp, ra.p_robot, ra.yaw_robot, 0.f, 0.f);
                    door_reaim_goal_ = std::make_pair(gs.goal.p, gs.goal.yaw.value_or(0.f));
                }
                // If facing away at the vantage without a fresh anchor, turn in place to face the door after checking sweep.
                {
                    const float yaw_now = step.robot_pose.theta + 0.5f * static_cast<float>(M_PI);
                    const float yaw_door = rc::interaction::wrap_pi(yaw_now + g.heading_err);
                    const bool turning = door_face_turning_key_ == leg.key;
                    const auto blk = grid_planner_.why_cannot_sweep(step.robot_pose.pos, yaw_now, yaw_door);
                    const auto fd = rc::face_decision(vact, route_arrived, yaw_now, g.heading_err, turning, blk.blocked);
                    if (fd.kind == rc::FaceKind::Turn)
                    {
                        door_face_yaw_ = fd.yaw;
                        door_face_turning_key_ = leg.key;
                        if (door_face_logged_ != leg.key)
                        {
                            door_face_logged_ = leg.key;
                            std::println("[door-route] {}: at the vantage but facing {:+.0f} deg off the door (no fresh anchor to re-aim on) — "
                                         "turning in place to face it", leg.door, g.heading_err * 57.2958f);
                        }
                    }
                    else if (fd.kind == rc::FaceKind::Report)
                    {
                        // a blocked arc ends in a report and a hand-back, as the re-aim's unreachable goal does — never a silent wait
                        const std::string why = std::format("at the vantage facing {:+.0f} deg off the door, the body cannot sweep the turn "
                                                            "({}/8 headings of the arc blocked by {} cell(s), nearest {:.2f} m at bearing {:.0f} deg)",
                                                            g.heading_err * 57.2958f, blk.headings_blocked, blk.cells_blocked, blk.nearest_m,
                                                            blk.nearest_bearing_deg);
                        std::println("[door-route] {}: {} — the route is blocked", leg.door, why);
                        door_face_turning_key_.clear();
                        door_route_active_ = false;
                        door_route_failed_ms_ = now;
                        door_passage_.note_route(leg.key, rc::DoorPassage::RouteReport::Failed, why);
                        path_controller.stop();
                        motion_commander.stop_robot();
                        cross_status_ = why;
                        return false;
                    }
                    else door_face_turning_key_.clear();
                }
                if (not front_of_open)
                    why_not = std::format("P(open) {:.2f}{} · seen {} · s {:+.2f} m{} · e {:+.2f} m of ±{:.2f}{} · heading {:+.0f} deg{}",
                                          p_open, open_belief ? "" : " ✗", open_seen ? "yes" : "no ✗", g.s, near_side ? "" : " ✗",
                                          g.e, 0.5f * anchor_cross_->width_m, within ? "" : " ✗", g.heading_err * 57.2958f,
                                          facing ? "" : " ✗");
                anchor_cross_last_mouth_missing_ = vact == rc::VantageAction::HoldNoMouth;   // placed, and still no mouth
                if (not front_of_open) anchor_cross_.reset();   // execute() must not run the servo on it
            }
            // Hold at the vantage if no open mouth is seen through the door (never drive blindly into a shut door).
            if (not front_of_open and anchor_cross_last_mouth_missing_)
            {
                path_controller.stop();
                motion_commander.stop_robot();
                cross_status_ = "holding at the vantage — no mouth seen through the door: " + why_not;
                if (door_mouth_hold_logged_ != leg.key)
                {
                    door_mouth_hold_logged_ = leg.key;
                    std::println("[door-route] {}: at the vantage, NO MOUTH seen through the door ({}) — holding here, not driving "
                                 "into it", leg.door, why_not);
                }
                // Bound the no-mouth hold to 2 * policy_horizon_s, then hand back so the passage repositions for a new view.
                const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
                if (mouth_wait_.on_tick(true, now_s, 2.0 * (params_ != nullptr ? params_->policy_horizon_s : 1.0)))
                {
                    std::println("[door-route] {}: no mouth seen from a placed vantage for a plan duration — handing the cross back "
                                 "to reposition", leg.door);
                    cross_hand_back("no mouth seen through the door from a placed vantage for a plan duration", /*timed_out=*/false,
                                    motion_commander);
                    door_passage_.reposition("no mouth seen from here");
                    mouth_wait_.reset();
                }
                return true;
            }
            mouth_wait_.reset();
            if (door_face_yaw_.has_value())
                cross_status_ = "turning in place to face the door: " + why_not;
            else if (door_reaim_goal_.has_value())
            {
                cross_status_ = "re-aiming on the perceived opening: " + why_not;
                if (door_reaim_logged_ != leg.key)
                {
                    door_reaim_logged_ = leg.key;
                    std::println("[door-route] {}: route arrived but not in front of the opening ({}) — re-aiming on the anchor",
                                 leg.door, why_not);
                }
            }
            else if (not front_of_open and not why_not.empty()) cross_status_ = "servo not started, route drives: " + why_not;
            if (not front_of_open and not why_not.empty() and door_servo_refused_logged_ != leg.key)
            {
                door_servo_refused_logged_ = leg.key;
                std::println("[door-route] {}: at the vantage but not in front of an open door ({}) — the route keeps driving",
                             leg.door, why_not);
            }
            if (front_of_open)
            {
                door_passage_.note_servo();
                if (door_servo_logged_ != leg.key)
                {
                    door_servo_logged_ = leg.key;
                    std::println("[door-route] {}: the doorway is driven on the anchor {} in the robot frame (Active-Inference "
                                 "cross) — the route is dropped", leg.door, anchor_cross_->name);
                }
                if (door_route_installed_) { path_controller.stop(); door_route_installed_ = false; }
                current_plan_.reset();
                return true;
            }
        }
    // Build each leg key once on door_concept's targets; retry after failure waits kDoorRouteRebuildMs.
    if (not door_route_active_ and leg.key != door_route_key_ and now - door_route_failed_ms_ >= kDoorRouteRebuildMs)
        if (not build_door_route(step.robot_pose, now, path_controller.goal_threshold())) door_route_failed_ms_ = now;
    if (not door_route_active_)
    {
        path_controller.stop();
        motion_commander.stop_robot();
        note_hold(std::format("door route for '{}' not built ({})", leg.door, last_plan_failure_.empty() ? "waiting" : last_plan_failure_));
        note_why(rc::why::Cause::NoRoute, hold_reason_);
        return false;
    }
    // Install the presmoothed C2 door route on the tracker (ends by arc length, not endpoint distance).
    if (not path_controller.is_active() or not door_route_installed_)
    {
        // as drive_mission_route: the curve is already C2 and footprint-checked
        ++path_generation_;
        path_controller.set_path_presmoothed(door_route_.path());
        path_controller.set_route(&door_route_.spline());
        path_controller.set_carrot_hint(static_cast<int>(door_route_.progress() / std::max(0.01f, door_route_.spline().spacing())));
        path_controller.set_goal_facing_yaw(std::nullopt);
        path_controller.set_arrival_point(std::nullopt);
        path_controller.set_endpoint_arrival(false);   // the route ends by arc length (execute_plan: door_route_.finished)
        current_plan_ = ControllerPathPlan{.room_path = door_route_.path()};
        door_route_installed_ = true;
    }
    return true;
}
// Reads this cycle's anchor for a `_cross` affordance (by interaction_node_id, else latched by name).
// With accept_stale = true, returns a stale anchor with fresh = false so the cross can wait and turn toward it.
std::optional<ControllerSession::AnchorCrossReading>
ControllerSession::read_cross_anchor(std::uint64_t affordance_id, const std::string &affordance_name, bool accept_stale) const
{
    if (graph_ == nullptr) return std::nullopt;
    const auto now = static_cast<std::int64_t>(rc::provenance::now_ms());   // the clock door_concept stamps with
    std::uint64_t named = 0;
    if (const auto aff = graph_->get_node(affordance_id); aff.has_value())
        named = graph_->get_attrib_by_name<interaction_node_id_att>(aff.value()).value_or(0);
    // The affordance's anchor first, then the one latched for this same cross.
    std::optional<std::pair<rc::interaction::RelPose, float>> read;
    std::uint64_t id = 0;
    for (const std::uint64_t cand : {named, anchor_latched_for_ == affordance_name ? anchor_latched_id_ : std::uint64_t(0)})
    {
        if (cand == 0 or read.has_value()) continue;
        if (read = rc::interaction::read_anchor_latest(*graph_, cand); read.has_value()) id = cand;
    }
    // width_m 0 = the attribute is absent: nothing says whether the body fits, so the servo would only creep. The
    // room route is the honest fallback.
    if (not read.has_value() or id == 0 or read->second <= 0.f) return std::nullopt;
    const std::int64_t age = now - read->first.stamp_ms;
    const auto node = graph_->get_node(id);
    // Freshness requires both stamp within kAnchorStaleMs and owner's drivable flag (interaction_anchor.h).
    const bool fresh = node.has_value() and rc::interaction::anchor_fresh(*graph_, node.value(), read->first.stamp_ms, now);
    if (not fresh and not accept_stale) return std::nullopt;
    const int unseen = node.has_value() ? graph_->get_attrib_by_name<unseen_time_att>(node.value()).value_or(0) : 0;
    return AnchorCrossReading{.anchor_id = id,
                              .name = node.has_value() ? node->name() : std::to_string(id),
                              .pose = read->first,
                              .width_m = read->second,
                              .fresh = fresh,
                              .age_ms = age,
                              .unseen_ms = std::max(0, unseen),
                              .drivable = node.has_value() and rc::interaction::anchor_drivable(*graph_, node.value()),
                              .leaves = rc::interaction::read_anchor_leaves(*graph_, id)};
}
// Once a `_cross` is anchored it never falls back to the room route:
//   fresh anchor                         -> drive on it;
//   stale after a fresh anchor this step -> stop and wait;
//   stale before any fresh anchor        -> wait while turning toward last published pose;
//   no anchor                            -> room route.
// Wait is bounded by the cross contract's timeout, then handed back Unreachable.
void ControllerSession::reset_anchor_cross_state()
{
    anchor_mode_logged_ = -1;
    anchor_cross_engaged_ = false;
    anchor_wait_since_ms_ = 0;
    anchor_wait_stamp_ = 0;
    anchor_wait_blocked_ = false;
    anchor_spin_since_ms_ = 0;
    anchor_backoff_logged_ = false;
    anchor_turn_room_logged_ = false;
    anchor_leaf_logged_ = false;
    anchor_through_ = false;
    anchor_carried_logged_ = false;
    anchor_predicted_logged_ = false;
    cross_gate_ = {};
    anchor_last_reading_.reset();
    anchor_gone_logged_ = false;
    last_judged_verdict_ = rc::StallVerdict::None;   // a window judged before this claim is not this claim's
    anchor_claim_since_ms_ = 0;                      // next read stamps the claim start
    anchor_prev_room_.reset();
    anchor_lost_ = {};
    anchor_parked_logged_ = false;
    policy_goal_line_known_ = false;
    doorway_belief_ = {};
    doorway_belief_t_ = -1.0;
    policy_pose_ring_.clear();                       // poses recorded for an earlier claim never serve this one
    anchor_uncovered_logged_stamp_ = 0;
    anchor_clearing_released_ = false;               // given-up clearing belongs to its claim
    policy_clearing_no_route_.reset();
    policy_door_route_no_route_.reset();
    switch_sigma_r_ = -1.f;                          // latched at this claim's own switch
}
// Per-block anchor bookkeeping:
//   - refuse blocks stamped before this claim began (parked predictions from a prior claim);
//   - score newer blocks against anchor_prev_room_ via p_reinitialised (if MAP > 0.5, drop engaged so wait turns);
//   - recursively update anchor_lost_ (AnchorLostBelief) on every new block.
std::optional<ControllerRobotPose> ControllerSession::policy_pose_at(std::int64_t stamp_ms) const
{
    if (policy_pose_ring_.empty()) return std::nullopt;
    // the nearest recorded cycle (the ring is in time order); a stamp older than the ring gets its oldest pose — the motion then
    // counted is a LOWER bound, stated
    const auto it = std::ranges::min_element(policy_pose_ring_, {}, [&](const auto &e) { return std::abs(std::get<0>(e) - stamp_ms); });
    return ControllerRobotPose{.pos = std::get<1>(*it), .theta = std::get<2>(*it)};
}
void ControllerSession::note_anchor_block(const ControllerRobotPose &robot_pose)
{
    const auto now = static_cast<std::int64_t>(rc::provenance::now_ms());   // the clock door_concept stamps with
    // Drop pose ring and previous block across room-frame changes (no cross-room transform for re-init comparison).
    if (anchor_block_frame_.changed(current_room_name_))
    {
        if (anchor_prev_room_.has_value() or not policy_pose_ring_.empty())
            std::println("[anchor] cross: the room frame changed to '{}' — the pose record and the last block are the old frame's: "
                         "dropped, no re-initialisation test across the switch", current_room_name_);
        policy_pose_ring_.clear();
        anchor_prev_room_.reset();
        anchor_prev_covered_ = false;
    }
    policy_pose_ring_.emplace_back(now, robot_pose.pos, robot_pose.theta);
    while (not policy_pose_ring_.empty()
           and double(now - std::get<0>(policy_pose_ring_.front())) * 1e-3 > rc::policy::kDoorwaySwitchS)
        policy_pose_ring_.pop_front();
    if (not anchor_cross_.has_value()) return;
    auto &a = *anchor_cross_;
    if (anchor_claim_since_ms_ == 0) anchor_claim_since_ms_ = now;
    const bool parked = a.pose.stamp_ms < anchor_claim_since_ms_;
    if (a.fresh and parked)
    {
        a.fresh = false;
        if (not anchor_parked_logged_)
            std::println("[anchor] cross: {}'s newest block was written {} ms before this claim began — a parked prediction of the "
                         "claim that ended, not drivable for this one (waiting for this claim's own)", a.name,
                         anchor_claim_since_ms_ - a.pose.stamp_ms);
        anchor_parked_logged_ = true;
    }
    else if (not parked) anchor_parked_logged_ = false;
    if (not a.pose.x.allFinite() or not a.pose.P.allFinite()) return;
    // One observation per published block stamp.
    if (anchor_prev_room_.has_value() and anchor_prev_room_->stamp_ms == a.pose.stamp_ms) return;
    // Place the block via the robot pose recorded at its stamp; skip re-init tests if stamp predates the ring.
    const bool covered = not policy_pose_ring_.empty() and a.pose.stamp_ms >= std::get<0>(policy_pose_ring_.front());
    if (not covered and anchor_uncovered_logged_stamp_ != a.pose.stamp_ms)
    {
        anchor_uncovered_logged_stamp_ = a.pose.stamp_ms;
        std::println("[anchor] cross: {}'s block (stamped {} ms ago) predates this claim's pose record — placed through the oldest "
                     "pose, no re-initialisation test on it", a.name, now - a.pose.stamp_ms);
    }
    const bool comparable = covered and anchor_prev_room_.has_value() and anchor_prev_covered_;
    const ControllerRobotPose then = policy_pose_at(a.pose.stamp_ms).value_or(robot_pose);
    const auto cur = rc::policy::anchor_in_room(a.pose, then.pos, then.theta);
    const double dt = anchor_prev_room_.has_value() ? std::max<std::int64_t>(0, a.pose.stamp_ms - anchor_prev_room_->stamp_ms) * 1e-3 : 0.0;
    const Eigen::Matrix3d robot_cov = Eigen::Vector3d(double(policy_pose_xy_std_) * policy_pose_xy_std_,
                                                      double(policy_pose_xy_std_) * policy_pose_xy_std_,
                                                      double(policy_pose_theta_std_) * policy_pose_theta_std_).asDiagonal();
    const double range = a.pose.x.head<2>().norm();
    const double before = anchor_lost_.lambda;
    double p = 0.0;   // P(this block is a re-initialisation of the last one), under the current λ
    if (parked or not a.drivable)
    {
        // NOT SEEN, by the owner's own word (a wait pose) or a block of a claim that ended: evidence INTO λ — one observation
        // weighted by the span it stands for (since the last block; or, first read, since it was written)
        if (comparable)
            p = rc::policy::p_reinitialised(*anchor_prev_room_, cur, a.width_m, robot_cov, range, anchor_lost_.lambda);
        anchor_lost_.observe_not_seen(dt, anchor_prev_room_.has_value() ? dt : std::max<std::int64_t>(0, now - a.pose.stamp_ms) * 1e-3);
    }
    else if (a.unseen_ms > 0)
        anchor_lost_.predict(dt);   // predicted block carried by odometry: no observation evidence
    else if (comparable)
        p = anchor_lost_.observe(*anchor_prev_room_, cur, a.width_m, robot_cov, range, dt, /*seen=*/true);
    else
        anchor_lost_.predict(dt);
    if (p > 0.5)   // the MAP of {continuation, re-initialisation}
    {
        const Eigen::Vector3d d = cur.x - anchor_prev_room_->x;
        std::println("[anchor] cross: {} RE-INITIALISED ({:.2f} m, {:+.1f} deg from its last block; P {:.3f}) — P(anchor lost) "
                     "{:.3f} -> {:.3f}{}", a.name, d.head<2>().norm(), std::remainder(d.z(), 2.0 * std::numbers::pi) * 57.2958, p,
                     before, anchor_lost_.lambda,
                     anchor_cross_engaged_ and not a.fresh and not door_passage_.clearing()
                         ? "; a new belief to LOOK for — no longer engaged, turning toward it" : "");
        // Past the room switch, the carried pose finishes the crossing; do not turn toward a re-init.
        if (not a.fresh and not door_passage_.clearing()) anchor_cross_engaged_ = false;
    }
    anchor_prev_room_ = cur;
    anchor_prev_covered_ = covered;
}
bool ControllerSession::update_cross_anchor(const ControllerPlanningStep &step)
{
    anchor_cross_.reset();
    anchor_drawn_.reset();
    const bool cross = step.target.from_affordance and step.target.node_name.ends_with("_cross");
    if (not cross or graph_ == nullptr)
    {
        anchor_latched_id_ = 0;
        anchor_latched_for_.clear();
        reset_anchor_cross_state();
        return false;
    }
    if (anchor_latched_for_ != step.target.node_name)       // a different cross: nothing latched carries over
    {
        anchor_latched_id_ = 0;
        anchor_latched_for_ = step.target.node_name;
        reset_anchor_cross_state();
    }
    anchor_cross_ = read_cross_anchor(step.target.node_id, step.target.node_name, /*accept_stale=*/true);
    note_anchor_block(step.robot_pose);
    if (anchor_cross_.has_value())
    {
        anchor_last_reading_ = anchor_cross_;
        anchor_gone_logged_ = false;
    }
    if (not anchor_cross_.has_value())
    {
        // Past the room switch without an anchor, end clearing/drive-in instead of falling back to the departed room's route.
        const auto gone = rc::anchor_gone_action(/*gap_carries=*/false, door_passage_.clearing(), door_passage_.driving_in());
        if (gone == rc::AnchorGoneAction::EndDriveIn)
        {
            std::println("[door-route] drive-in: the anchor of '{}' is gone past THROUGH — the drive-in ends here (never a room "
                         "route on the room left's cross pose); the passage completes by the room switch", step.target.node_name);
            door_passage_.note_drive_in_done();
            cross_status_ = "drive-in ended: the anchor is gone past THROUGH";
        }
        if (gone == rc::AnchorGoneAction::EndClearing or gone == rc::AnchorGoneAction::EndDriveIn)
        {
            if (anchor_cross_engaged_)
                std::println("[anchor] cross: the anchor of '{}' is gone past the room switch and no held gap carries the "
                             "cross — it ends here (the passage moves on by its room-switch rule)", step.target.node_name);
            anchor_cross_engaged_ = false;
            anchor_through_ = false;
            anchor_wait_since_ms_ = 0;
            anchor_spin_since_ms_ = 0;
            return true;   // no route: execute_plan finds neither an anchor nor a plan, and stops the base
        }
        if (anchor_mode_logged_ != 0)
        {
            std::println("[anchor] cross: no anchor named by '{}' — room route", step.target.node_name);
            anchor_mode_logged_ = 0;
        }
        return false;
    }
    anchor_latched_id_ = anchor_cross_->anchor_id;
    if (not anchor_cross_->fresh)
    {
        if (anchor_mode_logged_ != 2)
        {
            anchor_mode_logged_ = 2;
            std::println("[anchor] cross: waiting for the anchor {} (stale {} ms) — {}", anchor_cross_->name,
                         anchor_cross_->age_ms,
                         anchor_cross_engaged_ ? "stopped: it was driven on in this step and is no longer seen"
                                               : "not seen yet: turning toward where it was last published");
        }
        return true;
    }
    anchor_cross_engaged_ = true;
    if ((anchor_cross_->unseen_ms > 0) != anchor_predicted_logged_)
    {
        anchor_predicted_logged_ = anchor_cross_->unseen_ms > 0;
        if (anchor_predicted_logged_)
            std::println("[anchor] cross: driving on the PREDICTED anchor (last seen {} ms ago)", anchor_cross_->unseen_ms);
        else
            std::println("[anchor] cross: the anchor is SEEN again");
    }
    if (anchor_mode_logged_ != 1)
    {
        const auto g = rc::anchor_cross_geometry(anchor_cross_->pose);
        if (anchor_mode_logged_ == 2)
            std::println("[anchor] cross: anchor {} fresh again — resumed", anchor_cross_->name);
        anchor_mode_logged_ = 1;
        std::println("[anchor] cross: using anchor {} — opening {:.2f} m wide, e {:+.2f} m, s {:+.2f} m, "
                     "heading {:+.1f} deg, sigma_lat {:.3f} m",
                     anchor_cross_->name, anchor_cross_->width_m, g.e, g.s,
                     g.heading_err * 180.f / std::numbers::pi_v<float>, g.sigma_lat);
    }
    return true;
}
// clearance_speed_limit's braking model, asked along a straight robot-frame line instead of a curve: the body
// cannot touch anything before ds + (c − support), so v ≤ sqrt(2·a_dec·(ds + c − support)). Same a_dec, same
// worst-case support, same horizon.
float ControllerSession::anchor_brake_decel(const rc::TrajectoryController &path_controller) const
{
    float a_dec = std::max(0.05f, path_controller.params.cbf_max_decel);
    if (base_capability_.max_linear_decel_mps2.has_value())
        a_dec = std::min(a_dec, std::max(0.05f, *base_capability_.max_linear_decel_mps2));
    return a_dec;
}
ControllerSession::LiveReturns ControllerSession::live_returns(const ControllerRobotPose &pose,
                                                             ControllerObstacleTracker &obstacle_tracker,
                                                             const rc::TrajectoryController &path_controller) const
{
    LiveReturns lr;
    lr.margin = approach_body_.safety_margin();
    // Inside a doorway passage corridor, drop comfort margin to 0 (bare body contact only) so narrow jambs do not halt crossing.
    if (door_route_leg_.has_value() and door_route_leg_->through
        and std::ranges::any_of(door_passages_, [&](const auto &pass)
                                { return pass.size() >= 3 and rc::corner_visibility::point_in_polygon(pose.pos, pass); }))
        lr.margin = 0.f;
    lr.a_dec = anchor_brake_decel(path_controller);
    lr.v_max = params_ != nullptr ? params_->max_adv_speed_mps : 0.35f;
    lr.w_max = params_ != nullptr ? params_->max_rot_speed_rps : 1.0f;
    lr.sigma = params_ != nullptr ? params_->lidar_range_sigma_m : ControllerParams{}.lidar_range_sigma_m;
    auto *lidar = obstacle_tracker.lidar_buffer();
    if (lidar == nullptr) return lr;
    // Reach: the grown body plus the braking distance from v_max — beyond it no return can cap anything this cycle.
    float body_reach = 0.f;
    for (const auto &v : rc::anchor_grown_body(returns_body(), lr.margin)) body_reach = std::max(body_reach, v.norm());
    lr.reach = body_reach + lr.v_max * lr.v_max / (2.f * lr.a_dec);
    // Transform room cloud into robot frame of `pose`; only the planning hull is unconditionally self-filtered.
    auto r = rc::lidar_guard_returns_from_buffer(*lidar, pose.as_transform(), returns_body(), lr.sigma, lr.reach, self_body_,
                                                 approach_body_.polygon(), &returns_world_memory_);
    if (not r.has_value()) return lr;
    lr.r = std::move(*r);
    lr.capture_self = obstacle_tracker.capture_self_dropped();
    lr.valid = true;
    return lr;
}
void ControllerSession::log_returns_census(const char *when, const LiveReturns &lr) const
{
    if (not lr.valid) { std::println("[returns] {}: no LiDAR cloud yet", when); return; }
    const auto c = rc::lidar_guard_census(lr.r, returns_body(), lr.margin, lr.a_dec, lr.v_max, lr.w_max);
    // Log counts per filter stage plus nearest return at any range so an empty near-field is distinguishable from a blind net.
    std::println("[returns] {}: {} returns dropped as the robot AT CAPTURE (rigid robot frame, obstacle tracker)", when,
                 lr.capture_self);
    std::println("[returns] {}: cloud {} pts ({} non-finite), {} beyond reach {:.2f} m, {} inside the hull (the body itself), "
                 "{} kept near the body ({} within sigma_r {:.3f} m OUTSIDE the hull: contact — or a body part the hull misses); "
                 "nearest kept {:.3f} m from the hull at {:+.0f} deg; nearest at any range {:.3f} m from the hull at {:+.0f} deg "
                 "(0 fwd, + right); caps: fwd {:.3f} back {:.3f} m/s, CCW {:.3f} CW {:.3f} rad/s",
                 when, c.n_read, c.n_nonfinite, c.n_far, lr.reach, c.n_self, c.n_kept, c.n_band, lr.sigma,
                 std::isfinite(c.nearest_sd) ? c.nearest_sd : -1.f, c.nearest_bearing_deg,
                 std::isfinite(c.nearest_any_sd) ? c.nearest_any_sd : -1.f, c.nearest_any_bearing_deg,
                 c.v_fwd, c.v_back, c.w_ccw, c.w_cw);
}
float ControllerSession::anchor_clearance_speed_limit(const Eigen::Vector2f &dir_robot, float v_cap,
                                                      const rc::TrajectoryController &path_controller) const
{
    const float a_dec = anchor_brake_decel(path_controller);
    const float support = path_controller.body_extent_max();
    const float horizon = v_cap * v_cap / (2.f * a_dec) + support;
    const float step = std::max(0.02f, path_controller.params.grid_resolution);
    float v = v_cap;
    for (float ds = 0.f; ds <= horizon; ds += step)
    {
        const Eigen::Vector2f r = ds * dir_robot;
        const float c = path_controller.clearance_at(r.x(), r.y());
        v = std::min(v, std::sqrt(2.f * a_dec * std::max(0.f, ds + (c - support))));
    }
    return v;
}
// Precision-fuse the approach standpoint's along-wall coordinate between the room-frame door and the
// fresh interaction anchor once per (node, epoch) proposal, then latch it (keeping the producer's depth).
void ControllerSession::apply_anchor_standpoint(ControllerPlanningStep &step, const ControllerRobotPose &robot_pose)
{
    const bool is_approach = step.target.from_affordance and step.target.node_name.ends_with("_approach");
    if (not is_approach or graph_ == nullptr) { anchor_standpoint_latch_.reset(); return; }
    const int epoch = approach_commit_.has_value() ? approach_commit_->epoch
                    : rc::AffordanceManager::producer_epoch(graph_, step.target.node_id).value_or(0);
    if (anchor_standpoint_latch_.has_value() and anchor_standpoint_latch_->node_id == step.target.node_id
        and anchor_standpoint_latch_->epoch == epoch)
    {
        step.target.room_pos = anchor_standpoint_latch_->room_pos;
        return;
    }
    anchor_standpoint_latch_.reset();
    std::uint64_t id = 0;
    std::optional<std::pair<rc::interaction::RelPose, float>> a;
    if (const auto aff = graph_->get_node(step.target.node_id); aff.has_value())
        if (id = graph_->get_attrib_by_name<interaction_node_id_att>(aff.value()).value_or(0); id != 0)
            a = rc::interaction::read_anchor(*graph_, id, static_cast<std::int64_t>(rc::provenance::now_ms()));
    if (not a.has_value() or not (a->second > 0.f)) return;   // the published standpoint, until a fresh anchor in this epoch
    const auto leaves = rc::interaction::read_anchor_leaves(*graph_, id);
    // The room-frame door's along-wall σ: its RT edge (parent → door) covariance at the newest stamp, on the wall direction.
    float sigma_room = -1.f;
    if (const auto anchor_node = graph_->get_node(id); anchor_node.has_value())
        if (const auto door_id = graph_->get_attrib_by_name<interaction_node_id_att>(anchor_node.value()); door_id.has_value())
            if (const auto door = graph_->get_node(door_id.value()); door.has_value())
                if (const auto parent = graph_->get_attrib_by_name<parent_att>(door.value()); parent.has_value())
                    if (const auto edge = graph_->get_edge(parent.value(), door->id(), "RT"); edge.has_value())
                        if (const auto stamps = graph_->get_attrib_by_name<rt_timestamps_att>(edge.value()); stamps.has_value())
                        {
                            std::uint64_t newest = 0;
                            for (const auto t : stamps->get()) newest = std::max(newest, t);
                            const auto rt = graph_->get_rt_api();
                            const auto T = rt->get_edge_RT_as_rtmat(edge.value(), newest);
                            const auto C = rt->get_edge_RT_covariance(edge.value(), newest);
                            if (newest != 0 and T.has_value() and C.has_value())
                            {
                                const Eigen::Vector2d u(T->linear()(0, 0), T->linear()(1, 0));   // the door's x: along the wall
                                const double v = u.x() * u.x() * (*C)(0, 0) + 2.0 * u.x() * u.y() * (*C)(0, 1) + u.y() * u.y() * (*C)(1, 1);
                                if (std::isfinite(v) and v > 0.0) sigma_room = static_cast<float>(std::sqrt(v));
                            }
                        }
    const float half_w = std::max(approach_body_.support_radius(0.f, Eigen::Vector2f(1.f, 0.f)),
                                  approach_body_.support_radius(0.f, Eigen::Vector2f(-1.f, 0.f)));
    const Eigen::Affine2f room_T_robot = robot_pose.as_transform();
    const Eigen::Vector2f q = room_T_robot.inverse() * step.target.room_pos;
    const Eigen::Vector2f q2 = rc::anchor_standpoint(a->first, a->second, leaves, half_w, q, sigma_room);
    const Eigen::Vector2f room2 = room_T_robot * q2;
    const auto g = rc::anchor_cross_geometry(a->first);
    std::println("[anchor] approach: '{}' epoch {} — standpoint ({:.2f},{:.2f}) -> ({:.2f},{:.2f}) [room], {:+.2f} m along the "
                 "wall: room σ {:.3f} m fused with the anchor's line (σ_lat {:.3f} m); latched for this proposal",
                 step.target.node_name, epoch, step.target.room_pos.x(), step.target.room_pos.y(), room2.x(), room2.y(),
                 g.a.dot(q2 - q), sigma_room, g.sigma_lat);
    anchor_standpoint_latch_ = AnchorStandpointLatch{.node_id = step.target.node_id, .epoch = epoch, .room_pos = room2};
    step.target.room_pos = room2;
}
// ── Cross protocol half (shared anchor bookkeeping) ───────────────────────────────────────────────────────────
// Handles drive-vs-wait on the anchor, near-side gate, through / not-a-crossing completion, and wait timeouts.
// Returns ended = true when nothing further may be commanded this cycle.
void ControllerSession::cross_hand_back(const std::string &why, bool timed_out, ControllerMotionCommander &motion_commander)
{
    if (door_passage_.clearing())
    {
        // Past the room switch there is no claim to hand back: drop anchor engagement and let the passage finish.
        std::println("[anchor] cross: {} while going through past the room switch — the anchor is given up", why);
        note_why(rc::why::Cause::AnchorHandBack, std::format("past the room switch: {} — the anchor is given up", why));
        anchor_cross_engaged_ = false;
        anchor_clearing_released_ = true;   // keep clearing released so nothing re-engages next cycle
        anchor_wait_since_ms_ = 0;
        anchor_spin_since_ms_ = 0;
        note_no_command(); motion_commander.stop_robot();
        return;
    }
    if (timed_out)
        std::println("[anchor] cross: {} — beyond the cross contract's timeout ({:.1f} s): handing '{}' back Unreachable",
                     why, target_contract_.timeout_ms * 1e-3f, anchor_latched_for_);
    else
        std::println("[anchor] cross: {}: handing '{}' back Unreachable", why, anchor_latched_for_);
    flag_reach_unreachable("anchor cross: " + why);
    note_why(rc::why::Cause::AnchorHandBack, std::format("'{}' handed back Unreachable: {}", anchor_latched_for_, why));
    anchor_wait_since_ms_ = 0;
    anchor_spin_since_ms_ = 0;
    note_no_command(); motion_commander.stop_robot();
}
ControllerSession::CrossProtocol ControllerSession::cross_protocol(const ControllerRobotPose &robot_pose,
                                                                   rc::TrajectoryController &path_controller,
                                                                   ControllerObstacleTracker &obstacle_tracker,
                                                                   ControllerMotionCommander &motion_commander,
                                                                   ControllerDisplay &display,
                                                                   rc::AffordanceManager &affordance_manager,
                                                                   const TimeSource &time_source)
{
    CrossProtocol out;
    const auto &a = *anchor_cross_;
    const std::uint64_t now = time_source();
    const float standoff = cross_standoff_m();
    const float half_w = std::max(approach_body_.support_radius(0.f, Eigen::Vector2f(1.f, 0.f)),
                                  approach_body_.support_radius(0.f, Eigen::Vector2f(-1.f, 0.f)));
    auto hand_back = [&](const std::string &why, bool timed_out = true) { cross_hand_back(why, timed_out, motion_commander); };
    // Swung-leaf hypotheses published on the anchor (anchor frame) serve guards and cross-line computation.
    const std::span<const rc::interaction::AnchorLeaf> leaves(a.leaves);
    if (not a.leaves.empty() != anchor_leaf_logged_)
    {
        anchor_leaf_logged_ = not a.leaves.empty();
        if (not a.leaves.empty())
        {
            const auto &l = a.leaves.front();
            const float line = rc::anchor_cross_line(a.width_m, leaves, half_w, rc::anchor_cross_geometry(a.pose).sigma_lat);
            std::println("[anchor] cross: {} carries {} leaf hypotheses — MAP (P {:.2f}) hinge ({:+.2f},{:+.2f}) free edge "
                         "({:+.2f},{:+.2f}) [anchor frame], phi {:.0f} deg sigma {:.1f} deg: obstacles to the guards; the cross "
                         "line at {:+.2f} m", a.name, a.leaves.size(), l.p, l.hinge.x(), l.hinge.y(), l.tip.x(), l.tip.y(),
                         l.phi * 57.2958f, l.sigma_phi * 57.2958f, line);
        }
        else
            std::println("[anchor] cross: {} carries no leaf — the jambs alone, the opening's centre line", a.name);
    }
    // Cross is driven on door_concept's anchor only.
    const rc::interaction::RelPose drive_pose = a.pose;
    const float drive_width = a.width_m;
    const std::string &drive_name = a.name;
    rc::interaction::RelPose pose = drive_pose;   // the pose the guards are asked about
    // Drive on fresh anchor, or on odometry-carried pose once engaged and past the door plane / room switch.
    const bool drive = rc::anchor_drive_on(a.fresh, door_passage_.clearing(), anchor_cross_engaged_, a.pose);
    if (drive and not a.fresh and not anchor_carried_logged_)
        std::println("[anchor] cross: {}, {} not seen for {} ms — going on, on the pose odometry carries (s {:+.2f}, σ_lat {:.3f} m)",
                     door_passage_.clearing() ? "past the room switch" : "past the door plane", a.name, a.age_ms,
                     rc::anchor_cross_geometry(a.pose).s, rc::anchor_cross_geometry(a.pose).sigma_lat);
    anchor_carried_logged_ = drive and not a.fresh;
    // Near-side observation gate: require an observed (unseen_ms == 0, not predicted/carried) anchor on the near side.
    {
        const bool observed = a.fresh and a.unseen_ms == 0;
        const float half_len = approach_body_.support_radius(0.f, Eigen::Vector2f(0.f, 1.f));
        if (drive_pose.x.allFinite() and cross_gate_.observe(observed, rc::anchor_cross_geometry(drive_pose).s, half_len))
        {
            std::println("[anchor] cross: robot observed on the near side of {} (s {:+.2f} m) — `through` may now complete",
                         drive_name, rc::anchor_cross_geometry(drive_pose).s);
        }
    }
    if (drive)
    {
        anchor_drawn_ = a;   // engaged AND fresh this cycle: the 2-D view shows it (update_display)
        anchor_wait_since_ms_ = 0;
        anchor_wait_blocked_ = false;   // seen again: a later wait may turn again
        auto progress = rc::cross_progress(drive_pose, standoff, cross_gate_);
        // Past the room switch, compute posterior P(body rear past plane and leaf sweep | s, room switch) every
        // clearing cycle (cross_through.h); MAP > 0.5 with near_seen completes as Through early, and p_through is
        // passed to door_passage_ so a given-up clearing does not close the door on a straddling robot.
        double p_through = -1.0;
        if (door_passage_.clearing() and drive_pose.x.allFinite() and drive_pose.P.allFinite())
        {
            const auto g = rc::anchor_cross_geometry(drive_pose);
            const float sigma_s = std::sqrt(std::max(0.f, g.n.dot(drive_pose.P.topLeftCorner<2, 2>() * g.n)));
            // the body's extent behind its centre along the normal (its support toward −n, robot frame): wholly past = s > it
            const float h = approach_body_.support_radius(0.f, -g.n);
            if (switch_sigma_r_ < 0.f)   // the first clearing cycle: the σ room_concept published with the switched pose
                switch_sigma_r_ = policy_pose_xy_std_;
            // unpublished (0) ⇒ ours (flagged: the switch then claims no more than the pose does)
            const float sigma_r = switch_sigma_r_ > 0.f ? switch_sigma_r_ : sigma_s;
            std::vector<rc::policy::LeafReach> reach;
            reach.reserve(a.leaves.size());
            for (const auto &l : a.leaves)
                reach.push_back({std::max(0.0, double(std::max(l.tip.y(), l.hinge.y())) + double(l.half_thick)), double(l.p)});
            p_through = rc::policy::p_through_past_leaf(g.s, sigma_s, h, sigma_r, reach);
            door_passage_.note_through_p(p_through);
            if (progress == rc::CrossProgress::Going and cross_gate_.near_seen and p_through > 0.5) progress = rc::CrossProgress::Through;
        }
        if (progress == rc::CrossProgress::NotACrossing)
        {
            // s >= standoff without ever observing the robot on the near side in this claim -> hand back.
            const auto g = rc::anchor_cross_geometry(drive_pose);
            hand_back(std::format("{} reads s {:+.2f} m (≥ standoff) but the robot was never observed on its near side in this "
                                  "claim — not a crossing", drive_name, g.s), /*timed_out=*/false);
            out.ended = true;
            return out;
        }
        if (progress == rc::CrossProgress::Through)
        {
            const auto g = rc::anchor_cross_geometry(drive_pose);
            // Past a room switch the cross node is gone; door_passage_ acts on anchor_through_.
            anchor_through_ = true;
            if (door_passage_.driving_in())   // drive-in reached the cross target
            {
                std::println("[door-route] drive-in: {} at the cross target, {:.2f} m past the plane — stopped in the new room",
                             drive_name, g.s);
                door_passage_.note_drive_in_done();
                cross_status_ = std::format("drive-in stopped: at the cross target, {:.2f} m past the plane", g.s);
            }
            if (door_passage_.clearing())
            {
                if (p_through > 0.5)
                    std::println("[anchor] cross: {} is {:.2f} m behind along its normal — THROUGH the doorway, in the new room: "
                                 "P(body past the plane and the leaf's sweep | s, room switch) {:.3f} (Task 3f; standoff {:.2f} m not "
                                 "needed){}", drive_name,
                                 g.s, p_through, standoff, "");
                else
                std::println("[anchor] cross: {} is {:.2f} m behind along its normal (standoff {:.2f} m) — THROUGH the doorway, "
                             "in the new room{}", drive_name, g.s, standoff, "");
                note_why(rc::why::Cause::PassageClearing,
                         std::format("THROUGH the doorway on {} ({:.2f} m past, standoff {:.2f} m) — the passage moves on",
                                     drive_name, g.s, standoff));
                path_controller.stop();
                note_no_command(); motion_commander.stop_robot();
                out.ended = true;
                return out;
            }
            std::println("[anchor] cross: {} is {:.2f} m behind along its normal (standoff {:.2f} m) — through{}",
                         drive_name, g.s, standoff, "");
            path_controller.stop();
            finalize_reached(affordance_manager, path_controller, motion_commander, display, robot_pose.pos,
                             time_source(), /*allow_dwell=*/false);
            out.ended = true;
            return out;
        }
    }
    else
    {
        if (anchor_wait_since_ms_ == 0) anchor_wait_since_ms_ = now;
        if (target_contract_known_ and double(now - anchor_wait_since_ms_) > double(target_contract_.timeout_ms))
        {
            hand_back(std::format("the anchor {} stayed stale for {:.1f} s", a.name, (now - anchor_wait_since_ms_) * 1e-3));
            out.ended = true;
            return out;
        }
        if (anchor_cross_engaged_)
        {
            // Driven on in this step and no longer seen: STOP and wait. Nothing is commanded on a pose nobody is looking at.
            note_why(rc::why::Cause::AnchorWaiting,
                     std::format("the anchor {} is stale ({} ms old) — stopped until it is seen again (handed back after "
                                 "{:.1f} s; waiting {:.1f} s)", a.name, a.age_ms, target_contract_.timeout_ms * 1e-3,
                                 (now - anchor_wait_since_ms_) * 1e-3));
            reset_stuck_window();
            note_no_command(); motion_commander.stop_robot();
            out.ended = true;
            return out;
        }
        // Not seen yet: turn in place toward where it was last published, carried by the robot's own turn since then.
        if (a.pose.stamp_ms != anchor_wait_stamp_)
        {
            anchor_wait_stamp_ = a.pose.stamp_ms;
            anchor_wait_pose_ = a.pose;
            anchor_wait_theta_ = robot_pose.theta;
        }
        pose = anchor_wait_pose_;
        pose.x = rc::interaction::move_mean(anchor_wait_pose_.x, 0.f, 0.f,
                                            rc::interaction::wrap_pi(robot_pose.theta - anchor_wait_theta_));
    }
    out.drive = drive;
    out.on_gap = false;
    out.drive_pose = drive_pose;
    out.pose = pose;
    out.drive_width = drive_width;
    out.anchor_pose = a.pose;
    out.anchor_width = a.width_m;
    out.anchor_age_ms = a.age_ms;
    out.gap_score = 0.f;
    out.drive_name = drive_name;
    out.drive_leaves.assign(leaves.begin(), leaves.end());
    return out;
}
