#include <format>
#include <numbers>
#include "arrival_completion.h"
#include "controller_session.h"
#include "controller_robot_body.h"
#include "../../common/mask_ingestor/mask_nodes.h"   // rc::masks::find_front_mask_node
#include "corner_visibility.h"   // point_in_polygon: is the standpoint in the room at all
#include "../../common/graph_provenance/creation_stamp.h"   // rc::provenance::now_ms — the anchor's clock
#include "residual_risk.h"
#include "focus_log.h"          // focus stage 1: the shadow log of the focus selector
#include "standpoint_fit.h"      // whether an affordance standpoint fits or must be handed back
#include "../../common/affordance_manager/affordance_room_scope.h"   // room scoping for `explore <room>`
#include "door_leaf_geometry.h"      // the canvas draws every door as aperture + believed leaf
#include "door_leaf_obstacles.h"     // mutually exclusive leaf hypotheses as planner ObjectObstacles
#include "controller_approach_view.h"   // the canvas draws an object-approach's options (one arrow per side)
#include "door_route.h"                 // the door route's waypoints (controller_door_passage.h ROUTE MODE)
#include "local_policy/contact.h"       // denoise_returns, the policy's surface model
#include "local_policy/control_period.h"   // measured control period (EMA) for rollout latency

#include "controller_stage_timer.h"
#include <algorithm>
#include <array>
#include <ranges>
#include <bit>
#include <chrono>
#include <unordered_map>
#include <cmath>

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
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <locale>
#include <iostream>
#include <limits>
#include <print>
#include <sstream>

namespace
{
// Suppression rounds after a refused affordance: kept short because suppression is by node id and
// room_concept reuses one `afford_room` node for all room standpoints. Breaks the immediate selection
// loop while known_useless_spot() handles position-based memory.
constexpr int kUnreachableRounds = 3;
// How long a failed-standpoint memory may veto a pose (capped at room_concept IorDecayTime = 120 s).
constexpr std::uint64_t kUselessSpotMemoryMs = 120000;
// Robot body height band in room-frame z (m): below is floor, above clears the 1.42 m robot mesh.
constexpr float kPlannerBodyZLo = 0.05f;
constexpr float kPlannerBodyZHi = 1.45f;

// Contract-resolution key for an affordance's parent object node: prefer object_subtype (generic
// "object" nodes store their class there), falling back to node.type().
std::string parent_contract_key(const DSR::Node &node)
{
    if (const auto subtype = node.attrs().find("object_subtype"); subtype != node.attrs().end())
        if (subtype->second.selected() == 0 and not subtype->second.str().empty())
            return subtype->second.str();
    return node.type();
}
}  // namespace

std::string ControllerSession::contract_key_of(const DSR::Node &node) { return parent_contract_key(node); }

void ControllerSession::set_params(const ControllerParams *params)
{
    params_ = params;
    if (params_)
    {
        // HOW (gains/caps/timing) — controller-owned. WHAT/WHEN (scalar_target, stable_n, timeout)
        // are per-affordance and come from the contract at begin() time.
        rc::LockOnConfig c;
        c.sweep_speed_mps = params_->lockon_sweep_speed_mps;
        c.sweep_range_m   = params_->lockon_sweep_range_m;
        c.k_yaw           = params_->lockon_k_yaw;
        c.max_yaw_rps     = params_->lockon_max_yaw_rps;
        c.dither_yaw_rps  = params_->lockon_dither_yaw_rps;
        c.settle_ms       = params_->lockon_settle_ms;
        c.settle_max_ms   = params_->lockon_settle_max_ms;
        c.settle_new_frames = params_->lockon_settle_new_frames;
        c.step_ms         = params_->lockon_step_ms;
        c.offset_tol      = params_->lockon_offset_tol;
        c.max_attempts    = params_->lockon_max_attempts;
        lockon_.configure(c);
    }
}

void ControllerSession::set_graph(std::shared_ptr<DSR::DSRGraph> graph)
{
    graph_ = std::move(graph);
}

void ControllerSession::clear_tracking_state()
{
    last_display_wp_index_ = 0;
}

bool ControllerSession::sync_world_state(std::uint64_t timestamp_ms,
                                         ControllerWorldModel &world_model,
                                         ControllerObstacleTracker &obstacle_tracker,
                                         rc::TrajectoryController &path_controller,
                                         ControllerMotionCommander &motion_commander,
                                         ControllerDisplay &display)
{
    // Measured control period (EMA; gaps past tick-gate max restart at that max, local_policy/control_period.h),
    // used only to price rollout latency.
    {
        const double now_s = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        policy_period_s_ = rc::policy::control_period_ema(policy_period_s_, policy_period_prev_s_, now_s);
        policy_period_prev_s_ = now_s;
    }
    // Refresh motion preferences every cycle in all drive modes (read_target_in_room is skipped in mission/Target/idle Command).
    {
        world_model.refresh_motion_prefs();
        motion_prefs_ = world_model.motion_prefs();
        motion_clear_ = world_model.clearance_footprints();
        motion_slow_ = world_model.slow_near_footprints();
    }
    // End-to-end perception latency against the RT edge's validity stamp (-1 when absent).
    if (const auto age = world_model.pose_stamp_age_ms(timestamp_ms); age.has_value())
        world_model_pose_stamp_age_ms_ = static_cast<float>(*age);
    else
        world_model_pose_stamp_age_ms_ = -1.f;
    // Published pose xy and heading std from room_concept (used by turn-sign belief).
    {
        const auto u = world_model.read_pose_uncertainty(timestamp_ms);
        policy_pose_xy_std_ = u.has_value() ? u->xy_std_m : 0.f;
        policy_pose_theta_std_ = u.has_value() ? u->theta_std_rad : 0.f;
    }
    // Refresh measured wheel speeds every cycle so relative moves (before build_planning_step) read fresh values.
    read_base_odometry(world_model, timestamp_ms);

    // control_loop refreshes the graph state at the top of every pass, right before compute(); no second scan here.
    if (!world_model.graph_state().ready())
    {
        room_polygon_.clear();
        current_plan_.reset();
        plan_spline_valid_ = false;   // the fitted curve belongs to the plan being dropped
        if (!room_wait_logged_)
        {
            qInfo() << "Controller waiting for room and robot nodes in DSR";
            room_wait_logged_ = true;
        }
        note_why(rc::why::Cause::NoWorld, "the room or robot node is not in DSR yet (room_concept / robot_concept)");
        update_display(std::nullopt,
                       display,
                       obstacle_tracker.display_obstacle_polygons(),
                       obstacle_tracker.temporary_obstacle_rfe_points(),
                       params_ ? params_->max_lidar_draw_points : 0);
        stop(path_controller, motion_commander);
        return false;
    }
    room_wait_logged_ = false;
    // Marks belong to one visit of one room: clear them on every room switch here (not only inside
    // step_chain_monitor, which does not run while the policy drives) so re-entering a room starts clean.
    if (const std::string &room_now = world_model.graph_state().room_name; room_now != current_room_name_)
    {
        if (not chain_marks_.empty() or chain_wait_)
            std::println("[chain] room switch '{}' -> '{}': {} marks and {} failure marks forgotten{}", current_room_name_, room_now,
                         chain_marks_.marks.size(), chain_marks_.fail.size(), chain_wait_ ? " — the WAIT on them ends" : "");
        chain_marks_ = {};
        chain_ep_marks_.clear();
        chain_marks_room_ = room_now;
        chain_marks_off_ = false;
        chain_clear_check_ = false;
        chain_have_prev_ = false;
        chain_wait_ = false;
    }
    current_room_name_ = world_model.graph_state().room_name;   // room frame the gap line is carried in

    const auto room_polygon = world_model.read_room_polygon();
    sync_room_look(world_model, timestamp_ms, room_polygon);   // credit camera pose every cycle, polygon or not (room_look.h)
    if (!room_polygon.has_value() || room_polygon->size() < 3)
    {
        room_polygon_.clear();
        current_plan_.reset();
        plan_spline_valid_ = false;   // the fitted curve belongs to the plan being dropped
        qInfo() << "Controller waiting for delimiting polygon attributes on room node";
        note_why(rc::why::Cause::NoWorld, std::format("room '{}' carries no polygon yet (room_concept)",
                                                      world_model.graph_state().room_name));
        update_display(std::nullopt,
                       display,
                       obstacle_tracker.display_obstacle_polygons(),
                       obstacle_tracker.temporary_obstacle_rfe_points(),
                       params_ ? params_->max_lidar_draw_points : 0);
        stop(path_controller, motion_commander);
        return false;
    }

    room_polygon_ = room_polygon.value();
    mission_.set_room_polygon(room_polygon_);   // missions record their frame / are registered against it

    // ── EVERY DOOR ON THE CANVAS, as the world model believes it (door_leaf_geometry.h): the aperture from the door node's
    //    pose + width_m exactly as published (a belief that pokes past its wall stays visible, the overhang flagged), and the
    //    LEAF. Hinge and swing side are NOT on the door node — door_concept publishes them only on the anchor "<door>@robot"
    //    (hinge x swing hypotheses with their P) — so a door with a live anchor shows those, any other shows phi with the four
    //    candidates faint ("side unknown"). Display only; ~5 Hz.
    if (graph_ != nullptr and timestamp_ms - door_views_last_ms_ >= 200)
    {
        door_views_last_ms_ = timestamp_ms;
        std::vector<rc::Viewer2D::DoorView> views;
        auto *ie = world_model.inner_eigen();
        const auto rp = world_model.read_robot_pose_latest(timestamp_ms);
        const std::string &room_name = world_model.graph_state().room_name;
        const auto now_ms = static_cast<std::int64_t>(rc::provenance::now_ms());
        std::vector<rc::doordraw::V2> poly(room_polygon_.begin(), room_polygon_.end());
        if (ie != nullptr)
            for (const auto &door : rc::world::doors_of_room(*graph_, world_model.graph_state().room_id))
            {
                const auto dn = graph_->get_node(door);
                const auto T = ie->get_transformation_matrix(room_name, door);
                const auto w = dn.has_value() ? graph_->get_attrib_by_name<width_m_att>(dn.value()) : std::nullopt;
                if (not T.has_value() or not w.has_value() or not (w.value() > 0.f)) continue;
                const rc::doordraw::V2 c(static_cast<float>(T->matrix()(0, 3)), static_cast<float>(T->matrix()(1, 3)));
                rc::doordraw::V2 u(static_cast<float>(T->matrix()(0, 0)), static_cast<float>(T->matrix()(1, 0)));
                if (not (u.norm() > 1e-3f)) continue;
                u.normalize();
                rc::Viewer2D::DoorView v;
                v.name = door;
                v.jamb_l = c - 0.5f * w.value() * u;
                v.jamb_r = c + 0.5f * w.value() * u;
                const auto ov = rc::doordraw::aperture_overhang(c, u, w.value(), poly);
                v.over_l = ov.lo; v.over_r = ov.hi;
                const float phi = graph_->get_attrib_by_name<door_phi_rad_att>(dn.value()).value_or(-1.f);
                // the anchor's believed leaf hypotheses, while its block is fresh (its pose is robot-relative)
                if (rp.has_value())
                    if (const auto an = graph_->get_node_info(door + std::string(rc::interaction::kAnchorSuffix)); an.has_value())
                        if (const auto rd = rc::interaction::read_anchor_latest(*graph_, an->id());
                            rd.has_value() and now_ms - rd->first.stamp_ms <= rc::interaction::kAnchorStaleMs)
                        {
                            const Eigen::Affine2f Tr = rp->as_transform();
                            const rc::doordraw::V2 ac = rd->first.x.head<2>();
                            const float ayaw = rd->first.x.z();
                            for (const auto &l : rc::interaction::read_anchor_leaves(*graph_, an->id()))
                            {
                                v.leaves.push_back({.hinge = rc::doordraw::anchor_to_room(l.hinge, ac, ayaw, Tr),
                                                    .tip = rc::doordraw::anchor_to_room(l.tip, ac, ayaw, Tr),
                                                    .p = l.p, .sigma_phi = l.sigma_phi});
                                v.phi = l.phi;
                            }
                            v.side_known = not v.leaves.empty();
                        }
                // no fresh anchor: the leaf as the DOOR NODE believes it — the side's two marginals (door_leaf_memory.h) and
                // phi +- door_phi_sd. Both at 0.5 (or absent) = the side is unknown: the four candidates, faint.
                const float p_plus = graph_->get_attrib_by_name<door_leaf_hinge_plus_prob_att>(dn.value()).value_or(0.5f);
                const float p_into = graph_->get_attrib_by_name<door_leaf_into_room_prob_att>(dn.value()).value_or(0.5f);
                if (not v.side_known and phi >= 0.f and (p_plus != 0.5f or p_into != 0.5f))
                {
                    v.phi = phi;
                    const float sd = std::max(0.f, graph_->get_attrib_by_name<door_phi_sd_att>(dn.value()).value_or(0.f));
                    for (const auto &l : rc::doordraw::leaves_from_side_probs(c, u, w.value(), phi, sd, p_plus, p_into,
                                                                              rc::doordraw::interior_sign(c, u, poly)))
                        v.leaves.push_back({.hinge = l.hinge, .tip = l.tip, .p = l.p, .sigma_phi = l.sigma_phi});
                    v.side_known = true;
                }
                if (not v.side_known and phi >= 0.f)
                {
                    v.phi = phi;
                    for (const int h : {-1, 1})
                        for (const int s : {-1, 1})
                        {
                            const auto l = rc::doordraw::leaf_from_aperture(c, u, w.value(), h, s, phi);
                            v.leaves.push_back({.hinge = l.hinge, .tip = l.tip, .p = 0.25f, .sigma_phi = 0.f});
                        }
                }
                views.push_back(std::move(v));
            }
        display.set_door_views(std::move(views));
    }

    // ── THE ACTIVE OBJECT-APPROACH'S OPTIONS ON THE CANVAS (controller_approach_view.h): one arrow per side the object
    //    offers, the chosen / executing one highlighted, the object's footprint, and our own working target. The node is
    //    the one an `approach` order requires, else the affordance being driven. Display only; ~5 Hz.
    if (graph_ != nullptr and timestamp_ms - approach_view_last_ms_ >= 200)
    {
        approach_view_last_ms_ = timestamp_ms;
        const bool driving = last_target_info_.has_value() and last_target_info_->from_affordance;
        const std::string node = not approach_required_.empty() ? approach_required_
                               : driving ? last_target_info_->node_name : std::string{};
        std::optional<Eigen::Vector3f> working;
        if (driving and last_target_info_->node_name == node)
            working = Eigen::Vector3f(last_target_info_->room_pos.x(), last_target_info_->room_pos.y(), last_target_info_->yaw_rad);
        display.set_approach_view(rc::approach_view::read(*graph_, world_model.inner_eigen(), world_model.graph_state().room_name,
                                                          node, approach_option_, working));
    }

    // ── Door passage (controller_door_passage.h): update before set_world so the grid includes the cross corridor.
    {
        // Report anchor engagement (keeping a given-up clearing released) and `through` status.
        door_passage_.note_anchor(anchor_cross_engaged_ and not anchor_clearing_released_, anchor_through_);
        // Provide robot position and arrival tolerance for out-of-band approach fallback.
        {
            const auto rp = world_model.read_robot_pose_latest(timestamp_ms);
            door_passage_.note_robot(rp.has_value() ? std::optional<Eigen::Vector2f>(rp->pos) : std::nullopt,
                                     path_controller.goal_threshold());
        }
        door_passage_.set_look_enabled(true);
        door_passage_.note_room_id(world_model.graph_state().room_id);
        door_passage_.note_archived_room_id(world_model.graph_state().archived_room_id);
        auto dp = door_passage_.update(*graph_, world_model.inner_eigen(), world_model.graph_state().room_name);
        if (dp.event.has_value()) std::println("{}", *dp.event);
        // Link 0 (exit_fact.h): maintain `interacting` robot -> door while crossing until the door is no longer
        // in the controller's room, so room_concept localises on odometry across the doorway even if cross is withdrawn.
        {
            const auto robot = world_model.graph_state().robot_id;
            const auto v = door_passage_.view();
            std::uint64_t want = 0;
            if (robot != 0 and door_passage_.active() and v.step == rc::DoorPassage::Step::Cross)
                if (const auto d = graph_->get_node_info(v.door); d.has_value()
                    and rc::exit_fact::room_of(*graph_, d->id()) == world_model.graph_state().room_id)
                    want = d->id();
            if (want != crossing_door_ and robot != 0)
            {
                if (crossing_door_ != 0) rc::exit_fact::clear_crossing(*graph_, robot);
                if (want != 0) rc::exit_fact::write_crossing(*graph_, robot, want);
                std::println("[door-route] link 0 {} ({})", want != 0 ? "written" : "cleared", want != 0 ? v.door : std::string("-"));
                crossing_door_ = want;
            }
        }
        // THE CROSSING FACT (link 1, common/room_transition/exit_fact.h): the body is through this door.
        if (dp.exit.has_value())
        {
            const auto robot = world_model.graph_state().robot_id;
            const auto face = graph_->get_node_info(dp.exit->door);
            if (robot != 0 and face.has_value() and rc::exit_fact::write_crossed(*graph_, robot, face->id(), dp.exit->predicted_room_id))
                std::println("[door-route] {}: exit written (predicted room id {})", dp.exit->door, dp.exit->predicted_room_id);
            else
                std::println("[door-route] {}: exit NOT written (robot node {}, door node {})", dp.exit->door, robot,
                             face.has_value());
        }
        // Single-command passage finishes -> return to AffordancesOnly; mission passages keep then_affordances false.
        if (door_passage_.take_finished())
        {
            if (door_passage_.view().failed)
                std::println("[door-passage] passage FAILED — the door could not be crossed in {} attempts",
                             rc::DoorPassage::kMaxCrossUnreachable);
            if (door_passage_.view().then_affordances)
            {
                mission_.set_mode(rc::DriveMode::AffordancesOnly);
                std::println("[door-passage] passage finished — back to AffordancesOnly until the next command or mission");
            }
        }
        door_required_ = std::move(dp.required);
        dp_chain_close_ = std::move(dp.chain_close);
        // Route mode: the leg to drive. A leg that ended or changed drops the route built for it (and the tracker's copy).
        door_route_leg_ = std::move(dp.route);
        if (not door_route_leg_.has_value() or door_route_leg_->key != door_route_key_)
        {
            door_route_active_ = false;
            door_face_yaw_.reset();
            door_face_turning_key_.clear();
            if (door_route_installed_)
            {
                path_controller.stop();
                current_plan_.reset();
                plan_spline_valid_ = false;
                door_route_installed_ = false;
            }
            if (not door_route_leg_.has_value()) door_route_key_.clear();
        }
        if (not door_route_leg_.has_value() or not door_route_leg_->through)
        {
            chain_end_.reset();   // the through-leg is over: the next one chooses its own end (chained_action.h)
            chain_end_key_.clear();
        }
        // Where the passage's door IS in this room — the door line the cross axis must be centred on. The cross
        // standpoint sits CrossStandoffM past it, a configured distance the controller must not assume.
        passage_door_centre_.reset();
        if (door_passage_.active())
            if (auto *ie = world_model.inner_eigen(); ie != nullptr)
                if (const auto T = ie->get_transformation_matrix(world_model.graph_state().room_name,
                                                                 door_passage_.view().door); T.has_value())
                    passage_door_centre_ = Eigen::Vector2f(static_cast<float>(T->matrix()(0, 3)),
                                                           static_cast<float>(T->matrix()(1, 3)));
        door_passages_ = std::move(dp.passages);
        grid_planner_.set_passages(door_passages_);
        obstacle_tracker.set_exempt_names(std::move(dp.exempt));
        // The window's status line and corridor overlay.
        const auto v = door_passage_.view();
        display.set_door_passage({.door = v.door, .step = rc::DoorPassage::step_name(v.step), .step_state = v.step_state,
                                  .attempts = v.attempts, .last_event = v.last_event,
                                  .cross = v.step == rc::DoorPassage::Step::Cross ? cross_status_ : std::string{}},
                                 door_passages_);
        observe_door_passage_why(timestamp_ms);   // motion_verdict.h — observability only
    }

    // ── Approach order (controller_approach_order.h): single-command approach holds position in Command mode when done.
    {
        auto ao = approach_order_.update(*graph_);
        if (ao.event.has_value()) std::println("{}", *ao.event);
        if (approach_order_.take_finished())
            std::println("[approach] order finished — {}", approach_order_.view().after == rc::ApproachOrder::After::Hold
                                                               ? "holding position until the next command or mission"
                                                               : "back to the mission");
        approach_required_ = std::move(ao.required);
        approach_option_ = std::move(ao.option);
    }

    // ── THE ROBOT'S OWN BODY, ONCE, AS SOON AS ITS NODE EXISTS ───────────────────────────────────
    // ★NOT IN initialize(). The robot node may not have synced from the persistent server yet at that point
    // — the same reason the stale-node sweep runs twice (CLAUDE.md) — and a body loaded from a node that is
    // not there yet is a silent fallback to the wrong robot. Here the graph state is known-good, and this
    // runs before anything asks the planner a question.
    // The mesh is the only PER-ROBOT statement of the shape in the system: the compiled hull is one robot's,
    // and the `body` node's width_m/depth_m are 0.47/0.47 in BOTH shadow.json and p3bot.json, i.e. a
    // placeholder. See controller_robot_body.h for what is wrong without this and by how much.
    if (not body_loaded_ and world_model.graph_state().robot_id != 0)
    {
        body_loaded_ = true;
        rc::RobotBodyReport report;
        approach_body_ = rc::load_robot_body(*world_model.graph(),
                                             world_model.graph_state().robot_id,
                                             world_model.graph_state().robot_name,
                                             params_ ? params_->robot_mesh_yaw_deg : 0.f,
                                             report);
        approach_body_.set_safety_margin(params_ ? params_->footprint_safety_margin_m : 0.f);
        rc::log_robot_body_report(report, approach_body_);
        // ONE body, pushed to everything that collides with the world. The grid planner's setter also drops
        // its per-heading rasterisation, which caches on cell size and margin alone and would otherwise keep
        // rasterising the previous robot for the life of the process.
        grid_planner_.set_footprint(approach_body_);
        path_controller.set_footprint(approach_body_);
        obstacle_tracker.set_body(approach_body_);
        // Returns-net body footprints (lidar_body_guard.h): include the real mesh outline so self returns outside
        // the planning hull do not block forward motion.
        {
            std::string why, mesh_path;
            const float sigma = params_ != nullptr ? params_->lidar_range_sigma_m : ControllerParams{}.lidar_range_sigma_m;
            // Mesh yaw is an asset property: Shadow's mesh is already in robot frame (0 deg), whereas P3Bot's uses RobotMeshYawDeg.
            const bool asset_is_robot_frame = world_model.graph_state().robot_name == "Shadow";
            const float mesh_yaw = asset_is_robot_frame ? 0.f : (params_ ? params_->robot_mesh_yaw_deg : 0.f);
            const auto mesh = rc::load_robot_mesh_outline(*world_model.graph(), world_model.graph_state().robot_id,
                                                          mesh_yaw, why, mesh_path);
            const auto &hull = approach_body_.polygon();
            const std::vector<Eigen::Vector2f> no_mesh;
            const auto &m = mesh.has_value() ? mesh->polygon() : no_mesh;
            returns_body_ = rc::lidar_returns_body(hull, m);
            self_body_ = rc::lidar_self_footprint(hull, m, sigma);
            // Drop only the bare body hull at capture; the outer self margin is weighed by the guard net so a
            // wall in contact with the body still reaches the net.
            obstacle_tracker.set_self_body(hull);
            const auto front = [](const std::vector<Eigen::Vector2f> &p)
            { float y = -1.f; for (const auto &v : p) y = std::max(y, v.y()); return y; };
            const auto side = [](const std::vector<Eigen::Vector2f> &p)
            { float x = 0.f; for (const auto &v : p) x = std::max(x, std::abs(v.x())); return x; };
            if (mesh.has_value())
                std::println("[returns] body: planning hull front y {:.4f} |x| {:.4f}; mesh '{}' (yaw {:.0f} deg) front y {:.4f} |x| {:.4f}; RETURNS body "
                             "front {:.4f} |x| {:.4f}; SELF footprint (mesh ⊕ sigma_r {:.3f}) front {:.4f} |x| {:.4f}",
                             front(hull), side(hull), mesh_path, mesh_yaw, front(m), side(m), front(returns_body_), side(returns_body_),
                             sigma, front(self_body_), side(self_body_));
            else
                std::println("[returns] body: NO MESH OUTLINE ({}) — the returns net uses the planning hull alone (front y {:.4f}); "
                             "a body part beyond it will read as contact", why, front(hull));
        }

        // Audit policy limits against hardware base capability (robot_capability.h): reports mismatches without retuning.
        base_capability_ = rc::read_base_capability(*world_model.graph(),
                                                    world_model.graph_state().robot_id);
        rc::PolicyAudit audit;
        if (params_)
        {
            audit.check("Controller.MaxAdvSpeed", "m/s", params_->max_adv_speed_mps,
                        base_capability_.max_linear_speed_mps);
            audit.check("Controller.MaxRotSpeed", "rad/s", params_->max_rot_speed_rps,
                        base_capability_.max_rot_speed_rps);
            // ⚠ Compiled-in, not config keys — see ControllerParams. That they are not even editable
            //   without a rebuild is part of why nobody had held them against the hardware.
            audit.check("max_lin_accel_mps2 (compiled)", "m/s^2", params_->max_lin_accel_mps2,
                        base_capability_.max_linear_accel_mps2);
            audit.check("max_lin_decel_mps2 (compiled)", "m/s^2", params_->max_lin_decel_mps2,
                        base_capability_.max_linear_decel_mps2);
            // ★Controller.MaxLateralAccel is deliberately NOT checked against robot_max_linear_accel.
            //  It is a CENTRIPETAL comfort budget shaping the route's curvature (rho = v^2/a_lat), bounded
            //  by traction and by what a passenger tolerates — not by the drive's ability to change speed
            //  along its own axis. The base config states nothing about it, and pairing the two numbers
            //  because they share a unit is exactly the kind of copy this channel exists to stop.
        }
        rc::log_base_capability(base_capability_, audit, "controller");

        // ★LATERAL DOF. The controller emits (adv, side, rot) and three of its five command sites can
        //  carry a non-zero `side`. On a differential base that component is simply dropped by the base,
        //  so a plan that relies on it silently under-executes — the robot goes somewhere other than
        //  where the trajectory said, with nothing in the log to say why. Report it once; do not gate
        //  the command here, because the fix belongs where the lateral term is GENERATED.
        if (base_capability_.holonomic.has_value() and not *base_capability_.holonomic)
            qInfo() << "[capability] this base is DIFFERENTIAL: any lateral (side) command component is"
                       " dropped by the base. Watch base_commands.jsonl's `side` field.";
    }

    { RC_STAGE("session.update_obstacle_polygons"); obstacle_tracker.update_active_obstacle_polygons(timestamp_ms, path_controller); }
    if (params_)
    {
        grid_planner_.params.cell_size_m = std::max(0.02f, params_->planner_cell_size_m);
        grid_planner_.params.safety_margin_m = params_->footprint_safety_margin_m;
        grid_planner_.params.clearance_weight = params_->planner_clearance_weight;
        grid_planner_.params.clearance_pref_m = params_->planner_clearance_pref_m;
        grid_planner_.params.residual_risk_weight = params_->planner_residual_risk_weight;
    }
    // Residual cells enter priced by Beta belief (residual_risk.h); live body-band LiDAR returns harden
    // corroborated cells this cycle. live_hard marks cells that were soft before hardening so GridPlanner
    // excludes transient live hits from persistent occupancy.
    std::vector<float> residual_risk = obstacle_tracker.residual_cell_risk_nats();
    std::vector<std::uint8_t> live_hard(residual_risk.size(), 0);
    for (std::size_t k = 0; k < residual_risk.size(); ++k) live_hard[k] = std::isfinite(residual_risk[k]) ? 1 : 0;
    int corroborated = 0;
    // Existence-weighted uncertain objects enter the soft layer with live body-band hits attached as hard cells
    // so low existence probability cannot price away real structure inside an inflated box.
    std::vector<rc::ObjectObstacle> soft_objects = obstacle_tracker.soft_objects();
    std::vector<std::string> soft_object_labels = obstacle_tracker.soft_object_labels();
    soft_object_labels.resize(soft_objects.size());
    // Passed-door leaf enters as one mutually exclusive obstacle group (door_leaf_obstacles) outside an active cross.
    const bool passed_leaf_known = not anchor_cross_.has_value() and not policy_passed_leaf_.empty()
                                   and policy_passed_leaf_room_ == current_room_name_;
    if (passed_leaf_known)
    {
        const std::string label = std::format("passed_leaf:{}@{}", policy_passed_leaf_room_, current_room_name_);
        for (auto &o : rc::policy::door_leaf_obstacles(policy_passed_leaf_, grid_planner_.cell_size()))
        {
            soft_objects.push_back(std::move(o));
            soft_object_labels.push_back(label);
        }
        if (policy_passed_leaf_logged_ != current_room_name_)
        {
            std::println("[policy] the leaf of the door just crossed ({} hypotheses) is a known obstacle for the planner in '{}'",
                         policy_passed_leaf_.hyps.size(), current_room_name_);
            policy_passed_leaf_logged_ = current_room_name_;
        }
    }
    if (auto *lidar = obstacle_tracker.lidar_buffer(); lidar != nullptr and (not residual_risk.empty() or not soft_objects.empty()))
        if (const auto [cloud_opt] = lidar->read_last(); cloud_opt.has_value())
        {
            const auto &[xs, ys, zs] = cloud_opt.value();
            if (not residual_risk.empty())
                corroborated = rc::residual_risk::harden_corroborated(
                    obstacle_tracker.residual_cells(), obstacle_tracker.residual_cell_size_m(), residual_risk,
                    xs, ys, zs, kPlannerBodyZLo, kPlannerBodyZHi);
            const std::size_t n = std::min({xs.size(), ys.size(), zs.size()});
            for (auto &o : soft_objects)
            {
                if (not std::isfinite(o.risk_nats) or o.polygon.size() < 3) continue;
                Eigen::Vector2f lo = o.polygon.front(), hi = lo;
                for (const auto &v : o.polygon) { lo = lo.cwiseMin(v); hi = hi.cwiseMax(v); }
                for (std::size_t i = 0; i < n; ++i)
                {
                    if (zs[i] < kPlannerBodyZLo or zs[i] > kPlannerBodyZHi) continue;
                    const Eigen::Vector2f q(xs[i], ys[i]);
                    if (q.x() < lo.x() or q.y() < lo.y() or q.x() > hi.x() or q.y() > hi.y()) continue;
                    if (rc::standpoint::detail::point_in_polygon(o.polygon, q)) o.live_hits.push_back(q);
                }
            }
        }
    // Re-price soft residual cells explained by the active cross's door leaf (explain_residual_by_leaf) using the
    // bare inscribed radius; hard cells stay occupied, and hypothesis-dependent excess joins policy fields via door_leaf_density.
    const bool leaf_explains = not policy_leaf_.empty() and policy_leaf_room_ == current_room_name_;
    policy_leaf_evidence_.reset();
    if (leaf_explains)
    {
        rc::RobotFootprint bare = approach_body_;
        bare.set_safety_margin(0.f);
        auto ev = std::make_shared<rc::policy::DoorLeafEvidence>(rc::policy::explain_residual_by_leaf(
            policy_leaf_, obstacle_tracker.residual_cells(), obstacle_tracker.residual_cell_size_m(), residual_risk,
            bare.inscribed_radius()));
        if (std::abs(ev->mass - policy_leaf_mass_logged_) > std::max(5.f, 0.25f * policy_leaf_mass_logged_))
        {
            std::println("[policy] the door's leaf ({} hypotheses, MAP P {:.2f}) explains {:.0f} soft residual cells' worth of belief "
                         "({} carry a hypothesis-dependent price); {} hard cells in its swept region stay occupied",
                         ev->leaf.hyps.size(), ev->leaf.hyps.front().p, ev->mass, ev->cells.size(), ev->hard_in_swept);
            policy_leaf_mass_logged_ = ev->mass;
        }
        policy_leaf_evidence_ = std::move(ev);
    }
    else policy_leaf_mass_logged_ = -1.f;
    // Include controller-local chain marks as planner obstacles when active (skipped when chain_marks_off_ triggers wait).
    // Frozen during an episode so mark updates do not trigger per-tick cost-to-go rebuilds; updates apply when the chain resumes.
    const bool frozen = chain_ep_.active;
    chain_marks_in_world_ = chain_marks_drive() and not chain_marks_off_ and chain_marks_room_ == current_room_name_
                            and (frozen ? not chain_ep_marks_.empty() : not chain_marks_.empty());
    ControllerPolygons polygons_with_marks;
    if (chain_marks_in_world_)
    {
        polygons_with_marks = obstacle_tracker.obstacle_polygons();
        if (frozen) polygons_with_marks.insert(polygons_with_marks.end(), chain_ep_marks_.begin(), chain_ep_marks_.end());
        else for (auto &poly : chain_marks_.polygons(grid_planner_.params.cell_size_m)) polygons_with_marks.push_back(std::move(poly));
    }
    const ControllerPolygons &planner_polygons = chain_marks_in_world_ ? std::as_const(polygons_with_marks)
                                                                       : obstacle_tracker.obstacle_polygons();
    // planner_attrib.h: one name per planner polygon, in planner_polygons' order (the tracker's, then the chain marks),
    // so a hard cell in the policy's field dump names its layer. The passed leaf carries its label in soft_object_labels.
    std::vector<std::string> planner_labels = obstacle_tracker.obstacle_labels();
    planner_labels.resize(obstacle_tracker.obstacle_polygons().size());
    if (chain_marks_in_world_) planner_labels.resize(polygons_with_marks.size(), frozen ? "chain_mark:episode" : "chain_mark");
    planner_labels.resize(planner_polygons.size());
    // 1 = finite before harden_corroborated, +inf after (the leaf never hardens a cell)
    for (std::size_t k = 0; k < live_hard.size(); ++k)
        live_hard[k] = (live_hard[k] and k < residual_risk.size() and not std::isfinite(residual_risk[k])) ? 1 : 0;
    {
    RC_STAGE("session.grid_set_world");
    grid_planner_.set_world(room_polygon_, planner_polygons,
                            {.centres = obstacle_tracker.residual_cells(),
                             .cell_size_m = obstacle_tracker.residual_cell_size_m(),
                             .risk_nats = residual_risk,
                             .live_hard = live_hard},
                            soft_objects);
    }
    // ...and the inputs it was given, named — read only by the policy's field dump (controller_policy_drive.cpp).
    planner_inputs_.room = room_polygon_;
    planner_inputs_.passages = grid_planner_.passages();
    planner_inputs_.polygons = planner_polygons;
    planner_inputs_.polygon_labels = std::move(planner_labels);
    planner_inputs_.cells = rc::OccupiedCells{.centres = obstacle_tracker.residual_cells(),
                                              .cell_size_m = obstacle_tracker.residual_cell_size_m(),
                                              .risk_nats = residual_risk, .live_hard = std::move(live_hard)};
    planner_inputs_.objects = soft_objects;
    planner_inputs_.object_labels = std::move(soft_object_labels);
    planner_inputs_.room_mask_usable = grid_planner_.room_mask_usable();
    // One line when the split changes materially — the soft/hard census is what says whether a "no route"
    // was decided by belief or by measurement.
    {
        const int soft = grid_planner_.residual_soft_in(), hard = grid_planner_.residual_hard_in();
        if (std::abs(soft - last_residual_soft_logged_) + std::abs(hard - last_residual_hard_logged_) > 0
            and timestamp_ms - last_residual_split_log_ms_ >= 10000)
        {
            last_residual_split_log_ms_ = timestamp_ms;
            last_residual_soft_logged_ = soft;
            last_residual_hard_logged_ = hard;
            std::println("[grid-world] residual cells: {} soft (priced by belief), {} hard ({} seen by the live "
                         "LiDAR in the body band, {} with no belief)", soft, hard, corroborated, hard - corroborated);
        }
    }
    return true;
}


// Standpoint audit (standpoint_audit.jsonl): written unconditionally (unlike deduped console logs)
// with wire, repaired, and robot poses side by side. Locale-pinned to classic for tool parsing.
namespace
{
void audit_standpoint(std::string_view event, std::uint64_t t_ms,
                      const Eigen::Vector2f &wire, const Eigen::Vector2f &tgt,
                      const Eigen::Vector2f &rob, std::string_view branch, std::string_view detail,
                      int target_new, int goal_reached, int arrival_real)
{
    static std::ofstream f;
    static bool ok = false;
    if (not ok)
    {
        f.open("standpoint_audit.jsonl", std::ios::out | std::ios::trunc);
        f.imbue(std::locale::classic());
        ok = f.is_open();
    }
    if (not ok) return;
    f << std::format(R"({{"t_ms":{},"event":"{}","wire_x":{:.3f},"wire_y":{:.3f},)"
                     R"("tgt_x":{:.3f},"tgt_y":{:.3f},"rob_x":{:.3f},"rob_y":{:.3f},)"
                     R"("d_wire":{:.3f},"d_tgt":{:.3f},"repair_m":{:.3f},)"
                     R"("branch":"{}","detail":"{}","target_new":{},"goal_reached":{},"arrival_real":{}}})" "\n",
                     t_ms, event, wire.x(), wire.y(), tgt.x(), tgt.y(), rob.x(), rob.y(),
                     (wire - rob).norm(), (tgt - rob).norm(), (tgt - wire).norm(),
                     branch, detail, target_new, goal_reached, arrival_real);
    f.flush();
}
}   // namespace

// Records at 5 Hz which branch ended a cycle without sending a base speed command.
void ControllerSession::note_no_command(std::source_location loc)
{
    why_.note_zero_site(rc::why::site_of(loc));   // every call, before the audit's throttle (motion_verdict.h)
    static std::uint64_t last_ms = 0;
    const auto now = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    if (now - last_ms < 200) return;
    last_ms = now;
    const Eigen::Vector2f here = current_target_room_.value_or(Eigen::Vector2f::Zero());
    audit_standpoint("no-command", now, here, here, here, "stopped",
                     std::format("line {}", loc.line()), -1, -1, -1);
}

// Observability only (motion_verdict.h): tracks each door-passage affordance across deletions so a
// withdrawn affordance still shows its last seen state and door-node metrics.
void ControllerSession::observe_door_passage_why(std::uint64_t now_ms)
{
    const auto v = door_passage_.view();
    if (v.door.empty() or not graph_) return;
    std::string door_now;
    if (const auto dn = graph_->get_node(v.door); dn.has_value())
    {
        std::vector<std::string> parts;
        const auto p_pass  = graph_->get_attrib_by_name<door_open_prob_att>(dn.value());
        const auto p_reach = graph_->get_attrib_by_name<door_reach_prob_att>(dn.value());
        const auto phi     = graph_->get_attrib_by_name<door_phi_rad_att>(dn.value());
        const auto w       = graph_->get_attrib_by_name<width_m_att>(dn.value());
        if (p_pass.has_value()) parts.push_back(std::format("P(passable)={:.2f}", p_pass.value()));
        if (phi.has_value() and phi.value() >= 0.f and w.has_value())
        {
            // The along-wall clear span door_concept rates passability on — rc::door::clear_width
            // (door_concept/src/door_passability.h): w·(1 − max(0, cos φ)). Display only.
            const float span = std::max(0.f, w.value() * (1.f - std::max(0.f, std::cos(phi.value()))));
            parts.push_back(std::format("clear span {:.2f} m at phi={:.2f} rad (aperture {:.2f} m)", span, phi.value(), w.value()));
        }
        else if (w.has_value())
            parts.push_back(std::format("aperture {:.2f} m, leaf angle not measured", w.value()));
        if (p_reach.has_value()) parts.push_back(std::format("P(reach)={:.2f}", p_reach.value()));
        for (const auto &p : parts) door_now += (door_now.empty() ? "" : ", ") + p;
    }
    else
        door_now = std::format("door node '{}' is not in the graph", v.door);
    for (const char *kind : {"approach", "open", "cross", "close"})
    {
        const std::string name = "aff_" + v.door + "_" + kind;
        const auto n = graph_->get_node(name);
        if (not n.has_value()) { why_aff_memory_.absent(name, now_ms); continue; }
        // The protocol's two flags (affordance_manager.h decode_protocol_state), as DoorPassage::state_of reads them.
        const bool a = graph_->get_attrib_by_name<active_att>(n.value()).value_or(false);
        const bool p = graph_->get_attrib_by_name<epistemic_pending_att>(n.value()).value_or(false);
        const char *st = p and not a ? "offered" : p and a ? "executing" : not p and not a ? "completed" : "active-not-pending";
        why_aff_memory_.seen(name, {.state = st,
                                    .outcome = graph_->get_attrib_by_name<aff_outcome_att>(n.value()).value_or(std::string{}),
                                    .precondition = door_now, .t_ms = now_ms});
    }
    if (not door_passage_.active()) return;
    const rc::why::PassageFacts f{.door = v.door, .step = rc::DoorPassage::step_name(v.step), .required = v.required,
                                  .state = v.step_state, .reached_door = v.reached_door, .opened = v.opened,
                                  .clearing = v.clearing, .attempts = v.attempts, .last_outcome = v.last_outcome,
                                  .door_now = door_now, .waiting_on = cross_status_, .offer_bound = v.offer_bound};
    if (auto note = rc::why::passage_note(f, why_aff_memory_, now_ms); note.has_value())
        why_.add(std::move(*note));
}

std::string ControllerSession::why_target_name() const
{
    if (last_target_info_.has_value() and not last_target_info_->node_name.empty()) return last_target_info_->node_name;
    if (manual_target_room_.has_value())
        return std::format("clicked point ({:.2f},{:.2f})", manual_target_room_->x(), manual_target_room_->y());
    return "—";
}

// Records protocol transitions (offers and selector choices) unthrottled, deduplicated per candidate,
// so single-cycle offers are not dropped by log_selection_json's 200 ms rate limit.
void ControllerSession::note_selection_protocol(std::uint64_t t_ms,
                                                const rc::AffordanceManager &affordance_manager)
{
    // ── THE SAME CANDIDATES, AS CONVERSATION ──────────────────────────────────────────────────────
    // A producer speaks by putting a node on offer; that is the only voice it has here. So an offer
    // appearing IS the producer's line, and the selector's choice among the offers is its own.
    // ★THE LINE WORTH HAVING IS THE ONE WHERE THE HIGHEST-SCORING CANDIDATE IS NOT TAKEN. That is
    // never wrong on its own -- JustCompleted is deliberately unclaimable -- but it is invisible in a
    // status readout, and it is what cost an entire competing traversal per pivot step.
    for (const auto &c : affordance_manager.last_candidates())
    {
        auto &last = affordance_last_state_[c.node_name];
        if (c.state == last) continue;                 // this candidate has not moved
        last = c.state;
        if (c.state == "Offered")
            note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Producer, t_ms,
                          std::format("'{}' on offer, {:.3f} nats", c.node_name, c.gain));
    }
    if (not affordance_manager.last_candidates().empty())
    {
        const auto &cs = affordance_manager.last_candidates();
        const std::string chosen = last_target_info_.has_value() ? last_target_info_->node_name
                                                                 : std::string{};
        if (not chosen.empty() and chosen != affordance_last_target_)
        {
            affordance_last_target_ = chosen;
            // Was anything scored higher and passed over? Say so, and say why.
            const auto *best = &cs.front();
            for (const auto &c : cs) if (c.gain > best->gain) best = &c;
            if (best->node_name != chosen and not best->eligible)
                note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Selector, t_ms,
                    std::format("chose '{}' -- '{}' scored higher ({:.3f}) but is {} and cannot be claimed",
                                chosen, best->node_name, best->gain, best->state));
            else
                note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Selector, t_ms, std::format("chose '{}'", chosen));
        }
    }
}

void ControllerSession::log_selection_json(std::uint64_t t_ms,
                                           const rc::AffordanceManager &affordance_manager,
                                           const std::optional<Eigen::Vector2f> &robot_xy,
                                           const char *stage)
{
    if (not select_json_open_)
    {
        select_json_.open("affordance_select.jsonl", std::ios::out | std::ios::trunc);
        select_json_open_ = select_json_.is_open();
    }
    if (not select_json_open_ or (t_ms - last_select_json_ms_) < 200) return;
    last_select_json_ms_ = t_ms;
    std::string cands;
    for (const auto &c : affordance_manager.last_candidates())
        cands += std::format(R"({}{{"name":"{}","state":"{}","eligible":{},"gain":{:.4f}}})",
                             cands.empty() ? "" : ",", c.node_name, c.state, c.eligible ? 1 : 0, c.gain);

    select_json_ << std::format(
        R"({{"t_ms":{},"stage":"{}","rob_x":{:.3f},"rob_y":{:.3f},"has_target":{},"target":"{}",)"
        R"("tgt_x":{:.3f},"tgt_y":{:.3f},"d_target":{:.3f},"raw_x":{:.3f},"raw_y":{:.3f},)"
        R"("repair_m":{:.3f},"has_plan":{},"reject":"{}","suppressed":"{}","candidates":[{}]}})" "\n",
        t_ms, stage,
        robot_xy ? robot_xy->x() : 0.f, robot_xy ? robot_xy->y() : 0.f,
        last_target_info_.has_value() ? 1 : 0,
        last_target_info_.has_value() ? last_target_info_->node_name : std::string{},
        // ★THE THREE POSES THAT MATTER, TOGETHER. `tgt` is what the controller is driving to, `raw` is
        // what the PRODUCER published, and `repair_m` is how far our own standpoint repair moved it.
        // Without these the log cannot answer "is the refusal about the producer's cell or ours?", which
        // is exactly the question a refusal reading "already at this standpoint" raises when the
        // published cell is 1.55 m away.
        last_target_info_.has_value() ? last_target_info_->room_pos.x() : 0.f,
        last_target_info_.has_value() ? last_target_info_->room_pos.y() : 0.f,
        (last_target_info_.has_value() and robot_xy)
            ? (last_target_info_->room_pos - *robot_xy).norm() : -1.f,
        last_raw_target_pos_ ? last_raw_target_pos_->x() : 0.f,
        last_raw_target_pos_ ? last_raw_target_pos_->y() : 0.f,
        (last_target_info_.has_value() and last_raw_target_pos_)
            ? (last_target_info_->room_pos - *last_raw_target_pos_).norm() : -1.f,
        current_plan_.has_value() ? 1 : 0,
        affordance_manager.last_reject_reason(), suppressed_affordance_, cands);
    select_json_.flush();
}

// Release the execution claim when an approach or track order ends (in Command mode with no active order,
// selection stops and would otherwise leave the node stuck in Executing). Called before any base owner.
void ControllerSession::release_ended_order(rc::AffordanceManager &affordance_manager)
{
    if (approach_order_claim_ == approach_required_) return;
    const std::string ended = std::exchange(approach_order_claim_, approach_required_);
    if (ended.empty()) return;
    // By name, not through last_target_info_: a mission that ends, "cancel", a move order or a click stops the order AND
    // drops the target in the same call, and the claim then stayed on the node.
    if (affordance_manager.release_claim_named(graph_, ended))
        std::println("[controller] the order on '{}' is over — its claim released", ended);
    if (last_target_info_.has_value() and last_target_info_->node_name == ended)
        drop_target_state();
}

void ControllerSession::drop_target_state()
{
    lockon_.reset();
    orient_start_ms_.reset();
    orient_stable_ = 0;
    feedback_node_id_ = 0;
    last_target_info_.reset();
    current_target_room_.reset();
    active_target_id_ = 0;
    current_plan_.reset();
    plan_spline_valid_ = false;
}

// What a lasting Orient's producer says about the thing it faces, read under the names its contract gives.
std::optional<rc::LastingInput> ControllerSession::read_lasting_input(const ControllerTargetInfo &target) const
{
    const auto &c = target_contract_;
    const std::uint64_t id = c.feedback_node_id != 0 ? c.feedback_node_id : target.parent_node_id;
    if (not graph_ or id == 0) return std::nullopt;
    const auto node = graph_->get_node(id);
    if (not node.has_value()) return std::nullopt;
    const auto &attrs = node->attrs();
    const auto state = attrs.find(c.err_vec_attr), stamp = attrs.find(c.scalar_attr), valid = attrs.find(c.valid_attr);
    if (state == attrs.end() or stamp == attrs.end() or valid == attrs.end()) return std::nullopt;
    const auto *xs = std::get_if<std::vector<float>>(&state->second.value());
    const auto *t = std::get_if<std::uint64_t>(&stamp->second.value());
    const auto p = rc::affordance::detail::attr_scalar(valid->second);
    if (xs == nullptr or t == nullptr or not p.has_value()) return std::nullopt;
    return rc::LastingInput{.state = *xs, .stamp_ms = *t, .valid = *p};
}

std::optional<ControllerPlanningStep> ControllerSession::build_planning_step(std::uint64_t timestamp_ms,
                                                                             ControllerWorldModel &world_model,
                                                                             ControllerObstacleTracker &obstacle_tracker,
                                                                             rc::AffordanceManager &affordance_manager,
                                                                             rc::TrajectoryController &path_controller,
                                                                             ControllerMotionCommander &motion_commander,
                                                                             ControllerDisplay &display)
{
    lasting_goal_.reset();   // a per-cycle reading: only the lasting branch below may set it
    const auto robot_pose = world_model.read_robot_pose_in_room(timestamp_ms, obstacle_tracker.last_lidar_timestamp_ms());
    if (robot_pose.has_value()) { live_esdf_src_ = &path_controller; live_esdf_pose_ = *robot_pose; }   // see make_route_optimizer_config
    if (!robot_pose.has_value())
    {
        qInfo() << "Controller waiting for robot pose in room frame";
        note_why(rc::why::Cause::NoPose, std::format("no robot pose in room '{}' (the room<-robot RT is missing or stale)",
                                                     world_model.graph_state().room_name));
        update_display(std::nullopt,
                       display,
                       obstacle_tracker.display_obstacle_polygons(),
                       obstacle_tracker.temporary_obstacle_rfe_points(),
                       params_ ? params_->max_lidar_draw_points : 0);
        stop(path_controller, motion_commander);
        note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                      std::format("no planning step (line {})", 327));
        return std::nullopt;
    }

    // Control-law pose: `robot_pose` above is scan-aligned for obstacle queries; resolve the latest RT
    // pose separately for tracker feedback (falls back to scan-aligned when absent).
    tracker_pose_.reset();
    tracker_pose_lead_m_ = 0.f;
    if (params_ == nullptr or params_->tracker_uses_latest_pose)
        if (const auto fresh = world_model.read_robot_pose_latest(timestamp_ms); fresh.has_value())
        {
            tracker_pose_ = *fresh;
            tracker_pose_lead_m_ = (fresh->pos - robot_pose->pos).norm();
        }

    update_base_speed(*robot_pose, timestamp_ms);   // base speed for the contract stillness gate
    overlay_now_ms_ = timestamp_ms;                 // overlay dead-reckoning target + base time
    overlay_lidar_ts_ms_ = obstacle_tracker.last_lidar_timestamp_ms();
    update_overlay_extrapolation(world_model, *robot_pose, timestamp_ms, obstacle_tracker.rt_block_lead_ms(),
                                 obstacle_tracker.rt_twist_fix_dt_ms(), obstacle_tracker);

    // ── THE VELOCITY PANEL MUST SHOW WHOEVER IS DRIVING, NOT ONLY US ─────────────────────────────
    // The trace is fed from our motion commander's output loop, so it went blank the moment anything
    // else commanded the base — a joystick with this controller halted being the obvious case, and the
    // one that prompted this. robot_ref_* in the shared graph is the agreed channel for exactly that.
    // Placed HERE rather than in update_overlay_extrapolation, which returns early when there is no
    // fresh lidar stamp and so is not called every cycle — a diagnostic that reports intermittently is
    // worse than one that reports not at all, because the gaps read as the robot having stopped.
    feed_external_velocity_trace(world_model, display, timestamp_ms);

    ControllerPlanningStep step;
    step.robot_pose = *robot_pose;
    step.plan_origin = robot_pose->pos;

    // ── IS THE WORLD THE PLANNER PLANS AGAINST ACTUALLY THERE? ───────────────────────────────────
    // ★★★WITH retina DOWN, residual_concept's occupancy grid is the ONLY channel that can put a real
    // obstacle in front of A*. `n_obst` and `n_temp` are 0 in every row of proximity_obstacles.csv, so
    // every tracked-obstacle column in every other diagnostic is describing an empty set — and nothing
    // recorded the one number that decides whether a collision is a PLANNING failure or a TRACKING one:
    // how many cells residual is publishing, and how far the nearest is. The controller even builds a
    // `grid_cells=` report string that it never prints.
    // ★A TIME SERIES ON PURPOSE. The documented failure of this channel is not "the obstacle was never
    // there", it is "the obstacle was there and then got RELEASED" — a grazing beam erasing a surface, a
    // decay un-latching a cell — after which the planner routes through what it has forgotten. A count
    // sampled once cannot tell those apart; a count over time shows the moment it blinks out.
    // Pure diagnostic: it reads what set_world was already handed and writes a row. It decides nothing.
    log_residual_world(timestamp_ms, obstacle_tracker, *robot_pose);

    // Fit the drawn cloud to the room polygon to diagnose yaw error vs omega (lag, fixed offset, or shear).
    log_cloud_wall_fit(timestamp_ms, obstacle_tracker, *robot_pose);
    // The rate the row shows. Fed from the tracker, which counts it where a scan is ACCEPTED — see
    // ControllerObstacleTracker::lidar_processed_hz(). ★It bounds the display lag too: the overlay is
    // registered at the newest scan's stamp, so 20 Hz is at most 50 ms of it and 10 Hz at most 100 ms.
    display.set_lidar_rate_hz(obstacle_tracker.lidar_processed_hz());

    // ── IS THE DRAWN CLOUD ANCHORED TO THE POSE THE ICON IS DRAWN AT? ────────────────────────────
    // ★THE ONE QUESTION LEFT, AFTER EVERYTHING ELSE WAS ELIMINATED. The cloud in the room buffer is
    // already in ROOM coordinates, so it cannot swing from a stale pose at DRAW time — absolute points
    // do not move. The registration query is Interpolated and SLERPs at the scan's own stamp. And the
    // localiser is sound. What remains is the PAIRING: the viewer draws read_last() from the buffer
    // while the icon is drawn from a pose read separately, and both are only pinned to proc_ts "by
    // construction" — which is an assumption, not a measurement, and this is the measurement.
    // dyaw_deg is the constant-plus-variation to read: a fixed offset is expected (a room YAW against
    // the display's theta convention); dyaw that GROWS with |omega| and returns to its baseline when
    // rotation stops is the cloud swinging off and snapping back, expressed as a number.
    // implied_deg is the same thing predicted from the timestamp gap alone — if dyaw tracks it, the
    // pairing is off by exactly that many milliseconds and nothing subtler is going on.
    if (timestamp_ms >= overlay_pairing_last_ms_ + 100)
    {
        overlay_pairing_last_ms_ = timestamp_ms;
        if (not overlay_pairing_csv_open_)
        {
            overlay_pairing_csv_.open("overlay_pairing.csv", std::ios::out | std::ios::trunc);
            overlay_pairing_csv_.imbue(std::locale::classic());   // decimal POINT (CLAUDE.md)
            overlay_pairing_csv_open_ = true;
            if (overlay_pairing_csv_.is_open())
                overlay_pairing_csv_
                    << "# Is the DRAWN cloud anchored to the pose the ICON is drawn at?\n"
                       "# cloud_ts   = scan stamp of the cloud sitting in the room buffer (what is drawn)\n"
                       "# pose_ts    = stamp the icon's pose was pinned to (last_lidar_timestamp_ms)\n"
                       "# dt_ms      = pose_ts - cloud_ts. Nonzero = the two are different instants.\n"
                       "# cloud_yaw  = room<-robot yaw the cloud was PLACED with (mount divided out)\n"
                       "# icon_yaw   = the pose the icon/plan are drawn with\n"
                       "# dyaw_deg   = icon_yaw - cloud_yaw. ★A CONSTANT OFFSET IS EXPECTED (yaw vs the\n"
                       "#   display's theta convention). Read the VARIATION with omega, not the value.\n"
                       "# implied_deg = dt_ms * omega, the disagreement the timestamp gap alone predicts.\n"
                       "#   dyaw tracking implied ⇒ a pure pairing lag; dyaw exceeding it ⇒ something else.\n"
                       "# raw_lidar_ts = the scan that JUST ARRIVED (= the registered one, unless a\n"
                       "#   frame was dropped or deduped since the one-frame hold was removed).\n"
                       "# newest_rt_ts  = newest room<-robot RT block at that instant.\n"
                       "# raw_minus_rt  = raw_lidar_ts - newest_rt_ts. POSITIVE is expected and is the\n"
                       "#   whole point: the pose is DERIVED from a scan, so the freshest scan must lead\n"
                       "#   the freshest pose by at least room_concept's processing time. That lead is\n"
                       "#   what the extrapolating RT query walks the pose across; the one-frame hold used to wait\n"
                       "#   it out instead, at ~48 ms of reaction latency.\n"
                       "t_ms,cloud_ts,pose_ts,dt_ms,omega,cloud_yaw,icon_yaw,dyaw_deg,implied_deg,"
                       "raw_lidar_ts,newest_rt_ts,raw_minus_rt\n";
        }
        if (overlay_pairing_csv_.is_open() and obstacle_tracker.last_cloud_yaw().has_value()
            and obstacle_tracker.last_cloud_ts().has_value())
        {
            const auto cloud_ts = *obstacle_tracker.last_cloud_ts();
            const auto pose_ts = obstacle_tracker.last_lidar_timestamp_ms().value_or(cloud_ts);
            const auto dt_ms = static_cast<std::int64_t>(pose_ts) - static_cast<std::int64_t>(cloud_ts);
            const float icon_yaw = static_cast<float>(robot_pose->theta);
            const float d = std::atan2(std::sin(icon_yaw - *obstacle_tracker.last_cloud_yaw()),
                                       std::cos(icon_yaw - *obstacle_tracker.last_cloud_yaw()));
            const auto raw_ts = obstacle_tracker.newest_raw_lidar_ts().value_or(0);
            const auto rt_ts  = obstacle_tracker.rt_block_newest_ts().value_or(0);
            overlay_pairing_csv_ << std::format(
                "{},{},{},{},{:.4f},{:.4f},{:.4f},{:.3f},{:.3f},{},{},{}\n",
                timestamp_ms, cloud_ts, pose_ts, dt_ms, room_vel_.omega,
                *obstacle_tracker.last_cloud_yaw(), icon_yaw,
                d * 180.f / static_cast<float>(M_PI),
                static_cast<float>(dt_ms) / 1000.f * room_vel_.omega * 180.f / static_cast<float>(M_PI),
                raw_ts, rt_ts,
                (raw_ts != 0 and rt_ts != 0)
                    ? static_cast<std::int64_t>(raw_ts) - static_cast<std::int64_t>(rt_ts) : 0);
            overlay_pairing_csv_.flush();
        }
    }

    if (manual_target_room_.has_value())
    {
        step.target.node_name = "mouse_target";
        step.target.room_pos = *manual_target_room_;
        current_target_room_ = step.target.room_pos;
        affordance_manager.clear_current();
        const bool use_snapped_manual_origin = manual_target_dirty_ && manual_target_origin_room_.has_value();
        if (use_snapped_manual_origin)
            step.plan_origin = *manual_target_origin_room_;
        step.target_changed = manual_target_dirty_ || !current_plan_.has_value();
        manual_target_dirty_ = false;
        last_target_info_.reset();
        active_target_id_ = 0;
        target_wait_logged_ = false;
        return step;
    }

    // The mission no longer supplies per-waypoint targets: it IS the route, driven in arc-length
    // coordinates by the RouteFollower in ensure_current_plan. Nothing to select here — but a running
    // mission still owns the base, so the affordance planner must not be consulted.
    if (mission_.running())
    {
        affordance_manager.clear_current();
        active_target_id_ = 0;
        target_wait_logged_ = false;
        step.target.node_name = "mission:" + mission_.selected_name();
        step.target.room_pos = robot_pose->pos;
        step.target_changed = false;
        last_target_info_ = step.target;
        return step;
    }

    // Post-affordance dwell: hold still BEFORE read_target_in_room so the selector does not claim the next
    // affordance while dwelling. Clock floor plus bounded wait for confirming mask hits when dwell_wants_mask_.
    const int hits_wanted = params_ ? params_->affordance_dwell_mask_hits : 0;
    // Decided when the dwell was armed, from the finished affordance's CONTRACT — not from whether an
    // object happens to be named, which was true of every affordance and so made this wait universal.
    const bool wants_mask = hits_wanted > 0 and dwell_wants_mask_ and not dwell_object_.empty();
    if (affordance_dwell_until_ms_ != 0 and timestamp_ms < affordance_dwell_deadline_ms_)
        count_dwell_mask_hits();
    const bool acquisition_done = not wants_mask or dwell_mask_hits_ >= hits_wanted;
    const bool dwelling = affordance_dwell_until_ms_ != 0
                      and timestamp_ms < affordance_dwell_deadline_ms_
                      and (timestamp_ms < affordance_dwell_until_ms_ or not acquisition_done);
    if (not dwelling and affordance_dwell_until_ms_ != 0)
    {
        // Report the OUTCOME on the way out, because "held 3 s and saw it 5 times" and "held 12 s and
        // never saw it" are the two different things this wait exists to tell apart.
        if (wants_mask)
            std::println("[affordance] dwell over: '{}' mask seen {}/{} times{}",
                         dwell_object_, dwell_mask_hits_, hits_wanted,
                         acquisition_done ? "" : " — GAVE UP (bounded wait elapsed)");
        affordance_dwell_until_ms_ = 0;
        affordance_dwell_deadline_ms_ = 0;
    }
    if (dwelling)
    {
        if (not dwell_logged_)
        {
            dwell_logged_ = true;
            std::println("[affordance] DWELL after '{}' — holding still for {:.1f} s{} (masks arrive at "
                         "camera rate, not at arrival).",
                         dwell_object_.empty() ? std::string("—") : dwell_object_,
                         static_cast<double>(affordance_dwell_until_ms_ - timestamp_ms) / 1000.0,
                         wants_mask ? std::format(" and until its mask returns {}x", hits_wanted)
                                    : std::string{});
        }
        // Periodic heartbeat while waiting for confirming masks (every 2 s).
        if (wants_mask and timestamp_ms - dwell_last_log_ms_ >= 2000)
        {
            dwell_last_log_ms_ = timestamp_ms;
            std::println("[affordance] dwell waiting: {}/{} confirming looks of '{}' "
                         "(predicate '{}' on node {}), {:.1f} s of bound left",
                         dwell_mask_hits_, hits_wanted,
                         dwell_object_.empty() ? std::string("—") : dwell_object_,
                         dwell_goal_.empty() ? std::string("—") : dwell_goal_.front().attr,
                         dwell_feedback_node_,
                         static_cast<double>(affordance_dwell_deadline_ms_ - timestamp_ms) / 1000.0);
        }
        update_display(robot_pose,
                       display,
                       obstacle_tracker.display_obstacle_polygons(),
                       obstacle_tracker.temporary_obstacle_rfe_points(),
                       params_ ? params_->max_lidar_draw_points : 0);
        // THE PANEL HAS TO KEEP TICKING THROUGH THE DWELL. Everything that publishes the affordance
        // view lives past this early return, so without republishing here the window would freeze on
        // the last cycle before the dwell — showing a countdown that never counts and a highlight
        // aimed at whatever was live before. A viewer that stops updating during the ONE interval it
        // exists to cover is worse than no viewer, because it looks like it is still reporting.
        attention_object_ = dwell_object_;
        // The finished affordance's standpoint is where the robot is STANDING right now — which is
        // exactly what makes the dwell readable: the marker is underfoot, not ahead.
        attention_standpoint_ = current_standpoint();
        affordance_view_.active = false;              // it FINISHED; the dwell is not execution
        affordance_view_.dwell_left_s = dwell_left_s(timestamp_ms);
        affordance_view_.dwell_mask_hits = dwell_mask_hits_;
        affordance_view_.dwell_mask_needed = wants_mask ? hits_wanted : 0;
        affordance_view_.suppressed = suppressed_affordance_;
        display.set_affordance_execution(affordance_view_);
        note_why(rc::why::Cause::Dwell,
                 std::format("after '{}': {:.1f} s of dwell left{}", dwell_object_.empty() ? std::string("—") : dwell_object_,
                             double(dwell_left_s(timestamp_ms)),
                             wants_mask ? std::format(", mask seen {}/{}", dwell_mask_hits_, hits_wanted) : std::string{}));
        stop(path_controller, motion_commander);
        note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                      std::format("no planning step (line {})", 505));
        return std::nullopt;
    }
    dwell_logged_ = false;

    // Report any flagged hand-back on its named node before selection can move the claim on.
    report_flagged_unreachable(affordance_manager);


    // Door passage / approach order start: release any current claim and drop lock-on/orient state so a
    // previous lock-on cannot complete against the newly claimed affordance.
    const bool door_started = door_passage_.take_just_started();
    const bool approach_started = approach_order_.take_just_started();   // evaluated whatever door_started is
    if (door_started or approach_started)
    {
        if (door_started)
            std::println("[door-passage] {} — releasing the current claim; selection now restricted", door_passage_.status());
        else
            std::println("{} — releasing the current claim; selection now restricted", approach_order_.view().last_event);
        affordance_manager.release_execution_claim(graph_);
        drop_target_state();
    }
    // A later door step came on offer while the current one was executing: drop it NOW — claim, lock-on, orient —
    // so the next step is selected this very cycle instead of after the current step's own (stricter) completion.
    if (door_passage_.take_preempted())
    {
        std::println("[door-passage] {} — current step pre-empted, claim released", door_passage_.status());
        affordance_manager.release_execution_claim(graph_);
        drop_target_state();
    }
    // Route mode still claims `cross` on the through-leg so door_concept maintains its passage anchor and crossing
    // history; the consumer ends its own claim when the passage leaves Step::Cross.
    {
        std::uint64_t want = 0;
        const bool crossing = door_passage_.view().step == rc::DoorPassage::Step::Cross;
        if (crossing and door_route_leg_.has_value() and door_route_leg_->through and door_route_leg_->cross.has_value())
            if (const auto n = graph_->get_node_info("aff_" + door_route_leg_->door + "_cross"); n.has_value()) want = n->id();
        if (want != 0)
        {
            const int epoch = rc::AffordanceManager::producer_epoch(graph_, want).value_or(0);
            const auto &c = *door_route_leg_->cross;
            if (epoch != 0) affordance_manager.publish_executing(graph_, want, epoch, c.x(), c.y(), door_route_leg_->cross_yaw);
            else affordance_manager.note_claim(graph_, want, 0);
            door_route_cross_claim_ = want;
        }
        else if (door_route_cross_claim_ != 0)
        {
            // complete_claim refuses a node whose flags no longer read Executing (a held node is frozen by its producer);
            // the edge is ours either way, so it comes off — that, not the flags, is what ends the producer's hold.
            if (not affordance_manager.complete_claim(graph_, door_route_cross_claim_,
                                                      door_passage_.view().failed ? rc::affordance::Outcome::Unreachable
                                                                                  : rc::affordance::Outcome::Satisfied))
                affordance_manager.clear_executing(graph_, door_route_cross_claim_);
            door_route_cross_claim_ = 0;
        }
    }
    // Chained close: publish claim on `close` at the robot's current pose while driving to the next goal;
    // end the claim when the step finishes.
    {
        std::uint64_t want = 0;
        if (not dp_chain_close_.empty() and robot_pose.has_value())
            if (const auto n = graph_->get_node_info(dp_chain_close_); n.has_value()) want = n->id();
        if (want != 0)
        {
            const int epoch = rc::AffordanceManager::producer_epoch(graph_, want).value_or(0);
            if (epoch != 0) affordance_manager.publish_executing(graph_, want, epoch, robot_pose->pos.x(), robot_pose->pos.y(), robot_pose->theta);
            else affordance_manager.note_claim(graph_, want, 0);
            chain_close_claim_ = want;
        }
        else if (chain_close_claim_ != 0)
        {
            affordance_manager.complete_claim(graph_, chain_close_claim_,
                                              door_passage_.view().failed ? rc::affordance::Outcome::Unreachable
                                                                          : rc::affordance::Outcome::Satisfied);
            chain_close_claim_ = 0;
        }
    }
    // ── DOOR ROUTE (route mode): the passage's route owns the base, as a running mission's route does — nothing to select.
    if (door_route_leg_.has_value())
    {
        affordance_manager.clear_current();
        active_target_id_ = 0;
        target_wait_logged_ = false;
        step.target.node_name = "door-route:" + door_route_leg_->door;
        step.target.room_pos = door_route_active_ and door_route_.valid()
                                   ? door_route_.spline().position_at(door_route_.length()) : robot_pose->pos;
        step.target_changed = false;
        last_target_info_ = step.target;
        current_target_room_ = step.target.room_pos;
        return step;
    }
    // One order at a time (starting either stops the other, specificworker.cpp); the door's has the base if both name one.
    if (not door_required_.empty()) affordance_manager.set_required_name(door_required_);
    else affordance_manager.set_required_name(approach_required_, approach_option_);
    // Room scope for `explore <room>`: release any standing claim on entering a new scope so out-of-scope
    // claims do not stay Executing; same-room renames update the scope name without releasing.
    rc::ScopeCycle sc{.explore_room = explore_room_, .manager_scope = affordance_manager.room_scope(),
                      .pending_rename = std::move(pending_explore_rename_)};
    pending_explore_rename_.clear();
    const rc::ScopeOutcome so = rc::scope_cycle(sc, command_explore_, door_required_);
    explore_room_ = sc.explore_room;
    if (const std::string &scope = so.scope; so.changed)
    {
        if (so.release)
        {
            std::println("[controller] explore '{}': the contest is confined to its affordances — releasing the current claim",
                         scope);
            affordance_manager.release_execution_claim(graph_);
            drop_target_state();
        }
    }
    // Reconcile ALWAYS: a same-room rename changes the scope name without `changed` (and without a release).
    if (affordance_manager.room_scope() != so.manager_scope) affordance_manager.set_room_scope(so.manager_scope);
    // Command mode only selects for an active order (door passage, approach, or explore); it does not forage.
    const bool command_without_order = mission_.mode() == rc::DriveMode::Command
                                   and door_required_.empty() and approach_required_.empty() and not command_explore_;
    auto target = rc::uses_mission(mission_.mode()) or mission_.mode() == rc::DriveMode::Target
                            or command_without_order
                            ? std::nullopt
                            : world_model.read_target_in_room(timestamp_ms);
    // Keep clearing_target_ past the room switch while clearing on the latched anchor so the new room's door is not claimed.
    if (not door_passage_.clearing() and target.has_value() and target->from_affordance and target->node_name.ends_with("_cross"))
        clearing_target_ = *target;
    if (door_passage_.clearing() and clearing_target_.has_value())
        target = clearing_target_;
    // Read straight after the selection that produced it — it is a per-call report, and any later read
    // would be describing a different cycle's contest.
    // The planner grid's identity, stamped before selection reads it: a verdict this side reached
    // from the map is remembered against that map, and lapses when it is rebuilt differently.
    affordance_manager.set_map_identity(grid_planner_.world_hash());
    suppressed_affordance_ = affordance_manager.suppressed_name();
    if (!target.has_value())
    {
        // Log idle transitions per DriveMode so switching modes announces waiting for a target.
        if (target_wait_logged_mode_ != mission_.mode())
        {
            target_wait_logged_mode_ = mission_.mode();
            if (mission_.mode() == rc::DriveMode::Target)
                std::println("[controller] IDLE in Target mode — no point has been clicked. "
                             "(Finishing an affordance clears the previous one.) Click to drive.");
            else
                std::println("[controller] IDLE in {} mode — waiting for a target.",
                             rc::to_string(mission_.mode()));
        }
        current_plan_.reset();
        plan_spline_valid_ = false;   // the fitted curve belongs to the plan being dropped
        last_target_info_.reset();
        active_target_id_ = 0;
        current_target_room_.reset();
        affordance_manager.clear_current();
        // ★PUBLISH THE IDLE STATE. This branch returned without touching the affordance view, so the
        // panel kept the LAST thing it was told — the final cycle of the dwell — and went on claiming
        // "DWELL 0.0 s, holding still until the acquisition is confirmed" while the robot was in fact
        // idle with nothing eligible to do. A window that freezes on its last frame does not merely
        // stop informing you, it actively misreports, and it misreports the state you most need to
        // recognise: stuck.
        affordance_view_.active = false;
        affordance_view_.dwell_left_s = 0.f;
        affordance_view_.dwell_mask_needed = 0;
        affordance_view_.suppressed = suppressed_affordance_;
        affordance_view_.phase = "idle — no eligible affordance";
        display.set_affordance_execution(affordance_view_);
        attention_object_.clear();
        attention_standpoint_.reset();
        update_display(robot_pose,
                       display,
                       obstacle_tracker.display_obstacle_polygons(),
                       obstacle_tracker.temporary_obstacle_rfe_points(),
                       params_ ? params_->max_lidar_draw_points : 0);
        {
            // ── WHY: nothing to drive to — and WHICH of the three reasons, with the contest's candidates.
            std::string d;
            if (mission_.mode() == rc::DriveMode::Target)
                d = "Target mode: no point has been clicked";
            else if (command_without_order)
                d = "Command mode with no order standing (it takes orders; it does not forage)";
            else if (rc::uses_mission(mission_.mode()))
                d = std::format("{} mode: no mission running", rc::to_string(mission_.mode()));
            else
            {
                d = not door_required_.empty() ? std::format("selector restricted to '{}': nothing eligible", door_required_)
                                               : std::string("selector: nothing eligible");
                const auto &cs = affordance_manager.last_candidates();
                if (cs.empty()) d += " — no affordance on offer";
                else
                {
                    d += " — candidates:";
                    constexpr std::size_t kShown = 6;   // display only: the rest are counted, not listed
                    for (std::size_t i = 0; i < cs.size() and i < kShown; ++i)
                        d += std::format(" '{}'({}{})", cs[i].node_name, cs[i].state, cs[i].eligible ? "" : ", ineligible");
                    if (cs.size() > kShown) d += std::format(" +{} more", cs.size() - kShown);
                }
                if (not suppressed_affordance_.empty()) d += std::format("; suppressed '{}'", suppressed_affordance_);
            }
            note_why(rc::why::Cause::NoTarget, std::move(d));
        }
        stop(path_controller, motion_commander);
        note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                      std::format("no planning step (line {})", 592));
        return std::nullopt;
    }

    target_wait_logged_ = false;

    // ★Record the selection outcome BEFORE any early return below can skip it.
    // Every cycle, unthrottled: an offer that exists for one cycle must still be heard.
    note_selection_protocol(timestamp_ms, affordance_manager);
    log_selection_json(timestamp_ms, affordance_manager,
                       std::optional<Eigen::Vector2f>{robot_pose->pos.head<2>().cast<float>()},
                       target.has_value() ? "selected" : "no-target");

    // Release any lingering execution claim when neither target nor plan exists (idempotent).
    if (not target.has_value() and not current_plan_.has_value() and graph_)
        if (affordance_manager.release_execution_claim(graph_))
        {
            std::println("[affordance] no target and no plan — releasing the execution claim so the "
                         "producer can offer again (it should not have to wait out a lease).");
            std::fflush(stdout);
        }

    // Commit the planning step: claim the final (post-repair) target pose on the wire, detect target change,
    // and record it. Idempotent because publish_executing compares before writing.
    const auto commit_step = [&]() -> ControllerPlanningStep
    {
        if (step.target.from_affordance and step.target.node_id != 0 and graph_)
        {
            const int claimed_epoch = approach_commit_.has_value()
                                    ? approach_commit_->epoch
                                    : rc::AffordanceManager::producer_epoch(graph_, step.target.node_id).value_or(0);
            // epoch 0 = a pre-rollout producer. We still drive; we just cannot name a proposal, and saying
            // nothing is honest where saying "epoch 0" would look like a real claim to a rebuilt peer.
            // The episodic journal is told either way: it is still a claim the robot is driving (note_claim).
            if (claimed_epoch != 0)
                affordance_manager.publish_executing(graph_, step.target.node_id, claimed_epoch,
                                                     step.target.room_pos.x(), step.target.room_pos.y(),
                                                     step.target.yaw_rad);
            else
                affordance_manager.note_claim(graph_, step.target.node_id, 0);
        }
        step.target_changed = !last_target_info_.has_value()
                           || !ControllerWorldModel::same_target_instance(*last_target_info_, step.target);
        if (step.target.from_affordance and step.target_changed)
            note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                          std::format("planning step built for '{}'", step.target.node_name));
        last_target_info_ = step.target;
        active_target_id_ = target->node_id;
        target_is_new_ = step.target_changed;   // consumed by the goal_reached branch, see target_is_new_
        return step;
    };

    // ── Anchored cross skips room-frame standpoint checks ─────────────────────────────────────────
    // An anchored `_cross` drives on the robot-frame interaction anchor (step_anchor_cross), not a
    // room-frame standpoint; pass it through so room-frame repair and reachability checks do not reject it.
    {
        const bool is_cross = target->from_affordance and target->node_name.ends_with("_cross");
        // Include stale anchors (wait path in update_cross_anchor) so room-frame checks do not hand back early.
        const bool anchored = is_cross and (read_cross_anchor(target->node_id, target->node_name, /*accept_stale=*/true).has_value());
        if (not is_cross) anchor_hoist_logged_ = false;
        else if (anchored != anchor_hoist_logged_)
        {
            anchor_hoist_logged_ = anchored;
            std::println("[anchor] cross: '{}' {}", target->node_name,
                         anchored ? "names an anchor — room-frame standpoint repair and reachability checks skipped"
                                  : "names no anchor — room-frame standpoint checks apply");
        }
        if (anchored)
        {
            step.target = *target;
            last_raw_target_pos_ = target->room_pos;
            hold_approach_commitment(step, timestamp_ms);
            resolve_target_contract(step.target);
            current_target_room_ = step.target.room_pos;
            return commit_step();
        }
    }

    // ── Lasting Orient (lasting_goal.h): no standpoint to judge or repair ────────────────────────
    // Working target is the robot's current position and live yaw toward the tracked target; the claim
    // keeps the constant offered pose so the moving yaw does not rewrite the edge every cycle.
    // A blocked turn holds heading and keeps the claim until the target moves into a clear turn.
    if (const auto node = target->from_affordance and graph_ ? graph_->get_node(target->node_id) : std::nullopt;
        node.has_value() and graph_->get_attrib_by_name<aff_lasting_att>(*node).value_or(false))
    {
        resolve_target_contract(*target);
        if (target_contract_.policy == rc::affordance::Policy::Orient)
        {
            const ControllerRobotPose &pose = tracker_pose_.has_value() ? *tracker_pose_ : step.robot_pose;
            const float yaw_now = rc::policy::to_policy_pose(pose).yaw;
            const float delay_s = policy_period_s_ + (params_ ? std::max(0.f, params_->policy_command_latency_s) : 0.f);
            rc::LastingGoal goal = rc::lasting_goal(read_lasting_input(*target), pose.pos, yaw_now, timestamp_ms, delay_s,
                                                    approach_body_.circumscribed_radius());
            const bool blocked = goal.verdict == rc::LastingGoal::Verdict::Turn and grid_planner_.has_world()
                             and grid_planner_.why_cannot_sweep(pose.pos, yaw_now, goal.yaw).blocked;
            if (blocked) goal = {.verdict = rc::LastingGoal::Verdict::Hold, .yaw = yaw_now};
            if (blocked != lasting_blocked_)
            {
                lasting_blocked_ = blocked;
                std::println("[controller] '{}': {}", target->node_name,
                             blocked ? "the body cannot sweep that turn here — holding the heading, the claim stays"
                                     : "the turn fits again");
            }
            lasting_goal_ = goal;
            approach_commit_.reset();
            if (const int epoch = rc::AffordanceManager::producer_epoch(graph_, target->node_id).value_or(0); epoch != 0)
                affordance_manager.publish_executing(graph_, target->node_id, epoch, target->room_pos.x(), target->room_pos.y(),
                                                     target->yaw_rad);
            else
                affordance_manager.note_claim(graph_, target->node_id, 0);
            // the SAME target for as long as the offer is the same: its heading changing is what it is for
            step.target_changed = not last_target_info_.has_value() or last_target_info_->node_id != target->node_id
                               or last_target_info_->epoch != target->epoch;
            step.target = *target;
            step.target.room_pos = pose.pos;
            step.target.yaw_rad = goal.yaw;
            last_raw_target_pos_ = pose.pos;
            last_target_info_ = step.target;
            active_target_id_ = target->node_id;
            current_target_room_ = step.target.room_pos;
            target_is_new_ = step.target_changed;
            return step;
        }
    }

    // ── A SPOT WE ALREADY FAILED AT, RECOGNISED BEFORE DRIVING TO IT AGAIN ───────────────────────
    // The producer does not know the approach failed — nothing tells it — so it re-publishes the same
    // standpoint as soon as the suppression lapses, and without this we would re-learn it the expensive
    // way every time: drive over, wedge three times, abandon, repeat. Matched on the RAW published pose,
    // because that is what the producer will send again; the repaired pose is ours, not theirs.
    if (target->from_affordance)
        if (const auto *spot = known_useless_spot(target->room_pos, timestamp_ms); spot != nullptr)
        {
            // Rate-limited: the producer re-offers continuously, and one line per cycle would bury the run.
            if (timestamp_ms - last_useless_log_ms_ >= 5000)
            {
                last_useless_log_ms_ = timestamp_ms;
                std::println("[controller] '{}' is offering ({:.2f},{:.2f}) again — the robot already failed "
                             "to reach that spot {}x. Skipping it without driving there.",
                             target->node_name, target->room_pos.x(), target->room_pos.y(), spot->hits);
            }
            // Report Unreachable on the wire once per (cell, pose, map) so the producer can pick another cell
            // instead of waiting on a silent skip for kUselessSpotMemoryMs (120 s).
            affordance_manager.note_map_verdict(target->room_pos, robot_pose->pos.head<2>().cast<float>());
            note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                          "-> Unreachable: no route from here to that pose");
            affordance_manager.mark_reached(graph_, rc::affordance::Outcome::Unreachable);
            audit_standpoint("fact-unreachable", timestamp_ms, target->room_pos, target->room_pos,
                             robot_pose->pos.head<2>().cast<float>(), "known-useless",
                             std::format("failed here {}x before", spot->hits), -1, -1, 0);
            current_plan_.reset();
            plan_spline_valid_ = false;
            note_why(rc::why::Cause::TargetRejected,
                     std::format("'{}' at ({:.2f},{:.2f}): failed from here {}x before — reported Unreachable", target->node_name,
                                 target->room_pos.x(), target->room_pos.y(), spot->hits));
            stop(path_controller, motion_commander);
            update_display(robot_pose, display, obstacle_tracker.display_obstacle_polygons(),
                           obstacle_tracker.temporary_obstacle_rfe_points(),
                           params_ ? params_->max_lidar_draw_points : 0);
            return std::nullopt;   // next cycle the selector picks something else
        }

    step.target = *target;
    // Remembered for the rejection path: what the PRODUCER published, before our repair moves it.
    last_raw_target_pos_ = target->room_pos;
    // ★HOLD THE STANDPOINT WE COMMITTED TO. Runs HERE — on the raw published pose, before the
    // reachability repair, the boxed-in search and the close-in re-check — so those still act on
    // whatever we are actually driving to. See ApproachCommitment in the header for the measurement.
    hold_approach_commitment(step, timestamp_ms);
    // Anchor-fused standpoint for approaches whose affordance names a fresh interaction anchor.
    apply_anchor_standpoint(step, *robot_pose);
    // Resolve contract before repair so we know whether a terminal rotation is required; active_contract_
    // stays resolved at arrival for the servo executor.
    resolve_target_contract(step.target);

    // Target repair uses grid_planner_'s own footprint predicate so "repaired" and "plannable" match.
    // Only the navigation target moves; parent_node_id is untouched.
    // After a route failure (recorded on (node_name, raw_pos, robot_pos) in route_failure_memory.h,
    // without world_hash so live obstacle updates do not invalidate it), widen to nearest_reachable.
    const bool routing_failed_here =
        route_failure_.failed_here(step.target.node_name, last_raw_target_pos_.value_or(step.target.room_pos),
                                   step.robot_pose.pos.head<2>().cast<float>(),
                                   /*fallback_engaged=*/unroutable_fix_.has_value());
    // Compute nearest_reachable once and hold it so moving the robot does not shift the target every cycle;
    // revalidate cheaply against the live grid each cycle and re-solve only if the held pose becomes invalid.
    if (not routing_failed_here) unroutable_fix_.reset();
    else
    {
        if (unroutable_fix_.has_value() and not fix_still_good(*unroutable_fix_, step.target))
        {
            std::println("[controller] '{}' — the repaired standpoint ({:.2f},{:.2f}) is no longer "
                         "usable against the current map; re-solving.",
                         step.target.node_name, unroutable_fix_->x(), unroutable_fix_->y());
            unroutable_fix_.reset();
        }
        if (not unroutable_fix_.has_value())
            unroutable_fix_ = grid_planner_.nearest_reachable(step.plan_origin, step.target.room_pos);
    }
    // ── THE STANDPOINT MUST BE SOMEWHERE THE ROBOT CAN TURN, NOT JUST STAND ──────────────────────
    // With GoalFacingYawEnabled the robot performs a terminal rotation IN PLACE here, and that rotation
    // runs with no obstacle check of any kind — the align branch returns ahead of every safety stage.
    // nearest_free only ever asked "does the footprint fit at the facing heading", which is one heading
    // out of the whole arc the body sweeps; for the shadow hull (farthest vertex 0.318 m; ROBOT_GEOMETRY.md) the swept width peaks at its DIAGONAL, so a spot that is fine to stand in can be impossible to turn in. Ask for the stronger
    // property, and prefer the roomiest spot that has it.
    // Falls back to nearest_free rather than failing: a standpoint that is merely reachable still beats
    // no standpoint, and this is a preference for clearance, not a new precondition for servicing an
    // object. When facing yaw is off there is no terminal rotation, so the old question is the right one.
    const bool will_rotate_here = wants_final_facing(step.target);

    // Policy::Orient drives to the published standpoint first, then checks whether the final in-place
    // turn fits (only once orient_at_standpoint holds); if the sweep is blocked, report Infeasible rather
    // than repairing, because an orient has no alternate standpoint.
    const bool orient_in_place = step.target.from_affordance and target_contract_known_
                             and target_contract_.policy == rc::affordance::Policy::Orient;
    // ★THE CONSUMER'S READING OF THE CONTRACT, ON DISK. Whether it knows this is an Orient decides
    // every branch below, and from outside the two failures look identical: a robot that will not
    // turn. Deduplicated by note_protocol, so this is one line per change of reading, not per cycle.
    if (step.target.from_affordance)
        note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
            std::format("reading '{}': contract {}, policy {}", step.target.node_name,
                        target_contract_known_ ? "known" : "NOT KNOWN",
                        target_contract_known_
                            ? (target_contract_.policy == rc::affordance::Policy::Orient  ? "Orient"
                             : target_contract_.policy == rc::affordance::Policy::Servo   ? "Servo"
                                                                                          : "Reach")
                            : "-"));
    if (orient_in_place and grid_planner_.has_world()
        and not orient_at_standpoint(step.target, target_contract_, tracker_pose_.has_value() ? *tracker_pose_ : step.robot_pose,
                                     {.tol_xy = path_controller.goal_threshold()}))
    {
        // still driving to the standpoint: nothing to report yet (the policy's own cost-to-go hands back a place it cannot reach)
    }
    else if (orient_in_place and grid_planner_.has_world())
    {
        const auto robot_xy = step.robot_pose.pos.head<2>().cast<float>();
        // Test only the short-way yaw arc from current forward heading (theta + pi/2) to target yaw, not a full 360 deg.
        const float yaw_now = step.robot_pose.theta + std::numbers::pi_v<float> / 2.f;
        if (const auto blk = grid_planner_.why_cannot_sweep(robot_xy, yaw_now, step.target.yaw_rad); blk.blocked)
        {
            if (timestamp_ms - last_repair_reject_log_ms_ >= 3000)
            {
                last_repair_reject_log_ms_ = timestamp_ms;
                std::println("[controller] '{}' is an orient affordance and the body cannot sweep the turn "
                             "from yaw {:.0f} to {:.0f} deg (the short way) at ({:.2f},{:.2f}), where the robot stands — "
                             "reporting infeasible. Nothing to repair: an orient has no standpoint.",
                             step.target.node_name, yaw_now * 57.2958f, step.target.yaw_rad * 57.2958f,
                             robot_xy.x(), robot_xy.y());
                std::println("[controller]   because: {}/{} headings of the arc blocked by {} cell(s){}; nearest "
                             "at ({:.2f},{:.2f}) = {:.2f} m, bearing {:.0f} deg",
                             blk.headings_blocked, 8, blk.cells_blocked,
                             blk.off_map ? ", footprint leaves the map" : "",
                             blk.nearest_cell.x(), blk.nearest_cell.y(), blk.nearest_m,
                             blk.nearest_bearing_deg);
            }
            // ★THE SHAPE OF THE OBSTRUCTION, NOT JUST ITS EXISTENCE. A refusal the producer must
            // believe and wait on deserves better than a verdict: one stray cell 15 cm from the body
            // centre and a wall across three headings are the same word from outside and call for
            // opposite responses. Recorded on the audit line so it survives the terminal.
            audit_standpoint("fact-orient-cannot-turn", timestamp_ms,
                             last_raw_target_pos_.value_or(step.target.room_pos), robot_xy, robot_xy,
                             "can_sweep_arc",
                             std::format("{}/8 arc headings blocked by {} cell(s){}; nearest {:.2f} m at "
                                         "bearing {:.0f} deg, cell ({:.2f},{:.2f})",
                                         blk.headings_blocked, blk.cells_blocked,
                                         blk.off_map ? ", off-map" : "", blk.nearest_m,
                                         blk.nearest_bearing_deg, blk.nearest_cell.x(),
                                         blk.nearest_cell.y()),
                             -1, -1, 0);
            affordance_manager.note_map_verdict(robot_xy, robot_xy);
            note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                          "-> Infeasible: the body cannot sweep its diagonal where it stands");
            affordance_manager.mark_reached(graph_, rc::affordance::Outcome::Infeasible);
            current_plan_.reset();
            plan_spline_valid_ = false;
            last_repair_applied_m_ = 0.f;
            note_why(rc::why::Cause::TargetRejected,
                     std::format("orient '{}': the body cannot sweep that turn here ({}/8 headings of the arc blocked, nearest {:.2f} m) — reported "
                                 "Infeasible", step.target.node_name, blk.headings_blocked, blk.nearest_m));
            stop(path_controller, motion_commander);
            update_display(robot_pose, display, obstacle_tracker.display_obstacle_polygons(),
                           obstacle_tracker.temporary_obstacle_rfe_points(),
                           params_ ? params_->max_lidar_draw_points : 0);
            note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                          std::format("no planning step (line {})", 822));
            return std::nullopt;
        }
        // Turnable here: there is no standpoint to resolve and no route worth repairing, so the whole
        // block below is skipped rather than run against a pose nothing will drive to.
    }
    else if (step.target.from_affordance and grid_planner_.has_world())
    {
        // Guard on has_world(): pose_free returns false before the grid is rasterised.
        // Room exploration publishes cell centres (producer_cell_size_m, default 0.5 m); resolving within half
        // a cell diagonal stays inside the producer's chosen cell.
        target_is_approach_only_ = false;
        // ── 1. IS IT EVEN IN THE ROOM? ──────────────────────────────────────────────────────────
        // ★THE FIRST QUESTION, BEFORE ANY GEOMETRY. A standpoint outside the room polygon cannot be
        // stood at, cannot be routed to, and cannot be repaired into one that can — every later test
        // would answer "no" for a reason that mis-describes what happened, and the producer would be
        // told "the body does not fit" about a place that is not in its own layout. Rejected with its
        // own word so a run full of these points at the exploration grid's extent, not at the planner.
        if (room_polygon_.size() >= 3 and not rc::corner_visibility::point_in_polygon(step.target.room_pos, room_polygon_)
            and not grid_planner_.inside_room_or_passage(room_polygon_, step.target.room_pos))   // a door passage's corridor is in
        {
            const Eigen::Vector2f cell = step.target.room_pos;
            if (timestamp_ms - last_repair_reject_log_ms_ >= 3000)
            {
                last_repair_reject_log_ms_ = timestamp_ms;
                std::println("[controller] '{}' at ({:.2f},{:.2f}) is OUTSIDE the room polygon — "
                             "reporting outside_room. Not a navigation failure: that cell is not in "
                             "the layout the producer itself published.",
                             step.target.node_name, cell.x(), cell.y());
            }
            audit_standpoint("fact-outside-room", timestamp_ms, last_raw_target_pos_.value_or(cell),
                             cell, step.robot_pose.pos.head<2>().cast<float>(), "room-polygon",
                             "outside the room layout", -1, -1, 0);
            affordance_manager.note_map_verdict(cell, step.robot_pose.pos.head<2>().cast<float>());
            note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                          "-> OutsideRoom: that pose is not inside the producer's own layout");
            affordance_manager.mark_reached(graph_, rc::affordance::Outcome::OutsideRoom);
            current_plan_.reset();
            plan_spline_valid_ = false;
            last_repair_applied_m_ = 0.f;
            note_why(rc::why::Cause::TargetRejected,
                     std::format("'{}' at ({:.2f},{:.2f}) is outside room '{}' — reported OutsideRoom", step.target.node_name,
                                 cell.x(), cell.y(), current_room_name_));
            stop(path_controller, motion_commander);
            update_display(robot_pose, display, obstacle_tracker.display_obstacle_polygons(),
                           obstacle_tracker.temporary_obstacle_rfe_points(),
                           params_ ? params_->max_lidar_draw_points : 0);
            note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                          std::format("no planning step (line {})", 875));
            return std::nullopt;
        }
        const float producer_cell_m = params_ ? params_->producer_cell_size_m : 0.5f;
        const float in_cell_m = 0.5f * std::numbers::sqrt2_v<float> * producer_cell_m;
        std::optional<rc::affordance::Outcome> fact;
        std::string why;
        std::optional<Eigen::Vector2f> in_cell_pose;

        // Object standpoints under the policy are served as published or handed back via standpoint_fit.h
        // (never re-sited, so producer reach bands stay intact); transient live-only hits are left to the
        // close-in approach recheck.
        const auto standpoint_decision = rc::standpoint::decide_standpoint(
            grid_planner_, step.target.room_pos, will_rotate_here, /*policy_on=*/true, target_contract_known_,
            target_contract_.policy == rc::affordance::Policy::Reach, rc::standpoint::Stage::Planning);
        const bool object_standpoint_under_policy = standpoint_decision.action != rc::standpoint::Action::LegacyRepair;
        if (object_standpoint_under_policy)
        {
            resolved_standpoint_.reset();
            if (standpoint_decision.action == rc::standpoint::Action::ServeAsPublished) in_cell_pose = step.target.room_pos;
        }

        // Reuse the held standpoint for this cell (revalidated locally each cycle) so grid flicker does not shift the target.
        const bool same_cell = (step.target.room_pos - resolved_for_cell_).squaredNorm() < 0.05f * 0.05f;
        if (not same_cell) resolved_standpoint_.reset();
        if (resolved_standpoint_.has_value())
        {
            const bool still_good = grid_planner_.pose_free(*resolved_standpoint_, step.target.yaw_rad)
                and (not will_rotate_here or grid_planner_.can_turn_here(*resolved_standpoint_));
            if (still_good) in_cell_pose = resolved_standpoint_;
            else            resolved_standpoint_.reset();
        }
        if (not in_cell_pose.has_value() and will_rotate_here and not object_standpoint_under_policy)
        {
            in_cell_pose = grid_planner_.nearest_rotatable(step.target.room_pos, in_cell_m);
            if (not in_cell_pose.has_value())
                in_cell_pose = grid_planner_.nearest_free(step.target.room_pos, step.target.yaw_rad, in_cell_m);
        }
        else if (not in_cell_pose.has_value() and not object_standpoint_under_policy)
            in_cell_pose = grid_planner_.nearest_free(step.target.room_pos, step.target.yaw_rad, in_cell_m);
        // Enforce the cell-diagonal bound on the result itself (ring search is quantised to the planner grid).
        if (in_cell_pose.has_value()
            and (*in_cell_pose - step.target.room_pos).norm() > in_cell_m)
            in_cell_pose.reset();
        // If the whole cell is occupied, widen to the closest clear pose and audit the displacement.
        if (not in_cell_pose.has_value() and not object_standpoint_under_policy)
        {
            in_cell_pose = will_rotate_here
                             ? grid_planner_.nearest_rotatable(step.target.room_pos)
                             : grid_planner_.nearest_free(step.target.room_pos, step.target.yaw_rad);
            // Throttle deterministic widening rows to 2 Hz or changed pose.
            static std::uint64_t last_widen_ms = 0;
            static Eigen::Vector2f last_widen{std::numeric_limits<float>::infinity(),
                                              std::numeric_limits<float>::infinity()};
            const bool widen_is_news = in_cell_pose.has_value()
                and (timestamp_ms - last_widen_ms >= 500 or (*in_cell_pose - last_widen).squaredNorm() > 1e-4f);
            if (widen_is_news) { last_widen_ms = timestamp_ms; last_widen = *in_cell_pose; }
            if (widen_is_news)
                audit_standpoint("widened", timestamp_ms, last_raw_target_pos_.value_or(step.target.room_pos),
                                 *in_cell_pose, step.robot_pose.pos.head<2>().cast<float>(),
                                 will_rotate_here ? "nearest_rotatable" : "nearest_free",
                                 std::format("whole {:.2f} m cell occupied; closest clear spot is {:.2f} m out",
                                             producer_cell_m, (*in_cell_pose - step.target.room_pos).norm()),
                                 -1, -1, -1);
        }
        if (not in_cell_pose.has_value() and object_standpoint_under_policy)
        { fact = rc::affordance::Outcome::Unreachable;
          why = std::format("occupancy belief: a wall, object or unbelieved residual cell lies under the body in the turn "
                            "it ends with at the published standpoint — object standpoint handed back, not re-sited "
                            "(Task 3c)"); }
        else if (not in_cell_pose.has_value())
        { fact = rc::affordance::Outcome::Infeasible;
          why = std::format("no pose the body fits in anywhere within reach of the {:.2f} m cell",
                            producer_cell_m); }
        // Under the policy, object standpoints are not re-sited toward the robot; no-route is reported at the published pose.
        else if (routing_failed_here and not object_standpoint_under_policy)
        {
            // Drive to the closest reachable pose as an approach-only target (flagged so arrival reports
            // Unreachable rather than Satisfied). If no closer pose exists, report Unreachable immediately.
            if (not unroutable_fix_.has_value())
                unroutable_fix_ = grid_planner_.nearest_reachable(step.plan_origin, step.target.room_pos);
            const float band = path_controller.goal_threshold() + approach_body_.circumscribed_radius();
            const auto robot_xy = step.robot_pose.pos.head<2>().cast<float>();
            if (unroutable_fix_.has_value()
                and (*unroutable_fix_ - robot_xy).norm() > band
                and (*unroutable_fix_ - step.target.room_pos).norm()
                        < (robot_xy - step.target.room_pos).norm())
            {
                audit_standpoint("approach", timestamp_ms, last_raw_target_pos_.value_or(step.target.room_pos),
                                 *unroutable_fix_, robot_xy, "nearest_reachable",
                                 "closest reachable — will report unreachable on arrival", -1, -1, -1);
                step.target.room_pos = *unroutable_fix_;
                target_is_approach_only_ = true;
                in_cell_pose = step.target.room_pos;     // already feasible by construction
            }
            else
            {
                fact = rc::affordance::Outcome::Unreachable;
                why = "no route from here, and no closer pose the robot can reach ["
                    + grid_planner_.last_failure() + "]";
            }
        }
        if (fact.has_value())
        {
            const Eigen::Vector2f cell = step.target.room_pos;
            if (timestamp_ms - last_repair_reject_log_ms_ >= 3000)
            {
                last_repair_reject_log_ms_ = timestamp_ms;
                std::println("[controller] '{}' at ({:.2f},{:.2f}): {} — reporting {} to the producer. "
                             "Not moving the standpoint: the cell is room's to choose.",
                             step.target.node_name, cell.x(), cell.y(), why,
                             rc::affordance::to_string(*fact));
            }
            // Remembered against (cell, pose, map) so it is decided ONCE from here — see
            // AffordanceManager::note_map_verdict for the two rate limits this replaces.
            affordance_manager.note_map_verdict(cell, step.robot_pose.pos.head<2>().cast<float>());
            audit_standpoint(*fact == rc::affordance::Outcome::Infeasible ? "fact-infeasible"
                                                                         : "fact-unreachable",
                             timestamp_ms, last_raw_target_pos_.value_or(cell), cell,
                             step.robot_pose.pos.head<2>().cast<float>(),
                             "no-repair", why, -1, -1, 0);
            // Snapshot the disconnected world (polygons, RFE blockers, residual cells) at most every 20 s for offline replay.
            if (*fact == rc::affordance::Outcome::Unreachable
                and timestamp_ms - last_pocket_dump_ms_ >= 20000)
            {
                last_pocket_dump_ms_ = timestamp_ms;
                std::ofstream f("unreachable_world.txt", std::ios::out | std::ios::trunc);
                if (f.is_open())
                {
                    f.imbue(std::locale::classic());     // es_ES writes commas; tools read points
                    f << std::setprecision(9);
                    f << "# the world the planner could not cross. " << why << "\n";
                    f << "t_ms " << timestamp_ms << '\n';
                    const auto r = step.robot_pose.pos.head<2>().cast<float>();
                    f << "start " << r.x() << ' ' << r.y() << '\n';
                    f << "goal " << cell.x() << ' ' << cell.y() << '\n';
                    for (const auto &p : room_polygon_) f << "room " << p.x() << ' ' << p.y() << '\n';
                    int i = 0;
                    for (const auto &o : obstacle_tracker.display_obstacle_polygons())
                    {
                        // The LABEL and the node name go with the polygon: "which polygon seals the
                        // pocket" is only actionable if it says WHOSE it is (a table's box, a residual
                        // hull, a temporary LiDAR blocker this agent dropped itself).
                        for (const auto &p : o.polygon)
                            f << "obs " << i << ' ' << p.x() << ' ' << p.y() << ' '
                              << (o.label.empty() ? "-" : o.label) << ' '
                              << (o.color_key.empty() ? "-" : o.color_key) << '\n';
                        ++i;
                    }
                    // temporary_obstacle_rfe_points() returns POLYGONS (the virtual blockers this agent
                    // drops when a path is blocked), not points — the name says points, the type says
                    // otherwise, and the compiler is the only reason that did not become another
                    // "a name is a claim" entry. Written as polygons, which is what they are.
                    int k = 0;
                    for (const auto &poly : obstacle_tracker.temporary_obstacle_rfe_points())
                    {
                        for (const auto &p : poly) f << "rfe " << k << ' ' << p.x() << ' ' << p.y() << '\n';
                        ++k;
                    }
                    // Include residual cells so offline replay sees the same occupancy grid frame.
                    f << "cell_size " << obstacle_tracker.residual_cell_size_m() << '\n';
                    for (const auto &c : obstacle_tracker.residual_cells())
                        f << "cell " << c.x() << ' ' << c.y() << '\n';
                }
            }
            // ★NOT REMEMBERED LOCALLY. The 120 s useless-spot memory exists for a DRIVE failure — the
            // robot went there and wedged — where re-driving is expensive and the evidence is not
            // otherwise recoverable. A PLANNING failure is not that: the planner re-answers it in a few
            // milliseconds on every offer, so a local veto adds nothing except a second authority with
            // its own clock, holding a cell for two minutes while room's own attempt suppressor is
            // already decaying on a different one. That is the "two authorities, different timers"
            // pattern that has caused most of the stalls in this pair; one guessed constant is enough.
            // ★THE FACT GOES ON THE WIRE, AND THE CLAIM COMES OFF WITH IT. mark_reached writes the
            // outcome and clears epistemic_pending/active in ONE node write, so the producer cannot
            // observe the release and read the previous outcome. It then de-prioritises the cell
            // itself through note_attempt/attempt_suppressor — a decaying score term, not a blacklist,
            // and NOT a stamp in its visit grid: nothing was observed, so nothing about the belief
            // may change. That is rule 5, and it is the producer's to apply, not ours.
            // ★We deliberately do NOT call suppress_target here: writing epistemic_refused into the
            // producer's node is the same ownership inversion in the opposite direction — the consumer
            // deciding what the producer may offer.
            note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                          std::format("-> {}", rc::affordance::to_string(*fact)));
            affordance_manager.mark_reached(graph_, *fact);
            current_plan_.reset();
            plan_spline_valid_ = false;
            last_repair_applied_m_ = 0.f;
            note_why(rc::why::Cause::TargetRejected,
                     std::format("'{}' at ({:.2f},{:.2f}): {} — reported {}", step.target.node_name, cell.x(), cell.y(), why,
                                 rc::affordance::to_string(*fact)));
            stop(path_controller, motion_commander);
            update_display(robot_pose, display, obstacle_tracker.display_obstacle_polygons(),
                           obstacle_tracker.temporary_obstacle_rfe_points(),
                           params_ ? params_->max_lidar_draw_points : 0);
            note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                          std::format("no planning step (line {})", 1074));
            return std::nullopt;
        }
        // Feasible somewhere in the producer's cell: take that pose and drive. Recorded as the repair
        // it is, so the arrival test's allowance (last_repair_applied_m_) stays exact.
        if (in_cell_pose.has_value())
        {
            resolved_standpoint_ = in_cell_pose;          // hold it: the next cycle must not re-answer
            resolved_for_cell_ = step.target.room_pos;
            last_repair_applied_m_ = (*in_cell_pose - step.target.room_pos).norm();
            if (last_repair_applied_m_ > 1e-3f)
            {
                // Throttle deterministic in-cell audit rows to 2 Hz or changed pose.
                static std::uint64_t last_ic_ms = 0;
                static Eigen::Vector2f last_ic{std::numeric_limits<float>::infinity(),
                                               std::numeric_limits<float>::infinity()};
                if (timestamp_ms - last_ic_ms >= 500 or (*in_cell_pose - last_ic).squaredNorm() > 1e-4f)
                {
                    last_ic_ms = timestamp_ms; last_ic = *in_cell_pose;
                    audit_standpoint("in-cell", timestamp_ms, last_raw_target_pos_.value_or(step.target.room_pos),
                                     *in_cell_pose, step.robot_pose.pos.head<2>().cast<float>(),
                                     will_rotate_here ? "nearest_rotatable" : "nearest_free",
                                     "within the producer's cell", -1, -1, -1);
                }
                step.target.room_pos = *in_cell_pose;
                if (step.target.parent_node_id != 0)
                    if (const auto obj = world_model.read_node_room_xy(step.target.parent_node_id, timestamp_ms);
                        obj.has_value())
                        step.target.yaw_rad = std::atan2(obj->y() - step.target.room_pos.y(),
                                                         obj->x() - step.target.room_pos.x());
            }
            recheck_standpoint_on_approach(step, world_model, obstacle_tracker, path_controller, timestamp_ms);
            current_target_room_ = step.target.room_pos;
            step.target_changed = !last_target_info_.has_value()
                               || !ControllerWorldModel::same_target_instance(*last_target_info_, step.target);
            last_target_info_ = step.target;
            active_target_id_ = target->node_id;
            target_is_new_ = step.target_changed;
            return step;
        }
    }
    // From here down the repair applies to targets this agent owns (a click, a mission waypoint) and,
    // until the grid exists, to an affordance too — with the budget below still bounding it.
    const auto safe = routing_failed_here
                    ? unroutable_fix_
                    : will_rotate_here
                        ? [&]() -> std::optional<Eigen::Vector2f>
                          {
                              if (const auto r = grid_planner_.nearest_rotatable(step.target.room_pos);
                                  r.has_value())
                                  return r;
                              return grid_planner_.nearest_free(step.target.room_pos, step.target.yaw_rad);
                          }()
                        : grid_planner_.nearest_free(step.target.room_pos, step.target.yaw_rad);
    // ★AUDIT THE REPAIR EVERY TIME IT IS ASKED, not only when its answer changes. Throttled to 2 Hz
    // and to real movement, so a steady state costs a row every half second instead of twenty.
    {
        static std::uint64_t last_audit_ms = 0;
        static Eigen::Vector2f last_audit_tgt{std::numeric_limits<float>::infinity(),
                                              std::numeric_limits<float>::infinity()};
        const Eigen::Vector2f repaired = safe.value_or(step.target.room_pos);
        if (timestamp_ms - last_audit_ms >= 500
            or (repaired - last_audit_tgt).squaredNorm() > 1e-4f)
        {
            last_audit_ms = timestamp_ms;
            last_audit_tgt = repaired;
            audit_standpoint("repair", timestamp_ms,
                             last_raw_target_pos_.value_or(step.target.room_pos),
                             repaired, step.robot_pose.pos.head<2>().cast<float>(),
                             routing_failed_here ? "nearest_reachable"
                                                 : will_rotate_here ? "nearest_rotatable" : "nearest_free",
                             safe.has_value() ? grid_planner_.last_failure() : std::string("no-repair-found"),
                             -1, -1, -1);
        }
    }
    // Cap repair displacement at the arrival band (goal_threshold + circumscribed radius) so repair
    // cannot substitute the robot's current pose for an unreachable standpoint; beyond that, suppress
    // for kUnreachableRounds (fails open) and remember the published pose as useless.
    const float repair_budget = path_controller.goal_threshold() + approach_body_.circumscribed_radius();
    const Eigen::Vector2f published = last_raw_target_pos_.value_or(step.target.room_pos);
    last_repair_applied_m_ = 0.f;
    if (safe.has_value() and (*safe - published).norm() > repair_budget)
    {
        if (timestamp_ms - last_repair_reject_log_ms_ >= 3000)
        {
            last_repair_reject_log_ms_ = timestamp_ms;
            std::println("[controller] '{}' at ({:.2f},{:.2f}) is NOT REACHABLE — the closest reachable pose "
                         "({:.2f},{:.2f}) is {:.2f} m away, past the {:.2f} m repair budget, and {:.2f} m from "
                         "the robot. Driving there would be arriving somewhere else. Reporting unreachable.",
                         step.target.node_name, published.x(), published.y(), safe->x(), safe->y(),
                         (*safe - published).norm(), repair_budget,
                         (*safe - step.robot_pose.pos.head<2>().cast<float>()).norm());
        }
        audit_standpoint("repair-rejected", timestamp_ms, published, *safe,
                         step.robot_pose.pos.head<2>().cast<float>(),
                         routing_failed_here ? "nearest_reachable"
                                             : will_rotate_here ? "nearest_rotatable" : "nearest_free",
                         "over-budget", -1, -1, -1);
        // Remembered on the PUBLISHED pose, because that is what the producer will offer again.
        remember_useless_spot(published, step.target.node_name, timestamp_ms);
        affordance_manager.suppress_target(graph_, target->node_id, kUnreachableRounds);
        current_plan_.reset();
        plan_spline_valid_ = false;
        note_why(rc::why::Cause::TargetRejected,
                 std::format("'{}' at ({:.2f},{:.2f}) is not reachable: the closest reachable pose is {:.2f} m away, past the "
                             "{:.2f} m repair budget — suppressed", step.target.node_name, published.x(), published.y(),
                             (*safe - published).norm(), repair_budget));
        stop(path_controller, motion_commander);
        update_display(robot_pose, display, obstacle_tracker.display_obstacle_polygons(),
                       obstacle_tracker.temporary_obstacle_rfe_points(),
                       params_ ? params_->max_lidar_draw_points : 0);
        note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, timestamp_ms,
                      std::format("no planning step (line {})", 1192));
        return std::nullopt;
    }
    if (safe.has_value() && (*safe - step.target.room_pos).squaredNorm() > 1e-6f)
    {
        last_repair_applied_m_ = (*safe - step.target.room_pos).norm();
        // Logged only when the ANSWER changes. Repair is deterministic and runs every cycle, so an
        // unchanged repair printed an identical line at 20 Hz — which buried the one line that mattered
        // (the hold) and made a steady state look like thrashing.
        if (not last_repair_.has_value() or (*last_repair_ - *safe).squaredNorm() > 1e-6f
            or last_repair_name_ != step.target.node_name)
        {
            last_repair_ = *safe;
            last_repair_name_ = step.target.node_name;
            std::println("[controller] target '{}' {} ({:.2f},{:.2f}) → ({:.2f},{:.2f}), {:.2f} m short{}",
                         step.target.node_name,
                         routing_failed_here ? "NOT REACHABLE → closest reachable"
                                            : will_rotate_here ? "→ moved to a spot it can TURN in"
                                                               : "blocked → repaired",
                         step.target.room_pos.x(), step.target.room_pos.y(), safe->x(), safe->y(),
                         (*safe - step.target.room_pos).norm(),
                         routing_failed_here ? " [" + grid_planner_.last_failure() + "]" : "");
        }
        step.target.room_pos = *safe;

        // Re-aim the heading at the object now that the standpoint moved (the producer's yaw faced the
        // object from the original, now-discarded viewpoint).
        if (step.target.parent_node_id != 0)
            if (const auto obj = world_model.read_node_room_xy(step.target.parent_node_id, timestamp_ms);
                obj.has_value())
                step.target.yaw_rad = std::atan2(obj->y() - step.target.room_pos.y(),
                                                 obj->x() - step.target.room_pos.x());
    }
    else if (not safe.has_value())
    {
        // No point within the search radius satisfies the clearance, so we are about to hand the planner a
        // target it cannot reach — it will fail, the no-progress clock will run, and stuck-recovery will start
        // reversing and dropping virtual obstacles. That was previously SILENT, which made it look like a
        // planner or perception fault rather than an unreachable goal. Raising the clearance to match the
        // controller makes this outcome more likely, so it must be visible. Rate-limited: the condition
        // persists for as long as the target does, and one line per cycle would bury everything else.
        if (timestamp_ms - last_unreachable_log_ms_ >= 3000)
        {
            last_unreachable_log_ms_ = timestamp_ms;
            std::println("[controller] target '{}' at ({:.2f},{:.2f}) is BOXED IN — no footprint-feasible pose "
                         "within reach. Planning will fail until the obstacles change.",
                         step.target.node_name, step.target.room_pos.x(), step.target.room_pos.y());
        }
    }

    // ── AND ONE MORE TIME, CLOSE IN, WITH EVIDENCE THE GRID DOES NOT CARRY ───────────────────────
    // Everything above this line reads the planner grid, and the grid forgets: residual_concept's hulls
    // decay, so a standpoint inside a real object reads free and keeps reading free no matter how often
    // it is re-tested. This asks the last metres against the live return cloud instead. It runs AFTER
    // the repair on purpose — the pose it must judge is the one the robot is actually driving to, not
    // the one the producer published.
    recheck_standpoint_on_approach(step, world_model, obstacle_tracker, path_controller, timestamp_ms);


    current_target_room_ = step.target.room_pos;
    return commit_step();
}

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

// See the call site. One row per cycle at 5 Hz: what residual published, and how far the nearest cell of
// it is from the robot — so "the boxes were in the world, and then they were not" becomes readable
// rather than something inferred after a collision.
// See the call site. Fits a single yaw about the robot that best lays the drawn cloud on the room
// polygon, and records it against omega. No ground truth, no second agent, no assumption about which
// stage is late — just the picture, measured.
void ControllerSession::log_cloud_wall_fit(std::uint64_t t_ms,
                                           ControllerObstacleTracker &obstacle_tracker,
                                           const ControllerRobotPose &robot_pose)
{
    if (t_ms < cloud_fit_last_ms_ + 200) return;         // 5 Hz; this searches, so it is not free
    cloud_fit_last_ms_ = t_ms;
    if (room_polygon_.size() < 3) return;
    // Shared room LiDAR buffer (used by overlay, ESDF, obstacles, and blockage detection).
    auto *buf = obstacle_tracker.lidar_buffer();
    if (buf == nullptr) return;
    const auto [cloud] = buf->read_last();
    if (not cloud.has_value()) return;
    const auto &[xs, ys, zs] = cloud.value();
    const std::size_t count = std::min({xs.size(), ys.size(), zs.size()});
    if (count < 50) return;

    // Distance from a point to the room polygon's boundary (nearest edge segment).
    const auto dist_to_wall = [this](const Eigen::Vector2f &p)
    {
        float best = std::numeric_limits<float>::max();
        for (std::size_t i = 0, n = room_polygon_.size(); i < n; ++i)
        {
            const Eigen::Vector2f a = room_polygon_[i], b = room_polygon_[(i + 1) % n];
            const Eigen::Vector2f ab = b - a;
            const float len2 = ab.squaredNorm();
            const float u = len2 > 1e-9f ? std::clamp((p - a).dot(ab) / len2, 0.f, 1.f) : 0.f;
            best = std::min(best, (p - (a + u * ab)).norm());
        }
        return best;
    };

    // Subsample, and keep only returns plausibly ON a wall: a point 2 m from every wall is furniture
    // or a person and would drag the fit toward nothing in particular.
    const Eigen::Vector2f robot = robot_pose.pos.head<2>().cast<float>();
    std::vector<Eigen::Vector2f> pts;
    pts.reserve(400);
    const std::size_t stride = std::max<std::size_t>(1, count / 400);
    for (std::size_t i = 0; i < count; i += stride)
    {
        const Eigen::Vector2f p(xs[i], ys[i]);
        if (dist_to_wall(p) < 0.50f) pts.push_back(p);
    }
    if (not cloud_fit_csv_open_)
    {
        cloud_fit_csv_.open("cloud_wall_fit.csv", std::ios::out | std::ios::trunc);
        cloud_fit_csv_.imbue(std::locale::classic());     // decimal POINT (CLAUDE.md)
        cloud_fit_csv_open_ = true;
        if (cloud_fit_csv_.is_open())
            cloud_fit_csv_
                << "# How far the DRAWN cloud is rotated off the walls, measured directly.\n"
                   "# dtheta_deg = the yaw about the robot that best lays the cloud on the room polygon.\n"
                   "# resid_before/after = mean point-to-wall distance (m) at 0 and at dtheta.\n"
                   "# ★IF resid_after IS NOT MUCH BELOW resid_before, THE FIT MEANS NOTHING and the\n"
                   "#   error is not a rigid rotation — do not read dtheta as an angle in that case.\n"
                   "# n_pts = wall-ish returns used (within 0.5 m of the polygon before rotating).\n"
                   "# dx,dy = the TRANSLATION the fit needed as well, measured at the robot (m).\n"
                   "#   A pure rotation lag would need none. If dx,dy are large the cloud is displaced,\n"
                   "#   not merely turned; if resid_after stays high even so, it is DEFORMED and no\n"
                   "#   rigid transform — hence no single late stage — can be the explanation.\n"
                   "# near_frac = fraction of SAMPLED returns lying within 0.5 m of a wall.\n"
                   "#   ~1 when the cloud is registered; COLLAPSING is the large-excursion signal, and\n"
                   "#   a row with empty fit columns means too few wall points to fit at all — which is\n"
                   "#   itself the measurement, not a gap in it.\n"
                   "# ★ctrl_near WAS HERE and is gone (2026-09-09). It repeated the near-wall fraction\n"
                   "#   for the CONTROL buffer, to answer 'is this only a drawing problem or does the\n"
                   "#   robot\'s own world model swing too'. The display buffer has been removed: both\n"
                   "#   consumers now read ONE buffer, so that column could only echo near_frac by\n"
                   "#   construction. A column that cannot disagree is not evidence — near_frac now\n"
                   "#   answers for the control cloud as well, because it IS the control cloud.\n"
                   "t_ms,omega,dtheta_deg,dx,dy,resid_before,resid_after,n_pts,near_frac\n";
    }

    // Always write the row even when fewer than 30 returns lie near a wall: collapsing near_frac signals a large excursion.
    const float near_frac = static_cast<float>(pts.size())
                          / static_cast<float>(std::max<std::size_t>(1, (count + stride - 1) / stride));
    if (pts.size() < 30)
    {
        if (cloud_fit_csv_open_ and cloud_fit_csv_.is_open())
            cloud_fit_csv_ << std::format("{},{:.4f},,,,{:.4f},,{},{:.3f}\n",
                                          t_ms, room_vel_.omega, -1.f, pts.size(), near_frac);
        return;
    }

    // Nearest point ON the polygon boundary, not just its distance — a rigid fit needs the
    // correspondence, not only the error.
    const auto closest_on_wall = [this](const Eigen::Vector2f &p)
    {
        Eigen::Vector2f best = room_polygon_.front();
        float best_d = std::numeric_limits<float>::max();
        for (std::size_t i = 0, n = room_polygon_.size(); i < n; ++i)
        {
            const Eigen::Vector2f a = room_polygon_[i], b = room_polygon_[(i + 1) % n];
            const Eigen::Vector2f ab = b - a;
            const float len2 = ab.squaredNorm();
            const float u = len2 > 1e-9f ? std::clamp((p - a).dot(ab) / len2, 0.f, 1.f) : 0.f;
            const Eigen::Vector2f q = a + u * ab;
            if (const float d = (p - q).norm(); d < best_d) { best_d = d; best = q; }
        }
        return best;
    };
    const auto residual_of = [&](const std::vector<Eigen::Vector2f> &v)
    {
        double acc = 0.0;
        for (const auto &p : v) acc += dist_to_wall(p);
        return static_cast<float>(acc / static_cast<double>(v.size()));
    };

    // Fit 2D rigid transform (Umeyama ICP against the room polygon) seeded by a full-circle 2-deg coarse scan
    // so rectangular-room local minima ~90 deg apart do not trap refinement.
    float R_tot_seed = 0.f;
    const float before = residual_of(pts);
    std::vector<Eigen::Vector2f> cur = pts;
    {
        float coarse_best = before, coarse_th = 0.f;
        for (int k = -90; k < 90; ++k)                     // +-180 deg at 2 deg
        {
            const float th = static_cast<float>(k) * 2.f * static_cast<float>(M_PI) / 180.f;
            const Eigen::Rotation2Df R(th);
            double acc = 0.0;
            for (const auto &p : pts) acc += dist_to_wall(robot + R * (p - robot));
            if (const float r = static_cast<float>(acc / pts.size()); r < coarse_best)
            { coarse_best = r; coarse_th = th; }
        }
        if (coarse_th != 0.f)
        {
            const Eigen::Rotation2Df R(coarse_th);
            for (auto &p : cur) p = robot + R * (p - robot);
            R_tot_seed = coarse_th;
        }
    }
    Eigen::Rotation2Df R_tot(R_tot_seed);
    Eigen::Vector2f t_tot = robot - Eigen::Rotation2Df(R_tot_seed) * robot;
    for (int iter = 0; iter < 6; ++iter)
    {
        Eigen::Vector2f mu_p = Eigen::Vector2f::Zero(), mu_q = Eigen::Vector2f::Zero();
        std::vector<Eigen::Vector2f> qs;
        qs.reserve(cur.size());
        for (const auto &p : cur) { const auto q = closest_on_wall(p); qs.push_back(q); mu_p += p; mu_q += q; }
        mu_p /= static_cast<float>(cur.size());
        mu_q /= static_cast<float>(cur.size());
        double sxy = 0.0, sxx = 0.0;
        for (std::size_t i = 0; i < cur.size(); ++i)
        {
            const Eigen::Vector2f a = cur[i] - mu_p, b = qs[i] - mu_q;
            sxx += a.x() * b.x() + a.y() * b.y();
            sxy += a.x() * b.y() - a.y() * b.x();
        }
        const float dth = static_cast<float>(std::atan2(sxy, sxx));
        const Eigen::Rotation2Df R(dth);
        const Eigen::Vector2f t = mu_q - R * mu_p;
        for (auto &p : cur) p = R * p + t;
        R_tot = Eigen::Rotation2Df(R_tot.angle() + dth);
        t_tot = R * t_tot + t;
        if (std::abs(dth) < 1e-5f and t.norm() < 1e-4f) break;
    }
    const float best_res = residual_of(cur);
    const float best_dth = R_tot.angle();
    // The translation the fit needed, measured AT THE ROBOT: how far the cloud had to slide, over and
    // above turning, to land on the walls.
    const Eigen::Vector2f slide = (R_tot * robot + t_tot) - robot;

    if (cloud_fit_csv_.is_open())
    {
        cloud_fit_csv_ << std::format("{},{:.4f},{:.3f},{:.4f},{:.4f},{:.4f},{:.4f},{},{:.3f}\n",
                                      t_ms, room_vel_.omega,
                                      best_dth * 180.f / static_cast<float>(M_PI),
                                      slide.x(), slide.y(), before, best_res, pts.size(), near_frac);
        cloud_fit_csv_.flush();
    }
}

void ControllerSession::log_residual_world(std::uint64_t t_ms,
                                           const ControllerObstacleTracker &obstacle_tracker,
                                           const ControllerRobotPose &robot_pose)
{
    if (t_ms < residual_world_last_ms_ + 200) return;   // 5 Hz; the grid updates far slower than we run
    residual_world_last_ms_ = t_ms;

    if (not residual_world_csv_open_)
    {
        residual_world_csv_.open("residual_world.csv", std::ios::out | std::ios::trunc);
        residual_world_csv_.imbue(std::locale::classic());   // decimal POINT regardless of LANG (CLAUDE.md)
        residual_world_csv_open_ = true;
        if (residual_world_csv_.is_open())
            residual_world_csv_
                << "# WHAT THE PLANNER'S WORLD ACTUALLY CONTAINS, 5 Hz. With retina down, residual's\n"
                   "# occupancy grid is the ONLY channel that can put a real obstacle in front of A*.\n"
                   "# n_cells    = cells residual published this cycle (0 = the planner sees empty floor)\n"
                   "# d_near_m   = distance from the ROBOT to the nearest of them (-1 = none at all)\n"
                   "# near_bearing_deg = where it is, in the ROBOT frame (0 = straight ahead)\n"
                   "# n_within_2m = how many sit inside 2 m. A picket fence and a wall differ HERE, not\n"
                   "#   in the total: 65 cells all smaller than the footprint is not an obstacle set.\n"
                   "# n_obst     = the OTHER obstacle channel, for contrast; expect 0 with retina down.\n"
                   "# occ_cells  = cells the grid planner actually rasterised, room mask included, so a\n"
                   "#   residual grid that never reaches the planner shows up as n_cells>0 with occ flat.\n"
                   "t_ms,n_cells,cell_size_m,d_near_m,near_bearing_deg,n_within_2m,n_obst,occ_cells,rx,ry,rtheta\n";
    }
    if (not residual_world_csv_.is_open()) return;

    const Eigen::Vector2f robot = robot_pose.pos.head<2>().cast<float>();
    const auto &cells = obstacle_tracker.residual_cells();
    float d_near = -1.f, bearing = 0.f;
    int within_2m = 0;
    for (const auto &c : cells)
    {
        const float d = (c - robot).norm();
        if (d < 2.f) ++within_2m;
        if (d_near < 0.f or d < d_near)
        {
            d_near = d;
            const Eigen::Vector2f v = c - robot;
            const float b = std::atan2(v.y(), v.x()) - static_cast<float>(robot_pose.theta);
            bearing = std::atan2(std::sin(b), std::cos(b)) * 180.f / static_cast<float>(M_PI);
        }
    }

    residual_world_csv_ << std::format("{},{},{:.3f},{:.3f},{:.1f},{},{},{},{:.3f},{:.3f},{:.3f}\n",
                                       t_ms, cells.size(), obstacle_tracker.residual_cell_size_m(),
                                       d_near, bearing, within_2m,
                                       obstacle_tracker.obstacle_polygons().size(),
                                       grid_planner_.has_world() ? grid_planner_.occupied_cells() : 0L,
                                       robot.x(), robot.y(), static_cast<float>(robot_pose.theta));
    residual_world_csv_.flush();
}

void ControllerSession::log_tracker_diagnostics(std::uint64_t t_ms,
                                             const rc::TrajectoryController::ControlOutput &o,
                                             float commanded_adv, float measured_speed,
                                             float path_kappa, float track_s, float measured_rot,
                                             float pose_xy_std, float pose_theta_std,
                                             const ControllerRobotPose &robot_pose,
                                             const ControllerMotionCommander::OutputRateStats &ors,
                                             float pose_stamp_age)
{
    if (!tracker_csv_open_)
    {
        tracker_csv_.open("tracker_diag.csv", std::ios::out | std::ios::trunc);
        tracker_csv_.imbue(std::locale::classic());  // decimal POINT regardless of LANG (CLAUDE.md)
        if (tracker_csv_.is_open())
            tracker_csv_ << "# per-cycle control record.\n"
                         "# ★17 COLUMNS WERE DROPPED 2026-09-09 (ess, ess_K, ess_ratio, lambda_used,\n"
                         "#   lambda_adaptive, cost_range, cost_best, g_goal, g_obs, g_vel, g_smooth, g_lat,\n"
                         "#   g_cbf, n_collisions, explore, p_free, steer_conc, side_asym). They described the\n"
                         "#   MPPI sampler's rollout set; the sampler is gone, and they had been constants\n"
                         "#   since ControlMode became plain on 2026-08-05. A parser that indexes by POSITION\n"
                         "#   will misread every older file against this one — read by column NAME.\n"
                         "# The gate_* columns are the SAFETY GATE, which runs in pd mode only (PLAIN has no\n"
                         "# gate at all: safety is the planner footprint predicate, the band, and\n"
                         "# blockage->replan). In PLAIN they hold their defaults every cycle, and sg_trig is\n"
                         "# structurally 0 — do NOT read a zero here as \"nothing came close\".\n"
                         "#   gate_scale   = fraction of commanded adv it let through (1 = untouched, pd only)\n"
                         "#   gate_horizon = its lookahead this cycle (speed-dependent: v/a_decel + 0.15)\n"
                         "#   gate_min_esdf= worst clearance along the PREDICTED arc; -1 = gate did not run\n"
                         "#   gate_hard_stop = even adv=0 was unsafe, so it rotated away instead (pd only)\n"
                         "# track_s = the TRACKER's OWN arc length (m), route_length - dist_to_goal.\n"
                         "#   DISTINCT from profile.csv's route_s_m, which is RouteFollower::progress() —\n"
                         "#   a different projection with a different search window. They can disagree, and\n"
                         "#   only THIS one drives the control law. -1 = no continuous route.\n"
                         "# path_kappa = SIGNED route curvature at the robot's projection (1/m). Sentinel\n"
                         "#   -999 = no continuous route, which is NOT the same as a straight (kappa=0).\n"
                         "# pd_cross_err_m = the cross-track error THE PD LAW SAW: signed lateral offset of the\n"
                         "#   path in the ROBOT frame (+ = path to the right), from the polyline projection.\n"
                         "#   ★NOT the run JSON's cross_track_rms_m, which the session computes against the\n"
                         "#   SPLINE with the OPPOSITE sign and for both modes. Two different estimators; do\n"
                         "#   not mix them.\n"
                         "#   With path_kappa this is the pair a gain self-tuner needs: under-gain shows\n"
                         "#   as e correlated with kappa, over-gain as e oscillating about zero.\n"
                         "# pose_stamp_age = END-TO-END perception latency in ms: wall clock now minus the\n"
                         "#   VALIDITY STAMP on the room<-robot RT edge, which room_concept sets from the\n"
                         "#   lidar scan that produced the pose. So it spans lidar capture -> room_concept\n"
                         "#   -> DSR -> this read. -1 = the edge carries no stamp history, which is not\n"
                         "#   the same as zero latency. This replaces a residual with a measurement.\n"
                         "# out_* / ice_* = the ACTUATION path, per control cycle (the same numbers the\n"
                         "#   5 s [vel-out] line prints — it is per-cycle, not per-5s, because the stats\n"
                         "#   reset on read and only the PRINT is throttled). ice_ms is the synchronous\n"
                         "#   setSpeedBase RPC to the bridge, a HARD FLOOR on the output period: measured\n"
                         "#   0.2-41.3 ms, so the delivery delay swings ~40 ms cycle to cycle. Variable\n"
                         "#   actuation delay costs more phase margin than fixed delay of the same size.\n"
                         "#   Lagged one control cycle (cached, so reading it cannot steal the window).\n"
                         "# model_dropped = room-frame MODEL points (furniture, room polygon) the ESDF\n"
                         "#   dropped because the lidar already reported an obstacle there. STEADY means\n"
                         "#   model and measurement agree — the normal case, NOT a fault. A sharp CHANGE\n"
                         "#   means they disagree, i.e. the pose moved under the model, so this is a\n"
                         "#   pose-jump detector that does not depend on the (blind) reported sigma.\n"
                         "# pose_x/pose_y/pose_th = the RAW room-frame pose this cycle was computed from,\n"
                         "#   logged so a localisation JUMP can be seen directly rather than inferred from\n"
                         "#   its consequences. A jump is |d(pose)| far larger than the commanded speed can\n"
                         "#   account for over the elapsed time. NOTE the covariance channel cannot show\n"
                         "#   this: a localiser that snaps to a scan match is CONFIDENT about the new pose,\n"
                         "#   so pose_xy_std stays small while the estimate teleports.\n"
                         "# carrot_bear/carrot_dist = the STEERING TARGET both modes chase, AFTER\n"
                         "#   clip_carrot_to_reachable. If this oscillates while cross-track is smooth, the\n"
                         "#   target is moving and neither control law is at fault.\n"
                         "# pose_xy_std / pose_theta_std = the localiser's own covariance, i.e. HOW NOISY\n"
                         "#   THE POSE IS. -1 = the RT edge carried no covariance, so the value is absent,\n"
                         "#   not zero. Lagged by one cycle (~100 ms) against a ~5 Hz localiser.\n"
                         "# bump_push = PD lateral bumper, signed, in [-1,1]: + = pushed RIGHT because\n"
                         "#   something is close on the LEFT. 0 = both sides clear (the term is one-sided,\n"
                         "#   so 0 means no deficit, NOT that the bumper is disabled). gap_l/gap_r are the\n"
                         "#   body-to-obstacle gaps it read; -1 = the bumper did not run.\n"
                         "# meas_rot = SIGNED measured angular rate (rad/s), EMA-smoothed and differenced\n"
                         "#   from the localiser pose (~5 Hz) — so it LAGS. Adequate to identify a plant lag\n"
                         "#   of order 0.2-0.5 s; do not read faster dynamics out of it.\n"
                         "t_ms,cmd_adv,cmd_rot,meas_speed,min_esdf,"
                         "sg_trig,gate_scale,gate_horizon,gate_min_esdf,gate_hard_stop,gate_hard_coll,"
                         "pd_cross_err_m,path_kappa,track_s,meas_rot,bump_push,gap_l,gap_r,pose_xy_std,"
                         "pose_theta_std,carrot_bear,carrot_dist,pose_x,pose_y,pose_th,model_dropped,"
                         "out_ticks,out_period_ms,out_period_max,ice_ms,ice_max,cmd_age_max,fresh_min,"
                         "pose_stamp_age,path_gen\n";
        tracker_csv_open_ = true;
    }
    if (!tracker_csv_.is_open()) return;
    tracker_csv_ << t_ms << ','
              << commanded_adv << ',' << o.rot << ',' << measured_speed << ',' << o.min_esdf << ','
              << (o.safety_guard_triggered ? 1 : 0) << ',' << o.gate_speed_scale << ','
              << o.gate_horizon_s << ',' << o.gate_min_esdf << ','
              << (o.gate_hard_stop ? 1 : 0) << ',' << (o.gate_hard_collision ? 1 : 0) << ','
              << o.cross_track_m << ',' << path_kappa << ',' << track_s << ',' << measured_rot << ','
              << o.pd_bumper_push << ',' << o.pd_gap_left_m << ',' << o.pd_gap_right_m << ','
              << pose_xy_std << ',' << pose_theta_std << ','
              << o.carrot_bearing_rad << ',' << o.carrot_dist_m << ','
              << robot_pose.pos.x() << ',' << robot_pose.pos.y() << ',' << robot_pose.theta << ','
              << o.esdf_model_dropped << ','
              << ors.ticks << ',' << ors.period_mean_ms << ',' << ors.period_max_ms << ','
              << ors.ice_mean_ms << ',' << ors.ice_max_ms << ','
              << ors.cmd_age_max_ms << ',' << ors.scale_min << ','
              << pose_stamp_age << ',' << path_generation_ << '\n';
}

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


// ── Final-approach black box ─────────────────────────────────────────────────────────────────────
// Records the last metre into an affordance standpoint and the entire terminal rotation (which runs
// ahead of ESDF/footprint safety checks) across target pose, actual stop pose, and swept headings.
void ControllerSession::log_approach_diagnostics(std::uint64_t t_ms,
                                                 const rc::TrajectoryController::ControlOutput &o,
                                                 const ControllerRobotPose &robot_pose,
                                                 const rc::TrajectoryController &path_controller)
{
    if (not last_target_info_.has_value() or not last_target_info_->from_affordance) { approach_active_ = false; return; }
    const auto &tgt = *last_target_info_;

    // The zone: the last metre in, plus the whole rotation regardless of distance. One metre is the
    // reporting window, not a control decision — nothing branches on it.
    const float d_target = (robot_pose.pos - tgt.room_pos).norm();
    const bool in_zone = o.aligning or d_target < 1.0f;
    if (not in_zone)
    {
        if (approach_active_) approach_active_ = false;
        return;
    }

    // Body theta -> the FORWARD heading the planner and the footprint both speak (+X right, +Y forward).
    const float facing_now = std::remainder(robot_pose.theta + static_cast<float>(M_PI_2), 2.f * static_cast<float>(M_PI));
    const float facing_des = tgt.yaw_rad;

    const float clear_now  = grid_planner_.pose_clearance(robot_pose.pos, facing_now);
    const float clear_des  = grid_planner_.pose_clearance(robot_pose.pos, facing_des);
    const bool  free_now   = grid_planner_.pose_free(robot_pose.pos, facing_now);
    const bool  free_des   = grid_planner_.pose_free(robot_pose.pos, facing_des);
    // ★The measurement that did not exist: can it turn where it ACTUALLY IS, not where it was aimed.
    const auto sweep       = grid_planner_.rotation_sweep(robot_pose.pos, facing_now, facing_des);
    // ... and the same question asked at the standpoint itself, which is what the repair should have
    // checked. Comparing the two separates "bad standpoint" from "stopped in a bad place".
    const auto sweep_tgt   = grid_planner_.rotation_sweep(tgt.room_pos, facing_now, facing_des);

    if (not approach_active_)
    {
        approach_active_ = true;
        approach_target_ = tgt.node_name;
        approach_start_ms_ = t_ms;
        approach_min_clear_ = std::numeric_limits<float>::max();
        approach_min_clear_align_ = std::numeric_limits<float>::max();
        // Say it BEFORE the robot commits, once per standpoint. This is the line that predicts the
        // collision instead of describing it: the sweep is evaluated at the standpoint, so it is known
        // as soon as the approach starts, a metre out, while there is still room to do something.
        if (approach_warned_ != tgt.node_name and not sweep_tgt.feasible)
            std::println("[approach] ⚠ '{}' — the standpoint ({:.2f},{:.2f}) is NOT rotatable: turning to "
                         "face {:.0f}° passes through {:.0f}° where the footprint does NOT fit "
                         "(tightest body clearance {:.3f} m). The terminal rotation runs with NO obstacle "
                         "check, so this is where a wall gets hit.",
                         tgt.node_name, tgt.room_pos.x(), tgt.room_pos.y(),
                         facing_des * 180.f / static_cast<float>(M_PI),
                         sweep_tgt.worst_heading_rad * 180.f / static_cast<float>(M_PI),
                         sweep_tgt.min_clearance_m);
        approach_warned_ = tgt.node_name;
    }
    approach_min_clear_ = std::min(approach_min_clear_, clear_now);
    if (o.aligning) approach_min_clear_align_ = std::min(approach_min_clear_align_, clear_now);

    if (not approach_csv_open_)
    {
        approach_csv_.open("approach_diag.csv", std::ios::out | std::ios::trunc);
        approach_csv_.imbue(std::locale::classic());   // decimal POINT regardless of LANG (see CLAUDE.md)
        approach_csv_open_ = approach_csv_.is_open();
        // Register for archiving only on open so runs that never write approach_diag.csv do not archive a prior run's file.
        if (approach_csv_open_) mission_.archive_on_stop("approach_diag.csv");
        if (approach_csv_open_)
            approach_csv_
                << "# FINAL APPROACH to an affordance standpoint. One row per cycle inside 1 m, plus every\n"
                   "# cycle of the terminal rotation (which has NO obstacle check of its own).\n"
                   "# phase        = approach | ALIGN (rotating in place) | reached\n"
                   "# d_target_m   = robot to the STANDPOINT.  d_arrival_m = the EUCLIDEAN distance to the\n"
                   "#                arrival point that the arrival test COMPARED against goal_thr, captured at\n"
                   "#                the test itself. It used to be read back out of dist_to_goal, which the PLAIN\n"
                   "#                tracker overwrites with REMAINING ARC LENGTH on every not-arrived cycle — so\n"
                   "#                the column silently changed meaning between approach and reached rows, and a\n"
                   "#                whole day of reading it against goal_thr compared two different quantities.\n"
                   "# arr_ran      = the goal check was REACHED this cycle (0 = compute() early-returned before it,\n"
                   "#                so end_arr/goal_thr describe a test that never ran). arr_end_on = endpoint_arrival_\n"
                   "#                AS SEEN BY THE TEST; if it disagrees with end_arr (polled after compute) the\n"
                   "#                flag moved during the cycle. arr_passed/arr_recede = the two non-proximity\n"
                   "#                arrival routes. d_arrival_m < goal_thr with arr_ran=1 and goal_reached=0 is a\n"
                   "#                CONTRADICTION — that is the thing to chase.\n"
                   "# clear_now/des_m = footprint slack at the CURRENT / DESIRED heading, at the robot's\n"
                   "#                actual pose. free_now/des = the same as the planner's yes/no predicate.\n"
                   "# sweep_min_m / sweep_ok = tightest slack over the headings the rotation passes through,\n"
                   "#                at the robot's ACTUAL pose. sweep_ok=0 means it cannot turn here.\n"
                   "# tgt_sweep_min_m / tgt_sweep_ok = the same asked at the STANDPOINT. tgt_sweep_ok=0 and\n"
                   "#                sweep_ok=0 => bad standpoint; tgt_sweep_ok=1 and sweep_ok=0 => it\n"
                   "#                stopped somewhere worse than where it was sent.\n"
                   "# min_esdf_m   = the LIVE field (residual + dynamic obstacles), which the model layers\n"
                   "#                above do not include. A gap between it and clear_now is a moving thing.\n"
                   "#                ★nan DURING ALIGN, AND THAT IS THE POINT: the align branch returns\n"
                   "#                before out.min_esdf is ever assigned, so the controller does not even\n"
                   "#                SAMPLE the field while turning. A 0 here would read as 'no clearance';\n"
                   "#                nan says 'not measured'. clear_now_m is the model-side answer instead.\n"
                   "# raw_tgt_x/y  = the standpoint AS PUBLISHED by the producer; tgt_x/y is what the\n"
                   "#                controller is actually driving to, and fix_held = 1 when a standpoint\n"
                   "#                repair is in force — so the two differ BY OUR DOING.\n"
                   "#                ★'Who moved the target' used to require aligning this file against\n"
                   "#                room_concept's log on one wall clock, and the answer changed the whole\n"
                   "#                diagnosis. It is a local question now: raw moving = producer, tgt\n"
                   "#                moving while raw stands still = us.\n"
                   "#                ⚠These three lines were first written INTO the column row itself,\n"
                   "# end_arr/goal_thr = whether the follower's ARRIVAL TEST IS RUNNING AT ALL, and the\n"
                   "#                radius it uses. end_arr=0 ⇒ every arrival is skipped: the robot\n"
                   "#                drives past its goal and keeps going, which from outside looks like\n"
                   "#                a tracking or planning fault and is neither.\n"
                   "#                ⚠⚠AND I SPLIT THE HEADER A SECOND TIME ADDING THESE, in the very\n"
                   "#                commit whose message said every legend line belongs above the column\n"
                   "#                row. The column row is ONE logical line assembled from adjacent\n"
                   "#                string literals; inserting a literal between them splices text into\n"
                   "#                the middle of it. Append legend lines HERE, never below.\n"
                   "#                which split the header across two lines and made the file unreadable\n"
                   "#                by its own header. Every legend line belongs above the column row.\n"
                   "t_ms,target,phase,tgt_x,tgt_y,tgt_facing_deg,rob_x,rob_y,rob_facing_deg,"
                   "d_target_m,d_arrival_m,yaw_err_deg,cmd_adv,cmd_rot,"
                   "clear_now_m,clear_des_m,free_now,free_des,sweep_min_m,sweep_ok,sweep_worst_deg,"
                   "tgt_sweep_min_m,tgt_sweep_ok,min_esdf_m,goal_reached,raw_tgt_x,raw_tgt_y,fix_held,"
                   "end_arr,goal_thr,arr_ran,arr_end_on,arr_passed,arr_recede\n";
    }
    if (not approach_csv_open_) return;

    constexpr float kDeg = 180.f / static_cast<float>(M_PI);
    approach_csv_ << t_ms << ',' << tgt.node_name << ','
                  << (o.goal_reached ? "reached" : (o.aligning ? "ALIGN" : "approach")) << ','
                  << tgt.room_pos.x() << ',' << tgt.room_pos.y() << ',' << facing_des * kDeg << ','
                  << robot_pose.pos.x() << ',' << robot_pose.pos.y() << ',' << facing_now * kDeg << ','
                  << d_target << ',' << o.dist_to_arrival_pt << ','
                  << (o.goal_yaw_err_rad.has_value() ? *o.goal_yaw_err_rad * kDeg : 0.f) << ','
                  << o.adv << ',' << o.rot << ','
                  << clear_now << ',' << clear_des << ',' << (free_now ? 1 : 0) << ',' << (free_des ? 1 : 0) << ','
                  << sweep.min_clearance_m << ',' << (sweep.feasible ? 1 : 0) << ','
                  << sweep.worst_heading_rad * kDeg << ','
                  << sweep_tgt.min_clearance_m << ',' << (sweep_tgt.feasible ? 1 : 0) << ','
                  << (o.aligning ? std::numeric_limits<float>::quiet_NaN() : o.min_esdf) << ','
                  << (o.goal_reached ? 1 : 0) << ','
                  // The producer's own standpoint, before any repair of ours, and whether a repair is
                  // in force. Attribution of every target move, without a second agent's clock.
                  << (last_raw_target_pos_ ? last_raw_target_pos_->x()
                                           : std::numeric_limits<float>::quiet_NaN()) << ','
                  << (last_raw_target_pos_ ? last_raw_target_pos_->y()
                                           : std::numeric_limits<float>::quiet_NaN()) << ','
                  << 0 << ','
                  << (path_controller.endpoint_arrival() ? 1 : 0) << ','
                  << path_controller.goal_threshold() << ','
                  << (o.arrival_test_ran ? 1 : 0) << ',' << (o.arrival_endpoint_on ? 1 : 0) << ','
                  << (o.arrival_passed_pt ? 1 : 0) << ',' << (o.arrival_by_recession ? 1 : 0) << '\n';

    // On arrival, one console line that says how it actually went — the three quantities you would
    // otherwise reconstruct from the CSV by hand every time.
    if (o.goal_reached)
    {
        std::println("[approach] '{}' reached in {:.1f} s — stopped {:.3f} m from the standpoint, "
                     "yaw err {:.1f}°, tightest body clearance {:.3f} m (during rotation {:.3f} m), "
                     "live min_esdf {}{}",
                     tgt.node_name, static_cast<float>(t_ms - approach_start_ms_) * 1e-3f,
                     d_target, o.goal_yaw_err_rad.has_value() ? *o.goal_yaw_err_rad * kDeg : 0.f,
                     approach_min_clear_ == std::numeric_limits<float>::max() ? 0.f : approach_min_clear_,
                     approach_min_clear_align_ == std::numeric_limits<float>::max()
                         ? 0.f : approach_min_clear_align_,
                     o.aligning ? std::string("not sampled while aligning")
                                : std::format("{:.3f} m", o.min_esdf),
                     sweep.feasible ? "" : "  ⚠ROTATED THROUGH AN INFEASIBLE HEADING");
        approach_csv_.flush();
        approach_active_ = false;
    }
}


// Single rule for whether a target ends with a terminal rotation (consulted by both executor and repair):
// Servo and Orient rotate when GoalFacingYawEnabled is true; Reach and manual targets never do.
// Local feasibility check for a held standpoint (footprint + turn room when needed); global reachability
// is checked by the planner.
bool ControllerSession::fix_still_good(const Eigen::Vector2f &pos, const ControllerTargetInfo &target) const
{
    return wants_final_facing(target) ? grid_planner_.can_turn_here(pos)
                                      : grid_planner_.pose_free(pos, target.yaw_rad);
}

// Temporary monitor comparing corrected vs legacy footprint orientation (whole-map census once, then
// per-cycle disagreements at robot and target poses). Delete with GridPlanner::pose_free_legacy.
void ControllerSession::monitor_footprint_orientation(const ControllerPlanningStep &step,
                                                      std::uint64_t timestamp_ms)
{
    if (not census_logged_ and grid_planner_.width() > 0 and grid_planner_.occupied_cells() > 0)
    {
        census_logged_ = true;
        const auto c = grid_planner_.orientation_census();
        std::println("[footprint] YAW CORRECTION census over the live map: {} (cell,heading) states, "
                     "{} free — unchanged in TOTAL, as it must be (a quarter turn is 2 of 8 buckets, so "
                     "the two rasterisations cover the same placements). {} of them ({:.1f}% of the free "
                     "C-space) CHANGED HANDS: that many headings the body may no longer hold where it "
                     "stands, and as many it now may. Expect corridors that close and standpoints that "
                     "stop reporting BOXED IN — not less room overall.{}",
                     c.states, c.free_now, c.lost,
                     c.free_legacy > 0 ? 100.0 * c.lost / c.free_legacy : 0.0,
                     c.lost == 0 ? "   ⚠ZERO — the correction did not land." : "");
    }

    // The robot's own pose, at the heading it is actually holding (body theta -> yaw).
    const float robot_yaw = step.robot_pose.theta + static_cast<float>(M_PI_2);
    ++yawfix_cycles_;
    const bool r_now = grid_planner_.pose_free(step.robot_pose.pos, robot_yaw);
    const bool r_was = grid_planner_.pose_free_legacy(step.robot_pose.pos, robot_yaw);
    yawfix_robot_now_blocked_ += (r_was and not r_now);
    yawfix_robot_now_free_ += (r_now and not r_was);
    const bool t_now = grid_planner_.pose_free(step.target.room_pos, step.target.yaw_rad);
    const bool t_was = grid_planner_.pose_free_legacy(step.target.room_pos, step.target.yaw_rad);
    yawfix_target_now_blocked_ += (t_was and not t_now);
    yawfix_target_now_free_ += (t_now and not t_was);

    // Report only when the two rasterisations DISAGREED about something the robot cared about. Steady
    // state should look steady: on an open floor they agree every cycle and this stays silent.
    const long disagreements = yawfix_robot_now_blocked_ + yawfix_robot_now_free_
                             + yawfix_target_now_blocked_ + yawfix_target_now_free_;
    if (disagreements > 0 and timestamp_ms - yawfix_log_ms_ >= 10000)
    {
        yawfix_log_ms_ = timestamp_ms;
        std::println("[footprint] yaw-correction monitor, {} cycles: at the ROBOT's own pose the "
                     "corrected body was refused {}x where the old one passed (and freed {}x); at the "
                     "TARGET, refused {}x / freed {}x. A 'refused at the robot' is the interesting one — "
                     "it means the body was already somewhere the old rasterisation thought was fine.",
                     yawfix_cycles_, yawfix_robot_now_blocked_, yawfix_robot_now_free_,
                     yawfix_target_now_blocked_, yawfix_target_now_free_);
    }
}

// See the header. One get_node plus three attribute reads per cycle, all mutex-guarded; the display
// decides whether the values are actually drawn, because only it knows whether our own higher-rate feed
// has spoken since the last cycle.
void ControllerSession::feed_external_velocity_trace(const ControllerWorldModel &world_model,
                                                    ControllerDisplay &display,
                                                    std::uint64_t timestamp_ms)
{
    float ref_adv = 0.f, ref_rot = 0.f, meas_adv = 0.f, meas_rot = 0.f;
    bool fresh = false;
    if (graph_)
        if (const auto rid = world_model.graph_state().robot_id; rid != 0)
            if (const auto robot_node = graph_->get_node(rid); robot_node.has_value())
            {
                ref_adv = graph_->get_attrib_by_name<robot_ref_adv_speed_att>(*robot_node).value_or(0.f);
                ref_rot = graph_->get_attrib_by_name<robot_ref_rot_speed_att>(*robot_node).value_or(0.f);
                // Read measured base speed (robot_current_*) as well, since robot_ref_* is only written by this agent.
                meas_adv = graph_->get_attrib_by_name<robot_current_advance_speed_att>(*robot_node).value_or(0.f);
                meas_rot = graph_->get_attrib_by_name<robot_current_angular_speed_att>(*robot_node).value_or(0.f);
                // Staleness against WHEN THE REFERENCE WAS WRITTEN, not against whether it is non-zero:
                // a commander holding still writes a legitimate 0, and that must not read as nobody driving.
                if (const auto ts = graph_->get_attrib_by_name<robot_ref_speed_timestamp_att>(*robot_node);
                    ts.has_value() and timestamp_ms >= *ts)
                    fresh = timestamp_ms - *ts <= kRefSpeedStaleMs;
            }
    display.update_velocity_trace_external(ref_adv, ref_rot, fresh, meas_adv, meas_rot);
}

// Hold the committed affordance standpoint for one approach so mid-flight viewpoint republishes do not
// move the goalposts before arrival. Released when last_target_info_ clears, node_id changes, or the
// producer withdraws our `executing` edge. Never applied to manual click targets.
void ControllerSession::hold_approach_commitment(ControllerPlanningStep &step, std::uint64_t timestamp_ms)
{
    if (not step.target.from_affordance or step.target.node_id == 0)
    { approach_commit_.reset(); return; }

    // ── THE EPOCH IS WHAT MAKES THIS A POSITION RATHER THAN A UNILATERAL ACT ─────────────────────
    // ★★★DEGRADATION FIRST, because it is the half that is easy to forget and it breaks the fleet if
    // it is wrong. nullopt means the producer has not been rebuilt against the new cortex header yet,
    // so it cannot publish an epoch and CANNOT SEE our executing edge either. Holding a commitment it
    // has no way to observe is exactly the silent divergence this whole change exists to abolish — so
    // with no epoch we do what the controller did before any of this: follow every republish.
    // Worse behaviour, honestly arrived at, and it disappears the moment that agent is rebuilt.
    const auto epoch = rc::AffordanceManager::producer_epoch(graph_, step.target.node_id);
    if (not epoch.has_value())
    {
        if (approach_commit_.has_value())
        {
            std::println("[approach] '{}' publishes no proposal epoch — a pre-rollout producer cannot see "
                         "our claim, so deferring would be invisible to it. Following its republishes "
                         "until it is rebuilt.", step.target.node_name);
            std::fflush(stdout);
        }
        approach_commit_.reset();
        return;
    }

    // A different affordance, or an approach that concluded since the last cycle, is a new epoch.
    if (approach_commit_.has_value()
        and (approach_commit_->node_id != step.target.node_id or not last_target_info_.has_value()))
        approach_commit_.reset();

    // A newer proposal than the one we hold is not a reason to reset the commitment — it is exactly the
    // case the commitment exists for. But an OLDER or equal epoch with a moved pose would mean the
    // producer rewrote content without bumping, which is a producer bug; take the new pose in that case
    // rather than pin the robot to something nobody is offering.
    if (approach_commit_.has_value() and approach_commit_->epoch > epoch.value())
        approach_commit_.reset();
    // Producer preemption: once our `executing` edge has been observed, its removal ends the commitment.
    if (approach_commit_.has_value())
    {
        if (rc::AffordanceManager::read_executing(graph_, step.target.node_id).has_value())
            approach_commit_->edge_seen = true;
        else if (approach_commit_->edge_seen)
        {
            std::println("[approach] '{}': the producer withdrew epoch {} (our executing edge is gone) — "
                         "adopting its offer, epoch {}", step.target.node_name, approach_commit_->epoch,
                         epoch.value());
            std::fflush(stdout);
            approach_commit_.reset();
        }
    }

    if (not approach_commit_.has_value())
    {
        approach_commit_ = ApproachCommitment{.node_id = step.target.node_id,
                                              .epoch = epoch.value(),
                                              .room_pos = step.target.room_pos,
                                              .yaw_rad = step.target.yaw_rad,
                                              .last_offer = step.target.room_pos,
                                              .deferred = 0};
        return;                                   // the first offer IS the commitment
    }

    // ★THE SAME EPSILON same_target_instance USES, and for the same reason: below it the two poses are
    // the same standpoint and there is nothing to defer. A second number here would let a move be
    // "different enough to replan" and "not different enough to defer" at once.
    constexpr float pos_eps_m = 0.05f;
    const Eigen::Vector2f offered = step.target.room_pos;
    const bool moved = (offered - approach_commit_->room_pos).cwiseAbs().maxCoeff() >= pos_eps_m;
    approach_commit_->last_offer = offered;
    if (not moved) return;

    // Count distinct republishes (moves >= pos_eps_m), not cycles.
    if ((offered - approach_commit_->last_offer_counted).cwiseAbs().maxCoeff() >= pos_eps_m)
    {
        ++approach_commit_->deferred;
        approach_commit_->last_offer_counted = offered;
    }
    step.target.room_pos = approach_commit_->room_pos;
    step.target.yaw_rad  = approach_commit_->yaw_rad;
    // Keep last_raw_target_pos_ equal to the committed epoch's pose so driving and arrival judge the same target.
    last_raw_target_pos_ = approach_commit_->room_pos;
    // Rate-limited: the producer re-offers continuously and one line per cycle would bury the run.
    if (timestamp_ms - approach_commit_log_ms_ >= 3000)
    {
        approach_commit_log_ms_ = timestamp_ms;
        std::println("[approach] '{}' is offering epoch {} at ({:.2f},{:.2f}), {:.2f} m from epoch {} which "
                     "this approach is executing ({:.2f},{:.2f}) — HOLDING ({} republishes). We publish what "
                     "we are driving to on the `executing` edge, so the producer can see the disagreement "
                     "and decide: wait, or withdraw. It is no longer ours to settle alone.",
                     step.target.node_name, epoch.value(), offered.x(), offered.y(),
                     (offered - approach_commit_->room_pos).norm(), approach_commit_->epoch,
                     approach_commit_->room_pos.x(), approach_commit_->room_pos.y(),
                     approach_commit_->deferred);
        std::fflush(stdout);
    }
}

// ── THE STANDPOINT, RE-ASKED IN THE LAST METRES AGAINST EVIDENCE THAT HAS NOT FADED ──────────────
// WHAT WAS ALREADY THERE, so this is not mistaken for a check that did not exist: the standpoint IS
// re-tested every cycle. set_world() re-rasterises the whole obstacle set each compute, and the repair
// in build_planning_step re-runs nearest_free / nearest_rotatable on the raw published pose. What was
// missing is not FREQUENCY, it is EVIDENCE. Every one of those tests reads the planner grid, and the
// grid's occupancy is rasterised from beliefs that DECAY — residual_concept's occupancy hulls above
// all. When the hull over a real object fades, the cells under it read free, `pose_free` answers "fine"
// and goes on answering "fine" however many times it is asked, and the robot drives at a standpoint
// inside something the map has forgotten. Re-asking a stale question faster cannot fix that.
//
// The live return cloud does not decay: it is re-measured every sweep and nothing has to believe in it.
// So in the last metres — where those returns actually carry information about the standpoint, rather
// than about whatever occludes it — the standpoint is asked again with the cloud admitted as evidence,
// and moved if the body placed there would be in contact.
//
// Three properties keep this from becoming its own fault:
//   ANCHORED at the standpoint, never at the robot, so the search is deterministic and the target
//     cannot chase the robot the way a robot-relative repair once did.
//   HELD once taken (approach_fix_), so a cloud that flickers at the boundary cannot make the goal
//     jitter — the fix is dropped when it stops being admissible, not when the evidence blinks.
//   BOUNDED by the same window it was noticed in: an affordance viewpoint dragged further than that is
//     no longer a viewpoint of that object, and a target we cannot repair is reported, not invented.
void ControllerSession::recheck_standpoint_on_approach(ControllerPlanningStep &step,
                                                       ControllerWorldModel &world_model,
                                                       ControllerObstacleTracker &obstacle_tracker,
                                                       const rc::TrajectoryController &path_controller,
                                                       std::uint64_t timestamp_ms)
{
    const float window = params_ != nullptr ? params_->affordance_approach_recheck_m : 0.f;
    if (window <= 0.f or not step.target.from_affordance) return;
    // Keyed by NAME, like the reachability repair: the name is the identity that survives every repair
    // that moves the pose, and it needs no tolerance to compare.

    // The anchor is the standpoint as the grid repair left it — that is the pose the robot is actually
    // driving to, and searching around anything else would be answering about a pose already rejected.
    const Eigen::Vector2f anchor = step.target.room_pos;
    // A held fix belongs to the pose it repaired. If that pose has moved further than the fix itself was
    // allowed to move, it is a different standpoint and the old correction is about a problem elsewhere.

    // Skip when already inside goal_threshold so the self-return blind spot around the robot never triggers a refusal loop.
    if ((step.robot_pose.pos - anchor).norm() <= path_controller.params.goal_threshold)
    {
        return;
    }
    // Close-in standpoint check (within affordance_approach_recheck_m): test hard occupancy including live
    // LiDAR-corroborated cells (standpoint_fit.h, Stage::ApproachWindow) and hand back Unreachable without re-siting.
    {
        if (window <= 0.f or (step.plan_origin - anchor).squaredNorm() > window * window) return;
        const auto d = rc::standpoint::decide_standpoint(grid_planner_, anchor, wants_final_facing(step.target), true,
                                                         target_contract_known_,
                                                         target_contract_.policy == rc::affordance::Policy::Reach,
                                                         rc::standpoint::Stage::ApproachWindow);
        if (d.action != rc::standpoint::Action::HandBack) return;
        const auto &f = d.fit;
        const bool turning = f.turning;
        const bool news = reach_unreachable_why_.empty();
        if (flag_standpoint_unreachable(std::format("occupancy belief: the body cannot take standpoint ({:.2f},{:.2f}) {} "
                                                    "(-log P(fits) {:.1f}) — handed back, not re-sited", anchor.x(), anchor.y(),
                                                    turning ? "through its facing turn" : "at any heading", f.nats))
            and news)
            std::println("[approach] '{}' — {:.2f} m out: a hard cell lies under the body at ({:.2f},{:.2f}); handing it back "
                         "to the producer (Task 3c: object and Reach standpoints are never re-sited under the policy)",
                         step.target.node_name, (step.plan_origin - anchor).norm(), anchor.x(), anchor.y());
        return;
    }
}

// ── Room look (room_look.h) ──────────────────────────────────────────────────────────────────────────────────
// Credits each cycle's camera pose to stay-level room-boundary coverage. Read by the entry look (in-place
// RelativeMotion turns after a crossing, before the next mission/explore decision) and the place look
// (afford_room arrival facing within tol_xy). Bounded by a 2*pi TurnBudget and resolvable gain.
void ControllerSession::sync_room_look(const ControllerWorldModel &world_model, std::uint64_t timestamp_ms,
                                       const std::optional<std::vector<Eigen::Vector2f>> &polygon)
{
    const auto &gs = world_model.graph_state();
    if (gs.room_id != room_look_room_id_)   // a new stay: nothing seen yet (a rename keeps the id, and the stay)
    {
        if (room_look_room_id_ != 0)
            std::println("[room-look] left the room ({:.1f} m of its boundary never faced by the camera)", room_look_.uncovered_length());
        room_look_.reset();
        room_look_gaze_.reset();
        room_look_place_budget_.reset();
        room_look_node_ = 0;
        room_look_warned_ = false;
        room_look_room_id_ = gs.room_id;
    }
    room_look_rig_.reset();
    if (graph_ == nullptr or gs.room_id == 0) return;
    // the camera model from the zed node: hfov = 2 atan(W / 2 fx) (the sensor's published intrinsics), the mount from robot->zed
    std::string missing;
    if (const auto zed = graph_->get_node("zed"); zed.has_value())
    {
        const auto fx = graph_->get_attrib_by_name<cam_rgb_focalx_att>(zed.value());
        const auto w = graph_->get_attrib_by_name<cam_rgb_width_att>(zed.value());
        if (fx.has_value() and w.has_value() and fx.value() > 0 and w.value() > 0)
        {
            room_look_.set_hfov(2.0 * std::atan(0.5 * static_cast<double>(w.value()) / static_cast<double>(fx.value())));
            room_look_sigma_.pixel = 1.0 / static_cast<double>(fx.value());   // the camera's angular resolution, rad per pixel
        }
        else missing = "the zed node has no cam_rgb_width / cam_rgb_focalx";
        if (not room_look_mount_.has_value() and world_model.inner_eigen() != nullptr and not gs.robot_name.empty())
            if (const auto T = world_model.inner_eigen()->get_transformation_matrix(gs.robot_name, "zed", 0); T.has_value())
            {
                const auto &M = T->matrix();
                room_look_mount_ = rc::look::P{M(0, 3), M(1, 3)};
                // the zed frame's y is its optical axis (ROBOT_GEOMETRY.md); its heading in the robot frame, relative to forward (+y)
                room_look_mount_yaw_ = std::atan2(M(1, 1), M(0, 1)) - std::numbers::pi / 2.0;
            }
        if (not room_look_mount_.has_value() and missing.empty()) missing = std::format("no {} -> zed transform", gs.robot_name);
    }
    else missing = "no zed node";
    // Missing camera model disables room look (logged once per stay); driving continues.
    if (not missing.empty())
    {
        if (not std::exchange(room_look_warned_, true))
            std::println("[room-look] DISABLED in '{}': {} — no camera coverage is credited and no look is turned", gs.room_name, missing);
        return;
    }
    if (polygon.has_value() and polygon->size() >= 3)
    {
        std::vector<rc::look::P> poly;
        poly.reserve(polygon->size());
        for (const auto &v : *polygon) poly.push_back({v.x(), v.y()});
        room_look_.set_polygon(poly);
    }
    if (const auto u = world_model.read_pose_uncertainty(timestamp_ms); u.has_value())
    {
        room_look_sigma_.xy = u->xy_std_m;
        room_look_sigma_.yaw = u->theta_std_rad;
    }
    if (const auto rp = world_model.read_robot_pose_latest(timestamp_ms); rp.has_value())
    {
        room_look_rig_ = room_look_rig_at(*rp);
        const auto cam = room_look_rig_->cam(room_look_rig_->theta);
        room_look_.add(cam, room_look_sigma_);
        if (room_look_entry_.has_value() and room_look_entry_turning_) room_look_entry_budget_.observe(cam.heading);   // observe only while turning
        if (room_look_node_ != 0) room_look_place_budget_.observe(cam.heading);
    }
}

rc::look::Rig ControllerSession::room_look_rig_at(const ControllerRobotPose &robot_pose) const
{
    return {.base = {robot_pose.pos.x(), robot_pose.pos.y()}, .theta = robot_pose.theta,
            .mount = room_look_mount_.value_or(rc::look::P{}), .mount_yaw = room_look_mount_yaw_};
}

// Match room_concept's own epistemic place (`afford_room`) by name so other room-parented affordances keep their own behaviour.
bool ControllerSession::is_room_place(const ControllerTargetInfo &target) const
{
    return target.from_affordance and target.node_name == "afford_room" and room_look_room_id_ != 0
           and target.parent_node_id == room_look_room_id_ and not wants_final_facing(target);
}

std::optional<double> ControllerSession::room_entry_next(double tol, bool first, const rc::look::EntryLook::ClearFn &clear, std::string &why)
{
    if (first)
    {
        room_look_entry_.emplace();
        room_look_entry_budget_.reset();
        room_look_entry_turning_ = false;
    }
    if (not room_look_entry_.has_value()) { why = "no entry look in progress"; return std::nullopt; }
    if (not room_look_rig_.has_value()) { why = "no camera model or no pose this cycle"; return std::nullopt; }
    if (not room_look_.has_polygon()) { why = "the room has no polygon yet"; return std::nullopt; }
    room_look_entry_budget_.last.reset();   // the next order's turning is measured from where it starts
    return room_look_entry_->next(room_look_.options(*room_look_rig_, room_look_sigma_), room_look_.covered_length(), clear, tol,
                                  room_look_entry_budget_, why);
}

std::optional<float> ControllerSession::room_look_for(const ControllerTargetInfo &target, const Eigen::Vector2f &robot_pos,
                                                      float tol_xy, float tol_yaw)
{
    const auto end = [&](const std::string &why) -> std::optional<float>
    {
        if (room_look_node_ != 0 and room_look_node_ == target.node_id)
            std::println("[room-look] '{}': place look ended — {} ({:.1f} m of the room's boundary still unfaced)", target.node_name, why,
                         room_look_.uncovered_length());
        if (room_look_node_ == target.node_id) room_look_node_ = 0;
        room_look_gaze_.reset();
        room_look_place_budget_.reset();
        return std::nullopt;
    };
    if (not is_room_place(target)) return std::nullopt;
    if ((robot_pos - target.room_pos).norm() > tol_xy) return std::nullopt;   // gated on the place's own arrival tolerance
    // Log pre-start refusal once per place.
    const auto refused = [&](const std::string &why) -> std::optional<float>
    {
        if (room_look_node_ != target.node_id and std::exchange(room_look_refused_node_, target.node_id) != target.node_id)
        {
            std::println("[room-look] '{}': no place look — {}", target.node_name, why);
            return std::nullopt;
        }
        return end(why);
    };
    if (params_ != nullptr and not params_->goal_facing_yaw_enabled) return refused("GoalFacingYawEnabled=false");   // the kill switch over every terminal turn
    if (not room_look_rig_.has_value()) return refused("no camera model");
    if (not grid_planner_.can_turn_here(target.room_pos)) return refused("the body cannot turn at the place");
    if (room_look_place_budget_.spent()) return end("a full turn: every heading has been faced");
    const auto cam = room_look_rig_->cam(room_look_rig_->theta);
    const auto aim = room_look_gaze_.step(room_look_.look_heading(*room_look_rig_, room_look_sigma_,
                                                                  rc::look::Coverage::aligner_step_max(room_look_.hfov(), tol_yaw)),
                                          cam.heading, tol_yaw);
    if (not aim.has_value()) return end("everything reachable from here has been faced");
    if (room_look_node_ != target.node_id)
    {
        room_look_node_ = target.node_id;
        room_look_place_budget_.reset();
        room_look_place_budget_.observe(cam.heading);
        std::println("[room-look] '{}': at the place — turning in place over what the camera has not faced this stay ({:.1f} m unfaced)",
                     target.node_name, room_look_.uncovered_length());
    }
    return static_cast<float>(std::remainder(*aim - room_look_mount_yaw_, 2.0 * std::numbers::pi));   // the BASE's forward heading
}

bool ControllerSession::wants_final_facing(const ControllerTargetInfo &target) const
{
    if (not target.from_affordance) return false;                       // a clicked point has no facing
    if (params_ != nullptr and not params_->goal_facing_yaw_enabled) return false;
    if (not target_contract_known_) return false;   // unknown policy ⇒ do not invent a rotation
    using P = rc::affordance::Policy;
    return target_contract_.policy == P::Servo or target_contract_.policy == P::Orient;
}

// Same spot, within the width of the robot: a standpoint half a body away from one that wedged is the
// same approach through the same gap, not a new opportunity.
const ControllerSession::UselessSpot *ControllerSession::known_useless_spot(const Eigen::Vector2f &pos,
                                                                           const std::uint64_t now_ms) const
{
    constexpr float kSameSpotM = 0.30f;
    for (const auto &s : useless_spots_)
    {
        // ★EXPIRED EVIDENCE IS NOT EVIDENCE. The failure was about a situation — an obstacle field, an
        // approach bearing, a pose — and those change. Past the producer's recovery time the veto must
        // be allowed to be wrong, or it outlives everything that justified it.
        if (now_ms >= s.when_ms and now_ms - s.when_ms > kUselessSpotMemoryMs) continue;
        if ((s.pos - pos).norm() <= kSameSpotM)
            return &s;
    }
    return nullptr;
}

void ControllerSession::remember_useless_spot(const Eigen::Vector2f &pos, const std::string &name,
                                             const std::uint64_t now_ms)
{
    std::erase_if(useless_spots_, [&](const UselessSpot &s)
                  { return now_ms >= s.when_ms and now_ms - s.when_ms > kUselessSpotMemoryMs; });
    for (auto &s : useless_spots_)
        if ((s.pos - pos).norm() <= 0.30f) { ++s.hits; s.when_ms = now_ms; return; }   // re-failed: restamp
    useless_spots_.push_back({pos, name, 1, now_ms});
    std::println("[controller] remembering ({:.2f},{:.2f}) as unreachable — {} spot(s) now known bad. "
                 "The producer is not told, so it will offer this again; we will not drive there again.",
                 pos.x(), pos.y(), useless_spots_.size());
}

// ── THE AFFORDANCE'S TARGET, FOR THE OVERLAY ─────────────────────────────────────────────────────
// last_target_info_ carries the standpoint AFTER select_target's repair, which is the one the robot is
// driving to and therefore the only one worth marking; the pre-repair value is a pose the controller
// has already rejected. The facing comes from wants_final_facing() rather than a second reading of the
// contract, so the overlay draws a heading exactly when the executor will turn to it.
std::optional<ControllerStandpoint> ControllerSession::current_standpoint() const
{
    if (not last_target_info_.has_value() or not last_target_info_->from_affordance)
        return std::nullopt;
    return ControllerStandpoint{.room_pos = last_target_info_->room_pos,
                                .yaw_rad = last_target_info_->yaw_rad,
                                .has_facing = wants_final_facing(*last_target_info_)};
}

// Resolved once per target, when it is SELECTED. Same read the executor performs at arrival, done
// early because the policy now decides behaviour before the robot gets there.
void ControllerSession::resolve_target_contract(const ControllerTargetInfo &target)
{
    // ★KEYED ON THE PROPOSAL, NOT THE NODE. `afford_calib` is ONE node re-armed for every step of a
    // twelve-step pivot, so a node-id key made this whole function run ONCE for the entire sequence:
    // the contract was never re-read (a producer that changed it mid-sequence would be ignored), and
    // last_look_succeeded_ — reset here precisely so a new affordance cannot inherit the last one's
    // verdict — was never reset between steps, leaving step N holding step N-1's answer.
    if (target.node_id == contract_for_node_id_ and target.epoch == contract_for_epoch_) return;
    contract_for_node_id_ = target.node_id;
    contract_for_epoch_ = target.epoch;
    // Reset anchor state on a new epoch so a re-offered cross starts a fresh claim.
    reset_anchor_cross_state();
    target_contract_ = {};
    target_contract_known_ = false;
    // ★A NEW AFFORDANCE HAS NOT LOOKED AT ANYTHING YET. Reset here, at the ONE place a new affordance
    // becomes current, rather than only where a look begins: a REACH affordance is consumed on arrival
    // and never runs a look at all, so a leftover `true` from the PREVIOUS affordance's successful look
    // made its dwell wait for confirming masks of an object it had never even turned toward. That is
    // the "arrives, does not look, waits for five masks that never come" failure — a flag whose reset
    // lived on a path the failing case does not take.
    last_look_succeeded_ = false;
    if (not graph_ or not target.from_affordance or target.node_id == 0) return;
    const auto n = graph_->get_node(target.node_id);
    if (not n.has_value()) return;
    std::string parent_type;
    if (target.parent_node_id != 0)
        if (const auto pn = graph_->get_node(target.parent_node_id); pn.has_value())
            parent_type = parent_contract_key(pn.value());
    target_contract_ = rc::affordance::read_contract(n.value(), parent_type);
    target_contract_known_ = true;
}

std::optional<float> ControllerSession::feedback_scalar(std::uint64_t node_id, const std::string &attr) const
{
    if (not graph_ or node_id == 0) return std::nullopt;
    const auto node = graph_->get_node(node_id);
    if (not node.has_value()) return std::nullopt;
    const auto &attrs = node->attrs();
    const auto it = attrs.find(attr);
    if (it == attrs.end()) return std::nullopt;
    return rc::affordance::detail::attr_scalar(it->second);
}

namespace
{
const char *compare_symbol(rc::affordance::CompareOp op)
{
    using CO = rc::affordance::CompareOp;
    switch (op) { case CO::LE: return "<="; case CO::EQ: return "=="; case CO::NE: return "!="; default: return ">="; }
}
}   // namespace

// ── THE AFFORDANCE PROGRAM, AS DATA ──────────────────────────────────────────────────────────────
// Built fresh each cycle from state that already exists — nothing here drives anything, and nothing
// here is allowed to. In particular the contract is read into a DISPLAY-ONLY copy: active_contract_ is
// still resolved exactly where it always was (on arrival, in execute_plan), because moving that would
// change when a policy takes effect. The panel just wants to show the program BEFORE it starts, so it
// reads the same node itself.
// Append one protocol line, bounded. Deduplicated on the text itself: the caller runs every cycle
// and most cycles say nothing new, so a transcript that recorded them all would bury the transitions
// it exists to show.
void ControllerSession::note_protocol(rc::AffordanceExecution::ProtocolLine::Side side,
                                      std::uint64_t t_ms, std::string text)
{
    if (text.empty()) return;
    // Deduplicate per speaker side so alternating speakers still deduplicate.
    auto &last_for_side = protocol_last_by_side_[static_cast<int>(side)];
    if (last_for_side == text) return;
    last_for_side = text;
    // ★ALSO TO DISK. A transcript that exists only behind a window dies with the window, and these
    // exchanges are seconds long -- by the time anyone opens the panel the interesting part is over.
    // It is also the only way to read the conversation when the panel says nothing, which is exactly
    // the case that needs explaining.
    if (not protocol_log_open_)
    {
        protocol_log_.open("affordance_protocol.log", std::ios::out | std::ios::trunc);
        protocol_log_open_ = protocol_log_.is_open();
    }
    if (protocol_log_open_)
    {
        using Side = rc::AffordanceExecution::ProtocolLine::Side;
        protocol_log_ << std::format("{} {:<9} {}\n", t_ms,
            side == Side::Producer ? "producer" : side == Side::Consumer ? "consumer" : "selector",
            text);
        protocol_log_.flush();
    }
    affordance_transcript_.push_back({t_ms, side, std::move(text)});
    // ★BOUNDED. This lives for the life of the agent; an unbounded vector behind a GUI is a leak that
    // only shows after an hour of driving. 200 lines is several minutes of a busy exchange.
    if (affordance_transcript_.size() > 200)
        affordance_transcript_.erase(affordance_transcript_.begin(),
                                     affordance_transcript_.begin() + 100);
}

void ControllerSession::update_affordance_view(const ControllerRobotPose &robot_pose,
                                               const rc::TrajectoryController::ControlOutput &o,
                                               bool output_enabled, float align_tol_rad,
                                               std::uint64_t now_ms)
{
    using Step = rc::AffordanceStepView;
    using S = rc::AffordanceStepView::State;
    rc::AffordanceExecution v;
    v.recent = affordance_recent_;
    v.transcript = affordance_transcript_;

    const bool on_affordance = last_target_info_.has_value() and last_target_info_->from_affordance;
    if (not on_affordance)
    {
        // Retire the live run into `recent` once, then keep showing the last steps: a window opened
        // after the fact must still say what happened.
        if (affordance_view_.active and not affordance_view_.affordance.empty())
        {
            affordance_recent_.insert(affordance_recent_.begin(),
                std::format("{} {:.1f}s {}", affordance_view_.affordance, affordance_view_.elapsed_s,
                            lockon_.locked() ? "locked" : lockon_.phase() == rc::LockOn::Phase::GiveUp
                                                            ? "gave up" : "reached"));
            if (affordance_recent_.size() > 4) affordance_recent_.resize(4);
        }
        affordance_view_.active = false;
        orient_overlay_visible_ = false;   // nothing is turning; do not leave a bearing on the map
        affordance_view_.recent = affordance_recent_;
        affordance_view_.transcript = affordance_transcript_;
        return;
    }

    // Key on (node_name, epoch) so a re-offered claim on the same node resets the timer and logs a fresh claim.
    if (affordance_view_.affordance != last_target_info_->node_name
        or affordance_epoch_ != last_target_info_->epoch)
    {
        affordance_epoch_ = last_target_info_->epoch;
        note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, now_ms,
                      std::format("claimed '{}' (proposal {})", last_target_info_->node_name,
                                  last_target_info_->epoch));
        affordance_started_ms_ = now_ms;
        affordance_step_since_ms_ = now_ms;
        affordance_prev_step_.clear();
        affordance_nav_total_m_ = std::max(0.05f, o.dist_to_goal);   // the distance this run began with
        // The contract is already resolved — build_planning_step does it when the target is selected,
        // because the policy decides real behaviour now and not just what this window draws.
    }

    orient_overlay_visible_ = false;   // re-armed below only while an Orient is the running policy
    v.active = true;
    v.affordance = last_target_info_->node_name;
    v.contract_known = target_contract_known_;
    v.policy = std::string(rc::affordance::to_string(target_contract_.policy));
    v.elapsed_s = static_cast<float>(now_ms - affordance_started_ms_) * 1e-3f;
    if (graph_ and last_target_info_->parent_node_id != 0)
        if (const auto pn = graph_->get_node_info(last_target_info_->parent_node_id); pn.has_value())
            v.object = pn->name();

    // ★THE FEEDBACK NODE, RESOLVED THE WAY THE CONTRACT SAYS — not taken from feedback_node_id_.
    // That member is only set at ARRIVAL (execute_plan), so gating the clause rows on it meant they
    // could not populate during the approach at all, and worse: it is not cleared between affordances,
    // so a leftover value would have shown this affordance's clauses evaluated against the PREVIOUS
    // object's node. read_contract already defaults feedback_node_id to the affordance's parent, which
    // is the same rule the executor applies — so applying it here needs no new convention.
    const std::uint64_t fb = target_contract_.feedback_node_id != 0 ? target_contract_.feedback_node_id
                                                                  : last_target_info_->parent_node_id;

    const bool servo = target_contract_.policy == rc::affordance::Policy::Servo;
    const bool orient = target_contract_.policy == rc::affordance::Policy::Orient;
    // The timeout clock only means anything once the servo loop owns it.
    if (servo and lockon_.active()) v.timeout_s = target_contract_.timeout_ms * 1e-3f;

    // The one reason that is worth saying on EVERY row it applies to: a command computed and discarded.
    // This is the failure that looks like every other failure from the outside.
    const bool cmd_nonzero = std::abs(o.adv) > 1e-3f or std::abs(o.rot) > 1e-3f;
    const std::string disarmed = (not output_enabled and cmd_nonzero)
        ? std::format("BASE OUTPUT DISARMED — commanding {:.2f} m/s, {:.2f} rad/s, all discarded",
                      o.adv, -o.rot)
        : std::string{};

    const bool navigating = not o.aligning and not o.goal_reached and not lockon_.active();
    const bool aligning = o.aligning;

    // 1. CLAIM — by the time anything else runs, this is behind us.
    // The yaw is only worth showing when something ACTS on it. A Reach carries a yaw in the target
    // struct like every other target does, but nothing consumes it — printing "facing 156 deg" for a
    // room waypoint states a requirement that does not exist.
    // ── AN ORIENT IS A DIFFERENT PROGRAM, NOT A REACH WITH HOLES IN IT ────────────────────────────
    // The pipeline below is a Reach: claim, navigate, align, arrive. An Orient never navigates and has
    // no standpoint, so rendering it there produced a chart that was mostly Skipped boxes and said
    // almost nothing about what the affordance actually does. The steps a program shows should come
    // from the CONTRACT, since that is where the producer wrote down what it wants done.
    //
    // What an Orient actually is: turn to a bearing, at a rate the producer may have named, and hold
    // there long enough to count. The completion is the arrival at the bearing when there is no
    // predicate -- which is exactly the case the calibration pivot uses, and the case that once
    // completed on cycle one having turned nothing.
    if (orient)
    {
        // yaw_rad is the forward heading; convert to body angle theta = yaw - pi/2 (goal_adapter.h).
        const float target_yaw = rc::policy::facing_yaw_to_theta(last_target_info_->yaw_rad);
        const float yaw_err = std::atan2(std::sin(target_yaw - robot_pose.theta),
                                         std::cos(target_yaw - robot_pose.theta));
        constexpr float kAligned = 0.05f;                  // the executor's own band
        const bool aligned = std::abs(yaw_err) < kAligned;
        orient_overlay_yaw_ = target_yaw;
        orient_overlay_visible_ = true;

        v.steps.push_back({.label = "claim affordance", .kind = Step::Kind::Pipeline,
                           .state = S::Done, .progress = -1.f,
                           .detail = std::format("rotate in place to {:.0f} deg",
                                                 target_yaw * 180.f / static_cast<float>(M_PI))});

        {
            // The rate is the producer's if it named one, ours otherwise -- and which of those it is
            // matters, because a manoeuvre capped by a servo tuning it was never meant for is the
            // defect this field was added to fix.
            const float asked = target_contract_.max_yaw_rate;
            const float cap   = asked > 0.f ? asked
                                            : (params_ ? params_->lockon_max_yaw_rps : 0.12f);
            Step st{.label = "turn to bearing", .kind = Step::Kind::Pipeline};
            st.state = aligned ? S::Done : S::Active;
            // Fraction of the way there, from wherever the turn started.
            st.progress = orient_start_err_rad_ > 1e-3f
                        ? std::clamp(1.f - std::abs(yaw_err) / orient_start_err_rad_, 0.f, 1.f) : -1.f;
            st.detail = std::format("{:+.0f} deg to go, {:.2f} rad/s cap ({})",
                                    yaw_err * 180.f / static_cast<float>(M_PI), cap,
                                    asked > 0.f ? "producer's rate" : "our servo cap");
            v.steps.push_back(std::move(st));
        }

        {
            Step st{.label = "hold aligned", .kind = Step::Kind::Stable};
            const int need = std::max(1, target_contract_.stable_n);
            st.state = not aligned ? S::Pending
                     : orient_stable_ >= need ? S::Done : S::Active;
            st.progress = std::clamp(static_cast<float>(orient_stable_) / static_cast<float>(need),
                                     0.f, 1.f);
            st.detail = std::format("{}/{} cycles inside {:.0f} deg", orient_stable_, need,
                                    kAligned * 180.f / static_cast<float>(M_PI));
            v.steps.push_back(std::move(st));
        }

        {
            // ★NAMED, because an Orient with NO predicate is the case that silently completed on the
            // first cycle standing still. A chart that does not say which rule is deciding cannot show
            // the difference between "arrived" and "never had to".
            Step st{.label = target_contract_.goal.empty() ? "complete: the bearing IS the goal"
                                                           : "complete: predicate holds",
                    .kind = Step::Kind::Terminal};
            st.state = S::Pending;
            st.detail = target_contract_.goal.empty()
                      ? "no completion predicate — arriving at the bearing completes it"
                      : std::format("{} clause(s) on the feedback node", target_contract_.goal.size());
            v.steps.push_back(std::move(st));
        }

        v.transcript = affordance_transcript_;
        affordance_view_ = v;
        return;
    }

    v.steps.push_back({.label = "claim affordance", .state = S::Done, .progress = -1.f,
                       .detail = wants_final_facing(*last_target_info_)
                           ? std::format("({:.2f},{:.2f}) facing {:.0f} deg",
                                         last_target_info_->room_pos.x(), last_target_info_->room_pos.y(),
                                         last_target_info_->yaw_rad * 180.f / static_cast<float>(M_PI))
                           : std::format("({:.2f},{:.2f}) — orientation not used",
                                         last_target_info_->room_pos.x(), last_target_info_->room_pos.y())});

    // 2. NAVIGATE — skipped by Orient, which is a rotation in place and has no (x,y) target at all.
    {
        Step s{.label = "navigate to standpoint"};
        if (orient) { s.state = S::Skipped; s.detail = "orient policy — no standpoint"; }
        else
        {
            const float remaining = o.dist_to_goal;
            s.state = navigating ? S::Active : S::Done;
            s.progress = std::clamp(1.f - remaining / affordance_nav_total_m_, 0.f, 1.f);
            s.detail = std::format("{:.2f} m to go of {:.2f}", remaining, affordance_nav_total_m_);
            if (navigating and not disarmed.empty()) s.blocked_why = disarmed;
        }
        v.steps.push_back(std::move(s));
    }

    // 3. ALIGN — and this is where the rotation the controller performs WITHOUT ANY OBSTACLE CHECK
    // becomes visible. rotation_sweep asks the question the arrival path never asks: is there room to
    // turn HERE, at the pose the robot actually stopped in, through every heading on the way.
    {
        Step s{.label = "align to facing yaw"};
        const float tol = align_tol_rad;
        const float err = o.goal_yaw_err_rad.value_or(0.f);
        // ★SKIPPED, NOT PENDING, when the executor is configured never to run it. want_facing in
        // ensure_current_plan is `from_affordance and goal_facing_yaw_enabled`, so with
        // GoalFacingYawEnabled=false the controller is handed no facing yaw and NEVER aligns. Showing
        // that as a pending step reads as "stuck here", which is the opposite of the truth.
        // Same rule the executor uses — wants_final_facing() — not a third copy of it. The reason is
        // worth distinguishing: "this policy has no final orientation" is a property of the affordance,
        // while the kill switch being off is a property of the run.
        const bool facing_enabled = wants_final_facing(*last_target_info_);
        if (not facing_enabled)
        {
            s.state = S::Skipped;
            const bool killed = params_ != nullptr and not params_->goal_facing_yaw_enabled;
            s.detail = killed
                ? "GoalFacingYawEnabled=false — disabled for this run"
                : std::format("policy '{}' has no final orientation", v.policy);
            v.steps.push_back(std::move(s));
        }
        else
        {
            s.state = aligning ? S::Active : (o.goal_reached or lockon_.active()) ? S::Done : S::Pending;
            if (o.goal_yaw_err_rad.has_value())
            {
                s.progress = std::clamp(1.f - std::abs(err) / std::max(1e-3f, std::abs(err) + tol), 0.f, 1.f);
                s.detail = std::format("yaw err {:.1f} deg (tol {:.1f})",
                                       err * 180.f / static_cast<float>(M_PI),
                                       tol * 180.f / static_cast<float>(M_PI));
            }
            if (aligning)
            {
                if (not disarmed.empty()) s.blocked_why = disarmed;
                else
                {
                    const float facing_now = std::remainder(robot_pose.theta + static_cast<float>(M_PI_2),
                                                            2.f * static_cast<float>(M_PI));
                    const auto sweep = grid_planner_.rotation_sweep(robot_pose.pos, facing_now,
                                                                    last_target_info_->yaw_rad);
                    if (not sweep.feasible)
                        s.blocked_why = std::format("NO ROOM TO TURN HERE — footprint does not fit at "
                                                    "{:.0f} deg on the way (tightest {:.3f} m). The terminal "
                                                    "rotation runs with no obstacle check.",
                                                    sweep.worst_heading_rad * 180.f / static_cast<float>(M_PI),
                                                    sweep.min_clearance_m);
                }
            }
            v.steps.push_back(std::move(s));
        }
    }

    // 4. SERVO — the contract's micro-search, only under a Servo policy.
    if (servo)
    {
        Step s{.label = "servo lock-on", .kind = Step::Kind::ServoLoop};
        const auto ph = lockon_.phase();
        v.phase = ph == rc::LockOn::Phase::Settle ? "settle" : ph == rc::LockOn::Phase::Step ? "step"
                : ph == rc::LockOn::Phase::Locked ? "locked" : ph == rc::LockOn::Phase::GiveUp ? "gave up"
                                                             : "idle";
        s.state = lockon_.locked() ? S::Done
                : ph == rc::LockOn::Phase::GiveUp ? S::Failed
                : lockon_.active() ? S::Active : S::Pending;
        if (fb != 0 and lockon_.active())
        {
            const auto r = read_servo_reading(fb);
            s.detail = std::format("err_x {:+.3f}  scalar {:.3f} -> {:.3f}{}",
                                   r.err_x, r.scalar, target_contract_.scalar_target,
                                   r.valid ? "" : "   [feedback INVALID — dithering to reacquire]");
            if (not disarmed.empty()) s.blocked_why = disarmed;
        }
        else if (s.state == S::Pending)
            s.detail = "waiting for arrival";
        v.steps.push_back(std::move(s));
    }
    else
        v.phase = o.goal_reached ? "reached" : aligning ? "aligning" : "driving";

    // 5. THE COMPLETION CLAUSES — one row each, straight from the contract, because they are per
    // affordance and a hardcoded list would describe a different program.
    if (target_contract_known_ and fb != 0)
    {
        for (const auto &c : target_contract_.goal)
        {
            Step s{.label = std::format("{} {} {:.3f}", c.attr, compare_symbol(c.op), c.value),
                   .kind = Step::Kind::Clause};
            const auto now = feedback_scalar(fb, c.attr);
            if (now.has_value())
            {
                const bool holds = rc::affordance::clause_ok(*now, c.op, c.value);
                s.state = holds ? S::Done : S::Active;
                s.detail = std::format("now {:.3f}{}", *now, holds ? "  OK" : "");
            }
            else
            {
                s.state = S::Pending;
                s.blocked_why = std::format("'{}' is not published on the feedback node", c.attr);
            }
            v.steps.push_back(std::move(s));
        }
        // The stability requirement is a step of its own: a predicate that keeps flickering true is not
        // the same as one that HOLDS, and without this row the difference is invisible.
        if (not target_contract_.goal.empty())
        {
            Step s{.label = "hold stable", .kind = Step::Kind::Stable};
            s.state = lockon_.locked() ? S::Done : lockon_.active() ? S::Active : S::Pending;
            // ★THE REQUIREMENT COMES FROM THE LOOP ITSELF once it is running. Before arrival there is no
            // loop to ask, so the selection-time contract is the best available answer — but the moment
            // the servo begins, the only number that means anything is the one it is counting against.
            const int needed = lockon_.active() or lockon_.done() ? lockon_.stable_needed()
                                                                  : target_contract_.stable_n;
            s.progress = needed > 0 ? std::clamp(static_cast<float>(lockon_.stable()) /
                                                 static_cast<float>(needed), 0.f, 1.f) : -1.f;
            s.detail = std::format("{} of {} consecutive", lockon_.stable(), needed);
            v.steps.push_back(std::move(s));
        }
    }

    // Per-step elapsed: time since the ACTIVE row last changed, so a stall reads as a growing number on
    // the row that is stalling.
    std::string active_label;
    for (const auto &s : v.steps) if (s.state == S::Active) { active_label = s.label; break; }
    if (active_label != affordance_prev_step_) { affordance_prev_step_ = active_label; affordance_step_since_ms_ = now_ms; }
    const float in_step = static_cast<float>(now_ms - affordance_step_since_ms_) * 1e-3f;
    for (auto &s : v.steps)
        s.elapsed_s = s.state == S::Active ? in_step : (s.state == S::Done ? 0.f : 0.f);

    affordance_view_ = std::move(v);
}

void ControllerSession::update_display(const std::optional<ControllerRobotPose> &robot_pose,
                                       ControllerDisplay &display,
                                       const ControllerObstacleVisuals &obstacle_polys,
                                       const ControllerPolygons &obstacle_rfe_points,
                                       int max_lidar_draw_points) const
{
    RC_STAGE("session.update_display");
    // Draw cloud and icon at the scan's own pose (no display-side dead-reckoning).
    const auto &icon_pose = robot_pose;
    const std::optional<Eigen::Affine2f> lidar_correction;

    // Interaction anchor overlay: drawn only while engaged on a fresh reading.
    {
        std::optional<ControllerDisplay::AnchorView> av;
        if (anchor_drawn_.has_value()
            and static_cast<std::int64_t>(rc::provenance::now_ms()) - anchor_drawn_->pose.stamp_ms <= rc::interaction::kAnchorStaleMs)
            av = ControllerDisplay::AnchorView{.centre = anchor_drawn_->pose.x.head<2>(), .yaw = anchor_drawn_->pose.x.z(),
                                               .width = anchor_drawn_->width_m, .predicted = anchor_drawn_->unseen_ms > 0};
        if (av.has_value() and cross_viz_.stamp_ms > 0
            and static_cast<std::int64_t>(rc::provenance::now_ms()) - cross_viz_.stamp_ms <= kCrossVizFreshMs)
            av->servo = ControllerDisplay::ServoView{
                .aim = cross_viz_.has_aim ? std::optional<Eigen::Vector2f>(cross_viz_.aim) : std::nullopt,
                .own_adv = cross_viz_.own_adv, .own_rot = cross_viz_.own_rot,
                .out_adv = cross_viz_.out_adv, .out_rot = cross_viz_.out_rot,
                .blockers = cross_viz_.blockers, .jambs = cross_viz_.jambs, .why = cross_viz_.why};
        display.set_anchor_overlay(av);
    }
    display.update(icon_pose,
                   room_polygon_,
                   current_plan_,
                   obstacle_polys,
                   obstacle_rfe_points,
                   current_target_room_,
                   last_display_wp_index_,
                   max_lidar_draw_points,
                   lidar_correction);

}

ControllerSession::DrivenCurve ControllerSession::driven_curve() const
{
    // The one curve the tracker drives: the point plan (click or affordance) fitted in plan_spline_.
    if (plan_spline_valid_ and plan_spline_.valid())
        return {DriveOwner::PointPlan, &plan_spline_, &plan_spline_.samples(),
                plan_spline_.control_points().size()};
    return {};
}

// ── Focus shadow log (focus_log.h) ───────────────────────────────────────────────────────────────────────────
// Computes rc::focus::select over the route being driven and appends one row per object to controller_focus.csv. Nothing reads the result.
// The file lives in the cwd like the controller's other live diagnostics and is registered with mission_.archive_on_stop when it is
// opened (the approach_diag.csv pattern), so a mission's rows are copied into its run folder at stop and a restart cannot lose them.
//   route    = the point plan's curve (driven_curve), else the door route's; none => nothing swept (rows logged, progress and r NaN)
//   progress = the tracker's arc length on the plan's curve, ABSENT outside PLAIN mode: then nothing is swept (never s = 0);
//              RouteFollower::progress() on the door route
//   target   = the plan's target: the door being crossed, else the approach order's object, else ""
// The selector runs every kFocusEveryCycles-th cycle (decimation in TIME, never in space); every row carries its cycle number.
void ControllerSession::log_focus(const ControllerRobotPose &robot_pose, const ControllerObstacleTracker &obstacle_tracker,
                                  const rc::TrajectoryController &path_controller)
{
    if (params_ == nullptr or not params_->focus_log) return;
    const std::uint64_t cycle = focus_cycle_++;
    if (cycle % rc::focus::kFocusEveryCycles != 0) return;
    const auto &soft = obstacle_tracker.soft_objects();
    const auto &labels = obstacle_tracker.soft_object_labels();
    constexpr std::string_view kPrefix = "object:";
    std::vector<rc::focus::ObjectIn> objects;
    objects.reserve(soft.size());
    for (std::size_t i = 0; i < soft.size() and i < labels.size(); ++i)
    {
        if (not labels[i].starts_with(kPrefix)) continue;
        std::string name = labels[i].substr(kPrefix.size());
        // node ids are stable for a node's life: resolve once per name (get_node returns a full node copy), keep only hits
        auto it = focus_ids_.find(name);
        if (it == focus_ids_.end() and graph_ != nullptr)
            if (const auto node = graph_->get_node_info(name); node.has_value())
                it = focus_ids_.emplace(name, static_cast<std::int64_t>(node->id())).first;
        const std::int64_t id = it != focus_ids_.end() ? it->second : 0;
        objects.push_back({id, std::move(name), soft[i].polygon, soft[i].risk_nats, soft[i].pos_cov});
    }

    const std::vector<Eigen::Vector2f> *curve_samples = nullptr;
    std::optional<double> progress;
    if (const DrivenCurve curve = driven_curve(); curve.valid() and curve.samples != nullptr)
    {
        curve_samples = curve.samples;
        if (const auto s = path_controller.tracker_arc_length(); s.has_value()) progress = static_cast<double>(*s);
    }
    else if (door_route_active_ and door_route_.valid())
    {
        curve_samples = &door_route_.path();
        // door_route_.progress() never advances (RouteFollower::advance() is not called on door_route_); the tracker is installed on
        // door_route_.spline() and path() is that spline's samples, so its arc length is on the same curve. No value = no sweep.
        if (const auto s = path_controller.tracker_arc_length(); s.has_value()) progress = static_cast<double>(*s);
    }

    const auto &body = policy_body_.has_value() ? *policy_body_ : approach_body_;
    const auto place_body = [&body](const Eigen::Vector2f &pos, float yaw) { return body.at_pose_yaw(pos, yaw, /*with_margin=*/false); };
    const double lookahead = path_controller.params.blockage_lookahead_m;
    std::string plan_target;
    if (door_passage_.active()) plan_target = door_passage_.view().door;
    else if (const auto ao = approach_order_.view(); ao.active) plan_target = ao.object;
    std::int64_t plan_target_id = 0;
    if (not plan_target.empty())
    {
        auto it = focus_ids_.find(plan_target);
        if (it == focus_ids_.end() and graph_ != nullptr)
            if (const auto node = graph_->get_node_info(plan_target); node.has_value())
                it = focus_ids_.emplace(plan_target, static_cast<std::int64_t>(node->id())).first;
        if (it != focus_ids_.end()) plan_target_id = it->second;
    }
    const auto rows = rc::focus::focus_cycle(curve_samples, progress, lookahead, place_body, objects, plan_target,
                                             params_->planner_clearance_pref_m);

    if (not focus_csv_open_)
    {
        focus_csv_.open("controller_focus.csv", std::ios::out | std::ios::trunc);
        focus_csv_.imbue(std::locale::classic());
        focus_csv_open_ = true;   // one attempt: an unwritable directory must not retry every cycle
        if (focus_csv_.is_open())
        {
            rc::focus::write_header(focus_csv_);
            mission_.archive_on_stop("controller_focus.csv");   // registered at open: a run that never logs archives nothing stale
            std::error_code ec;
            std::println("[focus] shadow log -> {}", std::filesystem::absolute("controller_focus.csv", ec).string());
        }
        else
            qWarning() << "[focus] cannot open controller_focus.csv in the working directory: the shadow log is OFF";
    }
    if (not focus_csv_.is_open()) return;
    rc::focus::write_rows(focus_csv_, static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count()),
                          cycle, progress.value_or(std::numeric_limits<double>::quiet_NaN()), robot_pose.pos.x(), robot_pose.pos.y(), robot_pose.theta, rows,
                          focus_plan_step_, plan_target, plan_target_id);
    if (const auto now = std::chrono::steady_clock::now(); now - focus_flush_at_ >= std::chrono::seconds(1))
    {
        focus_csv_.flush();
        focus_flush_at_ = now;
    }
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

// Complete the exact node captured when Unreachable was flagged (AffordanceManager::complete_claim),
// leaving any newer active claim untouched if selection has already moved on.
void ControllerSession::report_flagged_unreachable(rc::AffordanceManager &affordance_manager)
{
    if (reach_unreachable_why_.empty()) return;
    // Keep "Reach standpoint handed back" phrasing for Reach; object standpoints log "object".
    std::println("[controller] {} standpoint handed back — {} — reporting Unreachable to the producer",
                 (target_contract_known_ and target_contract_.policy == rc::affordance::Policy::Reach) ? "Reach" : "object",
                 reach_unreachable_why_);
    std::fflush(stdout);
    const bool named_is_current = reach_unreachable_node_ == 0 or affordance_manager.current_name() == reach_unreachable_name_;
    if (reach_unreachable_node_ == 0)
        affordance_manager.mark_reached(graph_, rc::affordance::Outcome::Unreachable);
    else if (not affordance_manager.complete_claim(graph_, reach_unreachable_node_, rc::affordance::Outcome::Unreachable))
        std::println("[controller] '{}' is no longer our claim (released or re-offered meanwhile) — the verdict has nothing to "
                     "complete", reach_unreachable_name_);
    reach_unreachable_why_.clear();
    reach_unreachable_node_ = 0;
    reach_unreachable_name_.clear();
    if (not named_is_current) return;   // the claim being driven now is another one: its route and state are its own
    route_dropped_ = true;
    approach_commit_.reset();
    reset_anchor_cross_state();      // claim ended: re-offer starts fresh
    contract_for_node_id_ = 0;       // ...and is resolved again even if the producer keeps the same epoch
    no_route_since_ms_ = 0;
}

void ControllerSession::report_unreachable_if_no_route(rc::AffordanceManager &affordance_manager,
                                                       const TimeSource &time_source)
{
    report_flagged_unreachable(affordance_manager);
    // Last-resort liveness fallback: if no route persists past kNoRouteReportMs (5 s, FLAGGED liveness constant),
    // drop a manual target or report Unreachable to the affordance producer.
    if (no_route_since_ms_ != 0 and time_source() - no_route_since_ms_ > rc::policy::kNoRouteReportMs)
    {
        // Manual targets have no producer, so drop them directly rather than blocking affordances.
        if (manual_target_room_.has_value())
        {
            std::println("[controller] no route for {:.1f} s to the manual target ({:.2f},{:.2f}) — dropping it",
                         (time_source() - no_route_since_ms_) / 1000.0,
                         manual_target_room_->x(), manual_target_room_->y());
            std::fflush(stdout);
            end_manual_target(ManualTargetEnd::NoRoute);
            manual_target_room_.reset();
            manual_target_origin_room_.reset();
            manual_target_dirty_ = false;
            current_target_room_.reset();
            current_plan_.reset();
            plan_spline_valid_ = false;
            last_target_info_.reset();
            route_dropped_ = true;
            approach_commit_.reset();
            no_route_since_ms_ = 0;
            return;
        }
        std::println("[controller] no route for {:.1f} s — reporting Unreachable to the producer",
                     (time_source() - no_route_since_ms_) / 1000.0);
        std::fflush(stdout);
        affordance_manager.mark_reached(graph_, rc::affordance::Outcome::Unreachable);
        route_dropped_ = true;
        approach_commit_.reset();
        no_route_since_ms_ = 0;
    }
}

// Shared point-target arrival protocol (used by both tracker and local policy).
bool ControllerSession::consume_goal_reached(bool goal_reached, const ControllerRobotPose &robot_pose,
                                             rc::TrajectoryController &path_controller,
                                             ControllerObstacleTracker &obstacle_tracker,
                                             ControllerMotionCommander &motion_commander, ControllerDisplay &display,
                                             rc::AffordanceManager &affordance_manager, const TimeSource &time_source)
{
    // Verify genuine physical arrival by distance, not path-active state (which clears on arrival and is also
    // false on an empty path): robot must be within goal_threshold + circumscribed radius of the target and
    // within arrival_band + last_repair_applied_m_ of the producer's published standpoint (except approach-only
    // targets, which complete as Unreachable).
    const float d_here =
        last_target_info_.has_value()
            ? (last_target_info_->room_pos - robot_pose.pos.head<2>().cast<float>()).norm()
            : std::numeric_limits<float>::infinity();
    const float d_published =
        (last_target_info_.has_value() and last_raw_target_pos_.has_value())
            ? (*last_raw_target_pos_ - robot_pose.pos.head<2>().cast<float>()).norm()
            : d_here;
    const float arrival_band = path_controller.goal_threshold() + approach_body_.circumscribed_radius();
    const bool arrival_is_real =
        not last_target_info_.has_value() or not last_target_info_->from_affordance
        or (target_is_approach_only_ ? d_here <= arrival_band
                                     : (d_here <= arrival_band
                                        and d_published <= arrival_band + last_repair_applied_m_));
    // ★AUDIT EVERY ARRIVAL DECISION, both verdicts. "Reached" is the claim the producer trusts, so the
    // operands that produced it have to be on disk: which pose the test measured against (the REPAIRED
    // target, not the published cell), how far the robot was from EACH, and whether a path existed at
    // all — compute() reports goal_reached with an empty path, which is not an arrival.
    if (goal_reached)
        audit_standpoint("arrival", time_source(),
                         last_raw_target_pos_.value_or(
                             last_target_info_.has_value() ? last_target_info_->room_pos
                                                           : robot_pose.pos.head<2>().cast<float>()),
                         last_target_info_.has_value() ? last_target_info_->room_pos
                                                       : robot_pose.pos.head<2>().cast<float>(),
                         robot_pose.pos.head<2>().cast<float>(),
                         path_controller.is_active() ? "path-active" : "no-path",
                         current_plan_.has_value() ? "plan" : "no-plan",
                         target_is_new_ ? 1 : 0, 1, arrival_is_real ? 1 : 0);
    if (goal_reached and arrival_is_real)
    {
        // Reached an affordance pose. Resolve its contract (type-level defaults + per-node
        // overrides). A Servo policy runs the lock-on micro-search to satisfy the contract's
        // completion predicate before consuming the target; Reach (and non-affordance targets like a
        // mouse click) finalise immediately.
        bool want_servo = false;
        if (params_ && params_->lockon_enabled && graph_
            && last_target_info_.has_value() && last_target_info_->from_affordance && active_target_id_ != 0)
        {
            if (const auto aff_node = graph_->get_node(active_target_id_); aff_node.has_value())
            {
                // Resolve the contract from the PARENT object's type (stable across affordance-node
                // renames on restart), not the affordance node name.
                std::string parent_type;
                if (last_target_info_->parent_node_id != 0)
                    if (const auto pn = graph_->get_node(last_target_info_->parent_node_id); pn.has_value())
                        parent_type = parent_contract_key(pn.value());
                active_contract_ = rc::affordance::read_contract(aff_node.value(), parent_type);
                feedback_node_id_ = active_contract_.feedback_node_id != 0
                                  ? active_contract_.feedback_node_id
                                  : last_target_info_->parent_node_id;   // default: the parent object
                want_servo = active_contract_.policy == rc::affordance::Policy::Servo
                          && feedback_node_id_ != 0;
            }
        }
        if (want_servo)
        {
            qInfo() << "[affordance]" << last_target_info_->node_name.c_str()
                    << "reached -> SERVO lock-on | feedback node" << feedback_node_id_
                    << "| goal clauses" << static_cast<int>(active_contract_.goal.size())
                    << "| timeout(ms)" << active_contract_.timeout_ms;
            last_look_succeeded_ = false;   // this look has not happened yet; do not inherit the last one's
            lockon_.begin(time_source(), active_contract_.scalar_target,
                          active_contract_.stable_n, active_contract_.timeout_ms);
            path_controller.stop();
            if (step_lockon(robot_pose, path_controller, obstacle_tracker, motion_commander, time_source))
                finalize_reached(affordance_manager, path_controller, motion_commander, display,
                             robot_pose.pos, time_source());
            return true;
        }
        // When already within the arrival band on the first cycle, complete as SATISFIED without
        // dwelling (there is no new acquisition to wait for, and refusing would livelock the
        // producer). Require d_to_standpoint <= goal_threshold() because goal_reached is also true
        // when the follower has no path yet.
        const float d_to_standpoint =
            last_target_info_.has_value()
                ? (last_target_info_->room_pos - robot_pose.pos.head<2>().cast<float>()).norm()
                : std::numeric_limits<float>::infinity();
        // ★ONCE PER STANDPOINT. Without this the branch re-fires every cycle (see instant_completed_at_).
        // Cleared when the robot leaves, so a genuine later re-offer of the same cell still works.
        const bool already_instant_done =
            instant_completed_at_.has_value()
            and (last_target_info_.has_value()
                 and (last_target_info_->room_pos - *instant_completed_at_).norm() < 0.30f);
        if (instant_completed_at_.has_value()
            and (robot_pose.pos.head<2>().cast<float>() - *instant_completed_at_).norm() > 0.60f)
            instant_completed_at_.reset();        // moved away: the cell may legitimately return
        if (target_is_new_ and last_target_info_.has_value() and last_target_info_->from_affordance
            and d_to_standpoint <= path_controller.goal_threshold()
            and not already_instant_done
            and not target_is_approach_only_    // an approach pose is ours, never the producer's: not SATISFIED
            and rc::controller::arrival_alone_completes(active_contract_))   // a goal about the WORLD is waited for / judged below
        {
            instant_completed_at_ = last_target_info_->room_pos;
            qInfo() << "[affordance]" << last_target_info_->node_name.c_str()
                    << "reached on the first cycle at" << d_to_standpoint
                    << "m — already at this standpoint. Completing as SATISFIED without the dwell.";
            finalize_reached(affordance_manager, path_controller, motion_commander, display,
                             robot_pose.pos, time_source(), /*allow_dwell=*/false);
            return true;
        }
        // Reaching an approach pose is a new vantage, not a verdict: drop the plan and failure record
        // so the next cycle re-asks the planner for the real standpoint from here. Each approach ends
        // strictly closer to the goal, so this cannot cycle on an unchanged map.
        if (target_is_approach_only_)
        {
            std::println("[controller] '{}' — approach ended at ({:.2f},{:.2f}); re-asking the planner for the "
                         "real standpoint from here before giving any verdict",
                         last_target_info_.has_value() ? last_target_info_->node_name : std::string{"?"},
                         robot_pose.pos.x(), robot_pose.pos.y());
            audit_standpoint("approach-end-retry", time_source(),
                             last_raw_target_pos_.value_or(robot_pose.pos.head<2>().cast<float>()),
                             last_target_info_.has_value() ? last_target_info_->room_pos
                                                           : robot_pose.pos.head<2>().cast<float>(),
                             robot_pose.pos.head<2>().cast<float>(), "approach", "", -1, 1, 1);
            route_failure_.clear();
            unroutable_fix_.reset();
            target_is_approach_only_ = false;
            current_plan_.reset();
            plan_spline_valid_ = false;
            path_controller.stop();
            motion_commander.stop_robot();
            return true;
        }
        // Already waiting on a Reach goal: step the wait here too, since the policy drive can
        // re-signal arrival every cycle.
        if (active_target_id_ != 0 and reach_wait_target_ == active_target_id_ and last_target_info_.has_value())
        {
            if (step_orient(robot_pose, path_controller, obstacle_tracker, motion_commander, time_source,
                            last_target_info_->yaw_rad))
            {
                reach_wait_target_ = 0;
                finalize_reached(affordance_manager, path_controller, motion_commander, display, robot_pose.pos, time_source());
            }
            return true;
        }
        // A Reach whose goal requires stillness (max_observe_vel > 0): keep the claim and wait at the
        // standpoint via reach_wait_target_ rather than completing immediately.
        if (active_target_id_ != 0 and reach_wait_target_ != active_target_id_
            and active_contract_.policy == rc::affordance::Policy::Reach and not active_contract_.goal.empty()
            and active_contract_.max_observe_vel > 0.f)
        {
            const std::uint64_t fb = active_contract_.feedback_node_id != 0
                                         ? active_contract_.feedback_node_id
                                         : (last_target_info_.has_value() ? last_target_info_->parent_node_id : 0);
            // Do not guard entry with `not goal_met(fb)`: the wait demands stable_n consecutive cycles,
            // so a genuinely satisfied goal finishes cleanly without tripping on an uninitialized attribute.
            if (fb != 0)
            {
                reach_wait_target_ = active_target_id_;
                feedback_node_id_ = fb;
                orient_start_ms_.reset();
                orient_stable_ = 0;
                path_controller.stop();
                motion_commander.stop_robot();
                std::println("[affordance] {} reached — its goal is the world's to bring about: holding the claim and WAITING at the "
                             "standpoint (until the goal holds, or {:.0f} s)",
                             last_target_info_.has_value() ? last_target_info_->node_name : std::string{"?"},
                             active_contract_.timeout_ms * 1e-3);
                return true;
            }
        }
        // A Reach with a non-empty goal that does not ask for stillness is judged at arrival against its
        // feedback node so finalize_reached reads the true predicate result. An empty goal means arrival
        // itself is the goal.
        if (not active_contract_.goal.empty())
        {
            const std::uint64_t fb = active_contract_.feedback_node_id != 0
                                         ? active_contract_.feedback_node_id
                                         : (last_target_info_.has_value() ? last_target_info_->parent_node_id : 0);
            last_look_succeeded_ = goal_met(fb);
        }
        qInfo() << "[affordance]" << (last_target_info_.has_value() ? last_target_info_->node_name.c_str() : "?")
                << "reached -> REACH (consume immediately)" << (active_contract_.goal.empty() ? "" : last_look_succeeded_ ? "| goal holds" : "| goal does NOT hold");
        audit_standpoint("arrival-end", time_source(),
                         last_raw_target_pos_.value_or(robot_pose.pos.head<2>().cast<float>()),
                         last_target_info_.has_value() ? last_target_info_->room_pos
                                                       : robot_pose.pos.head<2>().cast<float>(),
                         robot_pose.pos.head<2>().cast<float>(), "standpoint", "", -1, 1, 1);
        finalize_reached(affordance_manager, path_controller, motion_commander, display,
                         robot_pose.pos, time_source(), /*allow_dwell=*/true);
        return true;
    }
    return false;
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

// ─── Lock-on micro-search ─────────────────────────────────────────────────────

// The perception producer's monotonic frame counter, so the servo can wait for looks taken AFTER the
// base stopped instead of guessing the pipeline's latency with a fixed dwell. -1 when unavailable, and
// the servo then falls back to that dwell — the controller must not need the retina to run.
// A COUNTER, not a timestamp, on purpose: mask_timestamp_ms is the camera's clock and this is the
// controller's, and nothing in the fleet guarantees the two agree. A counter needs no such agreement.
// mask_frame_id advances on every published camera frame even when the scene is empty, so "2 new
// frames" means two genuine looks, not two detections.
// One pass over the newest masks frame: did it carry a mask of the object this dwell is waiting on?
// Counts at most once per PRODUCER FRAME (guarded on mask_frame_id), so the number means "separate
// looks that confirmed it" and not "control cycles that happened to run while one frame sat there" —
// at 20 Hz against a ~15 Hz producer the second would reach 5 off a single sighting.
void ControllerSession::count_dwell_mask_hits()
{
    if (not graph_ or dwell_feedback_node_ == 0 or dwell_goal_.empty())
        return;
    // For chair_front_seen contracts, count distinct advances of chair_front_seen_frame on the
    // feedback node (ignoring the frame standing when the dwell began) so each increment is one
    // front-camera look rather than a latched panorama detection.
    if (std::ranges::any_of(dwell_goal_, [](const rc::affordance::GoalClause &c) { return c.attr == "chair_front_seen"; }))
    {
        const auto feedback = graph_->get_node(dwell_feedback_node_);
        if (not feedback.has_value()) return;
        const auto seen_frame = graph_->get_attrib_by_name<chair_front_seen_frame_att>(feedback.value());
        if (seen_frame.has_value() and seen_frame.value() >= 0 and seen_frame.value() != dwell_last_mask_frame_)
        {
            const bool first = dwell_last_mask_frame_ < 0;   // the frame already standing when the dwell began is not a new look
            dwell_last_mask_frame_ = seen_frame.value();
            if (not first) ++dwell_mask_hits_;
        }
        return;
    }
    // Pace dwell counts by the front camera's mask_frame_id (one check per published frame, not per
    // control cycle) and judge completion using the contract's goal predicate on the feedback node.
    const auto masks_id = front_mask_node_id();
    if (not masks_id.has_value())
        return;
    const auto masks = graph_->get_node(*masks_id);
    if (not masks.has_value())
        return;
    const auto frame = graph_->get_attrib_by_name<mask_frame_id_att>(masks.value());
    if (not frame.has_value() or frame.value() == dwell_last_mask_frame_)
        return;
    dwell_last_mask_frame_ = frame.value();

    const auto feedback = graph_->get_node(dwell_feedback_node_);
    if (not feedback.has_value())
        return;
    if (rc::affordance::evaluate_goal(feedback.value(), dwell_goal_))
        ++dwell_mask_hits_;
}

// Id of the front camera's mask node, discovered through the rgbd cameras (never by name) and cached: the
// discovery builds a CameraAPI, too heavy for a per-cycle call. Re-discovered when the cached node is gone.
std::optional<std::uint64_t> ControllerSession::front_mask_node_id() const
{
    if (not graph_)
        return std::nullopt;
    if (front_mask_node_id_ != 0 and graph_->has_node(front_mask_node_id_))
        return front_mask_node_id_;
    front_mask_node_id_ = 0;
    if (const auto ref = rc::masks::find_front_mask_node(*graph_); ref.has_value())
        front_mask_node_id_ = ref->id;
    return front_mask_node_id_ != 0 ? std::optional{front_mask_node_id_} : std::nullopt;
}

int ControllerSession::masks_frame_seq() const
{
    if (not graph_)
        return -1;
    const auto ref = front_mask_node_id();
    if (not ref.has_value())
        return -1;
    const auto node = graph_->get_node(*ref);
    if (not node.has_value())
        return -1;
    const auto id = graph_->get_attrib_by_name<mask_frame_id_att>(node.value());
    return id.has_value() ? id.value() : -1;
}

// Fill the normalised servo Reading from the contract-named feedback attributes (object-agnostic).
rc::LockOn::Reading ControllerSession::read_servo_reading(std::uint64_t feedback_node_id) const
{
    rc::LockOn::Reading r;
    if (!graph_ || feedback_node_id == 0)
        return r;
    const auto node = graph_->get_node(feedback_node_id);
    if (!node.has_value())
        return r;
    const auto &attrs = node->attrs();
    const auto &c = active_contract_;

    r.valid = c.valid_attr.empty();   // no gate attr ⇒ always valid
    if (!c.valid_attr.empty())
        if (const auto it = attrs.find(c.valid_attr); it != attrs.end())
            if (const auto v = rc::affordance::detail::attr_scalar(it->second)) r.valid = *v != 0.0f;
    if (!c.scalar_attr.empty())
        if (const auto it = attrs.find(c.scalar_attr); it != attrs.end())
            if (const auto v = rc::affordance::detail::attr_scalar(it->second)) r.scalar = *v;
    if (!c.err_vec_attr.empty())
        if (const auto it = attrs.find(c.err_vec_attr); it != attrs.end() && it->second.selected() == 3)
        {
            const auto &v = it->second.float_vec();
            if (v.size() >= 1) r.err_x = v[0];
            if (v.size() >= 2) r.err_y = v[1];
        }
    return r;
}

// Evaluate the contract's completion predicate against the current feedback-node attributes.
bool ControllerSession::goal_met(std::uint64_t feedback_node_id) const
{
    if (!graph_ || feedback_node_id == 0)
        return false;
    const auto node = graph_->get_node(feedback_node_id);
    if (!node.has_value())
        return false;
    // The look is "done" only when the contract clauses hold AND the base is quiet enough for a clean,
    // motion-free observation (no blur / pose smear). max_observe_*=0 → stillness not required.
    return rc::affordance::evaluate_goal(node.value(), active_contract_.goal) && robot_still();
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

void ControllerSession::update_overlay_extrapolation(const ControllerWorldModel &world_model,
                                                     const ControllerRobotPose &robot_pose,
                                                     std::uint64_t timestamp_ms,
                                                     const std::optional<std::int64_t> &rt_block_lead_ms,
                                                     std::int64_t rt_twist_fix_dt_ms,
                                                     const ControllerObstacleTracker &obstacle_tracker)
{
    if (!params_)
        return;
    if (!overlay_lidar_ts_ms_.has_value() || timestamp_ms <= *overlay_lidar_ts_ms_)
        return;

    const std::uint64_t gap_ms = timestamp_ms - *overlay_lidar_ts_ms_;   // lidar staleness
    // Time since the pose value last moved by more than epsilon (large when stationary), NOT pose
    // latency. For scan staleness use gap_ms (t_ms - lidar_ts).
    const std::uint64_t pose_unchanged_ms = timestamp_ms >= last_pose_change_ms_ ? timestamp_ms - last_pose_change_ms_ : 0;

    // RT-staleness probe: the room←robot pose the tree returns at "now" vs at the lidar stamp. If
    // RTdelta≈0 while the robot moves, the upstream pose feed is stale/clamped — the real lag source.
    float rt_delta = -1.f;
    if (const auto pose_now_rt = world_model.read_robot_pose_in_room(timestamp_ms, std::nullopt);
        pose_now_rt.has_value())
        rt_delta = (pose_now_rt->pos - robot_pose.pos).norm();

    // Commanded (robot_ref_*) vs measured (robot_current_*) base velocity, read from the shared graph,
    // so the joystick/actuation sign can be checked against the robot's actual rotation. cmd_* is the
    // reference written by whoever commands (controller / joystick path); cur_* is the measured motion
    // (robot_concept writes it from the FullPose estimator). Same-sign rotation ⇒ consistent.
    float cmd_adv = 0.f, cmd_rot = 0.f, cur_adv = 0.f, cur_rot = 0.f;
    if (graph_)
    {
        if (const auto rid = world_model.graph_state().robot_id; rid != 0)
            if (auto robot_node = graph_->get_node(rid); robot_node.has_value())
            {
                cmd_adv = graph_->get_attrib_by_name<robot_ref_adv_speed_att>(*robot_node).value_or(0.f);
                cmd_rot = graph_->get_attrib_by_name<robot_ref_rot_speed_att>(*robot_node).value_or(0.f);
                cur_adv = graph_->get_attrib_by_name<robot_current_advance_speed_att>(*robot_node).value_or(0.f);
                cur_rot = graph_->get_attrib_by_name<robot_current_angular_speed_att>(*robot_node).value_or(0.f);
            }
    }

    // CSV (lazy-open + header, truncated each run), throttled to ~10 Hz.
    if (!params_->overlay_csv_path.empty() && timestamp_ms - overlay_csv_last_ms_ >= 100)
    {
        overlay_csv_last_ms_ = timestamp_ms;
        if (!overlay_csv_open_)
        {
            overlay_csv_.open(params_->overlay_csv_path, std::ios::out | std::ios::trunc);
            overlay_csv_.imbue(std::locale::classic());  // decimal POINT regardless of LANG (CLAUDE.md)
            if (overlay_csv_.is_open())
                overlay_csv_ << "t_ms,lidar_ts,gap_ms,pose_unchanged_ms,vx,vy,omega,RTdelta_m,"
                                "cmd_adv,cmd_rot,cur_adv,cur_rot,rt_lead_ms,rt_fix_dt_ms,"
                                "twist_pred_dt_ms,twist_pred_err_m,twist_pred_err_deg,"
                                // rt_outcome: 0 Exact, 1 Interpolated, 2 Extrapolated, 3 Clamped, 4 Stale
                                // (worst edge in the chain; 4 is expected because root->Shadow is written
                                // once at bootstrap; 3 means a live ring failed to bracket the query).
                                // rt_gap_ms: signed ms outside the ring (+ past newest block); non-zero
                                // with twist repair (rt_fix_dt_ms) is healthy.
                                "rt_outcome,rt_gap_ms,rt_stale_edges,"
                                // ★THE PER-CONSUMER POSE SPLIT, MEASURED. How far the FRESH pose given
                                // to the control law sits from the SCAN-ALIGNED one everything else
                                // uses — i.e. the correction the split actually applies, in metres.
                                // 0 means the tree had nothing fresher and the two are the same pose,
                                // which is also what this column reads when TrackerUsesLatestPose is
                                // false. Multiply by the (1/L^2)=2.78 rad/s per metre feedback gain to
                                // read it as the demand the loop is no longer making on stale evidence.
                                "tracker_pose_lead_m,"
                                // ★THE FORWARD GUESS, GRADED. Three cycles in four the pose used here
                                // was not measured at the scan instant — it was the last measured pose
                                // nudged along the robot's velocity. These columns are that nudge
                                // marked against the real pose for the SAME instant, once the ring
                                // caught up: err_m/err_deg are how far the guess was off, dt_ms is how
                                // far it had been nudged. Blank on cycles where nothing settled (no
                                // guess was outstanding, or the ring has not reached it yet) — blank
                                // means "not measured this cycle", NEVER zero, which would read as a
                                // perfect guess.
                                "extrap_check_dt_ms,extrap_check_err_m,extrap_check_err_deg\n";
            // Announce the resolved absolute path (it's a relative path → lands in the process CWD,
            // which is easy to miss), or the failure — so this is never silently a no-op again.
            std::error_code ec;
            const auto abs_path = std::filesystem::absolute(params_->overlay_csv_path, ec).string();
            std::cout << "[OverlayExtrap] CSV " << (overlay_csv_.is_open() ? "writing to " : "FAILED to open ")
                      << abs_path << std::endl;
            overlay_csv_open_ = true;
        }
        if (overlay_csv_.is_open())
        {
            overlay_csv_ << timestamp_ms << ',' << *overlay_lidar_ts_ms_ << ',' << gap_ms << ',' << pose_unchanged_ms << ','
                         << room_vel_.vx << ',' << room_vel_.vy << ',' << room_vel_.omega << ','
                         << rt_delta << ','
                         << cmd_adv << ',' << cmd_rot << ',' << cur_adv << ',' << cur_rot << ','
                         // empty (not 0) when the ring carries no timestamps at all — that is a
                         // different failure from "the feed is level with the scan".
                         << (rt_block_lead_ms.has_value() ? std::to_string(*rt_block_lead_ms) : std::string{}) << ','
                         // signed ms the twist walked the pose onto the scan (0 = query was inside
                         // the ring, nothing to repair). |rt_fix_dt_ms| * omega is the bulk cloud
                         // rotation this removed.
                         << rt_twist_fix_dt_ms << ','
                         // Twist-vs-RT residual over one lidar period: what dropping the one-frame
                         // buffer would cost in registration accuracy. Empty when the probe could
                         // not run (ring too short to hold both ends).
                         << obstacle_tracker.twist_pred_dt_ms() << ','
                         // Stream floats directly (never std::to_string, which uses the C locale and may emit decimal commas).
                         ;
            if (obstacle_tracker.twist_pred_err_m().has_value())
                overlay_csv_ << *obstacle_tracker.twist_pred_err_m();
            overlay_csv_ << ',';
            if (obstacle_tracker.twist_pred_err_deg().has_value())
                overlay_csv_ << *obstacle_tracker.twist_pred_err_deg();
            // Keep header and row column order identical.
            overlay_csv_ << ',' << obstacle_tracker.rt_query_outcome()
                         << ',' << obstacle_tracker.rt_query_gap_ms()
                         << ',' << obstacle_tracker.rt_query_stale_edges();
            overlay_csv_ << ',' << tracker_pose_lead_m_;

            // extrap_check_* appended at end of header and row; blank when nothing settled this cycle.
            overlay_csv_ << ',';
            if (obstacle_tracker.extrap_check_dt_ms().has_value())
                overlay_csv_ << *obstacle_tracker.extrap_check_dt_ms();
            overlay_csv_ << ',';
            if (obstacle_tracker.extrap_check_err_m().has_value())
                overlay_csv_ << *obstacle_tracker.extrap_check_err_m();
            overlay_csv_ << ',';
            if (obstacle_tracker.extrap_check_err_deg().has_value())
                overlay_csv_ << *obstacle_tracker.extrap_check_err_deg();

            overlay_csv_ << '\n';
            overlay_csv_.flush();
        }
    }
}

bool ControllerSession::robot_still() const
{
    return rc::affordance::stillness_ok(base_speed_lin_, base_speed_ang_, active_contract_);
}

bool ControllerSession::step_lockon(const ControllerRobotPose &robot_pose, const rc::TrajectoryController &path_controller,
                                    ControllerObstacleTracker &obstacle_tracker, ControllerMotionCommander &motion_commander,
                                    const TimeSource &time_source)
{
    const auto reading = read_servo_reading(feedback_node_id_);
    const bool met = goal_met(feedback_node_id_);
    const auto cmd = lockon_.update(reading, met, time_source(), masks_frame_seq());
    (void)cmd;   // the policy holds the heading goal (drive_with_policy step 2); the lock-on's own nudge is never sent
    if (lockon_.done())
    {
        last_look_succeeded_ = lockon_.locked();
        qInfo() << "[affordance] lock-on" << (lockon_.locked() ? "LOCKED" : "GIVE_UP")
                << "| node" << active_target_id_;
        // ★STAMP THE OUTCOME INTO THE RETAINED VIEW. The panel is built at the TOP of the cycle from
        // the previous cycle's lock-on state, and the caller finalizes (and lockon_.reset()s) the
        // moment this returns — so the last snapshot ever written showed the servo still running, and
        // "hold stable" could never render as anything but Active however well the look went. The row
        // that reports the outcome was structurally incapable of reporting it.
        using S = rc::AffordanceStepView::State;
        const bool ok = lockon_.locked();
        affordance_view_.phase = ok ? "locked" : "gave up";
        for (auto &s : affordance_view_.steps)
            if (s.kind == rc::AffordanceStepView::Kind::Stable
                or s.kind == rc::AffordanceStepView::Kind::ServoLoop)
            {
                s.state = ok ? S::Done : S::Failed;
                s.progress = ok ? 1.f : s.progress;
                if (ok and s.kind == rc::AffordanceStepView::Kind::Stable)
                    s.detail = std::format("{} of {} consecutive — HELD",
                                           lockon_.stable(), lockon_.stable_needed());
                if (not ok and s.blocked_why.empty())
                    s.blocked_why = "timed out before the predicate held";
            }
    }
    return lockon_.done();
}

bool ControllerSession::step_orient(const ControllerRobotPose &robot_pose,
                                    const rc::TrajectoryController &path_controller,
                                    ControllerObstacleTracker &obstacle_tracker,
                                    ControllerMotionCommander &motion_commander,
                                    const TimeSource &time_source, float target_yaw)
{
    // Convert the contract's forward-heading target_yaw to body angle theta once before comparing
    // with robot_pose.theta.
    target_yaw = rc::policy::facing_yaw_to_theta(target_yaw);
    const std::uint64_t now = time_source();
    if (!orient_start_ms_)
        {
            orient_start_ms_ = now;
            const float e0 = std::atan2(std::sin(target_yaw - robot_pose.theta),
                                        std::cos(target_yaw - robot_pose.theta));
            orient_start_err_rad_ = std::abs(e0);
        }

    // ★ONE DEFINITION OF "POINTING THERE", NOT TWO. This band already lived further down as the point
    // where the base stops rotating and holds still so the capture is quiet; making it also the
    // completion test for a bearing-only Orient keeps a single number instead of a second one free to
    // drift away from it.
    constexpr float kOrientAlignedRad = 0.05f;
    const float yaw_err = std::atan2(std::sin(target_yaw - robot_pose.theta),
                                     std::cos(target_yaw - robot_pose.theta));
    const bool aligned = std::abs(yaw_err) < kOrientAlignedRad;

    // With a goal predicate, completion is goal_met(); with an empty goal list, completion is
    // reaching aligned (evaluate_goal returns true trivially for an empty clause list).
    const bool bearing_is_the_goal = active_contract_.goal.empty();
    if (bearing_is_the_goal ? aligned : goal_met(feedback_node_id_)) ++orient_stable_; else orient_stable_ = 0;
    const bool looked    = orient_stable_ >= std::max(1, active_contract_.stable_n);
    const bool timed_out = static_cast<double>(now - *orient_start_ms_) > active_contract_.timeout_ms;
    if (looked || timed_out)
    {
        motion_commander.stop_robot();
        last_look_succeeded_ = looked;
        qInfo() << "[affordance] orient" << (looked ? "LOOKED (detection)" : "GIVE_UP (timeout)")
                << "| node" << active_target_id_;
        orient_start_ms_.reset();
        orient_stable_ = 0;
        return true;
    }

    // The turn itself is the policy's (a Heading goal, drive_with_policy step 3); this is the protocol only.
    return false;
}

void ControllerSession::finalize_reached(rc::AffordanceManager &affordance_manager,
                                         rc::TrajectoryController &path_controller,
                                         ControllerMotionCommander &motion_commander,
                                         ControllerDisplay &display,
                                         const Eigen::Vector2f &arrived_at,
                                         std::uint64_t now_ms,
                                         bool allow_dwell,
                                         std::optional<rc::affordance::Outcome> outcome_override,
                                         std::source_location floc)
{
    last_finalize_line_ = floc.line();
    note_why(rc::why::Cause::Arrived,
             std::format("'{}' completed{} at ({:.2f},{:.2f}){}", why_target_name(),
                         outcome_override.has_value() ? std::format(" ({})", rc::affordance::to_string(*outcome_override))
                                                      : std::string{},
                         arrived_at.x(), arrived_at.y(), allow_dwell ? " — a dwell may follow" : ""),
             floc);
    // Log caller line and distance to target for every completion site.
    {
        static std::ofstream fj;
        static bool ok = false;
        if (not ok) { fj.open("finalize_sites.jsonl", std::ios::out | std::ios::trunc);
                      fj.imbue(std::locale::classic()); ok = fj.is_open(); }
        if (ok)
        {
            // `arrived_at` is the pose the caller says the robot completed at — the honest source here.
            const float d = last_target_info_.has_value()
                ? (last_target_info_->room_pos - arrived_at).norm() : -1.f;
            fj << std::format(R"({{"caller_line":{},"d_to_target":{:.3f},"target":"{}","dwell":{}}})" "\n",
                              floc.line(), d,
                              last_target_info_.has_value() ? last_target_info_->node_name : std::string{},
                              allow_dwell ? 1 : 0);
            fj.flush();
        }
    }
    // A mission waypoint is reached the same way any target is; stepping the mission here means arrival
    // logic exists in exactly one place and a mission cannot drift out of sync with what the robot did.
    const bool mission_continues = false;   // a mission is ended by arc length, never by an arrival
    // ARM THE DWELL BEFORE mark_reached CLEARS THE AFFORDANCE — after it there is nothing left to say
    // which object this was. Only for an affordance: a clicked target is not an epistemic action and
    // has no acquisition to inspect, so holding the robot after one would just be a delay.
    const bool was_affordance = affordance_manager.has_current();
    // ── DOES THIS AFFORDANCE ACTUALLY NEED A MASK? ────────────────────────────────────────────────
    // Ask the CONTRACT, do not assume. Every look-shaped contract in the fleet states the requirement
    // outright — its completion predicate contains a `<class>_detection_alive` clause, which is the
    // producer saying "this affordance is finished when a detection of my object is live". An
    // affordance with no such clause (a Reach, a pose-only move) has no acquisition to wait for, and
    // making it wait anyway just parks the robot for the bound — which is exactly what it did.
    // The match is on the established attribute vocabulary rather than a dedicated flag; when the
    // contract grows an explicit one, this is the single line that moves to it.
    const bool contract_wants_detection =
        std::ranges::any_of(active_contract_.goal, [](const rc::affordance::GoalClause &c)
                            { return c.attr.find("detection") != std::string::npos or c.attr.ends_with("_front_seen"); });
    // Door-passage steps chain directly into the next step and skip the post-arrival mask dwell.
    const bool door_step = last_target_info_.has_value()
                       and last_target_info_->node_name.starts_with("aff_door_")
                       and (last_target_info_->node_name.ends_with("_approach")
                            or last_target_info_->node_name.ends_with("_open")
                            or last_target_info_->node_name.ends_with("_cross")
                            or last_target_info_->node_name.ends_with("_close"));
    if (allow_dwell and was_affordance and not door_step and params_ and params_->affordance_dwell_ms > 0.f)
    {
        affordance_dwell_until_ms_ = now_ms + static_cast<std::uint64_t>(params_->affordance_dwell_ms);
        // The bound is on the WHOLE wait, and never shorter than the clock — a max below the floor
        // would silently cancel the dwell it is supposed to bound.
        affordance_dwell_deadline_ms_ =
            std::max(affordance_dwell_until_ms_,
                     now_ms + static_cast<std::uint64_t>(std::max(params_->affordance_dwell_max_ms,
                                                                  params_->affordance_dwell_ms)));
        dwell_logged_ = false;
        dwell_object_ = affordance_view_.object;
        dwell_mask_hits_ = 0;
        dwell_last_mask_frame_ = -1;
        // ★AND ONLY WHEN THE LOOK ACTUALLY SUCCEEDED. A contract that GAVE UP gave up because the
        // detection never held; standing there waiting for five of them afterwards waits for the one
        // thing just demonstrated not to be coming, and burns the whole bound doing it.
        // Captured BEFORE the teardown below clears feedback_node_id_ and last_target_info_.
        dwell_goal_ = active_contract_.goal;
        dwell_feedback_node_ = feedback_node_id_ != 0
                                   ? feedback_node_id_
                                   : (last_target_info_.has_value() ? last_target_info_->parent_node_id : 0);
        dwell_wants_mask_ = contract_wants_detection and last_look_succeeded_
                        and dwell_feedback_node_ != 0 and not dwell_goal_.empty();
        dwell_last_log_ms_ = now_ms;
    }
    if (graph_)
    {
        // Report Satisfied vs Timeout from last_look_succeeded_ whenever the contract has a predicate
        // (non-empty goal, or Policy::Orient where step_orient evaluates alignment). A Reach with an
        // empty goal has no predicate: arrival itself satisfies it.
        const bool had_predicate = not active_contract_.goal.empty()
                                or active_contract_.policy == rc::affordance::Policy::Orient;
        // outcome_override wins: a refusal is a statement about the APPROACH, and no reading of the
        // contract's predicate can express it — there was no approach to judge.
        {
            const auto oc = outcome_override.value_or(
                (not had_predicate or last_look_succeeded_) ? rc::affordance::Outcome::Satisfied
                                                            : rc::affordance::Outcome::Timeout);
            // The order on it ends here and now (ApproachOrder::finish): read off the node later, a re-offer may hide it.
            if (last_target_info_.has_value())
                approach_order_.finish(last_target_info_->node_name, std::string(rc::affordance::to_string(oc)));
            note_protocol(rc::AffordanceExecution::ProtocolLine::Side::Consumer, now_ms,
                          std::format("-> {} after {:.1f} s{}", rc::affordance::to_string(oc),
                                      (now_ms - affordance_started_ms_) / 1000.0,
                                      had_predicate ? "" : " (no predicate: arriving IS the goal)"));
        }
        affordance_manager.mark_reached(graph_,
                                        outcome_override.value_or(
                                            (not had_predicate or last_look_succeeded_)
                                                ? rc::affordance::Outcome::Satisfied
                                                : rc::affordance::Outcome::Timeout));
    }
    lockon_.reset();
    orient_start_ms_.reset();
    orient_stable_ = 0;
    reset_stuck_state();
    feedback_node_id_ = 0;
    current_plan_.reset();
    plan_spline_valid_ = false;   // the fitted curve belongs to the plan being dropped
    last_target_info_.reset();
    active_target_id_ = 0;
    current_target_room_.reset();
    // The final-approach correction belongs to the standpoint just retired. Re-selecting the same
    // affordance later must re-measure, not inherit an answer taken against a scan that is now old.
    end_manual_target(outcome_override == rc::affordance::Outcome::Abandoned ? ManualTargetEnd::Cleared
                                                                             : ManualTargetEnd::Reached);
    manual_target_room_.reset();
    manual_target_origin_room_.reset();
    manual_target_dirty_ = false;
    // The clicked point has been reached, so its marker stops being the thing the robot is driving to.
    // Leaving it drawn would claim an active target that is already history.
    mission_.set_click_target(std::nullopt);

    if (mission_continues)
    {
        // ── FLY-THROUGH ──
        // An intermediate waypoint is a place to PASS, not a place to arrive. Stopping at each one would
        // measure the start/stop transient N times instead of the trajectory, and it is not what the tour
        // is asking for: the mission already has somewhere else to be.
        //
        // So: keep the base moving. current_plan_ is reset so the next cycle plans to the new waypoint, and
        // the target name changed, so ensure_current_plan hands the follower a fresh path — none of which
        // needs the base stopped first. Not calling stop_robot() means the motion commander keeps issuing
        // the last command (under its usual freshness decay) across the one cycle it takes to replan,
        // instead of a zero that the robot would have to accelerate out of again.
        // The MPPI's warm start is deliberately left intact for the same reason: it is the continuity.
        //
        // The corner-cutting this allows is bounded by the follower's goal threshold, and it is MEASURED —
        // arrival_error_m records exactly how close to each waypoint the robot actually came.
        return;
    }

    clear_tracking_state();
    display.clear_robot_trajectory();
    path_controller.stop();
    motion_commander.stop_robot();
}

bool ControllerSession::skip_current_affordance(rc::AffordanceManager &affordance_manager,
                                               rc::TrajectoryController &path_controller,
                                               ControllerMotionCommander &motion_commander,
                                               ControllerDisplay &display,
                                               const TimeSource &time_source)
{
    // A DWELL IS SKIPPABLE. It is the state most likely to be stuck — standing still waiting for a
    // confirmation that may never arrive — so the escape hatch has to reach it. Cancelling the wait is
    // the whole of the work here; the affordance it belonged to is already retired.
    if (affordance_dwell_until_ms_ != 0)
    {
        std::println("[affordance] dwell CANCELLED by operator after {}/{} confirming looks",
                     dwell_mask_hits_, params_ ? params_->affordance_dwell_mask_hits : 0);
        affordance_dwell_until_ms_ = 0;
        affordance_dwell_deadline_ms_ = 0;
        dwell_wants_mask_ = false;
        dwell_logged_ = false;
        affordance_view_.dwell_left_s = 0.f;
        affordance_view_.dwell_mask_needed = 0;
        display.set_affordance_execution(affordance_view_);
        return true;
    }

    const bool on_affordance = last_target_info_.has_value() and last_target_info_->from_affordance;
    if (not affordance_manager.has_current() and not on_affordance)
    {
        std::println("[affordance] SKIP ignored — no affordance is executing.");
        return false;
    }

    const std::string name = not affordance_view_.affordance.empty()
                                 ? affordance_view_.affordance
                                 : affordance_manager.current_name();
    std::println("[affordance] SKIPPED by operator: '{}' after {:.1f} s — retiring it and selecting the next.",
                 name.empty() ? std::string("?") : name, static_cast<double>(affordance_view_.elapsed_s));

    // Record the outcome HERE, and blank the live run so the automatic retirement in
    // update_affordance_view cannot file a second row for it — and cannot file it as "reached", which
    // is the one thing this outcome is not.
    affordance_recent_.insert(affordance_recent_.begin(),
        std::format("{} {:.1f}s skipped", name.empty() ? std::string("?") : name,
                    affordance_view_.elapsed_s));
    if (affordance_recent_.size() > 4) affordance_recent_.resize(4);
    affordance_view_.active = false;
    affordance_view_.phase = "skipped";
    affordance_view_.affordance.clear();
    affordance_view_.dwell_left_s = 0.f;
    affordance_view_.dwell_mask_needed = 0;
    affordance_view_.recent = affordance_recent_;
    display.set_affordance_execution(affordance_view_);

    lockon_.reset();
    // Same teardown as a finished affordance without dwelling, and pass Outcome::Abandoned explicitly
    // so reused affordance nodes (e.g. afford_calib) do not inherit a prior step's last_look_succeeded_.
    finalize_reached(affordance_manager, path_controller, motion_commander, display,
                     Eigen::Vector2f::Zero(), time_source(), /*allow_dwell=*/false,
                     rc::affordance::Outcome::Abandoned);
    return true;
}

int ControllerSession::smooth_selected_mission()
{
    if (grid_planner_.width() == 0 or grid_planner_.height() == 0)
    {
        std::println("[controller] cannot smooth: no occupancy grid yet — wait for the room and obstacles.");
        return 0;
    }
    return mission_.smooth_selected(
        [this](const Eigen::Vector2f &p, float heading) { return grid_planner_.pose_free(p, heading); });
}

void ControllerSession::set_manual_target(const QPointF &point,
                                          ControllerWorldModel &world_model,
                                          ControllerObstacleTracker &obstacle_tracker,
                                          rc::AffordanceManager &affordance_manager,
                                          rc::TrajectoryController &path_controller,
                                          const TimeSource &time_source,
                                          const WakeCallback &wake_callback)
{
    end_manual_target(ManualTargetEnd::Cleared);   // a target replaced before it ended
    manual_target_room_ = Eigen::Vector2f(static_cast<float>(point.x()), static_cast<float>(point.y()));
    manual_target_status_ = {.epoch = manual_target_status_.epoch + 1, .end = ManualTargetEnd::Pending};
    current_target_room_ = manual_target_room_;
    manual_target_origin_room_.reset();
    if (world_model.graph_state().ready() || world_model.refresh_graph_state())
    {
        if (const auto robot_pose = world_model.read_robot_pose_in_room(time_source(), obstacle_tracker.last_lidar_timestamp_ms());
            robot_pose.has_value())
        {
            manual_target_origin_room_ = robot_pose->pos;
        }
    }
    affordance_manager.clear_current();
    manual_target_dirty_ = true;
    current_plan_.reset();
    plan_spline_valid_ = false;   // the fitted curve belongs to the plan being dropped
    last_target_info_.reset();
    active_target_id_ = 0;
    path_controller.stop();
    if (wake_callback)
        wake_callback();
}

void ControllerSession::clear_manual_target(rc::AffordanceManager &affordance_manager,
                                            rc::TrajectoryController &path_controller,
                                            ControllerMotionCommander &motion_commander,
                                            const WakeCallback &wake_callback)
{
    end_manual_target(ManualTargetEnd::Cleared);
    manual_target_room_.reset();
    current_target_room_.reset();
    affordance_manager.clear_current();
    manual_target_origin_room_.reset();
    manual_target_dirty_ = false;
    current_plan_.reset();
    plan_spline_valid_ = false;   // the fitted curve belongs to the plan being dropped
    last_target_info_.reset();
    active_target_id_ = 0;
    path_controller.stop();
    motion_commander.stop_robot();
    if (wake_callback)
        wake_callback();
}

// ─── Physical-stuck recovery ──────────────────────────────────────────────────────────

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

void ControllerSession::stop(rc::TrajectoryController &path_controller,
                             ControllerMotionCommander &motion_commander,
                             std::source_location loc)
{
    path_controller.stop();
    reset_stuck_state();
    clear_tracking_state();
    why_.note_zero_site(rc::why::site_of(loc));   // the caller of stop(), not stop() itself
    motion_commander.stop_robot(loc);
}

void ControllerSession::abort(rc::TrajectoryController &path_controller,
                              ControllerMotionCommander &motion_commander)
{
    stop(path_controller, motion_commander);
    policy_reset();   // clear policy goal, plan, and evidence for the aborted activity
    // Everything that would let the next Run resume the OLD activity rather than start a new one.
    // The dwell included: it is a wait belonging to an affordance the operator has just abandoned, and
    // leaving it armed would hold the base still for seconds after an explicit Stop.
    affordance_dwell_until_ms_ = 0;
    affordance_dwell_deadline_ms_ = 0;
    dwell_mask_hits_ = 0;
    dwell_logged_ = false;
    current_plan_.reset();
    plan_spline_valid_ = false;   // the fitted curve belongs to the plan being dropped
    active_target_id_ = 0;
    last_target_info_.reset();
    // Band bookkeeping belongs to the route that is going away.
    band_cycle_ = 0;
}
