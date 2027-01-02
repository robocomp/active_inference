#include "controller_session.h"
#include "controller_session_internal.h"
#include "controller_robot_body.h"
#include "corner_visibility.h"   // point_in_polygon: is the standpoint in the room at all
#include "../../common/graph_provenance/creation_stamp.h"   // rc::provenance::now_ms — the anchor's clock
#include "residual_risk.h"
#include "door_leaf_geometry.h"      // the canvas draws every door as aperture + believed leaf
#include "door_leaf_obstacles.h"     // mutually exclusive leaf hypotheses as planner ObjectObstacles
#include "controller_approach_view.h"   // the canvas draws an object-approach's options (one arrow per side)
#include "local_policy/control_period.h"   // measured control period (EMA) for rollout latency
#include "controller_stage_timer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <print>


namespace
{
// Robot body height band in room-frame z (m): below is floor, above clears the 1.42 m robot mesh.
constexpr float kPlannerBodyZLo = 0.05f;
constexpr float kPlannerBodyZHi = 1.45f;
}  // namespace

namespace rc::session_detail
{

// Contract-resolution key for an affordance's parent object node: prefer object_subtype (generic
// "object" nodes store their class there), falling back to node.type().
std::string parent_contract_key(const DSR::Node &node)
{
    if (const auto subtype = node.attrs().find("object_subtype"); subtype != node.attrs().end())
        if (subtype->second.selected() == 0 and not subtype->second.str().empty())
            return subtype->second.str();
    return node.type();
}
}  // namespace rc::session_detail

using namespace rc::session_detail;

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



































































// ─── Lock-on micro-search ─────────────────────────────────────────────────────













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
