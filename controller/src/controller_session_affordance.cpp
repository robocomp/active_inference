// controller affordances: contracts, approach commitment, room look, unreachability, arrival completion, and skip.
#include "controller_session.h"
#include "controller_session_internal.h"
#include "arrival_completion.h"
#include "standpoint_fit.h"
#include "../../common/mask_ingestor/mask_nodes.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <fstream>
#include <limits>
#include <locale>
#include <numbers>
#include <print>
#include <ranges>

using namespace rc::session_detail;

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
