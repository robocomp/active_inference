// controller planning: target selection, standpoint repair, useless-spot memory, and the planning step.
#include "controller_session.h"
#include "controller_session_internal.h"
#include "corner_visibility.h"
#include "standpoint_fit.h"
#include "../../common/affordance_manager/affordance_room_scope.h"
#include <algorithm>
#include <cmath>
#include <format>
#include <iomanip>
#include <limits>
#include <locale>
#include <numbers>
#include <print>

using namespace rc::session_detail;

// Suppression rounds after a refused affordance: kept short because suppression is by node id and
// room_concept reuses one `afford_room` node for all room standpoints. Breaks the immediate selection
// loop while known_useless_spot() handles position-based memory.
constexpr int kUnreachableRounds = 3;
// How long a failed-standpoint memory may veto a pose (capped at room_concept IorDecayTime = 120 s).
constexpr std::uint64_t kUselessSpotMemoryMs = 120000;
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
// Single rule for whether a target ends with a terminal rotation (consulted by both executor and repair):
// Servo and Orient rotate when GoalFacingYawEnabled is true; Reach and manual targets never do.
// Local feasibility check for a held standpoint (footprint + turn room when needed); global reachability
// is checked by the planner.
bool ControllerSession::fix_still_good(const Eigen::Vector2f &pos, const ControllerTargetInfo &target) const
{
    return wants_final_facing(target) ? grid_planner_.can_turn_here(pos)
                                      : grid_planner_.pose_free(pos, target.yaw_rad);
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
