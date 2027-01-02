#pragma once

#include <QPointF>

#include <algorithm>
#include <deque>
#include <fstream>
#include <unordered_map>
#include <functional>
#include <limits>
#include <memory>
#include <optional>

#include "controller_display.h"
#include "controller_lockon.h"
#include "controller_affordance_view.h"
#include "controller_mission.h"
#include "controller_approach_order.h"
#include "lasting_goal.h"
#include "controller_door_passage.h"
#include "motion_verdict.h"
#include "controller_anchor_servo.h"
#include "lidar_guard_buffer.h"
#include "../../common/interaction_anchor/interaction_anchor.h"
#include "../../common/affordance_protocol/affordance_protocol.h"
#include "../../common/robot_capability/robot_capability.h"
#include "controller_motion_commander.h"
#include "controller_obstacle_tracker.h"
#include "controller_runtime_types.h"
#include "controller_world_model.h"
#include "grid_planner.h"
#include "route_failure_memory.h"
#include "route_follower.h"
#include "stall_judge.h"
#include "planner_attrib.h"
#include "trajectory_controller.h"
#include "../../common/affordance_manager/affordance_manager.h"
#include "mission_door_relation.h"
#include "local_policy/goal_adapter.h"
#include "door_route.h"                 // rc::door_route::Axis (the perceived door axis)
#include "door_reach_reading.h"         // shut door's approach as door_concept publishes it
#include "local_policy/doorway_hypotheses.h"   // MAP goal line and anchor re-init test
#include "local_policy/navigator.h"
#include "local_policy/field_extent.h"     // field over extent ∪ goals; unseen cells at the prior
#include "local_policy/cross_through.h"    // `through` as a posterior past the room switch
#include "local_policy/unseen_contact.h"
#include "chain_monitor/chain_monitor.h"   // the chain's monitors (shared with the 2-D mock)
#include "room_look.h"                   // room boundary coverage not yet faced this stay
#include "controller_status_snapshot.h"    // status_snapshot(): the status column's read-only copy

class ControllerSession
{
public:
    using WakeCallback = std::function<void()>;
    // ── THE ROUTE THE ROBOT IS FOLLOWING HAS BEEN REPLACED ───────────────────────────────────────
    // Fired when the curve is re-authored: a full build (start of a run, or the route optimiser's
    // pass over the whole tour) and every in-place repair or reinstatement of a SECTION.
    //
    // ★WHY THE DISPLAY WANTS IT. The driven trace is the one overlay that accumulates, and its whole
    // meaning is "where the robot went on the route it is on". Re-author the route and that trace
    // becomes a picture of a curve nobody is driving any more, sitting on the canvas beside the one
    // that replaced it — two trajectories where there should be one, and more with every repair.
    //
    // ★A CALLBACK RATHER THAN A DISPLAY REFERENCE, because the session must not acquire one: this is
    // the only thing it would use it for, drive_mission_route (where both repair sites live) is
    // deliberately display-free, and threading a ControllerDisplay through it to erase a line would
    // put a GUI type in the middle of the control path. The worker owns the policy; the session only
    // reports the event.
    using RouteChangedCallback = std::function<void()>;
    void set_route_changed_callback(RouteChangedCallback cb) { route_changed_cb_ = std::move(cb); }
    using TimeSource = std::function<std::uint64_t()>;

    void set_params(const ControllerParams *params);
    void set_graph(std::shared_ptr<DSR::DSRGraph> graph);

    bool sync_world_state(std::uint64_t timestamp_ms,
                          ControllerWorldModel &world_model,
                          ControllerObstacleTracker &obstacle_tracker,
                          rc::TrajectoryController &path_controller,
                          ControllerMotionCommander &motion_commander,
                          ControllerDisplay &display);

    std::optional<ControllerPlanningStep> build_planning_step(std::uint64_t timestamp_ms,
                                                              ControllerWorldModel &world_model,
                                                              ControllerObstacleTracker &obstacle_tracker,
                                                              rc::AffordanceManager &affordance_manager,
                                                              rc::TrajectoryController &path_controller,
                                                              ControllerMotionCommander &motion_commander,
                                                              ControllerDisplay &display);

    // Dispatcher: what both modes share, then hand off. Neither helper below serves the other's mode.
    bool drive_point_target(const ControllerPlanningStep &step,
                            ControllerObstacleTracker &obstacle_tracker,
                            rc::TrajectoryController &path_controller,
                            ControllerMotionCommander &motion_commander,
                            ControllerDisplay &display,
                            const TimeSource &time_source);
    // ── Door cross on the interaction anchor ─────────────────────────────────────────────────────────────────
    // While `aff_<door>_cross` executes, door_concept attaches `door_N@robot` (opening pose in the robot frame).
    // update_cross_anchor reads it via interaction_node_id (or the latched id once the affordance node disappears)
    // into anchor_cross_; drive_point_target then skips the room route and execute_plan drives through
    // step_anchor_cross with the standard guard chain (clearance ceiling, uncertainty limiter, stall judge).
    bool update_cross_anchor(const ControllerPlanningStep &step);
    struct AnchorCrossReading
    {
        std::uint64_t anchor_id = 0;
        std::string name;                       // e.g. door_1@robot
        rc::interaction::RelPose pose;          // opening pose (+ covariance) in robot frame, as last published
        float width_m = 0.f;
        bool fresh = true;                      // false if older than kAnchorStaleMs; wait, never drive on stale data
        std::int64_t age_ms = 0;                // now − newest stamp
        int unseen_ms = 0;                      // time since owner's last sighting (> 0 means predicted pose)
        bool drivable = false;                  // owner's drivable mark (false = wait pose: where to look)
        std::vector<rc::interaction::AnchorLeaf> leaves;   // swung leaf hypotheses in anchor frame (empty = none)
    };
    // Pure read of a `_cross` affordance's anchor (by interaction_node_id, else latched for the same name):
    // fresh, or stale with fresh = false when accept_stale is true, or nullopt. No state changes or logging.
    std::optional<AnchorCrossReading> read_cross_anchor(std::uint64_t affordance_id,
                                                         const std::string &affordance_name,
                                                         bool accept_stale = false) const;
    // clearance_speed_limit's braking model along a robot-frame straight line (the servo's own direction of travel).
    float anchor_clearance_speed_limit(const Eigen::Vector2f &dir_robot, float v_cap,
                                       const rc::TrajectoryController &path_controller) const;
    // The braking deceleration both ceilings use: the tracker's cbf_max_decel, never more than the base delivers.
    float anchor_brake_decel(const rc::TrajectoryController &path_controller) const;
    // Live returns in the robot frame, self-filtered by the body footprint grown by range noise
    // (lidar_body_guard.h) rather than the ESDF disc, as guard obstacles within `reach`.
    // Bundles returns and law constants so every caller applies the same guard net.
    struct LiveReturns
    {
        rc::LidarGuardReturns r;
        float margin = 0.f, a_dec = 0.f, v_max = 0.f, w_max = 0.f, sigma = 0.f, reach = 0.f;
        int capture_self = 0;   // newest sweep returns dropped as the robot body at capture (obstacle tracker)
        bool valid = false;   // true if a cloud was read
    };
    [[nodiscard]] LiveReturns live_returns(const ControllerRobotPose &pose, ControllerObstacleTracker &obstacle_tracker,
                                           const rc::TrajectoryController &path_controller) const;
    // Log one census line of what the guard net sees around the body right now.
    void log_returns_census(const char *when, const LiveReturns &lr) const;
    bool ensure_current_plan(const ControllerPlanningStep &step,
                             ControllerObstacleTracker &obstacle_tracker,
                             rc::TrajectoryController &path_controller,
                             ControllerMotionCommander &motion_commander,
                             ControllerDisplay &display,
                             const TimeSource &time_source);

    void update_display(const std::optional<ControllerRobotPose> &robot_pose,
                        ControllerDisplay &display,
                        const ControllerObstacleVisuals &obstacle_polys,
                        const ControllerPolygons &obstacle_rfe_points,
                        int max_lidar_draw_points) const;
    /// What the controller is doing, as plain values for the window's status column (controller_status_snapshot.cpp).
    /// Read-only copy, control thread; the GUI turns it into words at its own rate.
    [[nodiscard]] rc::ControllerStatusSnapshot status_snapshot(const std::optional<ControllerRobotPose> &robot_pose,
                                                               std::uint64_t now_ms) const;

    void execute_plan(const ControllerRobotPose &robot_pose,
                      rc::TrajectoryController &path_controller,
                      ControllerObstacleTracker &obstacle_tracker,
                      ControllerMotionCommander &motion_commander,
                      ControllerDisplay &display,
                      rc::AffordanceManager &affordance_manager,
                      const TimeSource &time_source);

    void set_manual_target(const QPointF &point,
                           ControllerWorldModel &world_model,
                           ControllerObstacleTracker &obstacle_tracker,
                           rc::AffordanceManager &affordance_manager,
                           rc::TrajectoryController &path_controller,
                           const TimeSource &time_source,
                           const WakeCallback &wake_callback);

    /// How the latest manual target ended — what a mission's `go_to` waits for. One epoch per set_manual_target, so
    /// a caller that remembers the epoch it started never reads the end of somebody else's target.
    enum class ManualTargetEnd { Pending, Reached, NoRoute, Cleared };
    struct ManualTargetStatus
    {
        std::uint64_t epoch = 0;
        ManualTargetEnd end = ManualTargetEnd::Pending;
    };
    [[nodiscard]] ManualTargetStatus manual_target_status() const { return manual_target_status_; }

    void clear_manual_target(rc::AffordanceManager &affordance_manager,
                             rc::TrajectoryController &path_controller,
                             ControllerMotionCommander &motion_commander,
                             const WakeCallback &wake_callback);

    void stop(rc::TrajectoryController &path_controller,
              ControllerMotionCommander &motion_commander,
              std::source_location loc = std::source_location::current());

    // ── Local policy drive (controller_policy_drive.cpp) ─────────────────────────────────────────────────────
    // execute_plan hands every cycle to drive_with_policy first; it returns true only for a hybrid plain Place
    // where the spline tracker runs, and owns every other motion.
    // policy_tick runs one Navigator step toward `spec` (calling set_goal only when moved beyond tolerance),
    // sends the command, and logs to policy_decisions.csv (`who` names the goal owner).
    enum class PolicyVerdict { Driving, Arrived, Held, Unreachable };
    // `stuck` is a HOLD, never a hand-back by itself; verdict is Unreachable when the trapped field disconnects
    // the goal or Navigator::Step::hand_back fires. Every hand-back site reads only `verdict`.
    // field_m / route_m are NaN with field_evaluated = false whenever no field was built or read (Blind / stale /
    // frame-wait / no-map hold); advance_no_route_clock reads only evaluated fields so holds do not read as no-route.
    struct PolicyTick { PolicyVerdict verdict = PolicyVerdict::Held; std::string why; bool stuck = false;
                        bool field_evaluated = false;
                        float field_m = std::numeric_limits<float>::quiet_NaN();    // priced cost-to-go at the robot
                        float route_m = std::numeric_limits<float>::quiet_NaN(); };  // cheapest route length in metres
    // `also_free`: extra passable space outside the planner map (e.g. a doorway corridor); empty = map alone.
    // `jambs`: opening jambs (anchor and score-weighted measured gap) whose contact risk joins the corridor density.
    // The current cycle's leaf-explained residual excess (policy_leaf_evidence_) joins the density for every goal.
    PolicyTick policy_tick(const rc::policy::GoalSpec &spec, const std::string &who, const ControllerRobotPose &robot_pose,
                           ControllerObstacleTracker &obstacle_tracker, ControllerMotionCommander &motion_commander,
                           std::uint64_t now_ms, std::function<bool(const Eigen::Vector2f &)> also_free = {},
                           std::function<bool(const Eigen::Vector2f &, float)> trap_veto = {},
                           std::optional<rc::policy::DoorwayRisk> jambs = std::nullopt);
    // Policy state belongs to one goal owner: dropped on Stop, abort, or owner end.
    void policy_reset();
    // Operator acknowledgement (Stop): the only path besides restart that clears turn-sign emergency and belief
    // (policy_reset keeps both because hand-back invokes it).
    void operator_clear_turn_sign_fault();
    // Call on any cycle the policy owns the base but did not drive (Pause/Halt/hold/LiDAR-stall) so the next tick
    // drops the committed plan and pending prediction unjudged.
    void policy_interrupt() { policy_gate_.on_hold(); }

    // ── WHY IS THE ROBOT NOT MOVING (motion_verdict.h) ── observability only: nothing that drives reads these.
    // The worker begin()s the evidence at the top of each control pass and selects the verdict at its end; every branch
    // of this class that ends a cycle without motion notes its cause here, with the numbers it decided on.
    [[nodiscard]] rc::why::Evidence &why() { return why_; }
    void note_why(rc::why::Cause c, std::string detail, std::source_location loc = std::source_location::current())
    {
        why_.note(c, std::move(detail), loc);
    }

    /// ABANDON the affordance being executed and let the planner choose the next one.
    /// The operator's override on the epistemic policy: the selector optimises expected information
    /// gain and cannot know that a particular look is hopeless — occluded, mis-posed, or simply not
    /// worth the wait — so there has to be a way to say so. It RETIRES the affordance (clears active +
    /// epistemic_pending on the node, exactly as a completed one) rather than merely dropping it: an
    /// affordance that is only released goes straight back into the pool and wins the very next
    /// selection, so the button would appear to do nothing. Returns false when nothing was running.
    bool skip_current_affordance(rc::AffordanceManager &affordance_manager,
                                 rc::TrajectoryController &path_controller,
                                 ControllerMotionCommander &motion_commander,
                                 ControllerDisplay &display,
                                 const TimeSource &time_source);

    /// ABORT: throw away the current activity entirely, leaving the session ready for a fresh Run.
    ///
    /// stop() halts the robot but keeps the route, the plan and the follower's progress, which is what
    /// a PAUSE wants. An abort must additionally drop the route, the current plan and any pending
    /// repair — otherwise the next Run re-installs the same curve at the same arc length and the robot
    /// carries on the old mission instead of starting the selected one.
    void abort(rc::TrajectoryController &path_controller,
               ControllerMotionCommander &motion_commander);

    // The session is where targets are arbitrated (mouse > mission > affordance), so the mission runner
    // lives here rather than in the worker — the alternative is a fourth party that has to be consulted
    // by everyone who asks "what are we driving to".
    // ROUTE mode: the tracker supplies its own turn rate from route curvature, so the curvature speed
    // limit must leave it headroom (see the note in route_speed_limit). Inert in PD/MPPI mode, which
    // have no feedforward to saturate.

    void set_route_reverse(bool reverse) { route_reverse_ = reverse; }
    [[nodiscard]] bool route_reverse() const { return route_reverse_; }

    void set_focus_plan_step(std::string step) { focus_plan_step_ = std::move(step); }   // focus shadow log: the running mission step
    rc::DoorPassage &door_passage() { return door_passage_; }
    rc::ApproachOrder &approach_order() { return approach_order_; }
    /// Mission (Command) mode: the open affordance contest runs only while an `explore` order holds it open — and,
    /// when the order names its room, only for affordances whose target is in that room (affordance_room_scope.h).
    void set_command_explore(bool on, std::string room = {}) { pending_explore_rename_.clear(); command_explore_ = on; explore_room_ = on ? std::move(room) : std::string{}; }
    /// The explored room was renamed in place (same node id): follow the name WITHOUT the scope-change path (which releases the
    /// claim, lock-on and plan). Mission explore's own rename; see rename_scope (mission_door_relation.h).
    void rename_command_explore_room(const std::string &name) { pending_explore_rename_ = name; }   // applied next cycle, names only
    rc::MissionRunner &mission() { return mission_; }
    // Smooth the selected mission against the SAME grid + footprint predicate the planner drives with,
    // so a smoothed route cannot contain a pose the planner would then refuse. Returns waypoints moved.
    int smooth_selected_mission();
    const rc::MissionRunner &mission() const { return mission_; }

    // ── Live tracking error, for the L-adaptation panel ────────────────────────────────────────────
    // Tracking objective available in every drive mode, computed from the tracker's cross-track error
    // (control_output.cross_track_m) on any active curve (mission route or point plan).
    struct TrackingLive
    {
        float cross_rms_m = 0.f;
        float cross_max_m = 0.f;
        float rot_per_m   = 0.f;   // rotation effort per metre — the constraint series
        bool  on_mission  = false; // true while a mission runs: the numbers are then the GRADED ones
    };
    [[nodiscard]] TrackingLive live_tracking() const;

private:
    void clear_tracking_state();

    // Contract-driven servo ("lock-on") on reaching an affordance pose. Returns true once finished
    // (LOCKED or GIVE_UP); drives the base directly via the motion commander.
    bool step_lockon(const ControllerRobotPose &robot_pose, const rc::TrajectoryController &path_controller,
                     ControllerObstacleTracker &obstacle_tracker, ControllerMotionCommander &motion_commander,
                     const TimeSource &time_source);   // protocol only: the policy drives the heading
    rc::LockOn::Reading read_servo_reading(std::uint64_t feedback_node_id) const;
    // Perception producer's monotonic frame counter (mask_frame_id), or -1. See the definition.
    [[nodiscard]] int masks_frame_seq() const;
    [[nodiscard]] std::optional<std::uint64_t> front_mask_node_id() const;   // front camera's mask node (cached)
    bool goal_met(std::uint64_t feedback_node_id) const;
    // Contract-driven Orient (Policy::Orient): rotate IN PLACE toward `target_yaw` (no navigation) until the
    // contract's completion predicate fires (a depth detection arrives) or the contract times out. Returns
    // true once finished (LOOKED or GIVE_UP); drives the base rotation directly. Owns the base while active.
    bool step_orient(const ControllerRobotPose &robot_pose, const rc::TrajectoryController &path_controller,
                     ControllerObstacleTracker &obstacle_tracker, ControllerMotionCommander &motion_commander,
                     const TimeSource &time_source, float target_yaw);   // protocol only: the policy drives the turn
    // What the 2D view draws for a running Orient: the bearing asked for, and whether to draw it at
    // all. Latched where the program is built (which is the only place that knows the policy) and
    // pushed to the display beside the rest of the overlay.
    float orient_overlay_yaw_ = 0.f;
    bool  orient_overlay_visible_ = false;
    int  contract_for_epoch_ = -1;   // proposal the latched contract belongs to (see resolve_target_contract)
    int  affordance_epoch_ = -1;     // proposal the running view belongs to
    std::optional<std::uint64_t> orient_start_ms_;
    // The heading error the current turn STARTED from, so the chart can show a fraction rather than a
    // raw angle. Reset with orient_start_ms_, i.e. once per turn, not once per cycle.
    float orient_start_err_rad_ = 0.f;   // rotate-to-look start stamp (for the contract timeout)
    int                          orient_stable_ = 0;  // consecutive goal-met measurements (→ stable_n = looked)
    // Contract observation-stillness gate: track the base speed (finite-difference of the room-frame
    // robot pose → m/s, rad/s) and test it against the active contract's max_observe_vel/omega.
    void update_base_speed(const ControllerRobotPose &pose, std::uint64_t timestamp_ms);
    // Append a lag-diagnostics row to the overlay CSV (lidar staleness, pose age, RT ring state,
    // twist-correction and twist-accuracy columns). Diagnostics only — nothing here steers.
    // `rt_block_lead_ms` is ControllerObstacleTracker::rt_block_lead_ms() — signed ms by which the
    // newest room←robot RT block leads the registered scan. Logged beside RTdelta_m because it is
    // the column that disambiguates it (see update_rt_block_lead).
    void update_overlay_extrapolation(const ControllerWorldModel &world_model,
                                      const ControllerRobotPose &robot_pose,
                                      std::uint64_t timestamp_ms,
                                      const std::optional<std::int64_t> &rt_block_lead_ms,
                                      std::int64_t rt_twist_fix_dt_ms,
                                      const ControllerObstacleTracker &obstacle_tracker);
    bool robot_still() const;
    // `arrived_at` / `now_ms` let a running mission close out the leg it just finished and step to the
    // next waypoint. The affordance path ignores them.
    // ★WHICH CALLER completed it. Six call sites reach finalize_reached; three are outside the
    // arrival branch (lock-on, step_orient, teardown). mark_reached logs its own line, which is
    // inside finalize_reached and therefore identical for all six — useless for telling them apart.

    void finalize_reached(rc::AffordanceManager &affordance_manager,
                          rc::TrajectoryController &path_controller,
                          ControllerMotionCommander &motion_commander,
                          ControllerDisplay &display,
                          const Eigen::Vector2f &arrived_at,
                          std::uint64_t now_ms,
                          // A SKIP is not an arrival: there is no acquisition to inspect, so it must not
                          // arm the post-affordance dwell. Everything else about retiring the run is the
                          // same, which is why this is a flag rather than a second teardown path — two
                          // of those would drift apart and one of them would forget to clear something.
                          bool allow_dwell = true,
                          // Overrides the outcome derived from the contract. Used by the
                          // "already there" refusal, which is NOT an arrival and must not be
                          // reported to the producer as one.
                          std::optional<rc::affordance::Outcome> outcome_override = std::nullopt,
                          std::source_location floc = std::source_location::current());

    // ── Policy drive (controller_policy_drive.cpp) ───────────────────────────────────────────────────────────
    // Returns true when the hybrid chain drives this cycle (plain Place, chain route installed, no episode or wait);
    // returns false when the policy or a hold owned the cycle.
    bool drive_with_policy(const ControllerRobotPose &robot_pose, rc::TrajectoryController &path_controller,
                           ControllerObstacleTracker &obstacle_tracker, ControllerMotionCommander &motion_commander,
                           ControllerDisplay &display, rc::AffordanceManager &affordance_manager, const TimeSource &time_source);
    // Shared arrival protocol for point targets (servo → lock-on, already-there, approach-only retry, Reach).
    // Returns true when the cycle ends (arrival consumed or lock-on started; lock-on leaves heading to the policy).
    bool consume_goal_reached(bool goal_reached, const ControllerRobotPose &robot_pose, rc::TrajectoryController &path_controller,
                              ControllerObstacleTracker &obstacle_tracker, ControllerMotionCommander &motion_commander,
                              ControllerDisplay &display, rc::AffordanceManager &affordance_manager, const TimeSource &time_source);
    // The cross's protocol half (step_anchor_cross's bookkeeping, shared with the policy): measured gap, near-side
    // gate, through / not-a-crossing / wait timeouts. `ended` = cycle is over (finalized, handed back, or stopped).
    struct CrossProtocol
    {
        bool ended = false, drive = false, on_gap = false;
        rc::interaction::RelPose drive_pose, pose;     // pose driven on; pose queried by guards and wait-turn
        float drive_width = 0.f;
        // Anchor opening (door_concept's door) and measured gap score used to weight jamb risk (DoorwayRisk).
        rc::interaction::RelPose anchor_pose;
        float anchor_width = 0.f, gap_score = 0.f;
        std::int64_t anchor_age_ms = 0;   // anchor block age in ms (information decays with motion since)
        std::string drive_name;
        std::vector<rc::interaction::AnchorLeaf> drive_leaves;
    };
    CrossProtocol cross_protocol(const ControllerRobotPose &robot_pose, rc::TrajectoryController &path_controller,
                                 ControllerObstacleTracker &obstacle_tracker, ControllerMotionCommander &motion_commander,
                                 ControllerDisplay &display, rc::AffordanceManager &affordance_manager, const TimeSource &time_source);
    void cross_hand_back(const std::string &why, bool timed_out, ControllerMotionCommander &motion_commander);
    static std::string contract_key_of(const DSR::Node &node);   // the affordance contract key of a parent object node
    void read_base_odometry(const ControllerWorldModel &world_model, std::uint64_t timestamp_ms);
    rc::policy::BaseLimits base_limits_now() const;   // the policy's base model; the stall judge predicts with it too
    rc::policy::Navigator policy_nav_;
    std::optional<rc::policy::GoalSpec> policy_goal_;            // the goal the Navigator holds
    std::string policy_goal_who_;
    std::size_t policy_world_hash_ = 0;                          // the planner world the field was built on
    // Motion preferences snapshot from sync_world_state; read by policy, route, and tracker limits.
    rc::pref::MotionPrefs motion_prefs_{};
    std::vector<rc::policy::ClearanceFootprint> motion_clear_{};
    std::vector<rc::policy::SlowNearFootprint> motion_slow_{};
    std::string motion_tracker_logged_{};
    std::string policy_motion_sig_{};                            // clearance_field_signature the field density was built with
    [[nodiscard]] float motion_body_radius() const;
    std::optional<rc::RobotFootprint> policy_body_;              // bare body hull (contact is checked against bare hull)
    rc::policy::UnseenContact policy_unseen_;
    std::deque<rc::policy::SentCommand> policy_sent_;            // send history (steady s) for commands in force
    std::optional<rc::policy::Pose2> policy_odom_;               // odometry pose: integrated wheel speeds, never relocalised
    rc::policy::RoomFrameGuard policy_frame_;                    // room-frame change resets the policy
    float policy_period_s_ = 0.f;                                // measured control period (EMA in sync_world_state); 0 = uninitialised
    double policy_period_prev_s_ = -1.0;
    rc::policy::PolicyTickGate policy_gate_;                     // holds and gaps interrupt the committed plan
    float odo_v_ = 0.f, odo_w_ = 0.f;                            // robot_current_advance / angular speed (CCW+), this cycle
    bool odo_valid_ = false;
    std::uint64_t odo_stamp_ms_ = 0;                             // robot_current_speed_timestamp (wall ms)
    rc::policy::TurnSignBelief policy_sign_;                     // turn-sign belief (goal_adapter.h)
    std::optional<Eigen::Vector2f> policy_prev_pose_p_;          // previous pose position (correction residual)
    float policy_pose_xy_std_ = 0.f;                             // room_concept's published pose xy std (0 = none)
    float policy_pose_theta_std_ = 0.f, policy_prev_theta_std_ = 0.f;   // published heading std (now / interval start)
    double policy_probe_t0_ = -1.0; float policy_probe_sign_ = -1.f;    // turn-sign probe phase
    rc::policy::TurnSignSafety policy_sign_safety_;                     // latched turn-sign emergency (operator-cleared)
    std::uint64_t policy_clock_prev_ms_ = 0;                     // last tick seen by the no-route clock
    std::optional<float> policy_prev_yaw_;                       // previous pose (time, heading) for turn-sign belief
    std::optional<double> policy_prev_pose_t_;
    std::deque<rc::policy::OdoSample> policy_odo_hist_;          // odometry turn rate + speed at their own times (steady s)
    int policy_last_mode_ = -1;
    std::string policy_last_why_;
    std::ofstream policy_csv_;
    std::uint64_t policy_no_field_since_ms_ = 0;
    // Latched Unreachable verdict for the current policy goal until the goal changes or policy resets, so the
    // Navigator restarting its belief after hand-back does not clear the no-route clock for Place/mouse targets.
    rc::policy::UnreachLatch policy_unreach_latch_;
    rc::policy::ClearingNoRoute policy_clearing_no_route_;            // clearing with no route is given up
    std::optional<std::uint64_t> orient_entry_ms_;               // when the policy orient step began (bounds hover)
    std::uint64_t orient_entry_node_ = 0;
    std::optional<std::uint64_t> place_entry_ms_;                // its own clock: a Place after an orient of the same node starts afresh
    std::uint64_t place_entry_node_ = 0;
    std::optional<rc::policy::OrientPrecondition> contract_precondition(const rc::affordance::Contract &c) const;
    bool published_target_admissible(const ControllerTargetInfo &t) const;
    /// Is the robot at the standpoint an Orient turns at? The ONE test: the policy drive switches from driving to turning on it, and
    /// build_planning_step asks whether the turn fits only once it holds.
    bool orient_at_standpoint(ControllerTargetInfo t, const rc::affordance::Contract &c, const ControllerRobotPose &pose,
                              const rc::policy::GoalAdapterParams &gp) const;
    std::uint64_t policy_no_anchor_since_ms_ = 0;                // cross claim waiting for its anchor
    rc::policy::StaleAnchorWait policy_stale_wait_;              // facing a never-published anchor
    rc::policy::StaleAnchorWait mouth_wait_;                     // placed at the vantage, no mouth seen (bounded hold)
    // Door leaf modelled by door_concept in `policy_leaf_room_`, held during a policy cross. sync_world_state
    // re-prices soft residual cells by it before set_world (hard cells stay occupied) via explain_residual_by_leaf.
    rc::policy::DoorLeaf policy_leaf_;
    std::string policy_leaf_room_;
    // Last cross's leaf and jambs (room frame of policy_held_room_), kept in policy fields while the body stays
    // within body_within_door_zone; policy_held_active_ records this cycle's verdict.
    rc::policy::DoorLeaf policy_held_leaf_;
    std::optional<rc::policy::DoorwayRisk> policy_held_jambs_;
    std::string policy_held_room_;
    bool policy_held_active_ = false;
    // Leaf of the door last crossed (room frame of policy_passed_leaf_room_), kept as a planner obstacle until the
    // next crossing or room-frame change (persists beyond body_within_door_zone because the room switch clears residuals).
    rc::policy::DoorLeaf policy_passed_leaf_;
    std::string policy_passed_leaf_room_;
    std::string policy_passed_leaf_logged_;
    rc::policy::ClearingNoRoute policy_door_route_no_route_;          // door route with no field route fails, like a clearing
    // Excess per-hypothesis leaf density from sync_world_state: added to every policy field this cycle via policy_tick
    // (null = no leaf held).
    std::shared_ptr<const rc::policy::DoorLeafEvidence> policy_leaf_evidence_;
    float policy_leaf_mass_logged_ = -1.f;                       // explained mass last logged (one line per material change)
    // Continuous-route tour driven by the policy as successive Place goals.
    std::vector<rc::policy::RouteWaypoint> policy_route_wps_;
    int policy_route_laps_ = 1, policy_route_index_ = -1;   // -1 = no tour latched

    // ── Physical-wedge recovery ──────────────────────────────────────────────────────
    // A wedge is a prediction error: the robot commands translation and fails to achieve a healthy fraction of it.
    // Returns true once `stalled_this_cycle` has held for stuck_confirm_ms.
    // Planner failure is not a wedge and never routes here; that branch holds and reports instead.
    // Judged on net displacement from window start, never on instantaneous speed (pose jitter reads as speed).
    // Returns true only for a Wedge (the only verdict answered by an escape). A ThrottleStall is counted and
    // reported without escaping (see stall_judge.h). When spin_is_not_a_wedge is true (rotation-dominant command),
    // a Spinning verdict is reported and returns false without escaping or handing back.
    bool detect_stuck(bool pursuing, float asked_lin_mps, float cmd_lin_mps, float pose_sigma_m,
                      const Eigen::Vector2f &pos_room, float heading_rad, float commanded_rot_rps, std::uint64_t now_ms,
                      bool spin_is_not_a_wedge = false, bool returns_hold = false);
    void reset_stuck_window();
    void reset_stuck_state();

    const ControllerParams *params_ = nullptr;
    // ── Affordance panel (display only) ──────────────────────────────────────────────────────────
    // Display-only read of the affordance node; active_contract_ is resolved on arrival in execute_plan.
    rc::AffordanceExecution affordance_view_;
    rc::affordance::Contract target_contract_;   // resolved when the target is SELECTED (see resolve_)
    bool target_contract_known_ = false;
    std::uint64_t contract_for_node_id_ = 0;     // which affordance target_contract_ belongs to
    [[nodiscard]] bool wants_final_facing(const ControllerTargetInfo &target) const;
    // ── Room look (room_look.h; sync_room_look / room_entry_next / room_look_for) ────────────────────────────────
    // Credits each cycle's camera pose to room-boundary coverage for the stay. Read by the entry look (in-place
    // turns after a crossing, ordered by SpecificWorker::step_entry_look via RelativeMotion) and the place look
    // (afford_room's arrival facing becomes the held gaze step).
    rc::look::Coverage room_look_;
    std::uint64_t room_look_room_id_ = 0;              ///< the stay's room (a new id resets the coverage)
    std::optional<rc::look::P> room_look_mount_;       ///< zed optical centre in the robot frame (x right, y forward), read once
    double room_look_mount_yaw_ = 0.0;                 ///< zed axis heading relative to the robot's forward
    std::optional<rc::look::Rig> room_look_rig_;       ///< rig at the pose credited this cycle (all plans use this)
    rc::look::Sigma room_look_sigma_;                  ///< pose covariance (xy, yaw std) + the zed's angular resolution 1/fx
    bool room_look_warned_ = false;                    ///< "no camera model" logged once per stay
    rc::look::Gaze room_look_gaze_;                    ///< the place look's held gaze step
    rc::look::TurnBudget room_look_place_budget_;      ///< the place look's turn budget (2 pi)
    std::uint64_t room_look_node_ = 0;                 ///< the place the look is running at (0 = none): logs start / end once
    std::optional<rc::look::EntryLook> room_look_entry_;   ///< the entry look in progress (nullopt = none)
    rc::look::TurnBudget room_look_entry_budget_;      ///< the entry look's turn budget (2 pi)
    bool room_look_entry_turning_ = false;             ///< an entry-look order is running (the budget observes only then)
    std::uint64_t room_look_refused_node_ = 0;         ///< place whose look was refused before start (logged once)
    void sync_room_look(const ControllerWorldModel &world_model, std::uint64_t timestamp_ms,
                        const std::optional<std::vector<Eigen::Vector2f>> &polygon);
    [[nodiscard]] bool is_room_place(const ControllerTargetInfo &target) const;
    [[nodiscard]] rc::look::Rig room_look_rig_at(const ControllerRobotPose &robot_pose) const;
public:
    /// The place look's facing for `target` this cycle (the base's forward heading): nullopt = not afford_room, not at it yet
    /// (`tol_xy`, the place's own arrival tolerance), or nothing reachable left. `tol_yaw` = the aligner's own tolerance.
    [[nodiscard]] std::optional<float> room_look_for(const ControllerTargetInfo &target, const Eigen::Vector2f &robot_pos,
                                                     float tol_xy, float tol_yaw);
    /// The ENTRY look's next in-place turn (rad, + = CCW), or nullopt with `why` it ends. `first` starts a new entry look.
    /// `tol` = the pivot's own completion tolerance (RelativeMotion::Params::yaw_tol_rad).
    [[nodiscard]] std::optional<double> room_entry_next(double tol, bool first, const rc::look::EntryLook::ClearFn &clear, std::string &why);
    /// The order last issued ended: completed, or refused / failed (its direction is then blocked from this spot).
    void room_entry_ended(double order, bool completed) { if (room_look_entry_.has_value()) room_look_entry_->ended(order, completed); room_look_entry_turning_ = false; }
    /// An order is running: the turn budget observes the held heading only while turning.
    void room_entry_turning() { room_look_entry_turning_ = true; }
    void room_entry_end() { room_look_entry_.reset(); room_look_entry_turning_ = false; }
    [[nodiscard]] int room_entry_orders() const { return room_look_entry_.has_value() ? room_look_entry_->orders() : 0; }
    [[nodiscard]] double room_look_unseen_m() const { return room_look_.uncovered_length(); }
private:
    // Is a standpoint chosen earlier still usable against the map as it stands NOW? The residual field
    // fills in as the robot approaches, so an answer computed once is an answer frozen at the moment of
    // least information.
    [[nodiscard]] bool fix_still_good(const Eigen::Vector2f &pos, const ControllerTargetInfo &target) const;
    void resolve_target_contract(const ControllerTargetInfo &target);
    std::vector<std::string> affordance_recent_;
    // The protocol conversation. Bounded: this runs for the life of the agent, and an unbounded log
    // in a GUI struct is a slow leak that only shows up after an hour of driving.
    std::vector<rc::AffordanceExecution::ProtocolLine> affordance_transcript_;
    // Keyed per candidate node name so multiple candidates do not overwrite each other's dedup state.
    std::map<std::string, std::string> affordance_last_state_;   // node name -> last protocol state
    // Keyed per speaker side so alternating speakers still deduplicate.
    std::map<int, std::string> protocol_last_by_side_;
    std::string affordance_last_target_;
    std::ofstream protocol_log_;
    bool          protocol_log_open_ = false;
    void note_protocol(rc::AffordanceExecution::ProtocolLine::Side side, std::uint64_t t_ms,
                       std::string text);
    std::uint64_t affordance_started_ms_ = 0;
    std::uint64_t affordance_step_since_ms_ = 0;
    std::string affordance_prev_step_;
    float affordance_nav_total_m_ = 1.f;
    // Draw whoever is commanding the base on the velocity panel, from the shared graph's robot_ref_*.
    // Only takes effect when our own output loop is silent — see ControllerDisplay::
    // update_velocity_trace_external. `kRefSpeedStaleMs` bounds how old a reference may be and still
    // count as a command: a leftover from a commander that has stopped is not one, and drawing it would
    // flat-line the panel at whatever was left behind instead of showing that nothing is driving.
    static constexpr std::uint64_t kRefSpeedStaleMs = 500;
    void feed_external_velocity_trace(const ControllerWorldModel &world_model,
                                      ControllerDisplay &display,
                                      std::uint64_t timestamp_ms);

    void update_affordance_view(const ControllerRobotPose &robot_pose,
                                const rc::TrajectoryController::ControlOutput &o,
                                bool output_enabled, float align_tol_rad, std::uint64_t now_ms);
    std::optional<float> feedback_scalar(std::uint64_t node_id, const std::string &attr) const;
public:
    [[nodiscard]] const rc::AffordanceExecution &affordance_view() const { return affordance_view_; }
private:

    rc::LockOn lockon_;
    rc::affordance::Contract active_contract_;     // resolved contract of the affordance in lock-on
    std::uint64_t feedback_node_id_ = 0;           // node carrying the contract's feedback attributes
    std::shared_ptr<DSR::DSRGraph> graph_;
    // Base speed (room frame) for the contract stillness gate, plus the previous pose it differences.
    float base_speed_lin_ = 0.0f;                  // m/s   (EMA-smoothed)
    float base_speed_ang_ = 0.0f;                  // rad/s (EMA-smoothed)
    ControllerRoomVelocity room_vel_;              // room-frame base velocity (EMA), for overlay dead-reckoning
    std::uint64_t overlay_now_ms_ = 0;             // current compute time (overlay extrapolation target)
    std::optional<std::uint64_t> overlay_lidar_ts_ms_;  // last lidar stamp (overlay extrapolation base time)
    std::ofstream overlay_csv_;                    // per-cycle overlay-lag diagnostics
    bool overlay_csv_open_ = false;
    std::uint64_t overlay_csv_last_ms_ = 0;        // throttle for CSV rows
    // Cloud-vs-icon pose pairing — see the block in build_planning_step.
    std::ofstream overlay_pairing_csv_;
    bool overlay_pairing_csv_open_ = false;
    std::uint64_t overlay_pairing_last_ms_ = 0;

    // Logs what the planner's world contains over time (including residual_concept's occupancy grid).
    std::ofstream residual_world_csv_;
    bool residual_world_csv_open_ = false;
    std::uint64_t residual_world_last_ms_ = 0;
    void log_residual_world(std::uint64_t t_ms, const ControllerObstacleTracker &obstacle_tracker,
                            const ControllerRobotPose &robot_pose);
    // Fits the drawn cloud onto the room polygon and records yaw error against omega.
    std::ofstream cloud_fit_csv_;
    bool cloud_fit_csv_open_ = false;
    std::uint64_t cloud_fit_last_ms_ = 0;
    void log_cloud_wall_fit(std::uint64_t t_ms, ControllerObstacleTracker &obstacle_tracker,
                            const ControllerRobotPose &robot_pose);
    // Rate limit for the deferred-waypoint re-offer (see drive_mission_route). ~1 Hz.
    std::uint64_t last_reinstate_ms_ = 0;
    // Planner free-space callback handed to RouteFollower.
    rc::RouteFollower::FreeFn route_free_fn();

    // Per-cycle control record (tracker_diag.csv): command, clearance, Frenet error, arc length,
    // safety gate verdict, pose, and actuation timing. Logged at 10 Hz only while a mission is running.
    std::ofstream tracker_csv_;
    bool tracker_csv_open_ = false;
    void log_tracker_diagnostics(std::uint64_t t_ms, const rc::TrajectoryController::ControlOutput &o,
                              float commanded_adv, float measured_speed,
                              float path_kappa, float track_s, float measured_rot,
                              float pose_xy_std, float pose_theta_std,
                              const ControllerRobotPose &robot_pose,
                              const ControllerMotionCommander::OutputRateStats &ors,
                              float pose_stamp_age);
    float world_model_pose_stamp_age_ms_ = -1.f;

    // Closest the BODY has come to an obstacle this run; the cycle that beats it gets snapshotted.
    float tightest_cycle_clearance_ = std::numeric_limits<float>::max();
    // Sign of the last commanded rotation outside the deadband, and whether a reversal has already been
    // snapshotted this run (the first is enough; later ones would overwrite the file).
    int  prev_cmd_rot_sign_ = 0;
    bool reversal_captured_ = false;

    std::ofstream proximity_csv_;                  // near-obstacle black box ("why didn't it react")

    // ── FINAL-APPROACH BLACK BOX ─────────────────────────────────────────────────────────────────
    // The last metre into an affordance standpoint, and the terminal rotation. That rotation is driven
    // by TrajectoryController's align branch, which returns BEFORE every safety stage — no ESDF, no
    // footprint test — so nothing in the running system could say whether the robot had room to turn.
    // This records it per cycle instead of inferring it after the collision.
    std::ofstream approach_csv_;
    bool approach_csv_open_ = false;
    bool approach_active_ = false;                 // are we inside a logged approach right now
    std::string approach_target_;                  // which standpoint this approach belongs to
    float approach_min_clear_ = 0.f;               // tightest body clearance seen during the approach
    float approach_min_clear_align_ = 0.f;         // ... and during the rotation alone
    std::uint64_t approach_start_ms_ = 0;
    std::string approach_warned_;                  // standpoint we have already warned about
    void log_approach_diagnostics(std::uint64_t t_ms,
                                  const rc::TrajectoryController::ControlOutput &o,
                                  const ControllerRobotPose &robot_pose,
                                  const rc::TrajectoryController &path_controller);
    bool proximity_csv_open_ = false;
    std::uint64_t proximity_csv_last_ms_ = 0;      // throttle for proximity CSV rows
    std::optional<ControllerRobotPose> prev_robot_pose_;   // last pose at which the value actually changed
    std::uint64_t prev_robot_ts_ms_ = 0;                   // timestamp of that change (velocity dt base)
    // Stamped when the pose VALUE moves by more than an epsilon. Feeds the overlay's
    // pose_unchanged_ms column, which is time-since-the-estimate-moved and NOT pose latency —
    // it reads largest when the robot is nearly still. See the note at the computation.
    std::uint64_t last_pose_change_ms_ = 0;
    ControllerPolygon room_polygon_;
    std::optional<ControllerPathPlan> current_plan_;
    std::optional<Eigen::Vector2f> current_target_room_;
    std::optional<Eigen::Vector2f> manual_target_room_;
    std::optional<Eigen::Vector2f> manual_target_origin_room_;
    std::optional<ControllerTargetInfo> last_target_info_;
    int last_display_wp_index_ = 0;
    bool manual_target_dirty_ = false;
    ManualTargetStatus manual_target_status_;
    /// The manual target ended this way, if one was pending (the first ending is the one reported).
    void end_manual_target(ManualTargetEnd end)
    {
        if (manual_target_room_.has_value() and manual_target_status_.end == ManualTargetEnd::Pending)
            manual_target_status_.end = end;
    }
    std::uint64_t active_target_id_ = 0;
    // Set on the first cycle after adopting a target: if already at the goal on that cycle, no approach occurred,
    // so it must not be consumed as an arrival (prevents an immediate reach/dwell/re-offer loop).
    bool target_is_new_ = false;
    bool room_wait_logged_ = false;
    // Latched on DriveMode so the idle notice speaks again after any mode change.
    std::optional<rc::DriveMode> target_wait_logged_mode_;
    bool target_wait_logged_ = false;

    // ── Post-affordance dwell (see ControllerParams::affordance_dwell_ms) ─────────────────────────
    // Set at finalize_reached; until it passes, build_planning_step holds the base still and does NOT
    // consult the affordance planner. Gating BEFORE select_target matters: merely refusing to drive
    // would still let the manager claim the next affordance and publish an execution edge, so the
    // graph would say the robot is servicing an affordance it has not started.
    std::uint64_t affordance_dwell_until_ms_ = 0;   // the CLOCK part of the wait
    std::uint64_t affordance_dwell_deadline_ms_ = 0;   // the hard bound on the whole wait
    bool          dwell_logged_ = false;
    // ── CONFIRMING LOOKS (see ControllerParams::affordance_dwell_mask_hits) ───────────────────────
    // How many separate producer frames have carried a mask of the affordance's object since the dwell
    // began. Counted off the front camera's mask node directly rather than through the panel's composer: the
    // composer only runs while the affordance WINDOW IS OPEN, and behaviour that depends on whether a
    // window is open is not behaviour, it is a coincidence.
    int           dwell_mask_hits_ = 0;
    int           dwell_last_mask_frame_ = -1;
    mutable std::uint64_t front_mask_node_id_ = 0;   // cache for front_mask_node_id()
    // Whether THIS dwell is waiting on an acquisition at all — decided once, when it is armed, from the
    // finished affordance's contract and whether its look succeeded. Latched rather than recomputed:
    // the contract is re-resolved as soon as the next target is picked, so asking again mid-dwell would
    // answer about a different affordance.
    bool          dwell_wants_mask_ = false;
    // WHAT counts as a confirming look, captured when the dwell is armed: the finished contract's own
    // completion clauses, and the feedback node they are evaluated on. Using the producer's own
    // detection predicate — the very signal the servo used to declare success — instead of re-deriving
    // "is my object in the masks" by matching a YOLO class label against a graph node NAME. That match
    // can never succeed for an affordance whose object is not named after a COCO class (a room, a
    // metaconcept), so the wait it gated was unsatisfiable BY CONSTRUCTION, not merely unlucky.
    std::vector<rc::affordance::GoalClause> dwell_goal_;
    std::uint64_t dwell_feedback_node_ = 0;
    std::uint64_t dwell_last_log_ms_ = 0;
    // Did the last affordance's look actually SUCCEED (locked / detection fired), as opposed to timing
    // out? Set by the two executors that know — step_lockon and step_orient.
    bool          last_look_succeeded_ = false;
    // Count the looks and report the outcome, so the log distinguishes "acquired" from "gave up on".
    void count_dwell_mask_hits();
    // What the dwell is showing off — the object of the affordance that just finished. Carried only so
    // the camera/masks view can highlight the masks that action was TAKEN TO ACQUIRE.
    std::string   dwell_object_;
public:
    // The object whose masks the panel should highlight: the live affordance's, or during the dwell the
    // one that just finished. Empty when neither. Read by the worker each cycle.
    [[nodiscard]] const std::string &attention_object() const { return attention_object_; }
    // The standpoint that object is being observed FROM — the affordance's own target pose. Mirrors
    // attention_object() exactly (live affordance, or the just-finished one through the dwell) so the
    // overlay can never mark a standpoint belonging to a different affordance than the object it
    // highlights. Empty when no affordance is in play, or when the target is a clicked point (which
    // designs no standpoint at all — it IS the point).
    [[nodiscard]] const std::optional<ControllerStandpoint> &attention_standpoint() const
    { return attention_standpoint_; }
    // Seconds left of the post-affordance dwell (0 when not dwelling) — shown in the affordance panel.
    // Two phases: the CLOCK floor, then the bounded wait for the acquisition. Once the clock has passed
    // and the dwell is still armed, the number that means something is how long the bound will keep
    // waiting for the mask — a countdown that hit zero while the robot was still standing there would
    // be the panel contradicting the robot.
    [[nodiscard]] float dwell_left_s(std::uint64_t now_ms) const
    {
        if (affordance_dwell_until_ms_ == 0) return 0.f;
        if (affordance_dwell_until_ms_ > now_ms)
            return static_cast<float>(affordance_dwell_until_ms_ - now_ms) / 1000.f;
        return affordance_dwell_deadline_ms_ > now_ms
                   ? static_cast<float>(affordance_dwell_deadline_ms_ - now_ms) / 1000.f : 0.f;
    }
    // Confirming looks counted so far, and how many are wanted (0 = the dwell is the clock alone).
    [[nodiscard]] int dwell_mask_hits() const { return dwell_mask_hits_; }

    /// Is the affordance at a step whose completion actually READS the masks?
    /// True during the servo lock-on, during an Orient glance, and through a dwell that is counting
    /// confirming looks — the three places the detection predicate is evaluated. False while claiming,
    /// navigating or aligning, where the masks are on screen but nothing is being decided by them.
    /// The affordance view uses it to decide whether to draw the YOLO ROIs at all: silhouettes shown
    /// during the drive are clutter over the one thing worth watching then (where the belief puts the
    /// object), and worse, they invite reading a detection as progress at a step that ignores it.
    [[nodiscard]] bool look_step_active() const
    {
        return lockon_.active() or orient_start_ms_.has_value()
            or (affordance_dwell_until_ms_ != 0 and dwell_wants_mask_);
    }
private:
    std::string attention_object_;
    std::optional<ControllerStandpoint> attention_standpoint_;
    // The standpoint of the target currently in force, or nothing when it is not an affordance's.
    // ONE derivation, called from every place attention_object_ is written, so the pair cannot drift.
    [[nodiscard]] std::optional<ControllerStandpoint> current_standpoint() const;
    // Mirror of AffordanceManager::suppressed_name(), pushed into the view. Held on the session because
    // the panel snapshot is assembled here and the manager is not reachable from the publish site.
    std::string suppressed_affordance_;
    // Names the branch that ended a cycle without sending a speed command (see the .cpp).
    void note_no_command(std::source_location loc = std::source_location::current());
    rc::why::Evidence why_;                 // this cycle's evidence (motion_verdict.h)
    rc::why::AffordanceMemory why_aff_memory_;   // the last sighting of each door-passage affordance, kept past deletion
    void observe_door_passage_why(std::uint64_t now_ms);   // passage note + memory, once per cycle (sync_world_state)
    // The name of what the robot is being driven to, for the "MOVING — to …" detail.
    [[nodiscard]] std::string why_target_name() const;

    // Rate limit for the "target is boxed in" warning — the condition persists as long as the target does.
    std::uint64_t last_unreachable_log_ms_ = 0;

    // Distance (m) our repair moved the standpoint this cycle, so the arrival test can distinguish being at
    // the producer's standpoint (up to small repairs) from a repair that relocated the goal onto the robot.
    float last_repair_applied_m_ = 0.f;
    // Rate limit for "the repair would have substituted a different standpoint".
    std::uint64_t last_repair_reject_log_ms_ = 0;
    std::uint64_t last_pocket_dump_ms_ = 0;   // rate limit for unreachable_world.txt
    // ★THE CURRENT TARGET IS AN APPROACH, NOT THE STANDPOINT ROOM ASKED FOR. Set when the published
    // cell is unroutable and we drive to the closest reachable pose instead: the drive is real work,
    // but the completion must say `unreachable`, or room books an observation from a vantage the robot
    // never stood at. It is the difference between "I could not get there" and "I was there".
    bool target_is_approach_only_ = false;

    // Physical-stuck recovery state. Decisions live in pure rc::StallJudge (stall_judge.h); this class feeds it
    // measurements and acts on the verdict.
    rc::StallJudge stall_judge_;
    // Throttle stalls (robot held still by our own speed limiter): reported and counted, never escaped.
    float stall_throttled_s_ = 0.f;
    int   stall_throttled_windows_ = 0;
    std::ofstream stall_events_csv_;
    bool  stall_events_csv_open_ = false;
    void  log_stall_event(const char *verdict, const rc::StallJudge::Report &r,
                          const Eigen::Vector2f &pos, float sigma, std::uint64_t t_ms);
    // Rate limit for the planner-failure HOLD message. Planner failure is deliberately NOT routed into the
    // stuck/escape reflex (reversing cannot fix a planner), so this line is the only signal that it happened.
    std::uint64_t last_no_route_log_ms_ = 0;
    std::uint64_t no_route_since_ms_    = 0;   ///< first cycle of the current no-route HOLD (0 = routing fine)
    std::string   reach_unreachable_why_;      ///< non-empty ⇒ report this Reach standpoint Unreachable next cycle
    /// Affordance node (id + name) captured when flagged, so the report completes that exact node even if selection moves on.
    std::uint64_t reach_unreachable_node_ = 0;
    std::string   reach_unreachable_name_;
    bool          route_dropped_ = false;      ///< an Unreachable was just reported: stop and drop the old route
    std::ofstream plan_track_csv_;             ///< plan_track.csv: per-cycle plan geometry + tracking errors
    // Chain monitors (controller_chain_monitor.cpp): marks + plan-first while the chain drives.
    // Returns true when the chain asks for a re-plan this cycle.
    enum class ChainAction { None, Replan, Episode };
    ChainAction step_chain_monitor(const ControllerRobotPose &robot_pose, const rc::ControlOutput &out,
                                   ControllerObstacleTracker &obstacle_tracker, const rc::TrajectoryController &path_controller);
    // Live returns (contact band, room frame, window span) and one update of the marks belief; run by the
    // monitor while the chain tracks and by the hybrid during an episode or wait (controller_chain_hybrid.cpp).
    struct ChainObs { std::vector<rc::policy::Return> cells; std::size_t cleared = 0; std::vector<Eigen::Vector2f> cleared_at; };
    ChainObs chain_observe(const rc::policy::Pose2 &bel, ControllerObstacleTracker &obstacle_tracker);
    float chain_sigma_track_now_ = 0.10f;      ///< this cycle's sigma_track posterior (the monitor's)
    // the monitor's last verdict, for the status panel: 0 clear, 1 problem seen beyond reach, 2 unmapped cause, 3 impassable,
    // 4 hand-off; its distance ahead (m, route arc), the progress monitor's last judgement, and when (steady ms)
    int chain_last_verdict_ = -1; float chain_last_ahead_m_ = 0.f; bool chain_last_stall_ = false; std::uint64_t chain_last_monitor_ms_ = 0;
    // Wait state: no route on map + marks, but one exists on the map alone -> stopped and watching until a mark clears.
    bool chain_wait_ = false;
    // Current drive mode and automatic switches (logged once per transition):
    //   "spline"  = chain tracker drives a fitted route
    //   "policy"  = local policy drives (handed-off episode, cross, door route, lock-on, orient, tour, or no chain route)
    //   "recover" = route failed and is being re-planned on map + marks
    //   "wait"    = recover found no route on map + marks, only on map alone — stopped, watching marks
    // Set from monitor verdicts only; note_mode builds the reason and logs only on change.
    std::string drive_mode_ = "none";
    std::string drive_mode_why_;
    template <class WhyFn> void note_mode(std::string_view mode, WhyFn &&why)
    {
        if (drive_mode_ == mode) return;
        drive_mode_why_ = why();
        std::println("[mode] {} -> {} (why: {})", drive_mode_, mode, drive_mode_why_);
        drive_mode_ = mode;
    }
    // ── Hybrid chain (Policy.HybridChain; controller_chain_hybrid.cpp) ──
    [[nodiscard]] bool chain_hybrid_on() const
    { return params_ != nullptr and params_->policy_hybrid_chain and params_->chain_monitor_enabled; }
    bool chain_hybrid_place_ = false;          ///< drive_with_policy reached its PLACE branch last cycle (the chain plans for it)
    bool plan_is_policy_stub_ = false;         ///< current_plan_ is the policy branch's unsmoothed display route, not the chain's
    std::uint64_t plan_stub_replaced_for_ = 0; ///< the target whose stub was already re-planned onto the chain (once per target)
    struct ChainEpisode
    {
        bool active = false, final = false;    ///< final: the episode's goal is the target itself (its Arrived completes it)
        Eigen::Vector2f sub = Eigen::Vector2f::Zero();
        float s_end = 0.f;                     ///< arc length where the handed-over stretch ends
        double next_pass_s = 0.0;              ///< next passability evaluation (twice a second)
        std::shared_ptr<std::vector<char>> corr; Eigen::Vector2f corr_origin = Eigen::Vector2f::Zero(); float corr_cell = 0.05f; int corr_w = 0, corr_h = 0;
        std::string why;
    };
    ChainEpisode chain_ep_;
    ControllerPolygons chain_ep_marks_;     ///< the marks' squares as the planner had them when the episode began (frozen during it)
    const char *chain_ep_request_ = nullptr;   ///< a hand-off asked for this cycle (why), served by the PLACE branch next
    int chain_ep_first_bad_ = 0;
    Eigen::Vector2f chain_last_replan_at_{1e9f, 1e9f};
    void chain_start_episode(const rc::policy::Pose2 &bel, const std::vector<rc::policy::Return> &cells, int first_bad, const char *why);
    // one cycle of an episode; true = it owned the cycle
    bool chain_drive_episode(const rc::policy::GoalSpec &final_spec, const std::string &who, const ControllerRobotPose &robot_pose,
                             const ControllerRobotPose &cpose, rc::TrajectoryController &path_controller,
                             ControllerObstacleTracker &obstacle_tracker, ControllerMotionCommander &motion_commander,
                             ControllerDisplay &display, rc::AffordanceManager &affordance_manager, const TimeSource &time_source);
    void chain_episode_failed(const rc::policy::Pose2 &bel, const std::vector<rc::policy::Return> &cells, float s0, float s1, const char *why);
    /// True when the hybrid chain drives with active marks: marks enter the planner world, a marked window
    /// triggers plan-first re-planning, a cleared mark may shorten the route, and no route on map + marks with
    /// one on the map alone enters wait.
    [[nodiscard]] bool chain_marks_drive() const
    { return params_ != nullptr and params_->chain_marks_drive and chain_hybrid_on(); }
    std::ofstream chain_csv_;                  ///< chain_monitor.csv
    rc::chain::MarkSet chain_marks_;           ///< controller-local marks (room frame of chain_marks_room_)
    std::string chain_marks_room_;             ///< the room whose frame the marks are in (a room switch drops them)
    bool chain_marks_in_world_ = false;        ///< this cycle's planner world holds the marks (sync_world_state)
    rc::attrib::PlannerInputs planner_inputs_;   ///< what set_world was given this cycle, named (planner_attrib.h; field dump only)
    bool chain_clear_check_ = false;            ///< a mark near the route cleared: next cycle, re-plan only if the route gets SHORTER
    bool chain_marks_off_ = false;             ///< no route with marks to current target: plan on map alone (triggers wait)
    rc::chain::ProgressMonitor chain_progress_;
    float chain_s_prog_ = 0.f, chain_last_t_s_ = 0.f;
    bool chain_have_s_ = false;
    std::uint64_t chain_last_gen_ = 0; 
    Eigen::Vector2f chain_last_mark_at_{1e9f, 1e9f};
    double chain_xt_w2_ = 0.0, chain_yaw_w2_ = 0.0, chain_xt_m_ = 0.0;   ///< sum x^2 ds, sum dyaw^2 ds, sum ds (driven along the route)
    // the marks' relocalisation carry: odometry integrated from odo_v_/odo_w_, and last cycle's (believed, odometry) poses
    rc::policy::Pose2 chain_odom_{Eigen::Vector2f::Zero(), 0.f}, chain_prev_odom_{Eigen::Vector2f::Zero(), 0.f},
                      chain_prev_bel_{Eigen::Vector2f::Zero(), 0.f};
    bool chain_have_prev_ = false;
    double chain_prev_pose_stamp_ms_ = 0.0;   ///< the believed pose's own stamp last cycle (now - pose age)
    std::uint64_t chain_prev_odo_stamp_ms_ = 0; double chain_odo_period_s_ = 0.0, chain_odo_period_n_ = 0.0;   ///< odometry sample period (running mean)
    /// A Reach standpoint (exploration: where exactly does not matter) the body cannot take — occupied, or wedged
    /// on the way in. Flag it; report_unreachable_if_no_route() tells the producer, which picks another.
    bool flag_reach_unreachable(std::string why)
    {
        if (not last_target_info_.has_value() or not last_target_info_->from_affordance) return false;
        if (not target_contract_known_ or target_contract_.policy != rc::affordance::Policy::Reach) return false;
        if (reach_unreachable_why_.empty()) name_flagged_node(std::move(why));
        return true;
    }
    void name_flagged_node(std::string why)
    {
        reach_unreachable_why_ = std::move(why);
        reach_unreachable_node_ = last_target_info_.has_value() ? last_target_info_->node_id : 0;
        reach_unreachable_name_ = last_target_info_.has_value() ? last_target_info_->node_name : std::string{};
    }
    /// Report the flagged verdict on the node it names; runs before selection and from the no-plan hold.
    void report_flagged_unreachable(rc::AffordanceManager &affordance_manager);
    /// With [Policy] Enabled: hand back any affordance standpoint the occupancy belief rejects (standpoint_fit.h)
    /// without re-siting, so the producer re-solves inside its own band.
    bool flag_standpoint_unreachable(std::string why)
    {
        if (not last_target_info_.has_value() or not last_target_info_->from_affordance) return false;
        if (reach_unreachable_why_.empty()) name_flagged_node(std::move(why));
        return true;
    }
public:
    /// No route for > 5 s ⇒ report Unreachable to the affordance producer. Called on EVERY cycle the worker
    /// fails to plan (ensure_current_plan false returns before execute_plan) and from execute_plan.
    void report_unreachable_if_no_route(rc::AffordanceManager &affordance_manager, const TimeSource &time_source);
    /// The order on an object's affordance ended without completing it (a stop): its claim is given back. Every cycle.
    void release_ended_order(rc::AffordanceManager &affordance_manager);
private:

    // Grid planner with exact robot-footprint collision (rasterised obstacle polygons, single explicit safety_margin_m).
    rc::GridPlanner grid_planner_;
    // Session totals: metres driven and wall time since startup, across every mission, target and
    // affordance (see the cycle). Distinct from MissionRunner's, which counts only while a mission runs.
    float session_distance_m_ = 0.f;
    std::optional<Eigen::Vector2f> odo_last_pos_;
    std::uint64_t odo_last_ms_ = 0;
    std::uint64_t session_start_ms_ = 0;

    // Log dedup: repair and unreachability are both DETERMINISTIC and re-evaluated every cycle, so an
    // unchanged answer must not reprint. Steady state should look steady in the log.
    std::optional<Eigen::Vector2f> last_repair_;
    std::string last_repair_name_;
    // Records where ensure_current_plan failed to route so repair can widen the search. Keyed on
    // (node name, producer raw pose, robot pose) — not world_hash, which changes every set_world (route_failure_memory.h).
    // plan() is always tried first, so recovery when the map opens needs no map key.
    rc::RouteFailureMemory route_failure_;
    // The soft/hard residual census line (sync_world_state): logged on change, at most every 10 s.
    int last_residual_soft_logged_ = -1, last_residual_hard_logged_ = -1;
    std::uint64_t last_residual_split_log_ms_ = 0;

    // ── Resolved standpoint and path generation ──────────────────────────────────────────────────
    // The resolved standpoint is held across cycles so belief-field flicker does not shift the target
    // and trigger endless replans; local footprint/turn feasibility is rechecked every cycle and drops
    // the hold if it fails.
    // Path generation counter: bumped on every replan so cross-track samples spanning a path switch
    // are not misread as trajectory excursions.
    std::uint32_t path_generation_ = 0;
    std::uint64_t last_carrot_collapse_log_ms_ = 0;   // rate limit for the collapse report

    std::optional<Eigen::Vector2f> resolved_standpoint_;
    Eigen::Vector2f                resolved_for_cell_ = Eigen::Vector2f::Zero();
    // The reachability repair, computed ONCE for a given raw standpoint and held. Recomputing it per
    // cycle makes the target follow the robot (nearest_reachable is measured FROM the robot).
    std::optional<Eigen::Vector2f> unroutable_fix_;

    // ── PER-CONSUMER POSE (see ControllerWorldModel's two readers) ───────────────────────────────
    // The freshest pose the RT tree holds, resolved once per cycle and given ONLY to the control law.
    // Everything else keeps the scan-aligned pose it already had, because the split is the point: the
    // tracker's e_y/e_psi are about where the robot IS, while anything reasoning about the obstacle set
    // alongside the instant it was captured wants the pose that goes with it. Empty ⇒ the tree had
    // nothing fresher and the scan-aligned pose is used, which is exactly the previous behaviour.
    std::optional<ControllerRobotPose> tracker_pose_;
    // How far the fresh pose sits from the scan-aligned one, i.e. the correction actually applied. This
    // is the number that says whether the split bought anything, and it costs one subtraction.
    float tracker_pose_lead_m_ = 0.f;

    // ── Yaw-correction monitor (temporary; delete with GridPlanner::pose_free_legacy) ─────────────
    // Measures how often the corrected footprint orientation differs from pose_free_legacy over C-space
    // and at the current robot and target poses.
    bool census_logged_ = false;
    long yawfix_cycles_ = 0;
    long yawfix_robot_now_blocked_ = 0;    // corrected refuses the robot's own pose; legacy allowed it
    long yawfix_robot_now_free_ = 0;       // ...and the reverse: room the correction gave back
    long yawfix_target_now_blocked_ = 0;
    long yawfix_target_now_free_ = 0;
    std::uint64_t yawfix_log_ms_ = 0;
    void monitor_footprint_orientation(const ControllerPlanningStep &step, std::uint64_t timestamp_ms);

    // ── Approach commitment ──────────────────────────────────────────────────────────────────────
    // Holds the producer's accepted standpoint for the duration of one approach so mid-flight viewpoint
    // republishes do not move the goalposts before arrival. Taken when an affordance standpoint is first
    // accepted and released when that approach concludes (clearing last_target_info_).
    // Applied before our own repairs (reachability, boxed-in, recheck_standpoint_on_approach), so world-
    // driven repairs can still relocate an occupied or unroutable standpoint.
    struct ApproachCommitment
    {
        std::uint64_t node_id = 0;          // the affordance this commitment belongs to
        int epoch = 0;                      // WHICH producer proposal this is — echoed on the wire
        Eigen::Vector2f room_pos{0.f, 0.f}; // the standpoint we accepted and will drive to
        float yaw_rad = 0.f;                // and the facing that came with it — a pose is both
        Eigen::Vector2f last_offer{0.f, 0.f};          // the most recent thing the producer published
        Eigen::Vector2f last_offer_counted{0.f, 0.f};  // the last offer the counter below has counted
        int deferred = 0;                   // republishes held off — REPUBLISHES, not cycles
        bool edge_seen = false;             // our `executing` edge has been observed in the graph
    };
    // ── WHY THE PIPELINE REFUSED TO PLAN THIS CYCLE ──────────────────────────────────────────────
    // ★ensure_current_plan() returning false is the one outcome with NO diagnosis attached, and it is
    // also the one that freezes the canvas: compute() returns on it WITHOUT updating the display, so
    // exactly when something has gone wrong the view stops telling you anything. Each false return now
    // names itself, and the worker prints it throttled.
    std::string hold_reason_;
    void note_hold(std::string why) { hold_reason_ = std::move(why); }

public:
    [[nodiscard]] const std::string &hold_reason() const { return hold_reason_; }
    // For the relative-motion executor (controller_relative_motion.h): the SAME footprint predicate the planner
    // plans with, and the room polygon it was rasterised from — both refreshed every cycle in sync_world_state.
    [[nodiscard]] const rc::GridPlanner &grid_planner() const { return grid_planner_; }
    [[nodiscard]] const ControllerPolygon &room_polygon() const { return room_polygon_; }
private:

    RouteChangedCallback route_changed_cb_;
    // One place to fire it, so a future re-authoring site cannot forget: everything that replaces the
    // curve already funnels through on_route_reauthored() or build_route().
    void note_route_changed() { if (route_changed_cb_) route_changed_cb_(); }

    std::optional<ApproachCommitment> approach_commit_;
    std::uint64_t approach_commit_log_ms_ = 0;   // rate limit for the deferral line
    // Applied where the producer's pose lands, before every repair. Returns nothing: it edits
    // `step.target` in place, which is the only way a caller can be sure it cannot be forgotten.
    void hold_approach_commitment(ControllerPlanningStep &step, std::uint64_t timestamp_ms);
    void apply_anchor_standpoint(ControllerPlanningStep &step, const ControllerRobotPose &robot_pose);
    struct AnchorStandpointLatch { std::uint64_t node_id = 0; int epoch = 0; Eigen::Vector2f room_pos = Eigen::Vector2f::Zero(); };
    std::optional<AnchorStandpointLatch> anchor_standpoint_latch_;   // one fused standpoint per proposal

    std::uint64_t approach_blocked_log_ms_ = 0;   // rate limit for "found nowhere better"
    // Shared robot footprint built once from the graph's mesh (controller_robot_body.h) and pushed to
    // grid_planner_ and path_controller; all other consumers read it here.
    rc::RobotFootprint approach_body_ = rc::RobotFootprint::shadow();
    std::uint64_t aif_trace_next_ms_ = 0;
    std::uint64_t reach_wait_target_ = 0;
    bool anchor_cross_last_mouth_missing_ = false;   // at the vantage, no mouth seen through the door (or not believed open)
    std::string door_mouth_hold_logged_;   // a Reach whose goal the world brings about, waiting at its standpoint (close)   // [cross-aif] 1 Hz trace of the door servo's state
    // Guard-net footprints (lidar_body_guard.h): returns_body_ (planning hull ∪ mesh outline: what a return can hit)
    // and self_body_ (hull ∪ mesh ⊕ σ_r: self-filter mask). Empty until body loads ⇒ falls back to planning hull.
    std::vector<Eigen::Vector2f> returns_body_, self_body_;
    // Room-frame cells that held a world return on the previous sweep, preventing a wall the robot touches from
    // being dropped as self (rc::lidar_guard_returns_from). Updated by live_returns.
    mutable rc::LidarWorldMemory returns_world_memory_;
    bool tracker_turn_room_logged_ = false;   // tracker turn room state (logged on transitions)
    [[nodiscard]] const std::vector<Eigen::Vector2f> &returns_body() const
    {
        return returns_body_.empty() ? approach_body_.polygon() : returns_body_;
    }
    bool anchor_returns_binding_logged_ = false;   // returns ceiling binding (logged on transitions)
    bool returns_hold_in_window_ = false;   // live returns held the command during the open stall-judge window
    bool startup_census_done_ = false;      // parked start-up returns census logged once
    std::string anchor_census_for_;         // cross whose first-cycle returns census was logged
    std::string anchor_band_logged_for_;    // cross whose first band return was logged
    bool body_loaded_ = false;                 // one-shot guard: load when the robot node first appears
    // ★WHAT THIS BASE CAN DO, as opposed to what we have chosen to ask of it. Read once beside the body
    // (the robot node states both), and held rather than re-read because it is a property of the hardware,
    // not a signal. Every field is optional and absent means "the base did not say — keep our constant",
    // never zero. Nothing here clamps anything: see common/robot_capability/robot_capability.h on why the
    // audit reports and does not retune.
    rc::BaseCapability base_capability_;
    // Re-ask the standpoint against the LIVE return cloud once the robot is close enough for that cloud
    // to carry information about it, and move it if it is occupied by something the grid has forgotten.
    // Mutates step.target (position and, when it moves, the facing yaw that aims at the object).
    void recheck_standpoint_on_approach(ControllerPlanningStep &step,
                                        ControllerWorldModel &world_model,
                                        ControllerObstacleTracker &obstacle_tracker,
                                        const rc::TrajectoryController &path_controller,
                                        std::uint64_t timestamp_ms);

    // Drive the selected tour in REVERSE waypoint order. A property of the RUN, set when Run is
    // pressed, honoured by build_route — which reverses a local copy, so the recorded mission on disk is
    // never touched and the flag cannot leak into missions.toml.
    bool route_reverse_ = false;

    rc::MissionRunner mission_;
    rc::DoorPassage door_passage_;                                  // controller_door_passage.h
    std::uint64_t crossing_door_ = 0;                               // link 0 written on this door (0 = none)
    /// Servo overlay on the 2D canvas (aim direction and blocking returns/jambs). Robot frame, written every servo
    /// cycle, drawn while fresh (kCrossVizFreshMs).
    struct CrossViz
    {
        std::int64_t stamp_ms = 0;
        bool has_aim = false;
        Eigen::Vector2f aim = Eigen::Vector2f::Zero();          ///< the law's target for the body's front
        float own_adv = 0.f, own_rot = 0.f;                     ///< the servo's own command (before any guard)
        float out_adv = 0.f, out_rot = 0.f;                     ///< what was sent
        std::vector<Eigen::Vector2f> blockers;                  ///< live returns binding the cap
        std::vector<Eigen::Vector2f> jambs;                     ///< the anchor's jambs/leaf, when the jamb guard backs off
        std::vector<std::string> why;                           ///< one short line per active limiter
    };
    static constexpr std::int64_t kCrossVizFreshMs = 500;   // display staleness: a few control cycles
    CrossViz cross_viz_;
    std::string cross_status_;   // status column "cross:" line explaining why the servo is or is not advancing
    std::string door_required_;                                     // its required affordance this cycle ("" = none)
    rc::ApproachOrder approach_order_;                              // controller_approach_order.h
    std::string approach_required_, approach_option_;               // its node and side this cycle ("" = none)
    std::string approach_order_claim_;                              // …and the one last cycle (release_ended_order)
    std::optional<rc::LastingGoal> lasting_goal_;                   // this cycle's goal of a lasting Orient (lasting_goal.h)
    bool lasting_blocked_ = false;                                  // log dedup: its turn does not fit where the robot stands
    std::optional<float> turn_only_rate_;                           // set around the policy tick of a lasting Orient: no travel
    void drop_target_state();
    std::optional<rc::LastingInput> read_lasting_input(const ControllerTargetInfo &target) const;
    bool command_explore_ = false;                                  // Mission mode: an `explore` order is active
    std::string pending_explore_rename_;                             // a same-room rename awaiting the next selection cycle
    std::string explore_room_;                                       // …and the room it confines the contest to ("" = none)
    std::optional<Eigen::Vector2f> passage_door_centre_;            // the passage's door node, current room frame
    // ── DOOR ROUTE ([DoorPassage] UseRoute — controller_door_passage.h ROUTE MODE, door_route.h). The passage names the leg;
    //    the session builds ONE RouteFollower route for it (grid-planned hops, one curve) and drives it: the tracker follows
    //    the curve (the [Policy]-off chain, as a mission route), or the policy takes its points as successive Place goals
    //    (as a mission tour under the policy). Kept apart from route_ — that one belongs to a recorded mission.
    std::optional<rc::DoorPassage::RouteLeg> door_route_leg_;      // this cycle's leg (nullopt = no door route to drive)
    rc::RouteFollower door_route_;
    std::string door_route_key_;                                    // the leg door_route_ was built (or last tried) for
    bool door_route_active_ = false;                                // built for the current leg and not yet ended
    bool door_route_installed_ = false;                             // handed to the tracker (policy off)
    std::uint64_t door_route_build_ms_ = 0;                         // last build attempt
    Eigen::Vector2f door_route_n0_{0.f, 1.f};                      // the perceived opening's through-normal, latched per leg (near side)
    std::string door_route_n0_key_, door_route_through_key_;       // door|room it was latched for / already reported THROUGH
    std::string door_route_opening_key_;                           // door|room whose OPENING the body was seen in (THROUGH needs it)
    std::string door_route_latch_room_;                            // the room the latch belongs to (a change resets it)
    bool door_route_body_in_opening_ = false;                      // some part of the body is in the perceived opening
    float door_route_last_s_body_ = -1e9f;    ///< the body's s past the perceived opening, last measured (drive_door_route)
    float door_route_last_r_body_ = 0.f;      ///< the body's circumscribed radius used with it
    std::uint64_t anchor_servo_last_ms_ = 0;  ///< the AIF law's last step (its control period)
    std::string door_servo_logged_;           ///< the leg key whose servo hand-over was logged
    std::string door_servo_refused_logged_;   ///< the leg key whose refused hand-over was logged
    /// Re-aim goal (room frame: position, yaw) set by drive_door_route when arrived at vantage but off-axis/misfaced;
    /// drive_with_policy drives it instead of holding.
    std::optional<std::pair<Eigen::Vector2f, float>> door_reaim_goal_;
    std::string door_reaim_logged_;   ///< the leg key whose re-aim was logged
    std::optional<float> door_face_yaw_;   ///< forward heading to turn the body to, in place, at the vantage (set afresh each cycle; should_face_door)
    std::string door_face_turning_key_;   ///< the leg key whose turn-to-face has begun (kept until the servo can start or the goal is reached)
    std::string door_face_logged_;    ///< the leg key whose turn-to-face was logged
    std::uint64_t door_route_anchor_id_ = 0;                        // the anchor whose PERCEIVED opening the route was built on (0 = the room-frame door)
    // The opening door_concept's interaction anchor measures for this door (robot frame ∘ the robot's pose), if one is fresh:
    // the door route's axis (door_route.h) and the gap the installed route must still pass through.
    struct PerceivedDoor { rc::door_route::Axis axis; rc::policy::RoomGap gap; std::uint64_t anchor_id = 0; std::string name; };
    std::optional<PerceivedDoor> perceived_door(const std::string &door, const ControllerRobotPose &robot_pose) const;
    std::uint64_t door_route_failed_ms_ = 0;                        // last failure (build or drive): a rebuild waits kDoorRouteRebuildMs
    static constexpr std::uint64_t kDoorRouteRebuildMs = 2000;      // as the mission route's build retry: the map gets a moment
    std::vector<rc::policy::RouteWaypoint> door_route_goals_;       // the curve's points as Place goals (policy on)
    int door_route_goal_index_ = 0;
    int door_route_vantage_goals_ = 0;                              // goals up to and including the vantage (a through leg holds there until the cross is raised)
    std::uint64_t door_route_cross_claim_ = 0;                      // aff_<door>_cross claimed by the through-leg (0 = none)
    // ── Chained actions (chained_action.h) ──
    std::string dp_chain_close_;                 ///< this cycle's chained close (DoorPassage::Out::chain_close)
    std::uint64_t chain_close_claim_ = 0;        ///< aff_<door>_close claimed while the robot drives on to the next goal (0 = none)
    struct ChainEnd { float s = 0.f; float yaw = 0.f; };   ///< the cross's end, chosen toward the next step's goal
    std::optional<ChainEnd> chain_end_;          ///< for the CURRENT through-leg (reset when the leg ends)
    std::string chain_end_key_;                  ///< the leg key (+ next goal) chain_end_ was computed for
    /// The cross servo's / policy's through standoff: the chosen chained end, else Controller.AnchorCrossStandoffM.
    [[nodiscard]] float cross_standoff_m() const
    {
        return chain_end_.has_value() ? chain_end_->s : (params_ != nullptr ? params_->anchor_cross_standoff_m : 2.0f);
    }
    void update_chain_end(const ControllerPlanningStep &step);
    std::optional<Eigen::Vector2f> door_route_vantage_;   // the point the route's vantage goal IS, for door_route_key_ (set when the route is built)
    bool door_route_no_vantage_ = false;                  // the route was built with no vantage: the body already stands in the doorway
    std::optional<bool> at_vantage_logged_;               // last logged value of the hand-over gate, to log only its changes
    float door_vantage_s_ = 0.f;                    // arc length of the vantage V along the door route
    bool build_door_route(const ControllerRobotPose &robot_pose, std::uint64_t now_ms, float tol_xy);
    /// door_concept's verdict / band for a shut door's approach, contract level cached per leg (door_reach_reading.h).
    rc::door_route::ShutApproach shut_approach_;
    /// Local policy free-space test (planner distance field extended past raster vs bare inscribed radius);
    /// door route vantages must pass it as well.
    [[nodiscard]] std::function<bool(const Eigen::Vector2f &)> policy_free_fn() const;
    bool drive_door_route(const ControllerPlanningStep &step, rc::TrajectoryController &path_controller,
                          ControllerMotionCommander &motion_commander, const TimeSource &time_source);
    std::vector<std::vector<Eigen::Vector2f>> door_passages_;       // its free corridor this cycle (room frame)
    std::optional<AnchorCrossReading> anchor_cross_;                // THIS cycle's anchor, fresh or WAITED for (nullopt = room route)
    // While a Cross step is anchored it never falls back to the room route. engaged = driven on a fresh anchor
    // (a stale one then stops and waits); before engagement, turns toward anchor_wait_pose_ (carried from
    // anchor_wait_theta_). Bounded by target_contract_.timeout_ms, then handed back Unreachable.
    bool anchor_cross_engaged_ = false;
    std::uint64_t anchor_wait_since_ms_ = 0;                        // first stale cycle of the current wait (0 = none)
    std::int64_t anchor_wait_stamp_ = 0;                            // the stale pose's stamp anchor_wait_pose_ holds
    rc::interaction::RelPose anchor_wait_pose_;                     // that pose, in the robot frame at anchor_wait_theta_
    float anchor_wait_theta_ = 0.f;                                 // the robot's room heading when it was latched
    bool anchor_wait_blocked_ = false;                              // wait turn was judged spinning
    // Elapsed time a spinning verdict has held on a rotation-dominant servo command (not treated as a wedge).
    std::uint64_t anchor_spin_since_ms_ = 0;
    bool anchor_backoff_logged_ = false;                             // the jamb-deadlock backoff: log on change
    bool anchor_turn_room_logged_ = false;                           // servo turn making room (log on change)
    bool anchor_leaf_logged_ = false;                                // anchor carries a leaf (log on change)
    bool anchor_carried_logged_ = false;                             // driving on carried pose past room switch (log on change)
    bool anchor_through_ = false;                                    // servo reached `through` in this claim
    std::optional<ControllerTargetInfo> clearing_target_;                // cross being executed, kept past the room switch
    bool anchor_predicted_logged_ = false;                           // driving on predicted anchor (log on change)
    // ── Anchor state per claim (policy enabled; reset by reset_anchor_cross_state) ──────────
    std::int64_t anchor_claim_since_ms_ = 0;                         // when this claim first read its anchor (door_concept's clock)
    std::optional<rc::policy::RoomAnchor> anchor_prev_room_;         // the last block read, room frame (the re-init test's reference)
    // Localiser room pose history over kDoorwaySwitchS (door_concept's clock), so each anchor block is placed at
    // its capture pose and aged by the motion made since.
    std::deque<std::tuple<std::int64_t, Eigen::Vector2f, float>> policy_pose_ring_;
    [[nodiscard]] std::optional<ControllerRobotPose> policy_pose_at(std::int64_t stamp_ms) const;
    bool anchor_prev_covered_ = false;                               // the last block was placed through a recorded pose
    rc::policy::BlockFrame anchor_block_frame_;                      // room frame the pose ring and last block are in
    bool anchor_clearing_released_ = false;                          // clearing was given up — do not re-engage on gap
    float switch_sigma_r_ = -1.f;                                    // room_concept pose σ at the room switch (< 0 = unset)
    std::int64_t anchor_uncovered_logged_stamp_ = 0;                 // the last uncovered stamp logged (one line per block)
    rc::policy::AnchorLostBelief anchor_lost_;                       // P(anchor is lost), recursive per block
    rc::policy::DoorwayBelief doorway_belief_;                       // P(gap line is the door), recursive per cycle
    double doorway_belief_t_ = -1.0;                                 // its last update (steady s; < 0 = none this claim)
    bool anchor_parked_logged_ = false;                              // a block from before this claim was refused (log on change)
    bool policy_goal_on_gap_logged_ = false;                         // the MAP goal line's last choice (log on change)
    bool policy_goal_line_known_ = false;
    /// Per-cycle anchor block bookkeeping: refuse blocks written before this claim (parked predictions from a prior
    /// claim) and score newer blocks against anchor_prev_room_ (p_reinitialised); re-initialisation ends `engaged`,
    /// and every block updates anchor_lost_.
    void note_anchor_block(const ControllerRobotPose &robot_pose);
    /// TODO hook: read door_concept's published P(anchor is lost) attribute here once available; nullopt falls back
    /// to anchor_lost_.lambda.
    [[nodiscard]] std::optional<double> anchor_owner_p_lost() const { return std::nullopt; }
    // Cross engaged / wait / spin state belongs to one claim: reset on target (node, epoch) change in
    // resolve_target_contract and on hand-back in report_unreachable_if_no_route.
    void reset_anchor_cross_state();
    rc::StallVerdict last_judged_verdict_ = rc::StallVerdict::None;  // the stall judge's last closed window
    std::uint64_t anchor_latched_id_ = 0;                           // last anchor read, kept while the cross lasts
    std::string anchor_latched_for_;                                // the cross affordance it was read for
    int anchor_mode_logged_ = -1;                                   // -1 none, 0 room route, 1 anchor, 2 waiting: log on change
    // Anchor drawn on the 2D view: set only by step_anchor_cross when engaged with a fresh anchor, cleared each
    // cycle and when update_cross_anchor finds none; update_display re-checks age against kAnchorStaleMs.
    std::optional<AnchorCrossReading> anchor_drawn_;
    std::uint64_t door_views_last_ms_ = 0;   // throttle of the canvas's believed-door drawing (door_leaf_geometry.h)
    std::uint64_t approach_view_last_ms_ = 0;   // throttle of the canvas's approach-options drawing (controller_approach_view.h)
    // `through` requires the robot to have been observed on the near side (s < -body half-length on a seen gap
    // or seen anchor) earlier in this claim.
    rc::CrossThroughGate cross_gate_;
    // Last anchor reading of this cross, retained for name and door width if the anchor is removed while a gap
    // continues the crossing (rc::cross_continues_without_anchor).
    std::optional<AnchorCrossReading> anchor_last_reading_;
    bool anchor_gone_logged_ = false;
    std::string current_room_name_;                             // the room frame robot poses are read in (this cycle)
    bool anchor_hoist_logged_ = false;                              // build_planning_step's bypass: log on change
    // CONTINUOUS ROUTE MODE. The whole mission as one arc-length curve; no per-waypoint target, no
    // arrival test, no per-waypoint replan. Built once when a mission starts.
    // The fitted curve for a NON-mission plan (affordance target, click target). Missions keep theirs
    // inside route_; this is the same object for everything else, retained for the same reason — so the
    // local elastic band can deform it every cycle instead of it being a one-shot fit.
    rc::RouteSpline plan_spline_;
    bool  plan_spline_valid_ = false;
    std::uint64_t plan_spline_gen_ = 0;   // bumped on every new fit of plan_spline_ (the object is reused in place)
    float plan_progress_s_ = 0.f;      // robot's arc length along plan_spline_, forward-only
public:
    [[nodiscard]] float session_distance_m() const { return session_distance_m_; }
    [[nodiscard]] float session_elapsed_s() const
    {
        return session_start_ms_ == 0 or overlay_now_ms_ < session_start_ms_
             ? 0.f : static_cast<float>(overlay_now_ms_ - session_start_ms_) * 1e-3f;
    }
private:
    // ── Local elastic band (see step_route_band / ControllerParams::band_*) ──
    // Deform the installed route in a window ahead of the robot against the live ESDF, every cycle.
    // Per-solve evidence lives in band_diag.csv (one row per ATTEMPT, so an inert band reads as inert);
    // there is deliberately no in-memory aggregate — it would be a second, unreadable copy of the file.
    // Single source of truth for which curve is currently driven; all consumers consult driven_curve()
    // so the elastic band and tracker never disagree on curve ownership.
    enum class DriveOwner { None, PointPlan };
    struct DrivenCurve
    {
        DriveOwner owner = DriveOwner::None;
        const rc::RouteSpline *spline = nullptr;
        const std::vector<Eigen::Vector2f> *samples = nullptr;   // deformed in place; stays current
        std::size_t control_count = 0;
        [[nodiscard]] bool valid() const { return owner != DriveOwner::None and spline != nullptr; }
    };
    [[nodiscard]] DrivenCurve driven_curve() const;

    // Focus stage 1 SHADOW LOG (focus_log.h): who the robot would be looking at. Reads only; never touches control state.
    void log_focus(const ControllerRobotPose &robot_pose, const ControllerObstacleTracker &obstacle_tracker,
                   const rc::TrajectoryController &path_controller);
    std::string focus_plan_step_;                            // the running mission step, set each cycle by SpecificWorker
    std::ofstream focus_csv_;
    bool focus_csv_open_ = false;
    std::uint64_t focus_cycle_ = 0;                          // control cycles seen with FocusLog on (the row's cycle column)
    std::unordered_map<std::string, std::int64_t> focus_ids_; // object name -> node id, resolved once
    std::chrono::steady_clock::time_point focus_flush_at_{};

    void step_route_band(const DrivenCurve &curve, const ControllerRobotPose &robot_pose, rc::TrajectoryController &path_controller);
    // Truncate band_diag.csv for THIS run, whether or not the band is enabled. Called before any early
    // return in step_route_band: a disabled run that never opens the file leaves the previous run's
    // rows at the fixed path for archive_on_stop to copy under this run's stamp.
    void ensure_band_csv(bool band_enabled);
    void log_band_diagnostics(std::uint64_t t_ms, const rc::RouteOptimizerReport &rep,
                              std::size_t freeze_before, std::size_t freeze_after, std::size_t ctrl_count);
    std::ofstream band_csv_;
    bool band_csv_open_ = false;
    long long band_cycle_ = 0;
    float band_solve_ms_ = 0.f;              // this cycle's band wall time (band_diag.csv solve_ms)
    // ── Live tracking accumulator (see live_tracking) ──────────────────────────────────────────────
    // Deliberately NOT hosted in MissionRunner. Sampling that outside a run would fold idle affordance
    // driving into the stats the run is graded on, and its clearance vector — copied and SORTED by
    // summary() — would grow without bound between missions. This is three sums and a max, reset on
    // each rising edge of "the controller is driving", so every target gets its own curve.
    double live_ct_sq_sum_ = 0.0;
    double live_rot_effort_rad_ = 0.0;
    double live_dist_m_ = 0.0;
    std::size_t live_ct_n_ = 0;
    float live_ct_max_m_ = 0.f;
    bool live_active_ = false;
    std::optional<Eigen::Vector2f> live_last_pos_;
    std::uint64_t live_last_ms_ = 0;
    void sample_live_tracking(bool driving, const ControllerRobotPose &robot_pose, float cross_track_m,
                              float rot_rps, std::uint64_t now_ms);
    bool waypoint_mode_logged_ = false;
    // Why the last hop the planner refused was refused. GridPlanner computes eight distinct reasons
    // (goal not footprint-feasible at any heading / start inside an obstacle / enclosed / expansion cap
    // / outside the grid ...) and the route builder was discarding all of them, which left "no path"
    // indistinguishable from every other cause. Recorded, not just printed.
    std::string last_plan_failure_;
    // Speed ceiling from the route's own curvature, looking ahead far enough to brake for what is coming.
    // Returns v_cap unchanged when there is no route (a click target has no curve).
    // ── Speed ceiling from live clearance (braking-distance model) ────────────────────────────────
    // For a route sample at arc distance ds ahead with robot-frame 1-Lipschitz ESDF clearance c, the body
    // cannot hit anything before ds + (c - support), giving v <= sqrt(2 a_dec (ds + c - support)).
    // Takes the minimum over the braking horizon — the fastest speed that can stop short of contact.
    [[nodiscard]] std::optional<float> clearance_speed_limit(const DrivenCurve &curve,
                                                             const ControllerRobotPose &robot_pose,
                                                             const rc::TrajectoryController &path_controller) const;
    // The tracker's speed ceilings from the preferences: v* / w* (the cost's minimisers), and the along-curve slow_near profile value here.
    [[nodiscard]] std::optional<float> motion_speed_limit(const DrivenCurve &curve, const ControllerRobotPose &robot_pose,
                                                          const rc::TrajectoryController &path_controller) const;
    // ROUTE REPAIR. Set by the recovery reflexes (visible blockage, or a wedge that dropped a virtual
    // disc) and consumed in the continuous-route branch of ensure_current_plan. Without it those
    // reflexes are inert in route mode: they create the obstacle and reset current_plan_, but the route
    // branch re-installs the SAME curve, so the robot backs off and drives at the blocker again.
    std::uint64_t last_route_repair_ms_ = 0;
    // Fit the C2 curve to ANY planned polyline — a click target and an affordance target deserve the
    // same smooth path a mission gets. Returns the polyline unchanged if smoothing is off or fails.
    // One place builds the optimiser's configuration; the mission route and every other planned path
    // both use it, so a clearance preference cannot apply to one and silently not the other.
    rc::RouteOptimizerConfig make_route_optimizer_config(bool with_live = true) const;
    // The controller's live ESDF and the (scan-aligned) pose it was built at: refreshed each planning step, read only
    // synchronously by make_route_optimizer_config, which snapshots it (see there).
    const rc::TrajectoryController *live_esdf_src_ = nullptr;
    ControllerRobotPose live_esdf_pose_;
    // NOT const: it RETAINS the fitted spline so the band can keep deforming it. A plan that is only a
    // list of samples cannot be re-optimised — the control polygon is the decision variable, and
    // throwing it away is what made an affordance route a one-shot fit.
    // door_axis_anchors: the [door-axis] centreline anchors for a passage's cross step (false for BandDrivesCross's route,
    // which is built on the anchor's opening itself).
    ControllerPolygon smooth_plan(const ControllerPolygon &poly, bool door_axis_anchors = true);
    // The live-returns net on the tracker path: returns_held_since_ms_ = it has held the tracker's whole command since then
    // (0 = not held); returns_block_pending_ = the stall judge called a window BLOCKED BY A REAL RETURN. Either hands the
    // stretch to the policy (chain_ep_request_ "backoff").
    std::uint64_t returns_held_since_ms_ = 0;
    bool          returns_block_pending_ = false;
    // ── Spots the robot has failed to reach ──────────────────────────────────────────────────────
    // Keyed by position (not affordance id, which changes across recreations) and not revalidated against
    // the map because physical wedges occur even when pose_free() reports clearance. They live for the
    // session, except entries expire after room IorDecayTime (120 s) so consumer memory does not outlive
    // producer recovery and trap offers in an instant-skip loop.
    struct UselessSpot
    {
        Eigen::Vector2f pos = Eigen::Vector2f::Zero();
        std::string name;
        int hits = 0;
        std::uint64_t when_ms = 0;
    };
    std::vector<UselessSpot> useless_spots_;
    std::optional<Eigen::Vector2f> last_raw_target_pos_;   // as PUBLISHED, before our repair moved it
    std::uint64_t last_useless_log_ms_ = 0;
    // Written from build_planning_step, before any early return, so a freeze RECORDS ITSELF.
    // The candidates as CONVERSATION — producer offers and the selector's choice. Separate from the
    // JSONL dump below and deliberately unthrottled: see the note at its definition.
    void note_selection_protocol(std::uint64_t t_ms, const rc::AffordanceManager &affordance_manager);
    void log_selection_json(std::uint64_t t_ms, const rc::AffordanceManager &affordance_manager,
                            const std::optional<Eigen::Vector2f> &robot_xy, const char *stage);
    unsigned last_finalize_line_ = 0;   // which caller completed the affordance
    // Standpoint last completed by the instant-arrival branch: prevents finalize_reached clearing
    // last_target_info_ from re-arming instant arrival on the same standpoint in a tight loop.
    std::optional<Eigen::Vector2f> instant_completed_at_;
    std::ofstream select_json_;            // per-cycle "why is nothing being executed" record
    bool          select_json_open_ = false;
    std::uint64_t last_select_json_ms_ = 0;
    [[nodiscard]] const UselessSpot *known_useless_spot(const Eigen::Vector2f &pos,
                                                       std::uint64_t now_ms) const;
    void remember_useless_spot(const Eigen::Vector2f &pos, const std::string &name,
                               std::uint64_t now_ms);
};