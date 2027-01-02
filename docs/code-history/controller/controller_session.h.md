# Code history: `controller/src/controller_session.h`

Removed historical comments from `controller/src/controller_session.h`, preserved verbatim by member or function.

## Includes

```cpp
#include "door_reach_reading.h"         // C1: the shut door's approach as door_concept publishes it
#include "local_policy/doorway_hypotheses.h"   // Task 3e: the MAP goal line, the anchor re-init test
#include "local_policy/field_extent.h"     // Task 3f (b): the field over extent ∪ goals; unseen cells at the prior
#include "local_policy/cross_through.h"    // Task 3f (a): `through` as a posterior past the room switch
#include "room_look.h"                   // LA1: the room look (what of the room boundary the camera has not faced this stay)
```

## `update_cross_anchor` / `AnchorCrossReading` / `read_cross_anchor`

```cpp
    // ── DOOR CROSS ON THE INTERACTION ANCHOR (2026-10-18) ────────────────────────────────────────────────────
    // While `aff_<door>_cross` is executed, door_concept hangs `door_N@robot` from the robot: the opening's pose in
    // the ROBOT frame. update_cross_anchor reads it (via the affordance's interaction_node_id, else the latched
    // anchor id once the affordance node is gone) into anchor_cross_; drive_point_target then skips the room route
    // and execute_plan drives the base from anchor_cross_command through step_anchor_cross — the same guard chain
    // (live clearance ceiling, uncertainty limiter, stall judge → escape) every other command passes.
        bool fresh = true;                      // Task 9: false = older than kAnchorStaleMs — wait for it, never drive on it
        int unseen_ms = 0;                      // fix round 1: the owner's last sighting this long ago (> 0 = PREDICTED pose)
        bool drivable = false;                  // Task 3e r2: the owner's drivable mark (false = a wait pose: where to LOOK)
        std::vector<rc::interaction::AnchorLeaf> leaves;   // Task 12 fix A: the swung leaf hypotheses, anchor frame (empty = none)
    // The anchor of a `_cross` affordance (its interaction_node_id, else the anchor latched for that same affordance
    // name): fresh, or — with accept_stale (Task 9) — the stale one it last published (fresh = false), or nullopt.
```

## `LiveReturns` / `log_returns_census`

```cpp
    // Task 14: the live returns in the ROBOT frame (the pose the field is built on), self-filtered by the BODY FOOTPRINT
    // grown by the range noise (lidar_body_guard.h) — not the ESDF's 0.405 m disc — as guard obstacles within `reach`.
    // One census line (review item 4): what the net sees around the body right now.
```

## `PolicyVerdict` / `PolicyTick` / `policy_tick` / `operator_clear_turn_sign_fault` / `policy_interrupt`

```cpp
    // ── Task 8: ONE LOCAL POLICY DRIVES EVERY MOTION (controller_policy_drive.cpp) ─────────────────────────────────────────
    // ★ F1 (local_policy/reachability_belief.h): `stuck` is the tick's Stuck decision — a HOLD, never a hand back by itself;
    //   the verdict is Unreachable when the trapped field disconnects the goal OR the reachability belief hands it back
    //   (Navigator::Step::hand_back). Every hand-back site reads the verdict, nothing else.
    // ★ Task 3d (rtD1e leg 5): field_m / route_m are OBSERVATIONS — NaN and field_evaluated = false on every tick that built or
    //   read no field (a Blind / stale / frame-wait / no-map hold; `why` says which); the no-route clock reads only an evaluated
    //   field (policy_tick_gate.h advance_no_route_clock). The old +inf default made 13 Blind holds read as "no route".
                        float route_m = std::numeric_limits<float>::quiet_NaN(); };  // the cheapest route's metres (Live fix 3)
    // `also_free`: space the planner's map does not hold but the goal may be reached through (a doorway's measured corridor,
    // goal_adapter.h in_doorway_corridor); empty = the map alone. `jambs` (F4): the opening's jambs (the anchor's, and the
    // measured gap's weighted by its score), whose contact risk is added to the field's per-metre density over the corridor
    // (doorway_corridor.h doorway_risk_density); nullopt = none. Task 3b: the door's leaf with the hypothesis-dependent excess
    // of the soft residual cells it explains this cycle (policy_leaf_evidence_) joins the density for every goal (door_leaf.h).
    // ★ Task 3d fix round 2 (CRITICAL-2): the operator's explicit acknowledgement (Stop) — the ONLY thing besides a restart that
    //   clears the turn-sign EMERGENCY and the turn-sign belief (policy_reset() keeps both: the hand-back itself runs it)
    // review I1: a cycle in which the policy did NOT drive although it owns the base (Pause / Halt / a no-step or hold / the
    // LiDAR-stall hold): the next tick drops the committed plan and the pending prediction unjudged.
```

## `TrackingLive`

```cpp
    // The objective the panel plots, available in EVERY drive mode. It used to read MissionRunner's
    // summary directly, which is gated twice on things a click target and an affordance both lack — a
    // RUNNING mission, and a continuous ROUTE to measure deviation from — so the panel drew three flat
    // zeros through exactly the driving L is being adapted on. (Same absent-vs-zero confusion the
    // per-cycle CSV had before it was moved off the mission gate; see the note at the log site.)
```

## `drive_with_policy` / `CrossProtocol` / policy fields

```cpp
    // ── Task 8: the policy drive (controller_policy_drive.cpp) ─────────────────────────────────────────────────────────
        // F4 (rtD1c leg 5): the anchor's opening (door_concept's door) and the measured gap's score — the route's jamb risk
        // weighs the gap against the anchor by it (doorway_corridor.h DoorwayRisk)
        std::int64_t anchor_age_ms = 0;   // Task 3e r1: how old the anchor's block is (its information decays with the motion since)
    // ★ MOTION PREFERENCES (2026-12-11): the world model's copy, taken once per cycle in sync_world_state; the policy, the route and the
    // tracker's limit all read these.
    rc::policy::RoomFrameGuard policy_frame_;                    // Live fix 2: a room-frame change resets the policy
    float policy_period_s_ = 0.f;                                // C9: the measured control period (EMA over control cycles, sync_world_state); 0 = not yet
    rc::policy::PolicyTickGate policy_gate_;                     // review I1 / fix 2.1: holds and gaps interrupt the plan
    std::uint64_t odo_stamp_ms_ = 0;                             // robot_current_speed_timestamp (wall ms) — review M6
    rc::policy::TurnSignBelief policy_sign_;                     // review I5 → Task 3d: a belief, not a latch (goal_adapter.h)
    std::optional<Eigen::Vector2f> policy_prev_pose_p_;          // Task 3d: the pose's last position (the correction residual)
    float policy_pose_xy_std_ = 0.f;                             // Task 3d: room_concept's published pose xy std (0 = none)
    float policy_pose_theta_std_ = 0.f, policy_prev_theta_std_ = 0.f;   // Task 3d r1: its published heading std (now / interval start)
    double policy_probe_t0_ = -1.0; float policy_probe_sign_ = -1.f;    // Task 3d r1: the turn-sign probe's phase
    rc::policy::TurnSignSafety policy_sign_safety_;                     // Task 3d r2: the latched turn-sign EMERGENCY (operator-cleared)
    std::uint64_t policy_clock_prev_ms_ = 0;                     // Task 3d: the last tick the no-route clock saw
    std::optional<float> policy_prev_yaw_;                       // review fix 2.2: the pose's last (time, heading) for I5
    // F1 fix round 1 (I4): an Unreachable verdict for the current policy goal (trapped field or reachability belief) is LATCHED
    // until the goal changes or the policy resets — the Navigator restarts its belief after a hand back, so the next tick is
    // no longer Unreachable, and it must not clear the no-route clock that reports a non-Reach target (Place / mouse)
    rc::policy::ClearingNoRoute policy_clearing_no_route_;            // Task 3f (c): a clearing with no route is given up
    std::optional<std::uint64_t> orient_entry_ms_;               // Task O I4: when the policy orient step began (bounds the hover)
    std::uint64_t policy_no_anchor_since_ms_ = 0;                // Live fix 4: a cross claim waiting for its anchor
    rc::policy::StaleAnchorWait policy_stale_wait_;              // Live fix 4: facing a never-published anchor
    rc::policy::StaleAnchorWait mouth_wait_;                     // clean50: placed at the vantage, no mouth seen (bounded hold)
    // ★ Task 3b (rtD1c leg 5): the leaf door_concept models, in the room frame of `policy_leaf_room_`, held by the policy's cross
    //   (drive_with_policy) — sync_world_state re-prices residual's SOFT cells by it before set_world (door_leaf.h
    //   explain_residual_by_leaf; hard cells stay occupied), so the leaf's smear stops counting as unexplained belief.
    // Task 3f r1 (I-1): the last cross's leaf and jambs (room frame of policy_held_room_), kept in every policy field while the
    // body is within the doorway's reach (door_leaf.h body_within_door_zone); policy_held_active_ = this cycle's verdict
    // clean18: the leaf of the door last crossed (room frame of policy_passed_leaf_room_), a known obstacle for the PLANNER until
    // the next crossing replaces it or the room frame changes. Unlike the held doorway it does not end when the body walks out of
    // the leaf's reach: the next route is planned from out there, on a residual map the room switch has just emptied.
    rc::policy::ClearingNoRoute policy_door_route_no_route_;          // clean18: a door route with no field route fails, as a clearing does
    // Task 8 ruling 1: a continuous-route tour driven by the policy — its waypoints as successive Place goals
```

## `detect_stuck`

```cpp
    // PLANNER FAILURE IS NOT A WEDGE and no longer reaches here. It used to (ensure_current_plan passed
    // stalled=true unconditionally), which produced a closed loop: no route → escape → escape ends → still
    // no route → escape, with the base pinned at the escape constants indefinitely. Reversing changes the
    // robot's position, which is the right response to being physically trapped and no response at all to a
    // planner that cannot return a path. That branch now HOLDS and reports instead.
    // See stall_judge.h for why the two must not be
    // conflated, and why judging on the post-throttle command alone made the second one invisible.
    // spin_is_not_a_wedge (Task 9, fix C): the caller's command is rotation-dominant and its own (the anchor servo's), so
    // a SPINNING verdict is reported and returned false — no escape, no hand-back. A Wedge still escapes.
```

## `affordance_view_`

```cpp
    // view_contract_ is a SEPARATE, display-only read of the same node. active_contract_ is still
    // resolved exactly where it always was (on arrival, in execute_plan) — moving that would change
    // when a policy takes effect, and this window is not worth a behaviour change.
```

## `room_look_` / `room_entry_*`

```cpp
    // ── LA1: THE ROOM LOOK (room_look.h; controller_session.cpp sync_room_look / room_entry_next / room_look_for) ────────────
    // Every cycle's camera pose is credited to the stay's coverage of the room boundary (motion covers what its headings face).
    // Two looks read it: the ENTRY look (fix round 1: right after a crossing, explicit in-place turns ordered by SpecificWorker
    // step_entry_look through RelativeMotion) and the PLACE look (afford_room's arrival facing becomes the held gaze step).
    std::optional<rc::look::Rig> room_look_rig_;       ///< the rig at the pose CREDITED this cycle — every plan is made from it (I1)
    bool room_look_warned_ = false;                    ///< M3: "no camera model" said once per stay
    std::uint64_t room_look_refused_node_ = 0;         ///< m4: the place whose look was refused before it started (logged once)
    /// An order is running: the turn budget observes the held heading only now (review m2).
```

## `affordance_last_state_` / `protocol_last_by_side_`

```cpp
    // ★ONE KEY PER CANDIDATE. A single string here was compared against EVERY candidate in the loop
    // below and then overwritten from the FIRST one, so any candidate that was not first mismatched
    // on every cycle and spoke on every cycle. Measured: 'afford_room on offer' at 5 Hz for the whole
    // run, which flushed the 200-line ring in ~20 s and buried every real transition in it.
    // Last line said by each SIDE. note_protocol used to dedup against the immediately previous entry
    // only, which two alternating speakers defeat completely — each differs from the other, so both
    // pass every cycle.
```

## Route events / world snapshot / `route_free_fn` / `tracker_csv_`

```cpp
    // ROUTE EVENTS. One row per route build / repair, appended immediately. These are RARE events whose
    // diagnostics used to exist only on stdout, where they scroll away and cannot be compared between
    // runs — a number you cannot read later is not a measurement.
    // WORLD SNAPSHOT at route-build time: the planner's raster, the waypoints (as recorded AND as
    // repaired), and every parameter the build consumed. It exists so the route can be rebuilt offline
    // by tools/route_bench against exactly this world — the route optimiser has weights whose effect is
    // GEOMETRIC, and measuring a geometric effect by driving one lap per weight costs a run apiece
    // against a 14.5%-noise reversal count. Written on every build; one file, last build wins.
    // The planner callbacks the route path hands to RouteFollower. ONE spelling: they were written out
    // character-for-character at the repair site and again at the reinstate site.
    // THE INVARIANT after anything re-authors the curve under the follower: count it, tell the mission,
    // and make the follower re-install. It was five statements copied twice; a missed line means the
    // robot keeps driving the old curve, which is not a failure that announces itself.
    // ★It began as the sampler's black box — temperature, cost spread, effective sample size, which
    // term owned the cost — to answer "is the optimiser choosing or averaging?". Those 17 columns went
    // with the sampler on 2026-09-09. What survives is the question that outlived it: a robot that
    // creeps looks identical from outside whatever the cause, so the cause has to be written down per
    // cycle.
```

## `target_is_new_` / `target_wait_logged_mode_`

```cpp
    // consuming it as a completion is what produced the dwell loop (reach instantly, hold 3 s,
    // get re-offered, repeat, indistinguishable from a hang).
    // Latched on the MODE, not a bool: the idle notice must speak again after a mode change, and once
    // per process is how a Target-mode idle stayed invisible.
```

## `last_repair_applied_m_`

```cpp
    // The arrival test measures against the REPAIRED target, so a repair that relocates the goal onto
    // the robot satisfies it without the robot going anywhere: measured 2026-08-19, 140 of 163 accepted
    // arrivals were a median 2.86 m from the cell the producer published, each one reported to room as
    // SATISFIED.
```

## `stall_judge_` / `stall_throttled_s_` / `reach_unreachable_node_`

```cpp
    // Physical-stuck recovery state. The DECISION lives in rc::StallJudge (stall_judge.h) — pure, and
    // therefore testable without a graph or a robot, which is why the defect it now fixes could survive
    // here for as long as it did.
    // Accumulated so the end-of-run line can say how much of
    // the run went this way, which is the number that would have made 2026-08-16 a glance.
    /// ★ Task 3e (3): the affordance node the flagged verdict is ABOUT (id + name), captured when it is flagged — the report
    /// completes THAT node (AffordanceManager::complete_claim), never whatever the current claim has become by then.
```

## `step_chain_monitor` / `chain_wait_` / `drive_mode_` / `chain_hybrid_on` / `chain_marks_drive` / `flag_standpoint_unreachable`

```cpp
    // ── THE CHAIN'S MONITORS (port step 2 logging, 2026-11-11; step 3: marks + plan-first while the CHAIN drives;
    //    controller_chain_monitor.cpp). Returns true when the chain asks for a re-plan this cycle (step 3 only).
    // ── PORT STEP 4 — WAIT: no route on map + marks, one on the map alone -> stopped and watching until a mark clears
    // ── THE MODE, and its switches (owner 2026-11-16: three modes, switched automatically, every switch logged once).
    // ── PORT STEP 5 — THE HYBRID (Policy.HybridChain; controller_chain_hybrid.cpp) ──
    /// step 3 in force: the HYBRID's chain drives, the monitors are on and their marks are allowed to act — they enter the
    /// planner's world, a plan-first re-plan follows a marked window, a cleared mark may shorten the route, and no route on
    /// map + marks with one on the map alone is a WAIT. (Until 2026-11-16 this required the policy OFF — the gate of port
    /// step 3, written before the hybrid existed — so in the live hybrid none of it ran, while the 2-D mock's hybrid had it.)
    bool chain_marks_off_ = false;             ///< no route WITH the marks to the current target: plan it on the map alone (WAIT = step 4)
    /// The flagged verdict, reported on the node it names. Run BEFORE the selection (Task 3e (3)) and from the no-plan hold.
    /// Task 3c ([Policy] Enabled only): ANY affordance standpoint the occupancy belief says the body cannot take
    /// (standpoint_fit.h) is handed back the same way — never re-sited — so the producer re-solves inside its own band.
```

## `grid_planner_`

```cpp
    // Grid planner with EXACT robot-footprint collision. Replaces the visibility graph: it rasterises the same
    // obstacle polygons once into a fixed grid, so cost is independent of polygon COUNT (measured on the real
    // apartment: 24 vs 960 polygons both build in 0.3 ms and plan in <1 ms, where the visibility graph needed
    // ~1.2e8 segment tests at 154 polygons and stopped returning). Collision is the authored footprint, not an
    // inflated obstacle, so the six stacked C-space margins collapse to one explicit safety_margin_m.
```

## `route_failure_`

```cpp
    // ── WHERE ROUTING FAILED, NOT WHICH NODE ─────────────────────────────────────────────────────
    // ★★★THIS WAS A std::string OF THE NODE NAME, SET ONCE AND NEVER CLEARED (fixed 2026-08-20).
    // Every standpoint room publishes rides the same node, `afford_room`, so the first routing
    // failure of the process latched "unroutable" onto the NODE and every later cell inherited it —
    // for the life of the agent. Measured: the controller reported `unreachable` for a cell 0.62 m
    // away that the same planner, replayed on the same captured world, routed to in 0.64 m with three
    // turning points; and the failure string it quoted was EMPTY, because the plan that actually
    // failed had happened minutes earlier and its message was long overwritten. Downstream this was
    // the engine of the phantom arrivals: routing_failed_here sent every target through
    // nearest_reachable, which relocated it onto the robot.
    // ★A ROUTE FAILURE IS A FACT ABOUT (goal, robot pose, map) — the same triple the map-verdict cache
    // is keyed on, and for the same reason: it cannot outlive any of the three. Quantised to 5 cm,
    // which is finer than the arrival band and coarser than a stationary robot's jitter.
    // ★★★AND NOT THE MAP EITHER (2026-10-19, try96 leg 3). The triple included world_hash(), and the
    // live obstacle layer changes the hash on every set_world — so the record written by a failed
    // plan() never matched the next cycle, nearest_reachable never ran, and a door approach with a
    // reachable pose 0.6 m short was reported Unreachable after the 5 s no-route liveness. Keyed now on
    // (node name, PRODUCER's raw pose, robot) — see route_failure_memory.h. A map that starts routing
    // again needs no key: plan() is always tried first, and nearest_reachable returns a reachable goal
    // exactly.
```

## `resolved_standpoint_` / `path_generation_`

```cpp
    // ── THE RESOLVED STANDPOINT, HELD FOR THE LIFE OF THE TARGET ─────────────────────────────────
    // ★★★A TARGET THAT MOVES WHEN THE MAP MOVES IS NOT A TARGET (2026-08-20). The clearance search
    // (in-cell, then widened to the closest clear spot) is deterministic given a grid — but the grid
    // is rebuilt every cycle from a belief field that flickers, so re-running the searchevery cycle
    // returned a different pose: measured, one published cell resolved 89 times to 14 DISTINCT
    // standpoints spread over 0.99 m. same_target_instance calls a target changed at 5 cm, so every
    // one of those was a replan: a fresh curve, arc length back to zero, and a tracker that never got
    // past acquisition — 432 consecutive cycles with rotation saturated at the cap, alternating sign
    // every half second, and track_s pinned at 0.07 m. That is the "repaired target chased the robot"
    // failure this file already documents for unroutable_fix_, reintroduced by a newer search that
    // was not given the same defence.
    // ★Cross-track is the quantity every safety layer is computed against, and it is meaningless
    // across a REPLAN: the robot is on its new path and metres from the old one, which reads as an
    // excursion it never made. Measured 2026-08-20: a 1.02 m "departure" with the carrot 14 cm ahead
    // and DEAD AHEAD (bearing -0.2 deg), no rotation saturation, driving calmly at 0.33 m/s — a
    // tracker following something faithfully, and nothing in the log to say the something had just
    // been replaced.
```

## `monitor_footprint_orientation`

```cpp
    // The footprint used to be rasterised 90 degrees from its direction of travel. Correcting it moves a
    // boundary the whole stack stands on, and the effect is invisible from behaviour — a robot that no
    // longer scrapes looks exactly like a robot that never did. So it is MEASURED: once, over the whole
    // C-space, for how much room the correction took and gave; and then continuously, at the only two
    // poses the controller actually commits to — where the robot IS and where it is going — for how
    // often the two answers differ in practice. A change nobody can see the effect of is a change
    // nobody can defend.
```

## `ApproachCommitment` / `apply_anchor_standpoint` / `anchor_standpoint_latch_`

```cpp
    // ── AN APPROACH IS A COMMITMENT, AND THE PRODUCER DOES NOT GET TO REVOKE IT MID-FLIGHT ───────
    // ★★★MEASURED 2026-08-23, one 11.4 min affordance run: `afford_room`'s standpoint was republished
    // MORE THAN A METRE AWAY 39 times — a republish every 9.4 s, the closest pair 3.0 s apart, single
    // jumps of 2.2, 3.1, 4.0 and 4.5 m — and 36 of the 39 forced a whole new path generation. Every one
    // of the 74 target moves in that file happened with the robot INSIDE 1 m of the target, median
    // 0.318 m. `d_target_m` bottomed out at 0.253 m against a 0.25 m goal_threshold: the robot was
    // walked to within THREE MILLIMETRES of arrival and the goalposts moved, over and over.
    // ZERO of 2235 rows were inside the threshold and `goal_reached` was never once true.
    // ★THIS IS THE PRODUCER, NOT US, and approach_diag.csv's raw/tgt pair is what proves it — the
    // discriminator that file was built for. All 41 of the >1 m moves moved `raw_tgt` as well, so they
    // came down the wire; our own repair (fix_held) accounts only for the small ones.
    // ★SAME DISEASE AS ApproachFix ABOVE, ONE AGENT OVER. That comment records a standpoint fleeing
    // 0.084 m/cycle against 0.027 m of robot closure with not one arrival in 139 s, and the cure was to
    // FREEZE the pose being approached. It froze the half we author. This freezes the half we are told.
    void apply_anchor_standpoint(ControllerPlanningStep &step, const ControllerRobotPose &robot_pose);   // Task 12 fix C
    std::optional<AnchorStandpointLatch> anchor_standpoint_latch_;   // fix round 1 (I-5): one fused standpoint per proposal
```

## `approach_body_` / `returns_body_` / `returns_world_memory_` / `returns_*`

```cpp
    // It was previously
    // a fresh RobotFootprint::shadow() temporary at eleven call sites, which is why a per-robot shape could
    // not be delivered at all: a static factory has nowhere to put "which robot".
    // Task 14 fix round 5: the returns net's two footprints (lidar_body_guard.h): the RETURNS body (planning hull ∪ the
    // mesh outline — what a return can hit) and the SELF footprint (hull ∪ mesh ⊕ σ_r — what the LiDAR sees of the robot).
    // Empty until the body loads ⇒ the planning hull.
    // try104: the room-frame cells that held a WORLD return in the last sweep the net read — the evidence that keeps a wall
    // the robot is touching from being deleted as "the robot" (rc::lidar_guard_returns_from). Written by live_returns
    // (const: it is the net's memory of the sweep, not session state anyone else reads).
    bool tracker_turn_room_logged_ = false;   // try104: the tracker's turn is being given its room (logged on transitions)
    bool anchor_returns_binding_logged_ = false;   // Task 14: the returns' ceiling binds (logged on transitions)
    bool returns_hold_in_window_ = false;   // Task 14 fix 1: the live returns held the command in the open judge window
    bool startup_census_done_ = false;      // Task 14 fix 1: the parked start-up census line, once
    std::string anchor_census_for_;         // Task 14 fix 1: the cross whose first-cycle census was logged
    std::string anchor_band_logged_for_;    // Task 14 fix 3: the cross whose first band return was logged
```

## `CrossViz` / `cross_status_`

```cpp
    /// THE SERVO ON THE CANVAS (user 2026-11-01: "show in the controller canvas the target direction once it has entered the
    /// servo mode — where it is heading at and what is blocking it"). Robot frame, written every servo cycle, drawn while
    /// fresh (kCrossVizFreshMs).
    std::string cross_status_;   // the status column's "cross:" line (user 2026-10-31: say why it does not advance)
```

## `door_reaim_goal_` / `dp_chain_close_` / `shut_approach_` / `policy_free_fn`

```cpp
    /// Door-passable spec step 2 (warm61): the re-aim goal (room frame: position, yaw) set this cycle by drive_door_route when
    /// the route has arrived at the vantage but the opening is off-axis/misfaced; drive_with_policy drives it instead of holding.
    // ── CHAINED ACTIONS (spec 2026-11-02, chained_action.h) ──
    /// C1: door_concept's verdict / band for a shut door's approach, the contract's level cached per leg (door_reach_reading.h)
    /// C1: the local policy's free-space test (drive_with_policy's free_fn without the cross's also_free): the planner's distance
    /// field, extended past its raster, against the bare body's inscribed radius. The door route's vantage must pass it too.
```

## `anchor_cross_engaged_` / `note_anchor_block` / `anchor_owner_p_lost` / `reset_anchor_cross_state` / `anchor_drawn_` / `cross_gate_` / `anchor_last_reading_`

```cpp
    // Task 9, fix A: while a Cross step is anchored it never falls back to the room route. engaged = this Cross step has
    // driven on a FRESH anchor (a stale one then means STOP and wait); before that, a named anchor is waited for while
    // turning toward its last pose (anchor_wait_pose_, carried by the robot's own turn since anchor_wait_theta_). The wait
    // is bounded by the cross contract's own timeout (target_contract_.timeout_ms), then handed back Unreachable — which
    // the door passage counts as an attempt.
    bool anchor_wait_blocked_ = false;                              // Task 11 fix 3: this wait's turn was judged SPINNING
    // Task 9, fix C: a SPINNING verdict on a rotation-dominant servo command is not a wedge; since when it has held.
    bool anchor_turn_room_logged_ = false;                           // try101: the servo's turn is making its room (log on change)
    bool anchor_leaf_logged_ = false;                                // Task 12 fix A: the anchor carries a leaf — log on change
    bool anchor_carried_logged_ = false;                             // Task 13: driving on the carried pose past the switch (log on change)
    bool anchor_through_ = false;                                    // Task 12 Fix E: the servo reached `through` in this claim
    std::optional<ControllerTargetInfo> clearing_target_;                // Task 12 Fix E: the cross being executed, kept past the room switch
    bool anchor_predicted_logged_ = false;                           // fix round 1: driving on a PREDICTED anchor: log on change
    // ── Task 3e ([Policy] Enabled only — rtD1h leg 5): THE ANCHOR'S OWN STATE, per claim (reset_anchor_cross_state) ──────────
    // Task 3e r2 (c): the localiser's room pose over the last kDoorwaySwitchS (door_concept's clock), so a block is put in the room
    // through the pose the robot had AT ITS STAMP, and aged by the motion actually made since
    rc::policy::BlockFrame anchor_block_frame_;                      // Task 3f (d): the room frame the ring / last block are in
    bool anchor_clearing_released_ = false;                          // Task 3f (c): the clearing was given up — no re-engaging on the gap
    float switch_sigma_r_ = -1.f;                                    // Task 3f r1 (M-8): room_concept's pose σ at the switch (<0 = not yet)
    rc::policy::AnchorLostBelief anchor_lost_;                       // P(the anchor is lost), recursive per block (fix round 1, I-2)
    rc::policy::DoorwayBelief doorway_belief_;                       // P(the gap's line is the door), recursive per cycle (I-2)
    /// Task 3e: book-keeping on this cycle's anchor block — refuse a block written before this claim (a PARKED prediction of the
    /// claim that ended: door_concept parks without clearing its drivable mark — that half is Task D-B), and score a newer block
    /// against the last one (rc::policy::p_reinitialised): a re-initialisation ends `engaged`; every block moves anchor_lost_.
    /// ⚑ Task D-B HOOK: door_concept's published P(the anchor is lost). Not published yet ⇒ nullopt ⇒ the controller's own
    /// anchor_lost_.lambda. When D-B lands, read its attribute on the anchor node here; nothing else changes.
    // Fix round 1: the cross's engaged / wait / spin state belongs to ONE claim — reset when the target (node, epoch)
    // changes (resolve_target_contract) and when a claim of it is handed back (report_unreachable_if_no_route).
    // Task 7, fix 3: the anchor DRAWN on the 2-D view — set only by step_anchor_cross (the cross is engaged AND this
    // cycle read a fresh anchor), cleared at every cycle's start and whenever update_cross_anchor finds none.
    // try89 fix: `through` needs the robot OBSERVED on the near side (s < −body half-length, on a seen gap or a seen anchor)
    // earlier in this claim; a claim that never was cannot complete as through.
    // try90 fix: the last anchor reading of this cross — once the anchor is REMOVED, a cross that holds a gap and has seen its
    // near side goes on with it (rc::cross_continues_without_anchor): the reading is kept only for its name and door width.
```

## `DriveOwner` / `DrivenCurve` / `band_solve_ms_`

```cpp
    // ONE decision, made in ONE place, then CONSULTED. It used to be re-derived independently by
    // ensure_current_plan and by step_route_band from the same raw flags
    // (route_active_ && mission_.running() && route_.valid(), plus plan_spline_valid_ &&
    // plan_spline_.valid()) — two answers to one question, which is a disagreement waiting to happen.
    // It happened: the band deformed a curve in place while another path toggled that curve's validity,
    // and a consumer keyed on pointer identity saw the pointer alternate and reset itself every other
    // cycle. A mission route and a point-target plan are the SAME TYPE reached by different paths, so
    // nothing in the type system was ever going to catch that. This seam is what catches it: no consumer
    // may pick a curve, so no consumer can pick a different one.
    // ── Task 6: the near field and [Route] BandDrivesCross ──
```

## `clearance_speed_limit`

```cpp
    // ── SPEED FROM CLEARANCE: THE BRAKING-DISTANCE MODEL (2026-10-09) ─────────────────────────────
    // Measured need (tracker_diag 2026-10-09 19:06:29-33): cmd_adv held at 0.35 while min_esdf
    // fell 1.34 -> 0.20 m, then 3.5 s of commanded 0.33 at zero measured speed before any verdict.
    // Until plain SLAM, the pose-covariance ramp did this job by accident (see TRACKER_REVIEW history
    // in config.toml: "the broken bound had been holding the system together"); with mm sigma it is
    // released, and nothing else bounds speed by what is in front of the robot.
```

## `UselessSpot` / `instant_completed_at_`

```cpp
    // ★NOT revalidated against the map, deliberately. These spots failed PHYSICALLY: the grid said
    // 0.31-0.38 m of clearance while the base achieved 2-19% of every commanded metre. pose_free() would
    // therefore call them fine and forget them instantly, and the robot would go back and wedge again.
    // The map is not the arbiter of a failure the map cannot see. They live for the session.
    // ★A CONSUMER MEMORY MUST NOT OUTLIVE THE PRODUCER'S. Without `when_ms` this was a PERMANENT
    // blacklist: each entry vetoes a 0.30 m disc for ever, coverage only grows, and the skip that reads
    // it costs no physical time — so once enough discs accumulate, offer→instant-skip→re-offer closes
    // into a loop at software speed. Measured 2026-08-19, completions per minute: +2,+2,+4,+2 for four
    // minutes (the physical rate), then +103, then ~+150 sustained — 1694 in 15 min, all Refused, robot
    // pinned, zero net closure. A phase transition, not a drift.
    // ★The bound is the PRODUCER's recovery time (room IorDecayTime = 120 s): a consumer memory that
    // outlives it permanently refuses what the producer legitimately re-offers, and the two can never
    // settle. It also restores the rule stated everywhere else here — "no blacklist; a cell refused
    // only because the robot happened to be parked on it comes back into play on its own".
    // ★★★THE STANDPOINT THE INSTANT-ARRIVAL BRANCH LAST COMPLETED. That branch fires on
    // `target_is_new_ && d <= goal_threshold`, and finalize_reached CLEARS last_target_info_ — which
    // is exactly what makes the next adoption look new. So completing re-arms the condition that
    // completes: measured 4522 calls at an unchanging d = 0.18 m, at full loop rate, while room's
    // actual offer sat 3.96 m away and the robot never moved. The completion is legitimate ONCE per
    // standpoint; the loop is it firing for the same one for ever.
```
