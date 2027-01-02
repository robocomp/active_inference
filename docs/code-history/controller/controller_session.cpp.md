# Code history: `controller/src/controller_session.cpp`

Removed historical comments from `controller/src/controller_session.cpp`, preserved verbatim by function or section.

## Includes and anonymous helpers

```cpp
#include "standpoint_fit.h"      // Task 3c: does an affordance standpoint serve, or is it handed back
#include "../../common/affordance_manager/affordance_room_scope.h"   // Task 4: explore room_X scopes the contest
#include "local_policy/contact.h"       // Task 6: denoise_returns, the policy's surface model
#include "local_policy/control_period.h"   // C9: the measured control period (EMA) the rollouts are priced with

// Short CSV tag for the obstacle layer that owns a polygon — the whole point of Stage 0 is that
// "an obstacle is 0.13 m away" is useless until you know WHICH agent put it there.

// It was 400 rounds (~20 s at 20 Hz), which in a room-only run leaves the robot
// with nothing to do at all.

// Post graph-schema migration the
// node type is the generic "object" and the class lives in the object_subtype attribute; prefer it
// so rc::affordance::default_contract_for() recovers the class-specific default (table/chair/…)
// rather than the generic Reach fallback. Per-node baked aff_* overrides still win on top. Falls
// back to type() for legacy typed nodes (e.g. bottle_concept's "cylinder").
```

## `ControllerSession::sync_world_state`

```cpp
    // C9 — THE CONTROL PERIOD, measured here once per control cycle (EMA; a gap beyond the tick gate's longest legitimate
    // interval restarts it AT that interval — local_policy/control_period.h). The policy reads it for its rollouts' latency only
    // (controller_policy_drive.cpp); the minimum-rate hold was retired by the owner 2026-12-17 (tourEDw_p2).
    // Task 3d: room_concept's published pose xy std — the size of a correction the localiser can make (the turn-sign belief)
    // (fix round 1) and its published heading std — the pose's own heading noise and the heading scale of its corrections
    // Task 8 (review C1): the wheels' measured speeds for the local policy — refreshed HERE, every cycle, so a move order
    // (stepped before build_planning_step) reads them fresh too.
    // ★ THE MARKS BELONG TO ONE VISIT OF ONE ROOM (owner 2026-11-16). They record transient obstacles the map does not have,
    //   in that room's frame; on the room switch they are forgotten, so a re-entry starts with none. Done HERE, where the room
    //   name changes — step_chain_monitor's own check runs only while the chain's tracker drives, so a room crossed and left
    //   under the policy never dropped them, and coming back to a room of the same name found the old visit's marks still
    //   "in its frame" (hy2_explore2: room_1 -> room_2 -> room_1, a WAIT on 60 marks of the first visit).
    current_room_name_ = world_model.graph_state().room_name;   // Task 18: the frame the gap line is carried in
    sync_room_look(world_model, timestamp_ms, room_polygon);   // LA1: every cycle's camera pose, polygon or not (room_look.h)
        // Task 12 Fix E: whether the cross is driven on an anchor, and whether its servo is through — the passage keeps the
        // cross going past a room switch on the anchor until then.
        // Task 3f (c): a clearing the session gave up stays given up — the held gap re-engaged it on the next cycle, so
        // cross_hand_back's "the anchor is given up" never took effect (both drivers: a protocol bug)
        // Live fix 1 (review): the evidence for falling back to `approach` at the door — where the robot is, and the arrival
        // tolerance an approach completes with (the controller's goal_threshold).
        door_passage_.set_look_enabled(true);   // Task E: the look-vs-step choice belongs to the [Policy] chain
        // LINK 0 — THE CROSS IS UNDER WAY (exit_fact.h; Fable review 2026-10-31 B1/B2): `interacting` robot -> door from
        // the passage's Cross step until room_concept has SWITCHED (the door is no longer in the controller's room), so
        // room_concept localises on odometry only across the whole doorway on a fact the controller owns. The `executing`
        // edge on door_concept's cross affordance died whenever door_concept withdrew the cross mid-doorway.
        // Model: room_concept/estimation_scripts/scripts/crossing_window_mock.py (current keying 1834/2000 violations, this 0).
        // A single command's passage is over (crossed, door closed behind or left open): the base goes back to the
        // affordances until the next command or mission (2026-10-18, user).
    // ── APPROACH ORDER (controller_approach_order.h): `approach <object> [from <side>]` — the object's ONE approach
    //    affordance and the side asked for. A single command HOLDS position when it ends (2026-10-18, user):
        // ── Task 14 fix round 5: THE RETURNS NET'S OWN BODY. The planner keeps the compiled hull (above); the LiDAR sees
        //    the robot's real front cover, which the mesh reaches and the hull does not (try78/79/80: self returns at
        //    y ≈ +0.26 across the front, 3 cm outside the hull, closed every forward motion). See lidar_body_guard.h.
            // try81 read it with the P3Bot +90 and swapped the axes (front 0.2420, |x| 0.2472).
            // try104: AT CAPTURE only the TRUE body is dropped (exact in the rigid robot frame, round 3).
            // Task 18: the learned self map (fix rounds 6–7) is REMOVED — the static footprint above is the whole self model.
        // ★WHAT THIS IS EXPECTED TO FIND ON THE FIRST RUN (measured off both real SVD48VBase configs,
        // 2026-08-29). Speeds are fine; the two output-stage ACCELERATION limits are not limits at all:
        //                       policy        Shadow cap      P3Bot cap
        //     MaxAdvSpeed       0.70 m/s      0.90            0.70   <- equal on P3Bot, no headroom
        //     MaxRotSpeed       0.80 rad/s    2.00            1.50
        //     max_lin_accel     1.50 m/s^2    0.50            0.35   <- 3x / 4.3x the base's own ramp
        //     max_lin_decel     3.00 m/s^2    1.00            1.00   <- 3x
        // The slew limiter was measured and justified against the COMMAND chatter it was built to
        // absorb, which is a real job it still does; what it cannot be is a model of the actuator,
        // because the base saturates first and by a wide margin. Whether to bring it down to the
        // hardware's ramp is a live-control decision and is deliberately left to a person.
    // Rasterise the SAME obstacle set the visibility graph used into the footprint planner's grid. Cheap
    // enough to redo every cycle (0.3 ms on the apartment)
    // ── RESIDUAL AS BELIEF, EXCEPT WHERE THE LIDAR SEES IT NOW (2026-10-19, try96 leg 3) ─────────
    // Task 3c fix round 1: which cells were priced BEFORE the live LiDAR hardened them
    // ── OX1 (2026-12-09): OBJECTS WEIGHTED BY THEIR EXISTENCE BELIEF ─────────────────────────────────────────────────
    // ... (bed_30 on a TV stand). docs/superpowers/specs/2026-12-09-ox1-existence-weighted-obstacles.md
    // clean18 + leaf-guesses: the door the robot has just come through enters as ONE mutually exclusive obstacle group
    // ★ Task 3b (rtD1c leg 5) — THE DOOR'S LEAF EXPLAINS ITS OWN RETURNS. ... (fix round 1, I-1) ... (M-4).
    // PORT STEP 3 (2026-11-11): while the CHAIN drives, the controller-local marks ... (WAIT = step 4).
    // ★ FROZEN WHILE THE POLICY DRIVES AN EPISODE (live hybrid1, 2026-11-11): every mark the belief cleared changed the planner's
    //   world, and the policy rebuilt its cost-to-go on each change — 165 ms a tick at a shut door, the controller fell from 19
    //   to 9 Hz.
```

## `audit_standpoint` / `note_no_command` / `observe_door_passage_why` / `note_selection_protocol` / `release_ended_order`

```cpp
// ★★★THE RECORD MUST SURVIVE THE FAILURE IT EXPLAINS. The first version of this logged from inside
// execute_plan, so when the selector found nothing there was no plan, execute_plan never ran, and the
// log went SILENT for the whole freeze — a 55 s hole where the evidence should have been.
// (measured 2026-08-19: 112 completions, robot < 5 cm, not one repair line).
// ★"Stalled" has meant three different things in this run's diagnostics, and only one of them is a
// zero command:
// (try97 leg 2: 'aff_door_1_cross' withdrawn at P(passable)=0.12, the
// passage at Cross waiting for it for ~7 minutes, nothing on screen saying so).
// ★★★THIS USED TO LIVE INSIDE log_selection_json, BELOW ITS 200 ms THROTTLE. That function exists to
// rate-limit a JSONL dump, and the producer's only voice in the transcript was riding on it as a
// passenger. A pivot step is OFFERED for exactly one cycle — the producer re-arms and the selector
// claims it on the next — so three times in four the throttle swallowed the very cycle the offer
// existed in. Measured 2026-08-24: 175 consumer lines, 2 producer lines, for a sequence of 38 offers.
// ── AN ORDER THAT ENDS GIVES ITS CLAIM BACK (2026-12-27) ────────────────────────────────────────────────────────────
```

## `ControllerSession::build_planning_step` (first half)

```cpp
    // ── NO POSE-JUMP GATE HERE, DELIBERATELY ─────────────────────────────────────────────────────
    // The measurement stands and is worth keeping: 2172 of 122841 localiser cycles in one run (1.77%)
    // imply a speed above 1 m/s on a base that tops out near 0.6, 35 of them are steps over 0.30 m,
    // the worst 11.63 m in 50 ms — and the covariance does not see it (sigma after the six worst:
    // 1.023, 1.583, 7.164, 1.164, 0.086, 3.076). Everything downstream inherits it: cross-track of
    // 4.98 m against a path built before the jump, `start was NOT footprint-feasible` storms, a
    // ten-minute stall. See the memory note localiser-pose-jumps-sigma-blind.
    // ★WHAT WAS TRIED AND REMOVED: a gate rejecting a step above `2*v_max*dt + 3*sigma + 0.10`. Three
    // invented numbers, and a hard cutoff on a continuous quantity — the same shape as the carrot gate
    // removed just below, which stopped the robot twice in one hour.
    // ★THE FORM THIS SHOULD TAKE: the disagreement between the displacement the localiser reports and
    // the one the robot's own motion predicts IS a standard deviation, in metres, of the pose estimate
    // — and the speed limiter already consumes a pose sigma continuously. Feed it there and a robot
    // whose pose is in doubt slows and stops through the mechanism that exists, with nothing to tune
    // and no cliff to fall off. That is a real change, and it needs a bench and a watched run before
    // it goes anywhere near the robot.
    // and the cost is not hypothetical: the newest RT block already leads that scan by 33 ms at the
    // median and 68 ms at p90 (measured over 6000 cycles of overlay_lag_eval.csv), so the loop was
    // declining a fresher pose that already existed. At 0.35 m/s that is 12-24 mm of cross-track error
    // the feedback then demanded 0.034-0.067 rad/s to correct, on evidence it did not need to be
    // holding.
    // ★★★SEVEN HYPOTHESES HAVE DIED HERE, EVERY ONE OF THEM KILLED BY READING THE PLUMBING RATHER
    // THAN THE PICTURE: the residual publish rate, TimeQuery::Nearest, the localiser, a clock offset,
    // interleaved RT writers, the cloud/icon pairing, and the one-frame hold (removed for the display
    // first, and the swing did not change; removed outright 2026-09-09).
    // Reaching a clicked point used to fall straight through to this branch: the affordance planner
    // handed over a target on the very next cycle and the robot drove off again, which looked like it was
    // returning to where it started.
    // the previous version logged once at the start and then went
    // silent, which is how a wait that could never be satisfied looked exactly like a wait that was
    // nearly over.
    // ★ Task 3e (3): a flagged hand-back is reported on the node it names BEFORE the selection can move the claim on.
        // (live try23: the epistemic aff_door_36 servo LOCKED after `cross` was claimed and reported
        // `cross` Satisfied with the robot still in room 2, progress −1).
    // ★ (2026-11-17, trace S1 / RoomTransitionExit.tla CT_Done) The through-leg outlives the crossing (it still stands while the
    //   door is closed behind), and the claim used to end only because door_concept DELETED aff_<door>_cross at the room switch.
    //   With door_concept holding a claimed door until its claim ends (REAP_HOLD), that left the claim re-published every cycle
    //   for a whole leg (s1_warm1: door_1 held 1100 -> 2586). The consumer ends its own claim when the passage leaves Cross.
    // ★ A CHAINED CLOSE IS CLAIMED WHILE THE ROBOT DRIVES ON (spec 2026-11-02 chained actions, user: "close may fire while the robot
    //   is moving, as it leaves the swept arc").
    // ★ `explore room_X` CONFINES THE CONTEST TO room_X (2026-10-21, user: "anything in room_X").
    // ★ MISSION (COMMAND) MODE TAKES ORDERS, IT DOES NOT FORAGE (2026-10-18, user). ... With no order standing — after `stop`, or before the first — the contest stayed open and the robot
    //   went off on its own: live, after a chat `stop` it claimed aff_door_1 (an inspect look) over and over.
    // ── Task 12 Fix E: THROUGH THE DOORWAY PAST THE ROOM SWITCH.
        // This spoke only in AffordancesOnly. In Target mode it stopped the base and returned in total
        // silence, writing not even a diagnostic row, which is indistinguishable from a hang:
    // ★★★SAY SO WHEN WE STOP EXECUTING. ... Measured 2026-08-19: 39% of cycles read Executing on the
    // wire while the consumer held no target and no plan — it had dropped both (no route) and left the
    // claim standing, so room waited on an affordance nobody was driving.
        // Those moved the standpoint by up to 0.3 m in ordinary running and 5.5 m in the
        // no-path cases, and the producer has never once been told.
```

## `ControllerSession::build_planning_step` (second half)

```cpp
    // ── A CROSS WITH AN INTERACTION ANCHOR IS NOT A ROOM-FRAME STANDPOINT (2026-10-18; Task 9: fresh or waited for) ─
        // Task 9, fix A: a STALE anchor the cross names counts too — the servo waits for it (update_cross_anchor), and the
        // room-frame checks below would otherwise hand the cross back before it could (try66 leg 2: "standpoint occupied").
        // try90 fix: …and so does a cross whose anchor is gone but which holds its measured gap (the anchor was its prior).
    // ── A LASTING ORIENT HAS NO STANDPOINT (lasting_goal.h, 2026-12-27) ─────────────────────────────────────────────
            // ★ONCE PER (cell, pose, map), like every other verdict this side reaches. Making the
            // silent skip SPEAK was right; making it speak twelve times a second was not — measured
            // 2026-08-20: 379 identical reports for one cell in five minutes, p50 0.1 s apart, each
            // one a completion the producer consumed and re-offered.
    // Task 12 fix C: an approach whose affordance names a fresh interaction anchor stands on the anchor's cross line.
    // They used to be two numbers in two files —
    // repair guaranteed 0.20 m of clearance while the controller enforced 0.425 m at the goal — which left a
    // 0.225 m band where repair reported success and the robot then hunted forever at a target it was never
    // permitted to reach.
    // ★KEYED BY NODE NAME, not by position. It was a position, and that made the whole fallback DEAD
    // CODE: ensure_current_plan records the target it tried to route to, which is the pose AFTER this
    // repair moved it, while the test here runs BEFORE the repair, against the raw DSR pose. The two
    // are 0.60 m apart for aff_refrigerator_1 — the repair's own displacement — so the match never
    // fired and nearest_reachable was never called. The name is the identity that survives the repair,
    // and it needs no tolerance to compare.
    // ★★★2026-10-19 (try96 leg 3): NOT KEYED ON THE MAP, and keyed on the PRODUCER's raw pose. The
    // record carried world_hash(), which changes on every set_world (residual's cells move every
    // cycle), so this was false on every cycle that followed a failure and the robot held for the 5 s
    // liveness instead of driving to a reachable pose 0.6 m short of the door approach.
    // (measured: track_s never exceeded 0.05 m over 300 cycles) while it orbited its own start at
    // 0.55 m/s with rot saturated.
    // ★★★NO REPAIR OF AN AFFORDANCE STANDPOINT (2026-08-19). ...
    // Measured on the loop this deletes: 208 nearest_reachable repairs, median displacement 1.80 m,
    // 139 of them landing within 0.21 m of the ROBOT, and 140 of 163 accepted arrivals a median 2.86 m
    // from the published cell, every one reported to room as SATISFIED.
    // Since live fix 4 the policy DRIVES to the published standpoint first (a Place with yaw) and turns only once settled there.
    // ★ 2026-12-27 — THE TURN IS ASKED ABOUT ONLY AT THE STANDPOINT. This block used to say "the (x,y) is never driven to"
    // and tested the arc at the robot's position on every cycle, also while it was driving there: tours ES, ET and EU gave up
    // the sofa approach 2-3 m short of it because the final turn did not fit where the robot happened to be passing.
        // ★ THE ARC THE BODY WILL TURN THROUGH, NOT THE FULL CIRCLE (onemodeloff01, 2026-11-15). An orient sweeps the
        // footprint from the current yaw to the target yaw; it was refused for cells BEHIND the robot that the 62 deg
        // arc never reaches ("4/8 headings blocked, nearest 0.40 m, bearing 176"), the door left shut and offered for
        // ever.
        // ★★★MEASURED IMMEDIATELY AFTER DELETING THE REPAIR OUTRIGHT (2026-08-19, 22:21): the pair
        // went honest and IDLE — cell after cell reported infeasible, the base stopped for ~20 s at a
        // time. Deleting the repair was half right.
        // ── Task 3c ([Policy] Enabled): AN OBJECT STANDPOINT IS SERVED AS PUBLISHED OR HANDED BACK — NEVER RE-SITED ───
        // ... (rtD1d leg 4). ... fix round 1 (I-1, I-2):
        // measured p50 0.403 m and max 0.455 m against a 0.354 m half-diagonal,
        // one target produced 355 identical rows in 40 s.
        // fix round 1 (M-3):
            // (140 of 163 arrivals, median 2.86 m).
            // "no route: 78106 expansions over 16246 free cells" says the search exhausted a large free space and
            // still could not reach a cell 1.60 m away
                    // Replaying the polygon-only dump found a clean 4.03 m route
                    // through a world the live planner had just called unroutable, which says the two
                    // were different frames, not different answers.
                // which produced 692 identical rows in 40 s.
    // ★★★MEASURED 2026-08-19: 208 repairs went through nearest_reachable with a MEDIAN displacement of
    // 1.80 m (max 3.54 m), and 139 of them pulled the standpoint from a median 2.86 m away to within
    // 0.21 m of the ROBOT. ... 20 completions a minute with the base commanded to zero.
```

## `ControllerSession::make_route_optimizer_config` / `smooth_plan`

```cpp
    // The route used to be shaped against that alone, so a fitting the scan sees but the grid does
    // not (a tank, a washbasin) was invisible to the clearance term.
    // ★THE SAME QUARTER TURN THE GRID PLANNER WAS MISSING. ... Passed raw, the guard tested a body lying 90 degrees across the
    // route it was checking: 4.2 cm too narrow where the route runs beside something and 4.2 cm too
    // long where it approaches one.
    // ★OPTIMISE THIS PATH TOO. It used to pass no optimiser at all, so an AFFORDANCE or click target
    // got A* + a C2 fit and nothing else: the clearance term never ran, the safety slider did nothing,
    // and BandEnabled did nothing either (step_route_band returns unless a mission is running). Which
    // is exactly what "I don't see any movement in the path" was.
    // ★ THROUGH A DOOR, ON ITS AXIS (2026-10-18, user: "make the spline get away from the door legs"). ... from
    //   an approach that ended 0.33 m to one side it ran diagonally through the opening, 0.2 m off centre at the
    //   door line (live try51 leg 1), and 0.13 m of tracking error put the 0.27 m half-body on the jamb.
        // (The live-gap probe that shifted this axis onto the
        // LiDAR's widest gap is gone, 2026-10-18: with a fresh interaction anchor the cross does not drive this
        // route at all — anchor_cross_command servoes on the robot-frame opening — and the probe misfired on
        // misplaced door nodes, try63.)
```

## `ControllerSession::log_cloud_wall_fit` / `log_tracker_diagnostics`

```cpp
    // It used to be measured against a separate display buffer to tell "the drawing
    // swings" from "the robot's own model of where the walls are swings"; with a single buffer that
    // question is answered by construction and the second read is gone.
    // The previous version returned here
    // when fewer than 30 returns lay near a wall — which is EXACTLY what a badly-swung cloud looks
    // like, so the instrument dropped the frames it existed to catch and reported only the healthy
    // ones. Same defect as the +-12 deg search window: unable to represent the effect, it answered
    // about something else.
    // A yaw-only fit left 0.138 m of the 0.182 m
    // residual unexplained at fast rotation while explaining most of it at rest
    // The previous version searched +-12 deg and
    // reported 5.63 deg at fast rotation — which was the WINDOW EDGE, not a measurement. The observed
    // swing reaches beyond 100 deg...
    // (gt_analyze: 3 modes, 24.7% of cycles in transition) and the deliberate 110.6 deg proto/graph yaw
    // mismatch P3Bot.proto documents as fragile.
        // ★RENAMED 2026-08-19: this is the TRACKER's per-cycle log, and the tracker is PLAIN, not MPPI.
        // The old name cost a real misdiagnosis — a 19 s off-path excursion with 39 rotation-cap
        // sign-flips was attributed to "MPPI mode-flipping between two near-equal-cost rollouts" purely
        // because the file said mppi. A filename is a claim like any column name, and this one was
        // false. (Five columns misread the same way today: yaw_err_deg, min_esdf vs clear_now,
        // rob_facing_deg, d_arrival vs the gate's operand, path_kappa's -999 sentinel.)
```

## `ControllerSession::ensure_current_plan` / `perceived_door` / `build_door_route`

```cpp
// ensure_current_plan is a DISPATCHER now, nothing more. It used to hold both regimes back to back in
// one 260-line function, sharing current_plan_, plan_spline_valid_ and route_repair_pending_ between
// them
    // Task 14 fix round 1, item 4: once, parked at start-up, what the live-returns net sees around the body — a body part
    // beyond the hull (a cable, a mount) shows here as returns within sigma_r OUTSIDE it, before it can cause a phantom stop.
        if (lr.valid and lr.r.n_read > 0)   // the first NON-EMPTY cloud (try76: before it, every count is 0)
        chain_marks_off_ = false;   // a new target is planned with the marks again (port step 3)
        chain_wait_ = false;        // ...and neither a WAIT nor an episode carries over to it (steps 4, 5)
        // Task 8 ruling 1: with the local policy driving, the tour's waypoints are its successive place goals
        // (drive_with_policy) — no arc-length curve is built or followed.
    // the anchor's +y goes THROUGH the opening from the robot's side (door_concept Task 21); the route's axis normal points
    // INTO the current room
    // (door_route.h Params::opening_half_m; warm11 door_23 mapped 0.1 m from a side wall)
    prm.standpoint_live = graph_ != nullptr and graph_->has_node("aff_" + leg.door + "_approach");   // CD1: door_route.h
    // ★ C1 (bedpilot4_P01): a SHUT door's approach is done where door_concept's approach contract holds (door_route.h in_reach)
```

## `ControllerSession::build_door_route` / `update_chain_end` / `drive_door_route`

```cpp
    // ★ C1: a shut door's vantage must also be free in the local policy's own field, which drives it (P01: the vantage passed
    //   pose_free while the policy's field read `free 0 field inf` there, and the route died at its last point)
        // C1: door_concept already rates the robot in the door's reach (its approach contract holds here) — nothing to drive; the
        // passage goes on to `open`, whose orient turn does the facing (P02/P04 passed this way)
    // (recog_try21 leg 2, cross_unreachable).
// ── THE CROSS'S END, CHOSEN TOWARD THE NEXT STEP (spec 2026-11-02, chained_action.h) ──────────────────────────────────────────
    // ★ C1: a SHUT door's approach ends where door_concept's approach contract first holds, not at the route's last point:
    // ★ THROUGH, MEASURED ON THE PERCEIVED OPENING (spec 2026-10-29 Rev 3, X1; pingpong3 leg 1). The crossing fact is the
    //   body wholly past the opening's plane, in the robot's own frame — not the route's end: pingpong3 drove the body into
    //   room_2 and then failed `cross_unreachable` rebuilding a route from inside the doorway. The normal is the anchor's +y
    //   (through, from the robot's side) LATCHED at the first reading of this door in this room, when the robot is on the
    //   near side, and kept across retries (pingpong5 leg 4: the body went through between two failed attempts, the retry
    //   re-latched on the far side and the fact was never written).
            // (pingpong9 leg 3: step.robot_pose had jumped, s read 1.64 m, a false THROUGH).
            // THROUGH = the body wholly past the opening, servo or not (user 2026-10-31: "go deeper, not screw the old room
            // by doing it"). ... With THROUGH held back until the body was 1.3 m in (e4c6067c), room_concept stayed in the old room's frame for ~5 s
            // and stored what it saw of the next room as the old room's floor (room_2: 22-28 m2 through pingpong13, then
            // 41/67/44/38/32 m2; pingpong29 leg 2: +3075 free cells with the body past the line before the switch).
            // ★ THROUGH THE OPENING, NOT ACROSS ITS LINE (2026-11-11, clean40/clean41: 2/2 exploration tours ended STUCK). s alone
            //   is a half-plane test: the bathroom is L-shaped, the line through its door to room_2 runs through the bathroom's
            //   own lower leg, and a robot starting back from there was on the far side of the line 2.5 m along the wall from the
            //   door — THROUGH fired, room_concept switched rooms, ltsm withdrew the crossing, the tour stopped.
    // ★ THE DOORWAY ON THE ANCHOR, IN THE ROBOT FRAME (C1, spec 2026-11-02: the LOCAL POLICY drives it, drive_with_policy step 1).
    //   ... (pingpong6/8/10: "no free point past the door on its axis"), no rebuild.
    // ★ ONLY FROM THE VANTAGE (spec §4: "the route is kept up to the vantage P_pre"; pingpong17 leg 2): ... Handed the doorway with the robot 5 m away after its survey, it aimed straight at
    //   the door through the furniture, the live returns held it, and it wedged — while the planned 5.35 m route sat
    //   unused.
    // ★ CD1: the route's progress is a latch; the body must also still BE there (vantage_held). ... (bedpilot2_P03: 8m31s).
    // pingpong18 leg 4 stopped 1.1 m in, 0.2 m short of the cross target, the crossing fact never written, because this block needed the affordance node.
            // ★ ONLY IN FRONT OF AN OPEN DOOR (user 2026-10-31),
                // ★ door-passable spec step 2 (warm61):
                // ★ AT THE VANTAGE, FACING AWAY (chat_e2e20):
            // ★ NO MOUTH, NO CROSSING (user 2026-11-01: "you can't throw the robot into a closed door — there has to be a mouth to go
            //   through"). warm24: DOOR_1 believed open at P 0.97, nothing seen through it, and the through-route drove on into the
            //   shut door.
                // ★ THE HOLD IS BOUNDED BY WHAT IT CAN STILL LEARN (clean50; Fable 2026-11-11 "a passage can wait forever"): ... (Live fix 4 ruling 4):
    // ★ 2026-10-31 (user; Fable review): the route is built ONCE per leg, on door_concept's targets. It was rebuilt "on the
    //   perceived opening" whenever the anchor came up or the route stopped passing through it as measured; pingpong30
    //   leg 3 a rebuild put the opening 0.66 m short of the door ("no vantage: the robot stands in the doorway").
    // ★ THE DOOR ROUTE IS FOLLOWED, NOT RE-DECIDED (2026-10-24, user: "a path … so the robot can follow it instead of
    //   wandering"): handed to the tracker even with the local policy on. Driven as the policy's Place goals it stalled in
    //   the doorway (the crossing's pose jump read as a failed prediction ⇒ "release" ⇒ backing up, recog_try10).
```

## `ControllerSession::drive_point_target`

```cpp
    // A continuous route switches this off on purpose (drive_mission_route: a tour ends by arc length,
    // and its euclidean endpoint test is true before the robot has moved). It has to come back on for a
    // point target, and the two places it was tried before were both too late:
    //   1. inside `if (target_changed or not is_active())` — ... That was 13c8bc3.
    //   2. at the END of the function — ...
    // Measured with (2) live, run of 11:42: 20 approach rows inside the 0.25 m goal_threshold —
    // d_arrival down to 0.196 m at 0.63 m/s — with ZERO `reached` and ZERO `ALIGN` rows in 202.
    // ── THE CROSS STEP ON ITS INTERACTION ANCHOR (2026-10-18) ────────────────────────────────────────────────
    // ★ Task 8 ruling I4: ... (M4):
    // PORT STEP 5:
    // ★ 2026-11-16: a plan left by the branch above (the policy's unsmoothed display route, e.g. the first cycle of a target
    //   after a door cross or a lock-on, when chain_hybrid_place_ was still false) is NOT the chain's:
    // ── PORT STEP 4 — WAIT.
        // ★ 2026-11-16: the marks are WATCHED HERE.
    // PORT STEP 3: a mark near the route cleared last cycle (step_chain_monitor).
        // PORT STEP 4:
            // PORT STEP 3: the chain's MARKS leave no route to this target. WAIT for them to clear is step 4 (not built);
        // This branch used to feed the no-progress clock and, after stuck_confirm_ms, reverse+turn out. ... Measured
        // live: the base sat at exactly the escape constants (−0.150 m/s, ±0.350 rad/s) for half a 35 s run,
        // beginning 1.3 s after start and never leaving.
            // DOOR PASSAGE DIAGNOSTIC (2026-10-11):
        // set_route() had exactly ONE caller — the mission branch — so `route_spline_` was null for every
        // affordance and every click, and the PLAIN dispatch fell through to PD. Invisible until the
        // fallback got a counter: 901 consecutive cycles on PD, zero recoveries, i.e. the whole run.
        // ★WIRED, REVERTED, AND NOW RE-WIRED — the middle step matters. Wiring it on 2026-08-09 made the
        // robot drive THROUGH its targets ("jumps over the target and moves forward until it hits an
        // obstacle"): PLAIN's stop taper had a floor made of the spline's own sampling grid, so it never
        // reached zero. That is fixed at the taper (see plain_tracker.cpp) and measured on
        // tracker_sim --stop-test: PLAIN now comes to rest 0.063 m from the endpoint against PD's
        // 0.124 m, having overshot by 0.056 m, and it tracks 4.7x tighter on this geometry (19 vs 91 mm
        // rms on a 2.5 m hop). Do not re-wire this without that fix present.
        // it used to be `from_affordance and <flag>`, so turning it on for an object
        // affordance also turned it on for every room waypoint, which is a Reach and has no use for
        // an orientation at all.
```

## `ControllerSession::read_cross_anchor` / `reset_anchor_cross_state` / `note_anchor_block` / `update_cross_anchor` / `live_returns` / `log_returns_census` / `apply_anchor_standpoint` / `cross_hand_back` / `cross_protocol` / `log_approach_diagnostics`

```cpp
// accept_stale (Task 9):
    // (final review I-2: a wait pose is "not drivable" on the node, not an older stamp).
// Task 9, fix A: ONCE A CROSS IS ANCHORED IT NEVER FALLS BACK TO THE ROOM ROUTE. The room route is known to fail in the
// doorway (try63–try66: the room-frame door 0.4–0.5 m off; try66 leg 2: "body refused at axis metres …", a standpoint
// "occupied", three escapes),
    anchor_claim_since_ms_ = 0;                      // Task 3e: the next read stamps the claim's start
    anchor_clearing_released_ = false;               // Task 3f (c): a given-up clearing belongs to its claim
    switch_sigma_r_ = -1.f;                          // Task 3f r1 (M-8): latched at this claim's own switch
// ★ Task 3e (2) — rtD1h leg 5 attempt 2. ([Policy] Enabled only: the old chain's servo path is unchanged for the A/B.)
//   (a) ... the retry's first read found it within kAnchorStaleMs and drove one tick on it ("driving on the PREDICTED anchor (last seen 6045 ms)"), which set `engaged`. ... (door_concept clearing the mark at park time is D-B.)
//   (b) ... door_concept then re-initialised the anchor 2.17 m away and published it as a wait pose; `engaged` (driven on a sighting in this attempt) made the controller STOP and wait 40 s for an anchor 90° to its left instead of turning toward it.
//   (c) Fix round 1 (I-2):
    // ★ Task 3f (d) (tour3A leg 1: "RE-INITIALISED (2.23 m, -13.0 deg) — P(anchor lost) 0.031 -> 1.000" at the room switch):
    // (fix round 2) ... (fix round 2 (c)) ... (fix round 2 (b))
        // past the room switch the carried pose IS the crossing (Task 13): nothing to turn toward there
    // Task 3e (policy only):
        // Final review I-1:
    // ★ IN THE DOORWAY THE TEST IS CONTACT, NOT COMFORT (recog_try16/17):
    // try104:
    // try76: the first census printed "0 / 0 / 0, nearest -1" both parked and at the cross's first cycle — read as a blind
    // net, while the same run's binding lines showed 3–4 returns near the body.
// Task 12 fix C (fix round 1, I-5):
// ── THE CROSS'S PROTOCOL HALF (Task 8: extracted from step_anchor_cross; the servo and the local policy share it) ────────
// One cycle of bookkeeping on this cycle's anchor: the measured gap (update_doorway_gap), whether to drive or wait (Task 9
// fix A, Task 13/16), the near-side gate (try89),
        // Task 12 Fix E:
        anchor_clearing_released_ = true;   // Task 3f (c): and stays given up — a held gap must not re-engage it next cycle
    // Task 12 fix A (fix round 1: every hinge × swing hypothesis with its probability):
    // THE CROSS IS DRIVEN ON door_concept's ANCHOR ONLY (owner 2026-10-31: a second, LiDAR-measured estimate of the doorway
    // competed with the one its owner publishes — "two pictures of one door" — and was switched off; removed 2026-11-16).
    // ★ Task 13 (try74 leg 1: 40 s at s +1.56 waiting for a far-side anchor that never published):
    // Task 16 (try76 leg 2): ... Task 16 fix (try81):
    // try89 fix: ... a carried pose is exactly what was wrong in try89.
        anchor_wait_blocked_ = false;   // Task 11 fix 3: seen again — a later wait may turn again
        // ★ Task 8: ...
        // ★ Task 3f (a) (tour3A leg 1: 9 min in `clearing` 0.5 m past the plane, room_concept already localising the robot in
        //   room_2, the 2.0-m line beyond the newborn room's outline). ... Fix round 1 (I-1) ... (M-1) ... (M-8)
            // try89 fix:
            // Task 12 Fix E:
            if (door_passage_.driving_in())   // v4 step 3: the drive-in reached the cross target
// One cycle of the cross on the anchor. The command takes the SAME guarded path the tracker's does in execute_plan:
//   1. the anchor's jambs (rc::anchor_jamb_guard: translation along the direction the base actually moves, unfloored, for
//      the last ~0.4 m the LiDAR self-filter cannot see; |rot| by the corners' sweep onto the jambs, unfloored; and, Task 9
//      fix C, the servo's own way out of the deadlock those two caps make with a jamb inside the grown body); then the
//      live field (LiDAR only, see refresh_lidar_field) along the same direction, floored at 0.05 m/s exactly as
//      set_speed_limit floors the tracker's; and (Task 14) the raw returns, body-filtered, on the swept path and the
//      corner sweep, UNFLOORED (lidar_body_guard.h) — the net that does not trust the anchor;
//   2. (no pose-uncertainty limiter: the servo drives in the robot frame — 2026-10-31, see the step below);
//   3. detect_stuck → begin_escape / step_escape (the Wedge and Spinning verdicts — Task 9: a Spinning verdict on the
//      servo's own rotation-dominant command is not a wedge, bounded below by the cross contract's timeout);
//   4. a zero command stops through stop_robot, anything else goes out through send_speed_command.
// A STALE anchor (Task 9, fix A) is waited for: after a fresh one in this step the base stops; before, it turns in place
// toward where the anchor was last published. The wait is bounded by the cross contract's timeout, then Unreachable.
// The LiDAR-stall EMERGENCY hold sits above all of this in SpecificWorker (compute() is not called at all).
        // ★ARCHIVE IT. This was the ONLY diagnostic in the controller that was truncated every run and
        // never kept — and it is the one that settled who was at fault for the affordance stall, by
        // aligning its `tgt_*` against room_concept's `pub_*` on one wall clock. Two runs in a row were
        // compared against a file that no longer existed for the earlier one, and the 2026-08-19 09:05
        // baseline was lost to the very next start.
        // ... which is exactly the lie band_diag.csv told on 20260802-135917 (see ensure_band_csv).
```

## `ControllerSession::wants_final_facing` / `monitor_footprint_orientation` / `feed_external_velocity_trace` / `hold_approach_commitment` / `recheck_standpoint_on_approach`

```cpp
// They were computing it separately, and the
// repair's copy had already drifted — it was moving ROOM WAYPOINTS to spots they could turn around in,
// for a rotation those targets never perform.
// It was previously the WHOLE answer, ANDed only with "is this an affordance" — so enabling it for the
// refrigerator enabled it for every room waypoint too.
// Measured on the
// recorded apartment: 74385 free states before, 74385 after, with 2882 of them (3.9%) swapping sides.
                // measured 2026-08-18, the robot drove at 0.640 m/s with the reference at exactly
                // 0.000 — so a panel fed from the reference alone is blank for a whole manual drive.
// measured, 39 republishes over a metre in 11.4 minutes, the robot never once closing the last 3 mm to its own goal threshold.
    // measured 2026-10-09, room_concept withdrew a stuck standpoint every 25 s for 13 proposals while the robot sat
    // 0.2 m from proposal 1.
    // The first version incremented every cycle the offer differed, so
    // ONE republish held for two minutes at 20 Hz printed "DEFERRED (2407x)" and read as 2407 separate
    // events.
    // ★ONE TARGET (clean34, 2026-11-10). The caller captured last_raw_target_pos_ = the NEW offer before this hold ran, and
    //  the policy's place branch drives to that "published" pose (goal_target_pos), while consume_goal_reached judges the
    //  arrival against step.target — the HELD pose. The robot drove to epoch 2, stopped 0.24 m from it, and every arrival
    //  was rejected as 0.85 m from epoch 1: 290 s parked, the producer waiting on a completion nobody would send.
    // ★THE LIVELOCK THIS BREAKS, from a live log 2026-08-19:
    //     [approach] 'afford_room' — 0.09 m out, the live LiDAR says (-1.50,-3.88) is OCCUPIED ...
    //                Standpoint moved to (-1.71,-3.64), 0.31 m away.
    //     [affordance] afford_room REFUSED: already at this standpoint on the first cycle
    //     [aff-select] 'afford_room' was the only affordance on offer — taking it again ...
    // ...repeating forever, with the robot stationary and both agents busy.
    // ── Task 3c ([Policy] Enabled): RE-ASKED CLOSE IN, BUT NEVER RE-SITED ─────────────────────────────────────────────
    // rtD1d leg 4: below, ANY live return inside a 0.62 m disc (hull + margin + goal_threshold, as a disc because a facing
    // turn sweeps every heading) MOVED door_concept's approach standpoint 0.44 m and then 0.58 m — to 2.09 m from the door,
    // outside the producer's [1.55, 2.00] m band, so P(reach) stayed 0.17 and the approach timed out twice. The policy's own
    // contact set held 0-1 returns there.
        // fix round 1 (I-2):
```

## `ControllerSession::sync_room_look` / `is_room_place` / `room_look_for` / `resolve_target_contract` / `note_protocol` / `update_affordance_view` / `update_display` / `log_focus`

```cpp
// ── LA1: THE ROOM LOOK ───────────────────────────────────────────────────────────────────────────────────────────────────────
//   · THE ENTRY LOOK (fix round 1, review I2 — the live diag_look runs never reached an afford_room place after the start room: legs go
//     door to door). ... under the exploration drive (DW1)
//   · THE PLACE LOOK: at afford_room (M5: by name, the room's own epistemic place) ... (M6).
// TERMINATION (review I1)
    // M3: a missing camera model disables the look
        if (room_look_entry_.has_value() and room_look_entry_turning_) room_look_entry_budget_.observe(cam.heading);   // m2: only while turning
// M5: matched by name
    if ((robot_pos - target.room_pos).norm() > tol_xy) return std::nullopt;   // M6: both regimes, the place's own arrival distance
    // m4: a look refused before it starts is said once per place
    // Fix round 1: a re-offered cross (a new epoch) is a new claim — its anchor state starts over (try67: engaged stayed
    // true across the re-offer, so the robot stood still for the whole timeout of every attempt).
    // That is what filled this transcript with a producer offer and a consumer
    // contract-reading at 5 Hz and pushed every claim and outcome out of the 200-line ring within
    // seconds
    // Keyed on the name alone, every step of a
    // pivot after the first read as "the same affordance still running": the elapsed clock kept
    // counting from the FIRST step, so the panel showed a 90 s step, and the transcript logged
    // "claimed 'afford_calib'" once for twelve claims
        // Task 8 ruling 2:
    // Display-side dead-reckoning to
    // "now" was removed 2026-08-04: it only ever applied when overlay_draw_one_frame_old was OFF, and
    // that A/B settled ON (see etc/config.toml)
    // The interaction anchor (Task 7, fix 3):
// ── FOCUS STAGE 1: SHADOW LOG (docs/superpowers/specs/2026-12-26-focus-selection-design.md §2-§4) ─────────────────────────
```

## `ControllerSession::step_route_band` / `report_flagged_unreachable` / `report_unreachable_if_no_route` / `consume_goal_reached`

```cpp
    // Observed exactly that on 20260802-135917, whose band_diag.csv was byte-identical to 20260802-135128's.
    // ★IT WAS 8, AND THAT RETURN SAT BEFORE THE DIAGNOSTIC ROW: at h = 0.40 every plan shorter than
    // ~3.2 m was refused silently — i.e. EVERY affordance approach. Run 2026-10-09 19:06: route-opt
    // fitted 7, 6 and 6 control points for the three approaches; band_diag.csv holds only ctrl_n = 13
    // rows, all after the escape. The band had never run where the collisions were.
    // ★★★MEASURED, LIVE, 2026-08-26 — THIS IS WHERE THE "GIANT LOOP" COMES FROM. While PLAIN holds the
    // wheels at zero and pivots to face a target behind the robot, arc-length progress is frozen, so the
    // window below is the SAME stretch of route every cycle — and the band re-solved it 20 times a
    // second. Its own log shows the result: over 1.65 s of one pivot (tracker_diag: adv 0.000,
    // rot 0.800 saturated, pose pinned at (-0.10,1.28), path generation unchanged) the bending energy
    // e_kappa grew from 0.0034 to 0.354 — a hundredfold — with cost_before RISING monotonically
    // cycle after cycle (0.008 -> 0.57) even though every individual solve lowered the cost it was
    // handed. Mean control-point movement 3-8 cm per solve, singles up to 0.87 m, for 30 s. The route
    // curled up into a loop while the robot stood still. Meanwhile plan_geometry.csv records the path
    // A* and the one-shot optimiser had produced: detour 0.994-1.001, deviation 0.000 m, 0 deg of
    // turning — a straight line. The planner was never the problem; the accumulator was.
    // conflating them is what deleted 15 m of a 3-lap tour once (see fit_from_polyline).
    // ★This is exactly what the two live measurements say: 1.0 m
    // (3 points at h = 0.40) tracked fine, 0.5 m (2 points) tripled cross-track rms — and the shipped
    // 0.6 m is ALSO 2 points (ceil(0.6/0.4) = 2), the same setting as the one that failed; nobody saw
    // it because the band was refused on every short plan (M < 8 above).
    // it is the architecture the user asked for (re-optimise the FIRST part of the spline against live obstacles)
        // 2026-10-10 (user): the band's obstacle repulsion deformed the stretches between waypoints too
        // much. Its OWN clearance weight, so the one-shot smoothing above (w_clear = 1.0) is unchanged.
        // ★ CLEARANCE AS CONTACT RISK (2026-11-11, owner: the spline shivered in free space).
// ★ Task 3e (3) — A HAND-BACK COMPLETES THE NODE IT NAMES (rtD1h leg 5). ... door_concept logged
//   `aff_door_1_approach → COMPLETED, unreachable` while the cross stayed Executing with no driver, and the passage waited 7 min.
    // fix round 1 (M-4): scripts grep "Reach standpoint handed back"; an object standpoint (Task 3c) says so apart
    reset_anchor_cross_state();      // the claim is over: its re-offer starts a fresh one (fix round 1)
    // ── NO ROUTE FOR LONG ⇒ REPORT UNREACHABLE (2026-10-09) ─────────────────────────────────────────────
    // The HOLD below (drive_point_target) never ended: the repair stage's unroutable_at_ record only applies
    // while world_hash() is unchanged, and the live obstacle layer changes it every cycle, so a claimed
    // standpoint with no route was held for ever ("HOLDING — no route", robot parked for minutes) while the
    // producer offered fresh epochs the approach commitment refused to follow.
    // ★2026-10-19 (try96 leg 3): the record is no longer keyed on world_hash() (route_failure_memory.h), so the
    // reachability fallback now engages on the cycle after a failure and drives to the closest reachable pose;
        // (2026-10-10 live: a focus-click at (11.46,3.25), outside the grid, parked the robot for minutes).
// ── THE ARRIVAL PROTOCOL OF A POINT TARGET (Task 8: extracted from execute_plan, shared with the local policy) ──────────
    // Consuming that told the producer a cell was visited while the robot stood 3.11 m away: 383 completions, robot
    // stationary, room re-offering an unvisited cell and the consumer answering "I just did that".
    // (measured live: 0.18 m of a 6.85 m approach); the degenerate one had the robot 3.11 m away.
    // 140 of 163 accepted arrivals were a median 2.86 m from the published cell (measured 2026-08-19, standpoint_audit.jsonl).
    // Measured: 163 of 163 arrivals — the genuine ones included — report no active path,
```

### `ControllerSession::consume_goal_reached`

```cpp
// ★★★THE "ALREADY THERE ⇒ REFUSE" RULE IS GONE (2026-08-19). Introduced by 9b3e5a4 for a real
// problem — a standpoint the robot already occupies yields no new image, so consuming it as an
// arrival and dwelling 3 s for an acquisition that cannot come was a loop — but reporting it as
// a REFUSAL made the producer and consumer livelock instead, and that turned out to be far
// worse. It was the proximate cause of every stall measured today:
//   · ~104 completions/min with the robot standing still (refuse → re-offer → refuse)
//   · the take→refuse cycle at exactly the retry period, target never held long enough to plan
//   · "REFUSED: already at this standpoint" logged with the published cell 1.55 m away
// ★A refusal is a statement to the PRODUCER that its cell is not standable. "I am already here"
// is not that: the cell was fine, the robot simply arrived early. Reporting it as SATISFIED is
// both true and terminating — room stamps the cell visited (mark_and_refresh writes the robot's
// own pose into the visit grid), its neglect drops, and the next selection goes elsewhere. That
// is the behaviour that ran for weeks before this rule existed.
// ★9b3e5a4's ACTUAL insight is kept: there is no acquisition to wait for, so skip the dwell.
// That removes the loop it was written to fix without inventing a refusal to do it.
// ★★★AND IT MUST ACTUALLY BE THERE. `goal_reached` is ALSO returned true by the follower's
// first line when it has no path yet (`if (!active_ || path_room_.empty()) { goal_reached =
// true; return; }`), so a target adopted this cycle reads "reached" BEFORE any path exists.
// Reporting that as Satisfied told the producer a cell had been visited that the robot was
// 3.11 m away from: 383 completions, robot stationary, room re-offering the same unvisited
// cell and the consumer answering "I just did that" — both frozen for 40 s at a time.
// ★So require the robot to be within the arrival band of the standpoint. Same quantity the
// arrival gate itself compares; no new constant. A degenerate "reached" with no path fails it.
```

```cpp
// ── THE END OF AN APPROACH IS A NEW VANTAGE, NOT A VERDICT (2026-10-19, try96 leg 3) ────────
// The approach existed because the real standpoint did not route from where the robot WAS. The
// robot is now somewhere else, has looked at the space in between, and the residual that sealed
// the way may have cleared (a false curtain does, once the robot sees through it). So ask again
// instead of reporting: drop the plan and the failure record and let the next cycle route to the
// real standpoint. If it still does not route, that cycle records the failure from HERE and the
// one after runs nearest_reachable from here — which returns where the robot already stands
// when nothing reachable is closer, and THAT is reported Unreachable at once (the approach branch
// in build_planning_step). Each approach must end strictly closer to the goal than it began, so
// this cannot cycle on an unchanged map.
```

```cpp
// ★ ALREADY WAITING (warm17: with [Policy] on, the policy drive re-arrives every cycle and its arrival lands HERE, not in the
//   tracker's orient branch — the second arrival consumed the waiting close as Timeout). The wait runs here too.
```

```cpp
// A Reach whose goal is the world's to bring about (it asks for stillness — `.still` — and its goal does not hold yet):
// keep the claim and WAIT at the standpoint (the orient branch above, reach_wait_target_), instead of completing it
// as Timeout on the spot (warm15: every close behind).
```

```cpp
// ★ NOT `and not goal_met(fb)` (warm16 leg 1: on the claim cycle the door had just been re-made as the mirror in the
//   new room, its door_open_prob not yet written, the goal read true for ONE cycle and the close ended Timeout). The
//   wait itself demands the goal for stable_n cycles: a goal that really holds completes it Satisfied in a few cycles.
```

```cpp
// ★ A Reach WITH a goal that did not ask for stillness is judged HERE, at arrival (language-agent chat_e2e3, 2026-11-11:
//   `approach chair_34` arrived inside the goal tolerances and was reported Timeout — finalize_reached reads
//   last_look_succeeded_, which only the servo/orient paths ever write). The contract's own predicate against its
//   feedback node, now: Satisfied if it holds, Timeout (honestly) if it does not. An empty goal stays "arriving IS the goal".
```

### `ControllerSession::execute_plan`

```cpp
// ── A HANDED-BACK STANDPOINT ENDS THE DRIVE TO IT (2026-10-09) ───────────────────────────────────────────
// Reporting Unreachable without stopping left the follower on the old route: live, the robot kept driving
// away from the (withdrawn) target and wedged itself between obstacles. Stop, drop the plan, wait for the
// producer's next offer.
```

```cpp
// ── THE PANEL MUST NAME THE AFFORDANCE IN EVERY STATE, INCLUDING THE ONES THAT RETURN EARLY ──
// ★★★MEASURED 2026-08-24: the window's first row read "no affordance yet" for the whole of an
// `afford_calib` run, while affordance_select.jsonl showed it selected on 404 of 407 cycles,
// state Executing, gain 50.0, zero rejections. The view was not wrong about its data — it was
// never reached.
// ★ROOT CAUSE IS ORDERING, NOT DATA. update_affordance_view sits ~100 lines below, and its own
// comment says it "runs EVERY cycle an affordance is live, not only while the window is open".
// Three returns above it break that, and one of them is fatal for an ORIENT affordance
// specifically: `afford_calib` publishes THE ROBOT'S OWN POSE as its standpoint (an orient does
// not navigate — room_scene_graph.cpp), so there is no plan, `!current_plan_` fires, and both the
// Orient branch below AND the panel are skipped. The one affordance whose whole behaviour is
// "turn in place" was structurally invisible to the window built to watch it.
// ★A ZEROED ControlOutput IS HONEST HERE. These three states own the base and are not tracking a
// curve, so there is no dist_to_goal to report; the fields that describe navigation are absent
// because navigation is absent, which is exactly what the panel should convey. What must NOT be
// absent is the identity — which affordance this is — and that comes from last_target_info_.
// ★★★AND IT HAS TO REACH THE DISPLAY, NOT JUST THE MEMBER. This lambda recomputed
// affordance_view_ and stopped there. The only push to the panel is at the END of execute_plan,
// and every branch that uses this lambda RETURNS before reaching it — so the four states that OWN
// the base (escape, no-plan, lock-on, orient) were precisely the four the window could not see.
// What it showed instead was whatever the last full cycle had left in it: the previous Reach, or
// at startup the empty view that reads "no affordance yet". Recomputing a view and not delivering
// it is indistinguishable from not recomputing it, and worse, because the code reads as if it had
// been handled. The bearing overlay goes out here for the same reason.
```

```cpp
// PORT STEP 5: the HYBRID's chain drives a plain Place — drive_with_policy says so and the tracker path below runs
```

```cpp
// PORT STEP 4: a WAIT with the chain alone driving still watches its marks (a clear ends it)
```

```cpp
// The MPPI gets the room's TRUE boundary. It used to get a copy shrunk inward by clearance_m (0.5 m),
// which is a C-space margin: it silently deleted a half-metre band of real floor along every wall, on top
// of the footprint test that already keeps the body inside. The body's extent is applied where it belongs
// — in the obstacle terms, per pose, per bearing.
```

```cpp
// Curvature-limited speed. Only a continuous ROUTE carries a speed profile; a plan keeps the full
// envelope, and the ceiling is cleared rather than left stale from a previous mission.
// ★AND THE CLEARANCE CEILING, FOR EVERY DRIVEN CURVE (2026-10-09). See clearance_speed_limit: the
// plain tracker reads no field, the band does not touch the stretch the tracker is reading, and
// blockage detection replans only after 15 cycles of route inside 0.20 m — so until this nothing
// slowed the robot for an obstacle the LiDAR could already see. set_speed_limit keeps its 0.05 m/s
// floor on purpose: a robot held at exactly zero opens no stall window (asked = 0), so a blocked
// final approach would never be reported; at 0.05 the Wedge verdict fires in one window and the
// Reach standpoint is handed back.
```

```cpp
// ★ MOTION PREFERENCES (2026-12-11): the tracker never exceeds the speed the person's preference settles on — min(the existing
//   limit, v* = preferred_speed, slow_near's profile value here). Not a new gate: v* is the minimiser of the same cost the policy pays,
//   so the tracker and the policy agree. The turn-rate ceiling likewise; with no preference it is the configured MaxRotSpeed again.
```

```cpp
// ── PER-CYCLE PLAN/TRACK RECORD (plan_track.csv, 2026-10-09) ─────────────────────────────────────────────
// Instrumentation asked for after a live run where the robot drove 3.8 m AWAY from a held target on a 2 m
// plan and nothing recorded why: the plan's geometry and the robot's errors against it were not logged.
// Robot pose (room frame), target, plan length and ends, the robot's arc length along it (forward-only
// hint), cross-track (+ = robot LEFT of the curve) and heading error against the tangent, follower state,
// and the clearance speed ceiling (-1 = none).
```

```cpp
// LA1: at afford_room, within the place's own arrival distance (the same gate as the policy's, M6), the terminal facing is the
// place look's held gaze step (sync_room_look / room_look_for); nullopt = the Reach's own (no facing)
```

```cpp
// the chain's monitors: judge and log (port step 2); step 3: a plan-first verdict (or a cleared mark the route went around)
// re-plans on map + marks — the plan is dropped and the next cycle routes again. The base is NOT stopped: this cycle's
// command still follows the old curve, which the window judged safe up to the failing stretch beyond the tracker's reach.
// step 5 (hybrid): a hand-off verdict (the window fails within reach, tight but passable) or a stalled progress monitor asks
// for a policy EPISODE — the base holds this cycle and drive_with_policy's PLACE branch starts it next cycle.
```

```cpp
// One row per cycle while the robot is being DRIVEN — not only while a MISSION runs.
// ★It used to be gated on mission_.running(), which silently switched off cross_track, the safety
// gate, the bumper and path_kappa for every affordance and click target: the file simply stopped
// being written and kept the previous mission's contents, timestamped an hour earlier. Asked to
// diagnose a bad affordance trajectory, the log on disk described a different run entirely — the
// same absent-vs-stale confusion that band_diag.csv had, in the other direction.
// is_active() is the honest condition: there is a path being followed. It still keeps an idle agent
// from writing forever, which is all the mission gate was for.
```

```cpp
// Localisation sigma, so "is the pose noisy right now" is a MEASUREMENT and not an inference.
// It only lived in profile.csv, which is gated on a mission running, so during affordance
// driving — the mode being developed — it was invisible exactly when it was being blamed.
// ★One cycle old: apply_uncertainty_speed_limit runs later in this same function, so this is
// the previous cycle's read. The localiser publishes at ~5 Hz, so a 100 ms lag is well inside
// one update and cannot change any conclusion drawn from it.
```

```cpp
// track_s: the TRACKER's own arc length, route_length - dist_to_goal. DISTINCT from
// profile.csv's route_s_m (RouteFollower::progress()) — different projection, different window.
// Only this one drives the control law, and it had never been recorded, so every "projection
// jump" measured before now described the session's projection instead of the tracker's.
// ★Read from the tracker, not reconstructed. It used to be route_length - dist_to_goal, which is
// s only because PlainTracker happens to put s_remaining in dist_to_goal; in PD that field is a
// EUCLIDEAN norm, so the same CSV column meant two different things by mode.
```

```cpp
// (THE HARDEST-CYCLE SNAPSHOT lived here, and the reversal snapshot below it. Both requested a
// cycle dump for tools/mppi_bench to replay; both are gone with the sampler, 2026-09-09. Their
// trigger — "every rollout infeasible" — was itself a statement about rollouts, and there are
// none. ★The finding that outlives them: a snapshot taken on open floor proves nothing, because
// a term that is load-bearing near contact is inert two metres away. Any future capture must
// still select the cycle where the robot had the LEAST room, not a comfortable one.)

// ── CAPTURE A REVERSAL ITSELF ─────────────────────────────────────────────────────────────
// The reversal count is the loudest defect in this stack and three hypotheses for it have now
// been falsified by measuring PROXIES: route geometry (the optimiser removed 3 of 4 tight corners
// and the count did not move), sampling dither, and mode averaging (which predicts flips
// clustered at obstacles, while measurement shows them spread over 83% of the lap).
// ★THE SNAPSHOT THIS ONCE REQUESTED IS GONE (2026-09-09): it existed to replay the flipping
// cycle under several RNG seeds and ask whether the flip was sampling noise, and both the seeds
// and the sampler are removed. The SIGN TRACKING stays — it is what rot_reversals counts, and
// that metric is how this change and the hold removal both get scored.
// ★Same deadband as TrajectoryStats::rot_reversals (0.05 rad/s) — a different one would count a
// different thing.
```

```cpp
// Subtract the body's reach TOWARD THE OBSTACLE, not its worst-case disc. Using the
// circumscribed radius (0.325 m) where the true reach at that bearing may be 0.230 m understates
// the gap by up to 9.5 cm — which is the same disc-for-footprint substitution this controller was
// rewritten to remove, reintroduced in the measurement instead of the model. It made every
// recorded run report 1-5 cm of clearance and fail the safety constraint.
```

```cpp
// ★tightest_cycle_clearance_ is still TRACKED (it is the run's closest approach, and the mission
// stats read it) but no longer REQUESTS a snapshot — see the note at the reversal capture.
// It measures the gap between the BODY and the nearest obstacle right now, deliberately not
// min_esdf: that was a minimum over a whole predicted horizon, so it named the cycle whose
// PREDICTION dipped lowest rather than the cycle where the robot was actually in trouble.
```

```cpp
// (a) Nearest RAW lidar return (room frame, same band-filtered buffer the viewer draws). Ignore
//     hits closer than kSelfR to skip the robot's own body returns — these extend to ~0.35 m
//     (observed: the column pinned at 0.15/0.33), so 0.40 clears them and reveals the real
//     approaching object in the 0.40–0.80 m window (contact is inside the footprint anyway).
```

```cpp
// ── NEAR-BODY CENSUS ──────────────────────────────────────────────────────────────────────────
// Everything above measures distance from the robot's ORIGIN in PLAN VIEW, which cannot answer the
// question that matters: is a surviving return actually ON the robot? A downward sensor puts floor
// returns at plan-view radius ~0 (measured: min_lidar_all median 0.0012 m on every cycle) and those
// are perfectly legitimate. What is NOT legitimate is a return inside the body's own silhouette AT
// BODY HEIGHT — that is a self-hit the mesh filter failed to remove, and until now nothing recorded
// it, so three separate diagnoses tonight were argued from a 2-D proxy instead of measured.
// Signed clearance to the body SURFACE, using the same support function the collision test uses:
// negative ⇒ the return is inside the footprint column.
```

```cpp
// ── THE ROBOT IS NOT A COLUMN ────────────────────────────────────────────────────────────────
// RobotFootprint is the 2-D PROJECTION, so it reports 0.31 m at every height. The real silhouette
// varies by a factor of 2.4: 0.311 at the base, 0.150 at the waist, 0.255 at the shoulder. A return
// beside the waist at 0.25 m is INSIDE the projection and 10 cm CLEAR of the body — and counting it
// as a self-hit is what sent me chasing a filter bug that was not there.
// Max radius per 0.1 m band, measured from shadow.obj recentred by +0.0534 m (the same mesh and the
// same placement the driver's self-filter uses). ★If that mesh changes this table must be regenerated
// — which is precisely why the real fix is a height-banded footprint derived from the mesh at load
// time rather than a copy living here. This is a DIAGNOSTIC, and it is labelled as one.
```

```cpp
// PORT STEP 5: the tracker stopped short of the standpoint — the policy finishes the approach (the target itself)
```

```cpp
// ── THE CARROT GUARD WAS REMOVED, AND WHY IT SHOULD NOT COME BACK AS A GATE ──────────────────
// The observation behind it is real: clip_carrot_to_reachable can pull the carrot onto the robot,
// and the bearing to a 4 cm carrot is pose noise, which is what saturates the rotation and walks
// the robot 0.73 m off the corridor. The RESPONSE was wrong three times over, live, in one hour:
//   · `d < 3 sigma, floor 0.08 m` — sigma read invalid on this path, so only the floor survived
//     and it fired 7 times a second, stopping the robot outright ("not working now");
//   · `d > 0` added to exclude the never-computed carrot — still 3.3 times a second;
//   · with sigma valid at 0.072 m, 3 sigma = 0.217 m while carrots legitimately sit at 0.13 m,
//     so the gate condemns ordinary driving.
// ★THE LESSON IS THE HOUSE RULE, RELEARNED THE EXPENSIVE WAY: this is a continuous quantity and a
// hard cutoff on it is a threshold wearing a derivation. The AI-aligned form is a PRECISION — the
// disagreement between what the localiser says the robot moved and what its own motion predicts is
// itself a standard deviation, and it belongs in the pose uncertainty the speed limiter already
// consumes continuously. Inflate that, and a robot whose pose is in doubt slows and stops on the
// mechanism that already exists, with nothing new to tune. Until that is built, the tracker keeps
// its own behaviour: better an excursion that is measured than a gate that stops the robot.
```

```cpp
// ★ Task 14 fix round 1, item 3: the SAME live-returns net on the tracker's command path — the approach to a door's
//   standpoint, and any drive after a Fix-E room switch that has lost its anchor, run through here (step_anchor_cross
//   covers the anchored cross and the anchored clearing). Unfloored, like the cross; the tracker's own field, gate and
//   floor are untouched. ⚠ side: the robot-frame convention (+x right) the anchor servo uses; Shadow commands none.
```

```cpp
// try104: the tracker's in-place turn refused by a wall its sweep reaches gets its ROOM first (the arc that backs
// away from the blockers while turning — rc::lidar_guard_command, the anchor servo's try101 answer on the live
// returns), then the caps. Before, the caps held it, the backoff turned it back, the tracker asked again: a limit
// cycle against the wall.
```

```cpp
// When the net holds the tracker's WHOLE command (nothing left to send) the judge opens no window — a robot commanded
// nothing predicts nothing, by design — so the hold was silent for ever (try79: the base motionless 300 s). Held for one
// judge window (stuck_confirm_ms, the judge's own length), or a window the judge called BLOCKED BY A REAL RETURN: the
// stretch is the POLICY's (owner 2026-11-16: the returns' back-off manoeuvre is gone; a held tracker hands off, as a
// wedge and a spin do).
```

```cpp
// ARRIVAL ROTATION: position reached, the controller is rotating IN PLACE to the target facing yaw
// (adv=side=0, goal_reached still false). This is a controller-owned maneuver that makes NO waypoint
// progress by design — turning around at a target. It must bypass the stuck/escape logic entirely,
// else it reads as a wedge and drops a recovery disc right at the target. Just issue the rotation.

// ★★THE ARRIVAL ROTATION IS NO LONGER EXEMPT FROM THE STALL DETECTOR — measured 2026-08-19.
// This used to call reset_stuck_state() every aligning cycle and return, so the detector was
// structurally blind for the whole of a manoeuvre that has no timeout of its own. Live: FIVE
// episodes in one 545 s run where the loop stopped reaching the MPPI stage for 19, 22, 39, 53
// and 54 seconds, each entered from healthy driving (adv ~0.6, track_s advancing) and each
// resuming with adv exactly 0.000, rot at the +-0.800 cap and track_s back at 0.00. From
// outside it is a robot that has stopped; from inside it was "turning around at a target",
// for the better part of a minute, with nothing able to contradict it.
// ★THE EXEMPTION WAS RIGHT ABOUT THE OLD QUESTION AND WRONG ABOUT THE NEW ONE. Its reason —
// "makes NO waypoint progress by design, so it reads as a wedge" — is entirely true of the
// TRANSLATION test, which is why the ask passed here is zero: a turn in place must never be
// called a wedge. But Spinning asks the other question, the one that IS meaningful during a
// rotation: you were told to sweep this much heading, did you end up anywhere new? A
// converging arrival rotation nets what it sweeps and stays silent. One that sweeps radians
// and nets nothing is not turning around at a target, it is stuck at one, and it needs exactly
// what a wedge needs — something to change the pose and force a replan.
// ★NO TIMEOUT, DELIBERATELY. A bound on the manoeuvre would be a threshold standing in for
// this question, and it would have to be loose enough for the slowest legitimate turn, which
// is most of the 19 s. The convergence test needs no such number.
// PORT STEP 5: in the hybrid a spin that nets nothing is the policy's stretch, not the escape reflex's
```

```cpp
// PORT STEP 5: in the hybrid a wedge is the policy's stretch (its Release), not the escape reflex's
```

```cpp
// MPPI produced no usable motion this cycle but we are not yet confirmed-wedged: hold the base.
// ★★REVERTED 2026-08-19, SAME DAY, ON A LIVE STALL. Plan §1.2 removed the `path_controller.stop()`
// here, on the argument that a single quiet cycle should not destroy a whole traversal — which is
// true, and is still one of the three churn mechanisms. But the safety argument attached to it was
// WRONG, and this is the exact hole:
//   this branch fires when adv AND rot are BOTH ~0, and StallJudge opens no window in that case by
//   design — `not (asked_mps > 0 or |commanded_rot| > 0)` resets it and returns (stall_judge.h).
//   A robot commanded EXACTLY NOTHING is invisible to the stall detector, deliberately: nothing is
//   predicted, so nothing can be contradicted. So neither the wedge nor Spinning can fire here, and
//   the commit message claiming Spinning covers it was simply mistaken. Removing stop() removed the
//   ONLY thing that broke a zero-command state, and `epistemic_gain` leaving the identity test
//   (same commit) removed the accidental second rescue — a per-cycle replan.
// The user reports the robot stalled with zero velocities commanded on the first run with this
// build, on a controller that had run for weeks. Restored to the known-good behaviour.
// ★The churn this re-introduces is real and still wants fixing — but it wants a BOUNDED version
// (retire the plan after N consecutive quiet cycles, not after one), designed and benched offline,
// not a valve removed live. Do not re-remove this line without that.
```

### `ControllerSession::count_dwell_mask_hits`

```cpp
// ★ A FRONT-CAMERA LOOK, COUNTED BY THE PRODUCER (2026-11-11, owner; objects session): when the contract asks for
//   `chair_front_seen`, the chair agent stamps `chair_front_seen_frame` = the mask frame of its last ZED win. Each DISTINCT
//   advance is one separate front look at THIS chair — no reliance on which of the two of us saw frame N first. The old
//   pacing below judged every front-camera frame by `chair_detection_alive`, which the 360° panorama keeps alive and which
//   latches for 40 cycles: chat_e2e8 counted 53 "looks" with the chair behind the robot.
```

```cpp
// PACED BY THE PRODUCER'S FRAME COUNTER, JUDGED BY THE CONTRACT'S OWN PREDICATE.
// The counter supplies the rhythm — one look per published camera frame, so the number means
// "separate looks that confirmed it" and not "control cycles that ran while one frame sat there"
// (at 20 Hz against a ~15 Hz producer the second reaches 5 off a single sighting).
// The predicate supplies the verdict, and it is the producer's, not ours: `<class>_detection_alive`
// on the object's own node, the same clause the servo used to declare the look successful. The
// previous version matched YOLO class labels against the graph node NAME, which is unsatisfiable by
// construction whenever the object is not named after a COCO class — so the robot stood waiting for
// a confirmation that could not arrive while the mask it wanted was plainly on screen.
// The FRONT camera's mask node (discovered via the rgbd cameras, never by name): its counter is the
// "one look per published camera frame" rhythm; the panorama's frames are not looks at the target.
```

### `ControllerSession::update_overlay_extrapolation`

```cpp
// The room←robot value updates coarser than the lidar, so the cloud's anchor pose is as old as
// the time since that value last changed. Reported, not acted on.
// ★THIS IS NOT THE AGE OF THE POSE, AND IT USED TO BE CALLED THAT. last_pose_change_ms_ is stamped
// whenever the pose VALUE moves by more than an epsilon, so this measures how long the estimate has
// sat effectively still -- which reads LARGE precisely when the robot is barely moving, i.e. when
// the pose is freshest. The latency it was mistaken for is a different quantity entirely: the
// newest RT block carries the LIDAR CAPTURE time, so pose latency is (now - that stamp), and on
// 2026-09-10 the two read 150 ms and 68 ms on the same robot at the same moment.
// ⚠The misreading already happened: HANDOFF_delay_and_feedforward.md quoted this column as "age of
// the pose the tracker used" and drew 49/102/400 ms from it. Renamed so the next reader cannot
// repeat it. For real latency use gap_ms (t_ms - lidar_ts) or common/tools/pose_lag_anatomy.py.
```

```cpp
// ── DID THE REGISTRATION QUERY COME FROM AN INSTANT NOBODY MEASURED? ──
// rt_outcome = what the RT query for THIS scan actually did:
//   0 Exact  1 Interpolated  2 Extrapolated  3 Clamped  4 Stale
//   Until RT_API reported it there was no way to ask — a clamped query
//   and a healthy one return the same shape of matrix, and the difference
//   only surfaces downstream as a bulk omega*dt rotation that appears
//   when the robot turns and vanishes at rest, which has been chased as
//   a sensor fault, a calibration error and a localiser problem in turn.
//   ★EXPECT 4 (Stale) ON THIS ROBOT AND DO NOT READ IT AS A FAULT. The
//   chain reports its WORST edge, and room<-robot crosses root->Shadow,
//   which robot_concept writes once at bootstrap and never again. 3
//   (Clamped) is the one that means something: a LIVE ring that failed
//   to bracket the query. This column was a boolean for one build and
//   read 1 on 139/139 rows, which is what a collapsed distinction looks
//   like from the outside.
// rt_gap_ms = how far outside the ring it fell, signed (+ past the newest
//   block). ★NON-ZERO WITH rt_clamped=0 IS THE HEALTHY CASE: it means the
//   query was outside the ring and the twist walked it back onto the scan
//   instant, which is rt_fix_dt_ms. rt_clamped=1 means it could not — no
//   twist on the edge, or further out than the ring's own span, so the
//   pose is stale by rt_gap_ms and the cloud is registered against it.
```

```cpp
// ★ NOT std::to_string for floats: it formats through the C locale, which is
// es_ES on this machine, so it emits a decimal COMMA — the field splits in two,
// the row grows past the header and every parse downstream is silently wrong
// (hit exactly that on 2026-08-04). Stream insertion uses the ofstream's own
// locale, same as every other float column in this row.

// rt_clamped,rt_gap_ms — position must match the header exactly. ★THE FIRST ATTEMPT AT
// THIS PUT THEM AFTER twist_pred_err_deg IN THE HEADER AND BEFORE twist_pred_dt_ms IN THE
// ROW, which shifted every later column by two and made twist_pred_err_m read 1.8e6 m. A
// shifted column does not look absent, it looks like data — the exact failure this file
// warns about for decimal commas two lines up. Header and row are edited together.

// extrap_check_* — appended at the END of header and row, edited together, for the reason
// spelled out above: the one time these were inserted mid-row the shift made a column read
// 1.8e6 m. Empty when nothing settled this cycle.
```

### `ControllerSession::step_orient`

```cpp
// ★ Task 8 ruling 2 — ONE YAW CONVENTION: the contract's target yaw is the FORWARD heading (goal_adapter.h
//   facing_yaw_to_theta cites the writers); everything below compares it with the controller's body angle theta, so it
//   is converted once, here. (Before, it was compared with theta directly — a quarter turn off for every writer that
//   fills a forward heading; afford_calib, the only writer that filled a body angle, now publishes the heading too.)
```

```cpp
// ★WHAT COMPLETES AN ORIENT DEPENDS ON WHETHER IT ASKED FOR ANYTHING BEYOND THE ROTATION.
// With a predicate — a glance, "turn that way until the detector fires" — the predicate is the
// completion and the rotation merely serves it; that is the only Orient anyone has authored so far
// and its behaviour is unchanged.
// With NO predicate the rotation IS the affordance, and the completion is arriving at the bearing.
// ★This is a fix, not a new mode: evaluate_goal on an empty clause list returns true, so before
// this an empty-predicate Orient satisfied its goal on the FIRST cycle, standing still, and
// reported LOOKED without having turned. A producer sequencing turns off those completions would
// have counted a whole pivot in half a second and believed the odometry closed perfectly.
```

### `ControllerSession::finalize_reached`

```cpp
// ★★★WHO COMPLETED IT, AND FROM HOW FAR. Six callers reach here; three are outside the arrival
// branch. The starvation returns because something completes an affordance the robot never drove
// to, which then makes the (correct) just-completed suppression block the very cell it should
// take: 78% of cycles rejected, 92 s with no base command. This names the caller and the distance.
```

```cpp
// A door-passage step chains straight into the next one: nothing is being acquired by a mask, and the dwell
// was 3 s of standing in front of (or inside) a doorway per step (live try16).
// warm17: a 3 s mask dwell after every close
```

```cpp
// ★ WHAT ACTUALLY HAPPENED, not "we got here". last_look_succeeded_ is the contract's own
// verdict — the completion predicate held for stable_n cycles — and it is already what decides
// whether the dwell is worth arming just above. Arriving at the standpoint is not the same as
// observing anything: a contract that ran to timeout arrives too, and used to be reported to
// the producer identically to one that succeeded.
// ★ ASK WHETHER THERE WAS A PREDICATE TO FAIL. last_look_succeeded_ is set ONLY by the servo
// lock-on and orient paths; a Reach contract never touches it, so it is false on every
// successful Reach arrival. Room affordances are policy=Reach with an EMPTY goal — arriving IS
// the completion, `evaluate_goal` returns true trivially for an empty clause set — and reading
// the look flag for them reported `timeout` for four consecutive arrivals, one of them logged
// at d=0.23 m. A contract with no predicate cannot fail one.
// ★AN ORIENT ALWAYS HAS A PREDICATE: THE BEARING. The empty-goal exemption above is right for a
// Reach -- arriving IS the completion and there is nothing that could have failed. An Orient
// with no goal clause is NOT that case: step_orient evaluates `aligned` as its predicate and
// writes last_look_succeeded_ from it, so it can and does fail -- it can run out of patience
// short of the bearing. Falling into `not had_predicate` reported those as `satisfied`, which
// is the one thing the producer must not be told: the calibration pivot advances its sequence
// on that word, and a step that never turned would be logged as a step that did.
```

### `ControllerSession::skip_current_affordance`

```cpp
// Same teardown a finished affordance gets — including mark_reached, which is what stops the
// selector handing the identical affordance straight back — but WITHOUT the dwell: a skip means
// "there is nothing here worth looking at", so holding still to look at it would invert the intent.
// ★AND SAY WHAT IT WAS. Without an explicit outcome this falls through to the predicate reading,
// which for an affordance whose predicate never ran reports whatever the LAST one left behind.
// `afford_calib` is one node reused for every step of its pivot, so resolve_target_contract's
// reset (keyed on node id) does not fire between steps: a skipped step would have inherited the
// previous step's `true` and been reported SATISFIED, advancing a twelve-step sequence by a step
// that never happened. Abandoned is the word for this and it already exists — "an operator or a
// higher-priority interrupt ended it".
```

### `ControllerSession::reset_stuck_state`

```cpp
// Task 14 fix round 4: a held window starts again with the stuck clock
```

### `ControllerSession::detect_stuck`

```cpp
// ── THE WINDOW IS OPENED BY THE ASK, AND THE VERDICT NAMES THE CAUSE ─────────────────────────
// Both halves used to be one number and one branch, taken AFTER the pose-covariance limiter had
// already scaled the command down — so the harder the limiter held the robot, the smaller the bar it
// had to clear, and a robot frozen at 0.011 m/s was certified healthy every window. See stall_judge.h
// for the measurement and for why "just use the pre-throttle ask" is not on its own a fix.
// The wedge is EVIDENCE (stall_judge.h, owner ruling 2026-12-14): the free base is the policy's own base model, the
// pose stream's relative noise its fitted OU variogram, the execution scatter the chain monitor's slip. No new knob.
```

```cpp
// Task 14 fix round 1, item 2 (c): did the live returns hold the command at any cycle of this window?
// ★ BLOCKED BY A REAL RETURN (fix round 1, item 2 c). The net capped the command because a measured return is on the
//   body's path: the robot is standing still in front of a real obstacle, exactly as told. That is neither a wedge (the
//   base did what it was commanded) nor our own limiter starving it — it is the world, seen. Reported under its own
//   name, no escape (the escape budget is for a body the model cannot explain), and kept out of the throttle totals.
// ★ Fix round 4 (try79): a Spinning verdict in a held window is the same thing — the net refused the turn — and it
//   used to fall through to an escape. Both now hand the base to the returns' backoff (returns_block_pending_), which
//   opens clearance from the very returns that hold it; the escape budget is not spent.
```

```cpp
// ── SPINNING: IT OBEYS EVERY ORDER, SWEEPS RADIANS, AND ARRIVES NOWHERE ──────────────────────
// ★MEASURED, and the reason this branch exists rather than the verdict merely being defined:
// without it a Spinning report FELL THROUGH to the throttle-stall block below and was written to
// stall_events.csv as `throttle_stall` — which by design never escapes, so nothing recovered it.
// Run 2026-08-19 09:05: 9 of the 12 logged "throttle_stall" events were this verdict wearing the
// wrong label (all of them at (-0.31,-2.38) over 20.3 s, every one with asked_m = 0 and
// delivered = 1 — a translation stall that asked for no translation is a contradiction on its
// face). They also inflated `stall_throttled_s_` to 18.5 s, of which ~14 s never happened.
// The robot sat there for 74 s of a 144 s run, commanded rotation at its cap on 80% of cycles,
// sweeping 3-6 rad per 6 s window and netting 0.07-0.87 of it (2-29%).
// It is a LIVELOCK, not an obstruction — but the response a wedge gets is the one it needs: change
// the pose and force a replan. And on an affordance the escape is already capped
// (kMaxEscapesPerAffordance = 3, see begin_escape), after which the standpoint is given up and the
// selector moves on — which is the correct end for a place the body cannot turn in.
// ★Task 9, fix C: the anchor servo's own ROTATION-DOMINANT command (its heading loop, or its way out of a jamb
//  deadlock) sweeping radians without netting them is the servo working against the doorway, not a body wedged in
//  it: reversing and dropping an obstacle there throws the crossing away (try66 leg 2: three such escapes, then
//  Unreachable). Reported; the servo keeps the base. Bounded by its caller (the cross contract's timeout).
```

```cpp
// ★A REACH APPROACH THAT ENDS IN THIS VERDICT IS AS BLOCKED AS A WEDGE. The judge tests Spinning
// BEFORE Wedge, so a robot pushing straight into furniture with any rotation in its command
// (live 19:06:36: cmd_adv 0.33, cmd_rot -0.47, v 0.00 for 3.5 s) is labelled "spinning" — and
// the hand-back added to the Wedge branch today never ran. Same response here.
```

### `ControllerSession::log_stall_event`

```cpp
// ★asked_rot/achieved_rot are what makes a `spin` row READABLE. Without them a spin logs as
// asked_m = 0, achieved_m ~ 0, delivered = 1 — numbers that carry no evidence at all, which is
// how 9 of these hid inside the throttle-stall rows of the 2026-08-19 run.
```

### `ControllerSession::reset_stuck_window`

```cpp
// Task 11 fix 3: the verdict belongs to the window it closed. Kept past a reset, a verdict from before (a wait cycle
// that was not judged, an escape, a new target) was read as this window's by the anchor spin bound.
```

### `ControllerSession::abort`

```cpp
// Task 8: the policy's goal, plan and evidence belong to the activity being aborted
```
