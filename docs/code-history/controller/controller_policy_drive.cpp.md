# Code History: `controller/src/controller_policy_drive.cpp`

Historical comments removed from `controller/src/controller_policy_drive.cpp`, preserved verbatim under their enclosing function or member.

### File header

```cpp
// controller_policy_drive.cpp — Task 8 of the local-motion policy: ONE authority drives the base.
//
// With [Policy] Enabled, execute_plan hands every cycle to drive_with_policy BEFORE the old chain (escape, returns backoff,
// anchor servo + jamb guards + make-room, lock-on and orient motion, the band, the tracker's command path with its caps,
// the uncertainty limiter and the clearance ceiling); none of those run, so none of them can write the base. What stays is
// the PROTOCOL: which goal the task layer asks for, when an arrival / a crossing is complete (consume_goal_reached,
// cross_protocol — the same code the old chain uses), and Unreachable through the affordance protocol.
//
// The policy itself is rc::policy::Navigator (local_policy/navigator.h): the SAME API the Task-6 closed-loop harness
// (tests/test_policy_scenarios.cpp) drives — set_goal on a new goal, step() every cycle with the returns, the base limits,
// the pose uncertainty and the clock; it commits to plans, judges them, lays traps only on failed predictions and reports
// Unreachable. This file builds its input from the controller's world (conversions: local_policy/goal_adapter.h) and sends
// its (v, w).
// D4: rc::standpoint::place_unreachable
// C9: rollout_latency_s — the measured control period priced as latency
```

### `ControllerSession::contract_precondition`

```cpp
// ★ Task O fix round 1: the active contract's precondition probability (policy-drive helpers)
```

### `ControllerSession::policy_reset`

```cpp
// Task 3d fix round 2 (CRITICAL-2): the turn-sign belief and its EMERGENCY are about the BASE, not the activity — a reset (run by
// a hand-back, a new goal, a room-frame change) keeps them; only the operator clears them (operator_clear_turn_sign_fault)
// Task 3d fix round 1 (M-1): a reset clock has no previous tick
```

### `ControllerSession::policy_tick`

```cpp
// Task 3f r1 (I-1): the held doorway's jambs
// Task 3d: a hold that returns before the tick's own 2-s trim (the latched turn-sign EMERGENCY holds every tick) must not
// grow the send history without bound
// review fix 2.1: a hold — however short — is an INTERRUPTION of the committed plan
// ★ Task 3d fix round 2 (CRITICAL-2): the latched turn-sign EMERGENCY holds the base idle whatever the goal — no hand-back here
//   (it was handed back ONCE on entry), no field evaluated, so the no-route clock does not advance
// ★ C9 (spec 2026-11-02): the CONTROL PERIOD (measured per control cycle in sync_world_state — see below). It enters the rollouts below as part of the latency (the command
//   decided now stays in force one period beyond the data it was decided on), so a slower loop is more cautious THROUGH the
//   contact probability itself. That is the ONLY place the rate enters: the Policy.MinControlHz hold was RETIRED by the
//   owner 2026-12-17 (tourEDw_p2: 200-290 ms ticks in a kitchen corner fell below 10 Hz, the gate held the base on 650 ticks
//   over 1m55s, and the held robot could never leave the spot that made the loop slow — the gate fed itself).
// ★ MEASURED ON THE CONTROL LOOP, not between the policy's own ticks (2026-11-11, warm67 leg 3): during a door passage
//   the cycles alternate between the policy and the passage's waits / refused steps, those ~180 ms gaps between POLICY
//   ticks entered the period as if the loop were slow, read "5.6 Hz below the minimum 10 Hz", and the policy held the
//   robot pinned at the door frame while the loop ran at 19 Hz. The period is now measured once per control cycle in
//   sync_world_state (policy_period_s_), which is what the latency term also wants.
// ★ Live fix 2 — A ROOM-FRAME CHANGE (policy_tick_gate.h RoomFrameGuard): everything held is in the old frame — reset
//   it (goal, field, plan, evidence), and hold until a scan accepted after the change (registered in the new frame).
```

```cpp
// ★ review M6: ODOMETRY FRESHNESS — v_now / w_now and the unseen-contact evidence come from robot_current_*; older than
//   Controller.CommandFreshnessTauMs (the age past which the base itself treats a command as stale) they describe a
//   motion that is over: Blind, hold.
```

```cpp
// ★ review I5 → Task 3d (rtD1e leg 5): the odometry TURN SIGN is a BELIEF (goal_adapter.h TurnSignBelief), folded here — BEFORE
//   the Blind check, so a Blind policy keeps observing and Blind ENDS when the belief drops (folded after it, as it was, a
//   Blind tick never observed again: a second latch). TIME-ALIGNED (review fix 2.2): the odometry sample describes the base at
//   now - its age (wall now minus robot_current_speed_timestamp); the pose describes it at now - the pose age; the pose's
//   heading change AND displacement between its last two times are compared with the odometry INTEGRATED over that same
//   interval. The history restarts only on a real gap in ticks (PolicyTickGate::kMaxTickGapS) — never on a hold: a Blind hold
//   is itself a hold, and clearing on it would never collect the two samples that end it.
```

```cpp
// fix round 1 (review C-1/b): the POSE's own heading noise — room_concept's published heading std, the larger of the
// interval's two ends (it rises to 0.16-0.18 rad at a relocalisation, rtD1e). 0 = not published: only the odometry's
// relative sigma remains, and a yaw-only correction is then explained only through the translation residual (flagged)
// Blind is decided below, once the contact returns are assembled: the policy may PROBE (fix round 1, review C-1/c)
// ★ review C1: the pose is the CALLER's — the freshest it has (drive_with_policy: tracker_pose_ else the scan-aligned one;
//   a move order: read_robot_pose_latest this cycle). Never a member that only some paths refresh.
```

```cpp
// ★ Task 3f (b) (tour3A leg 1: the doorway goal line 2.4 m past the door lay beyond the newborn room's planner raster ⇒ the
//   field was +inf everywhere for 9 min). The field's grid covers the planner's extent ∪ the goal points ∪ the robot
//   (local_policy/field_extent.h); a cell OUTSIDE the planner's raster is UNSEEN — its distance to a known obstacle is the
//   raster's border value plus the way out (extended_distance: an UPPER bound on the clearance), its price the honest prior for unseen space: ln 2 nats per
//   planner cell the body covers (residual_risk.h's surprisal at a symmetric no-evidence prior, Jeffreys Beta(½,½)), not free and not a wall.
// (the base test is policy_free_fn — ONE definition, shared with the door route's shut-door vantage, C1 review M2)
// ★ F4: with a measured opening, its jambs' contact risk joins the density over the doorway's corridor — the SAME weight
//   turns its nats into metres, so F1's route surprisal reads it as nats too (a crossing at offset e adds R(e) nats:
//   ~0 on the centre line of a passable opening, so a passable door does not lean Unreachable; see doorway_corridor.h)
// ★ Task 3b: the door's LEAF (door_concept's hypotheses, room frame) is a known obstacle: with the hypothesis-dependent
//   excess of the soft residual cells it explains this cycle (sync_world_state), one mixture over its hypotheses prices the
//   body's centre at p (door_leaf.h door_leaf_density, on the bare inscribed radius free_fn uses). Every goal adds it: the
//   planner's prices this cycle are the share all hypotheses agree on.
// ★ D4: an object / look / Reach place the field cannot reach from the robot (inside furniture the producer does not know of)
//   is HANDED BACK to the producer exactly like the approach standpoint (Task 3c) — it re-sites — never driven at.
//   (a goal that only turns has no place to hand back: the field is asked where the robot already stands)
// ★ Live fix 2 ruling 4 — DIAGNOSTIC: a new goal whose field at the robot exceeds 10x the straight-line distance is
//   dumped (free mask summary, traps, residual density stats, goal points) to a file named in the log.
// Live fix 3: the density where it matters, and the straight line robot -> nearest goal point every 0.10 m
// (free flag, residual density, field) — enough to tell a disconnected free mask from a priced region
// ── WHO DREW IT (planner_attrib.h, 2026-12-14): tourDVw_p2's dump said "free 0, dist 0.18" along a one-cell row of
//    hard cells and nothing about which layer put them there. For the robot and every line sample: the nearest hard
//    planner cell within 1 m and every source that marks it; then a census of the hard cells within 1 m of the
//    robot or the line, by source. Same inputs and rules as the rasteriser (test_planner_attrib checks exactness).
// Live fix 2 ruling 2 (after set_goal, which clears it); empty = none
```

```cpp
// ★ review I1: an explicit INTERRUPTION (policy_interrupt(): Pause / Halt / a hold / the LiDAR-stall hold) is the same
//   event, and the Navigator's committed plan and pending prediction are dropped unjudged (Navigator::interrupt).
// (Task 3d: the turn-sign history is NOT cleared on a hold — see the belief's fold above)
// Live fix 2 ruling 3: the TRUE pose age (no clamp) — tourP3 had 30 % of rows >= 0.5 s, hidden by the old 0.5 s clamp
// C9: + the measured control period
// Task R
// ★ MOTION PREFERENCES (2026-12-11): speed / turn-rate / slow_near are costs in nats the policy adds to each candidate
// ★ Task 3d fix round 1 (c) — BLIND WHILE THE TURN SIGN IS IN DOUBT, AND AN EPISTEMIC WAY OUT. The goal is not driven
//   (the world may be mirrored); instead the policy turns in place at the base's smallest executable rate if the contact
//   model clears BOTH directions (local_policy.h sign_probe) — the turn's evidence settles the sign either way: a false Blind
//   ends, a true flip stays Blind. The probe alternates direction every horizon so the net rotation stays ~0. No safe probe:
//   held, and reported. Any of these interrupts the Navigator's plan (a hold).
// ★ (ruling + fix round 2) EMERGENCY ENTRY — the probe's own evidence has answered "flipped": one more probe buys nothing.
//   Stop, report ONCE, hand the active goal back ONCE (this tick's Unreachable), then the latch holds idle (top of the tick).
// the cheapest route's METRES (progress; Live fix 3)
// ★ F1: Unreachable is the trapped field's (st.unreachable) or the reachability belief's (st.hand_back: the place's log-odds
//   that no motion escapes exceeds log(route / (v_max dt)) — reachability_belief.h). A Stuck alone is a hold (below).
// F1 (I4): reported by the protocol even after the belief restarts
// Live fix 2: a sensing contradiction (returns inside the body) is a HOLD, not a stuck verdict — never a hand back.
// F1: a Stuck is a HOLD too — the next tick decides again; the hand back is the belief's (above)
// Task 3d: the field was built and read at the robot this tick
```

### `ControllerSession::drive_with_policy`

```cpp
// set again only by the PLACE branch below (port step 5)
// Task 3b: the leaf is held while the cross below holds it — and (Task 3f r1, I-1) after it, while the body is still within
// the doorway's reach (door_leaf.h body_within_door_zone): the goal after a passage must still route around the leaf and
// the jambs it just went past. Released once outside, or on a room-frame change (the held geometry is the old frame's).
// the cross's goal line lies 2 tol_xy BEYOND the standoff (review I3)
// review I3: real slack — the protocol's through (s >= standoff) is the ONE
// definition of arrival; decide() never reports Arrived for a Doorway
```

```cpp
// ── 0. A CONTINUOUS MISSION ROUTE (Task 8 ruling 1): its waypoints are successive Place goals for the Navigator
//       (goal_adapter.h route_goal_step) — the authored order (reversed with the run), laps as the mission counts them,
//       each repaired to the nearest feasible pose as build_route repairs them; the next one on Arrived; the final one
//       keeps the route's end heading if it has one. A waypoint the policy cannot reach (Stuck / Unreachable) is
//       skipped with a line, as the route builder defers one. The tour ends by the mission's own stop.
// F1: a Stuck is a hold; only the Unreachable verdict (trapped field or reachability belief) skips the waypoint
```

```cpp
// ★ Task 3b: the LEAF door_concept models (anchor frame, rigid with the anchor's pose) in the room frame — a known
//   obstacle in the field (policy_tick) and the explanation of its residual cells (sync_world_state, next cycle)
// ★ Task 3b (rtD1c leg 5: a 0.03-0.3-score gap locked on the open leaf set the goal line and the veto): the
//   measured gap enters through F4's risk mixture and the corridor union below, and the trap veto is that union's
//   (doorway_corridor.h disc_meets_doorway_risk_corridor — fix round 1, I-2: no mean of a bimodal mixture). The
//   goal line was the ANCHOR's always; since Task 3e it is the MAP line below (a low-score leaf gap still loses).
// ★ Task 3e (1) (rtD1h leg 5: an anchor aliased ~1.9 m / 70° off the door replaced a 0.99-score gap on the true
//   opening and pulled the robot back out of the doorway): the goal line is the MAP of two hypotheses — "the
//   anchor is the door" (its own P(not lost) × its lateral coverage) vs "the gap is the door" (its score × its
//   coverage) — a SELECTION, never their average (doorway_hypotheses.h says why the disagreement cannot choose).
//   Fix round 1: the anchor's block is AGED by the motion since its stamp (I-1: one missed block widens it, it is
//   never zeroed; r2: the motion actually made, and a parked / not-drivable block raises λ), and the choice is the MAP of a RECURSIVE belief (I-2: evidence accumulates per cycle under a
//   switching hazard — inertia without a hysteresis band). The risk mixture and the veto below carry BOTH (F4/3b).
// ⚑ D-B hook: the owner's P(lost)
// fix round 2 (c): aged by the motion ACTUALLY made since the block's stamp (the localiser's pose then vs now)
// ★ F4: the jambs in the route's risk. Each opening's along-wall / along-normal sigmas from its own pose, the
//   contact model's shared offset (sigma_rel_xy with the body-geometry sigma PolicyInput carries — the sigma the
//   policy's rollouts use), each jamb edge measured with the LiDAR's range sigma.
// ★ rtD1c leg 5: the [gap] detector locked onto the open LEAF (0.40-0.52 m, score 0.03-0.3, against an 0.87 m
//   door) and the corridor followed it. The ANCHOR's opening is the door; the gap measurement is a second
//   hypothesis weighted by its own score (doorway_corridor.h DoorwayRisk) — and the corridor is either one's.
// Task 3f r1 (I-1): held for the goals after this cross while the body is within the doorway's reach
// clean18 + leaf-guesses: remember the leaf as the room's passed leaf only once the crossing has switched
// into the new room (clearing), so an aborted cross attempt of an uncrossed door ahead never overwrites it.
// Live fix 2 ruling 2: the measured opening (at least the body's width) is evidence the body fits there — no
// trap may block it; the bare body's full width = its lateral support both sides
// a waiting cycle carries no evidence about which line is the door: the hazard alone, so the next drive cycle
// weighs only its own interval (Task 3e r1)
// the hold's precision (fix A), as orient / lock-on
// F1: a Stuck is a hold; the crossing is handed back only on the Unreachable verdict (trapped field / belief)
// ★ Task 3f (c): past the room switch a field BUILT and READ non-finite at the robot for the no-route clock's span
//   gives the clearing up (policy_tick_gate.h ClearingNoRoute) — the passage concludes by its room-switch rule
// ★ Live fix 4 ruling 4: waiting for an anchor never seen, FACING where it was published, for one plan duration
//   (2 holds) — nothing at this pose changes it: hand the cross back and let the passage reposition (approach).
```

```cpp
// ── 2a. A DOOR ROUTE (controller_door_passage.h ROUTE MODE): the planned curve's points as successive Place goals, exactly
//        as a mission tour's waypoints are (step 0) — fixed points on ONE planned route, never re-decided per cycle. The
//        last carries the leg's heading. Arrived at the last ⇒ the passage is told; an Unreachable verdict (F1: not a Stuck)
//        ⇒ the route failed, and the passage rebuilds it once.
//        ★ C1 (2026-11-02): the policy drives the WHOLE passage. Up to the vantage the route's points are the APPROACH
//        target; past it the goal is the cross (step 1, anchor_cross_), which drive_door_route raises only when the
//        protocol's cross precondition holds (P(open), the mouth seen through it, near side, within, facing). Until it
//        does, the base HOLDS at the vantage — a shut door never gets a through goal.
// ★ clean18: a route point whose field goes infinite under a map update held the robot for 13 minutes: F1 folds no evidence
//   at T = inf, and this branch returned before the no-route clock. "No route" is the same observation here as for every
//   other goal (policy_tick_gate.h ClearingNoRoute, kNoRouteReportMs reused), and it ends in the route's failure path.
// door-passable spec step 2: off-axis at the vantage ⇒ re-aim on the perceived opening (set by drive_door_route)
// final review I1: an axis point the body cannot reach is the route's failure, reported as the route branch does
```

```cpp
// review I4: gated on a TARGET (and, below, on the field), not on an A* route. ★ Task 13: the claimed affordance OR the manual
// goal (click / mission go_to) — select_target clears last_target_info_ for a manual one, so gating on it alone stopped every
// go_to with "the policy has no goal" (vlm_live1). Only the PLACE below reads the manual goal; lock-on / orient stay affordance-only.
```

```cpp
// Live fix 4 ruling 1: the orient goes to its standpoint first (a Place with yaw); its protocol (look / timeout)
// runs only once there — on the way, an incidental heading match is not the look
// ★ Task O: the standpoint is the PUBLISHED target (our repair had put it 0.02 m from the robot, 0.18 m short of the
//   offer), and "there" is the affordance's OWN precondition: the `*_reach_prob >=` clause of ITS contract against
//   the feedback node (fix round 1, I3 — no sibling lookup); no such clause or no measurement: the distance tolerance.
// ★ I4: the bound runs from the STEP'S ENTRY with the contract's own timeout (nothing else started a clock before the
//   robot was settled, so an unmet precondition hovered for ever); the same give-up the protocol's timeout reports
```

```cpp
// ★ Live fix 4 ruling 2: a CROSS whose anchor door_concept has not hung yet is WAITED for, still — never driven as a room
//   route to the far room's through-pose (tourP8: `back up v=-0.35` toward a target 6.8 m away for a cycle per claim).
//   door_concept hangs one on every cross claim (the cycle after it sees it); bounded by the cross contract's timeout.
// ★ Task O fix round 1 (I2): toward the PUBLISHED target (the repair is an admissible substitute only), and — when the active
//   contract states a precondition probability — completed by IT, not by arriving within tol_xy
// ★ fix round 2 (b): a Place that waits on the precondition probability is bounded from its entry by the contract's own timeout
// LA1: at afford_room, inside the place's own tol_xy (= the chain's goal_threshold, M6; so the goal's yaw does not move during the
// approach), the arrival takes the place look's held gaze step as its facing (controller_session.cpp room_look_for)
// ── PORT STEP 5: THE HYBRID. A plain Place is the CHAIN's (planner -> spline -> PLAIN tracker, with the monitors); the policy
//    drives here only an EPISODE the chain handed it, and while the chain has no route yet. A WAIT (step 4) holds and watches.
// ★ 2026-11-16 (hy2_warm1, aff_door_24_close: 247 mode flips): A HOLD AT THE STANDPOINT IS NOT A PLACE TO DRIVE TO. Once a
//   Reach whose goal is the world's to bring about has arrived, consume_goal_reached keeps the claim and waits there
//   (reach_wait_target_). The chain still held its fitted route, so every other cycle it took the base, its window test
//   failed at the standpoint, it handed off, the policy re-arrived, and the wait's protocol ran only on those cycles.
//   While the hold is in force the goal is the policy's, exactly as without the hybrid: it re-arrives every cycle and the
//   wait runs in consume_goal_reached. No chain route, no episode, no re-plan for a target that has been reached.
// review I4 / M4 + Task 3d: "no route" = the FIELD, BUILT and READ at the robot, is non-finite; a tick that evaluated no field
// (Blind / stale / frame wait / no map) neither starts nor advances the clock (policy_tick_gate.h advance_no_route_clock)
// UNREACHABLE: handed back through the protocol (a mouse target is dropped by the no-route clock). F1: a Stuck is a hold —
// the reachability belief's verdict, not a single Stuck tick, is what hands back
```
