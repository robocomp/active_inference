# Code History: `controller/src/specificworker_mission.cpp`

Historical comments removed from `controller/src/specificworker_mission.cpp`, preserved verbatim under their enclosing function or member.

### File header

```cpp
// GROUNDED MISSIONS — the controller's side of language_agent/docs/mission_language_2026-10-13.md (2026-10-17).
//
// rc::mission::Interpreter (common/mission/mission_interpreter.h) runs the step tree; MissionHost maps each leaf to
// what the controller already does (§3.1):
//   cross / open   DoorPassage through the door (open: stop_after = Open)        done: passage Done
//   go_to pose     the manual target (Target mode), the same as a click           done: arrival · no route · cleared
//   explore room   Command mode with no door required: the selector is free       ended by the interpreter (until/budget)
//   wait           the base held, armed (Target mode, no target)                  ended by the interpreter (s/until/resume)
//   move           RelativeMotion ("turn <deg> move <m>")                          done: its Done / Failed
// A leaf fails on the FIRST failed completion of what it started (a passage step ending timeout/unreachable); the
// mission's `retry=N` is what tries again, so the number of attempts is the user's, not the passage's.
//
// Phase-1 limits, stated where they bite:
//   · go_to takes a pose in the CURRENT room; cross-room routes are Phase 1(c) (resolver). The pose's yaw is not
//     driven to yet (a manual target has no final facing).
//   · a passage ref resolves through the LIVE passage_<n> (ltsm passage_live.h), which exists only while the room
//     beyond is proto; otherwise it is refused (passage_unresolved).
//   · explored(room) is room_concept's `room_explored_p` on the room node (mission_explored.h, Task 5): absent =
//     never assessed = unknown, which never satisfies an `until`.
// Everything here runs on the control thread.
```

### `SpecificWorker::MissionHost::start_now`

```cpp
// `close <door>` (2026-11-01, user: the PLAN triggers door_concept's close affordance). A relation may resolve late —
// `close room_1` waits for ltsm's recall_room_1 under the face just crossed — and the robot HOLDS meanwhile (it is at
// the door it is about to close: exploring would walk it out of reach).
```

### `SpecificWorker::MissionHost::explore_while_waiting`

```cpp
// A relation that resolves to no door yet (`cross new` before the door is seen) must not stand still: a door is only born
// from a view of it (recog_try29 leg 4: the explore step was already satisfied, the hold stood the robot still for 360 s and
// DOOR_2 was never seen). Explore the room until the door passage takes over (start_door_passage closes the explore).
```

### `SpecificWorker::MissionHost::poll`

```cpp
// ── CD2: A DOOR STEP OF A LEG WITH NO ELIGIBLE ACTION FOR LONGER THAN WAITING IS WORTH ⇒ FAIL IT (stall_giveup.h) ──
// The controller alone knows it has nothing to do but wait for the world. Only the cross/open/close steps of `leg`
// missions (the fitted domain); the clock must already be on THIS step (it learns a new step one pass late).
// The stake is the CALLER's: Mission::replan_s (absent = it does not replan ⇒ G = 0, stake = the leg's V).
// N7: say where the stake came from
```

```cpp
// `cross new` / `cross <room>` name a RELATION, not a node: if the door it resolved to leaves the graph before the
// crossing (door_concept removed it for absence — recog_try26 leg 3: phantom door_12 removed, the passage then waited
// 600 s for a door that no longer existed), drop the passage and resolve the relation again.
// only while still on the NEAR side: once the passage drives THROUGH, door_concept re-makes the door on the far
// side — possibly before room_concept switches the room (recog_try31 leg 2), so the room is no witness
```

```cpp
// a FAILED passage ends Done too (finish()): it is a failure, not a success (Live fix 3: a ruled-out look)
// ★ LA1: THE ENTRY LOOK RUNS BEFORE THE CROSS IS SUCCEEDED (fix round 1). The leg's next step (the close behind) and the
//   next leg the tour issues on completion wait for it: a short in-place turn over what the crossing's driving did not
//   face (controller_session.cpp "LA1: THE ROOM LOOK"). It ends by itself (geometric completion, no progress, or a full
//   turn) or yields to anything that cancels its turn; either way the cross then completes as before.
// ★ A NEW ROOM IS SURVEYED BEFORE IT IS LEFT (user 2026-10-31: "until the room is established the robot must follow
//   the affordances drawn by the epistemic planner"). pingpong13 leg 1 stood 18 s in the provisional room_2 and
//   left it unpromoted; ltsm archived that half-seen layout and every re-entry relocalised against it. So a cross
//   that lands in a PROVISIONAL room ends only when room_concept promotes it; meanwhile the room is explored —
//   the selector free to take room_concept's epistemic affordances (afford_room), as `explore <room>`.
```

### `SpecificWorker::MissionHost::current_room`

```cpp
// ★ WHERE THE ROBOT PHYSICALLY IS, not the identity resolver's room (final review I1): right after a crossing ltsm's
//   `current` may still name the room just left while the robot stands in the new proto-room. `bind` latching the old
//   room would send a later `explore $next` back through the door. Same rule as the chat's report (room_resolve.h).
```

### `SpecificWorker::MissionHost::matches`

```cpp
// seen(what): `what` names a class (chair) or a node (chair_34). The interpreter turns "present now and not when
// the step started" into an appearance; here only who is there now (spec 2026-11-14 triggers-and-conditionals).
// people are nodes of type "person" (human_concept), their class is "person" (final review F4: seen(person) never fired)
```

### `SpecificWorker::MissionHost::interruptible`

```cpp
// A passage restarts at Approach (controller_door_passage.h start()): from the doorway that drives the robot back out
// and can write the exit fact twice. So a watch's reaction waits until the passage has ended or has not got past it.
// At Done (final review F1) a RESTART is refused: the interpreter tends watches before it polls the leaf, so a moving
// reaction would cancel a cross that has already succeeded and restart it from the far side; it runs after the next
// poll ends the leaf. A cancel WITHOUT a restart (a stop watch) goes through at Done (room re-review): the exit fact
// is written and there is nothing to undo, so "stop at a bottle" does not wait through a provisional-room survey.
// Known limitation: a moving continue reaction does wait through that survey.
```

### `SpecificWorker::resolve_door`

```cpp
// Live fix 3: a remembered door (door_concept offers aff_door_look_<door>) resolves — the passage starts with the look
```

### `SpecificWorker::set_explore_tour` / `explore_doors` / `explore_evidence`

```cpp
// ════ EXPLORATION TOUR (exploration_drive.h; spec docs/superpowers/specs/2026-11-05-exploration-tour-design.md) ════
```

```cpp
// ★ A DOOR IS CROSSED BY ITS PASSAGE, NOT BY ITS NAME (clean52, 2026-11-11): re-entering the bathroom left TWO live door nodes on
//   one opening — door_3 (restored by name from door_concept's identity table) and door_5 (the face made for the doorway just
//   crossed). ltsm matched door_5 to passage_1 (crossed) at 228 s, but the topology names ONE live door per passage (door_3), so
//   door_5 read uncrossed: the drive crossed DOOR_0 four times (88, 227, 551, 892 s) and the tour took 1078 s. Every live door
//   joined by a `match` edge to a live passage node the LTSM remembers as crossed is that crossed passage.
```

```cpp
// exploration_drive.h DoorEvidence: the door's DISCRETE belief — a failed door is retried only once this changes (clean58)
```

### `SpecificWorker::service_explore_tour`

```cpp
// A CROSSING WITHDRAWN (clean16, 2026-11-09): the room this cycle is the room the last crossing went into (same id) under the name of the
// room it came from: recognition concluded the robot never left. The door is failed there, the false room forgotten, and the drive
// goes on: nothing here waits for a room or a polygon.
```

```cpp
// while the old face still lives (final review I2)
// the in-flight door's node VANISHED before the crossing (explore_tour8: door_concept's existence removed door_3 under a
// misassociated mask; the passage then waited for ever for affordances of a node that no longer existed). A door that
// is gone cannot be crossed: retarget the passage to the live door now standing for the same passage, else end it as a
// failure so the drive decides again (a failed Return ends in a logged Stuck, never a loop).
// ... or when the door is still there but worth exactly nothing (P = 0: door_value 0). A door with 0 < P < 1 is NOT cancelled: the
// passage continues unless another door's door_value is strictly better (reconsider, below) — the one rule of choosing, continuing
// and holding. A phantom is ended by the model: door_concept's failed opens lower P until it deletes the node (the vanished
// branch: note_failed, node_id 0), after which Return / Done are reachable (test_exploration_drive: phantom decays and is deleted).
```

```cpp
// a door found AFTER a Return was decided supersedes it while the Return has not committed to its doorway (explore_tour11:
// room_3 promoted, the drive returned 0.2 s later, DOOR_0 born 2.6 s after that while the robot drove to the entry door)
// (the same rule for a door in flight: another door supersedes it only when its door_value is strictly greater)
```

```cpp
// the CROSSING is the room switch: explore_tour4 crossed into room_2 and the passage still ended `cross_unreachable`
// LA1: the look runs before the drive's next decision (below)
```

```cpp
// ★ LA1: THE ENTRY LOOK RUNS BEFORE THE DRIVE DECIDES (fix round 1). Right after a crossing, with no passage in flight: while
//   its in-place turn owns the base the drive takes no decision (no door choice, Return or hold changes); it ends by itself or
//   yields (anything that cancels its turn), and the drive decides on the next poll. The room's MaxRoomS clock keeps running.
// no decision until the face just come in by is known (explore_tour5: back in room_1 the drive decided in the cycle it entered
// and chose door_4, the mirror of the doorway just crossed — the twin edge's old face was gone and the LTSM not caught up).
// Bounded by the same flagged room limit: an entry never resolved stops holding the drive after MaxRoomS.
// a recognition proposal is being judged: this room may be about to become a remembered one (explore_tour6 decided a Return
// under the provisional name room_3 while ltsm proposed it was room_1) — no decision until the verdict
// Only while it is PENDING: ltsm keeps an accepted proposal node until the robot leaves the room (explore_tour7 held for
// 12 min after "ACCEPTED: room_4 adopted as r2_room_2"); room_concept writes state accepted | rejected (room_proposal.h).
// ... and BEFORE there is a proposal (clean13): back in R1, still the provisional room_5, the drive decided a Return 1 s before ltsm proposed room_1, and the
// robot left R1 for the bedroom while the graph said R1. While recognition's best explanation of this room is a remembered room, the room's identity is
// open: no decision. A room recognition says is new is not held. Bounded by the same flagged room limit.
// the operator's and missions' orders come first (final review I1): no decision while either holds the base
```

```cpp
// ★ AFTER A FAILED PASSAGE, SAY WHAT THE ROBOT DOES NEXT (clean58: owner "we cannot leave the robot stuck as a dumbfounded staring at
//   a phantom door"). A decision with a door is logged below; no decision means the drive is holding its leave for an open question
//   (a door coming, an undecided candidate, a remembered door unseen) — the base is with the affordances meanwhile: afford_room and
//   door_concept's looks (aff_door_look_place_<key>) compete, so the robot keeps exploring the room.
// STUCK is a state the drive waits out, not an end (clean58): logged once per room, the drive stays on, the base stays with the
// affordances (the room's exploration and door looks), and new evidence about the failed way back lifts it (DoorEvidence).
// a door name goes stale when its room is left and re-entered (final review C1): the passage's live door now
```
