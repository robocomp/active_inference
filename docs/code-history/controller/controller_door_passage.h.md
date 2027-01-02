# Code history: `controller/src/controller_door_passage.h`

Removed historical comments from `controller/src/controller_door_passage.h`, preserved verbatim by member or function.

## File header / includes

```cpp
 * controller_door_passage.h — DOOR PASSAGE: take the robot through one door by sequencing door_concept's three
 * pragmatic affordances (2026-10-11, plan room_concept/docs/superpowers/plans/2026-10-11-cross-door-into-adjacent-room.md).
 * CLOSE BEHIND (2026-10-18, user):
 * ★ ROUTE MODE ([DoorPassage] UseRoute, 2026-10-24, user: "we need a path that goes to a point in front of the door and then
 *   into the other room, so the robot can follow it instead of wandering" / "we have a planner for that"). The chain above
 *   lets the local policy re-decide every step's goal — live, the approach standpoint was handed back by a bed, re-sited
 *   sideways, and the robot drifted into the wrong arm of an L-shaped room.
 *     Cross     the route on through P_ap to P_post. P_post reached = the body is THROUGH (the controller's own
 *               measurement, on the perceived opening): it writes the crossing fact (`exit`, common/room_transition/
 *               exit_fact.h, spec Revision 3) ONCE
#include "controller_anchor_servo.h"   // rc::anchor_cross_end (Task 12 Fix E)
#include "chained_action.h"            // rc::chain::NextGoal (spec 2026-11-02 chained actions)
```

## `Step` / `look_available` / `start_close` / `set_next_goal`

```cpp
    // Look (Live fix 3): the epistemic look at a REMEMBERED door that is not in the graph (door_concept's
    // `aff_door_look_<door>`, door_look.h) — the passage's first step until the door is re-born.
    /// Live fix 3: is the epistemic look at a remembered-but-absent `door` on offer (or being executed)? Then a passage can
    /// start with it (start(..., look_first = true)) instead of failing "not in the graph".
    /// A mission's `close <door>` (2026-11-01, user: the PLAN triggers the close affordance, not the passage): the Close step
    /// alone — no approach, no cross.
    /// CLOSE ON THE WAY (spec 2026-11-02 chained actions, user decision 1): with `next` (the next step's first standpoint) the
    /// close is CHAINED — the passage claims nothing for the selector to drive to (`required` empty) and asks the session, through
    /// Out::chain_close, to publish the claim on the affordance WHILE the robot follows its route to `next`. door_concept serves
    /// the claim the moment its own precondition P(clear of the swing) holds; the step is judged by the door's state as always.
    /// Without `next`: the old close (drive to door_concept's standpoint, which faces the door just crossed).
    /// The mission's look-ahead of ONE step (spec 2026-11-02):
```

## `choose_look_or_step` / `note_robot` / `reposition` / `note_anchor` / `note_through_p`

```cpp
    /// ★Task E — THE PASSAGE'S CHOICE BETWEEN ITS GOAL-DIRECTED STEP AND AN EPISTEMIC LOOK, on ONE scale (nats, the selector's
    /// Task 12 Fix E — the session's word on the cross, each cycle before update(): is it being driven on an interaction
    /// anchor (engaged, not lost), and has the servo reached `through` (s ≥ AnchorCrossStandoffM)?
    /// Live fix 1 (review): the robot's position (room frame of the affordances; nullopt = unknown) and the arrival tolerance
    /// the approach completes with — the EVIDENCE for falling back to `approach` once at the door (see update()).
    /// Live fix 4 ruling 4: the session handed the cross back because the anchor stays unpublished from where the robot
    /// stands — go back to `approach` (door_concept's standpoint) to change the viewpoint.
    /// Task 3f r1 (M-1): the session's posterior P(through) while clearing ([Policy]; never set by the old chain). A clearing
    /// that ends without `through` and with this ≤ ½ may leave the body straddling the doorway: the passage does not close.
```

## `note_servo` / `note_drive_in_done` / `RouteLeg` / `next_eligible`

```cpp
    /// The doorway is driven on the anchor by the servo (CrossServo). Spec 2026-10-31 room-crossing v4: THROUGH — the
    /// crossing fact — is the body wholly past the opening (drive_door_route) whoever drives; the deep-entry variant that
    /// held THROUGH back until the body was at the cross target (e4c6067c) made room_concept map the next room as the old
    /// one's floor and is gone. Its reason (pingpong11 leg 4: 0.4 m in, a 179 deg relocaliser flip looking back through
    /// the door) is now met by the new room carrying the crossed door (room_concept note_passage_handover, every crossing).
    /// DRIVE-IN (spec 2026-10-31 room-crossing v4, step 3):
        std::optional<chain::NextGoal> next;               ///< the next step's first standpoint (spec 2026-11-02): the cross's end is chosen toward it
    /// Is the NEXT affordance of this leg's door eligible by door_concept's own measure (the approach leg's end, 2026-11-02)?
    /// Computed by update() for the leg it last published; a report for another leg's key is false -- a verdict is per installed
    /// route, never carried to the next door (warm32 leg 3).
```

## `update`

```cpp
        // ★ Live fix 3 — THE LOOK PRE-STEP (tourP7 leg 1: `cross door_2` with door_2 not in the graph, door_concept offering
        //   aff_door_look_door_2).
        // Jump to the latest step its producer is offering — EVEN WHILE THE CURRENT ONE IS BEING EXECUTED
        // (2026-10-12). ... Waiting for the current step's own, stricter completion added nothing but standing still — live try16: the
        // approach servo held the robot ~20 s while P(reach) crept 0.70→0.94, with `open` already on offer.
            // (live try20: a transient P(passable) on a SHUT door sent the robot to cross it, `open` was offered a moment later).
            // FROM APPROACH STRAIGHT TO CROSS when door_concept offers it. This used to be forbidden (2026-10-12) because
            // door_concept then rated a SHUT door passable from across the room (try20/21/26: P(passable)=1.00 at phi=0.44
            // rad, clear span 0.10 m). That belief was the defect, and it is fixed at its source (10-19: the leaf model
            // scores every return and explains the room's walls, so a shut door reads shut from either side). Keeping
            // the rule made an OPEN, passable door wait for the approach servo's own completion — try99 leg 2: cross on
            // offer at P(passable)=1.00, phi 1.57 rad, while the approach servo micro-searched until approach_timeout.
            // ★ R2:
                // ★ Live fix 4 ruling 3: ... (tourP8: cross -> open -> cross within 1 s).
                attempts_ = 0;   // ★ R3: a step change starts the new step clean — no attempt carried over to fail it
        // ★ Task 3e (5), rtD1h leg 5 — AN `open` WITHDRAWN BECAUSE ITS GOAL HOLDS IS SATISFIED. ... The passage had
        //   entered `open` from a satisfied approach and waited for that offer 7 min (until the mission timeout), with the door
        //   measured open (P(shut) 0.00, phi 1.57).
        // ★ Fix round 1 (I-3):
        // ★ M-4:
        // ★ F2 (D3 fix round 2, gold14): an `open` that is COMPLETED (Satisfied) and WITHDRAWN is a door already open — the passage
        //   sat on it for ~10 min waiting for it to come back.
        // Without this the passage waited for a withdrawn step for ever (live try21: `cross` taken on
        // a transient P(passable) of the SHUT door from across the room, then withdrawn — robot parked, door shut).
        // …but NOT once the robot has reached the door (2026-10-13, try36/37/40): a `cross` withdrawn for a few cycles by
        // a flickering P(passable) sent the robot back to `approach` while it stood AT the door, inside the band the
        // approach servo needs, and the servo gave up for ever. At the door the passage waits for `cross` instead.
        // ★ Live fix 1 (controller ruling, tourP1 leg 1, 2026-10-20): …EXCEPT back to `approach` itself. After `open` the
        //   local policy's release moved the robot 0.26 m back, out of the 2.0 m reach band: door_concept withheld `cross`
        //   (P(reach) 0.09) and kept offering `approach`, and the passage waited 9 min for a `cross` that could not appear.
        // ★ REVIEW (Live fix 1):
        // Not once `open` has succeeded in this passage: a re-offer of `open` after that is the flicker of a door we just
        // opened (try38: 223 open/cross alternations), not news that it shut.
        // ★ THE CROSSING ENDS WHEN THE ROBOT IS THROUGH (Task 12 Fix E, user 10-18: "keep going inside so it can localise in
        //   the room"). room_concept's crossing evidence moves the robot's RT to the new room with the body only ~0.3 m past
        //   the plane (try71: close-behind then "ended infeasible", and exploration wedged the robot beside the 97° leaf).
        // Task 3f r1 (M-8): ... A relocaliser jump into a third room (rtD1e: 4.4 m / 179° at a hand-over) is not the robot through this door.
            // Task 3f r1 (M-1):
                // ★ THE GOAL IS THE WORLD'S STATE, NOT THE CLAIM'S LABEL (warm30 leg 1: door_concept's actuator CLOSE was
                //   accepted and the door read shut, but the controller had ended the claim `unreachable` (cost-to-go infinite
                //   behind the closing leaf) and the step reported door_left_open).
                // ⚑ Task 9 fix round 1 — a FLAGGED decision level (controller ruling): kMaxCrossUnreachable Unreachable crosses
                //   per passage, then the passage reports failure.
        // ★Task E — a step that is not clearly the better policy yields to the door's epistemic look
```

## `door_reads_open` / `bound_offer_wait` / `update_route_cycle`

```cpp
    /// (a live owner, M-4) — and it does NOT offer `open` (its own MAP that the door is shut wins, try20).
    /// ★ A WAIT ON AN OFFER NOBODY MAKES IS BOUNDED — for EVERY step of the route, not only `open` (clean51: 28m36s on an `open`
    ///   nobody offered, bounded by c0e6d000; clean58, 2026-11-12: 26+ min at the vantage of the phantom door_3, "aff_door_3_cross
    ///   is not in the graph", the cross step waiting for a target door_concept never published, the approach withdrawn, nothing
    ///   eligible; owner: "the robot should do something if it is not allowed to cross").
        // ── THE CROSSING WAS WITHDRAWN (clean16):
            and (not servo_ or drive_in_done_))   // v4 step 3: and the servo has driven in as far as it will
        // ── A WITHDRAWN CROSS SENDS THE ROBOT BACK TO THE APPROACH (user 2026-10-31, pingpong15 leg 2): door_concept withdrew
        //    `cross` because the robot is not oriented to the door (P(reach) 0.15) and offers `approach`; holding the cross
        //    waited for ever.
        // ── THE PASSAGE FOLLOWS THE DOOR'S CURRENT STATE, NOT THE STEP HISTORY (warm37 leg 2, 2026-11-02): `open` was satisfied from a
        //    MEMORY of the door open, the door was in fact shut, and the cross held for 600 s at the vantage ("no mouth", P(open) 0.00)
        //    while nobody ever asked the door to open.
        // ── PUSHED AWAY AFTER THE APPROACH ENDED (2026-11-02):
            // ★ `open door` (stop after Open) ENDS when the door is open — with or without a cross target in the route (warm22
            //   leg 2: the route was built while the door was shut, so it had none; the open completed SATISFIED and the
            //   passage waited for ever on a withdrawn step, the selector idle).
            // ★ ON THE CROSS once the door is open — WITH OR WITHOUT a cross target yet (warm22 leg 2: the route was built while
            //   DOOR_2 was shut, so it had none; the passage stayed on `open`, whose offer never comes for an open door, and
            //   waited 600 s).
        if (through and exited_ and servo_ and not drive_in_done_)   // v4 step 3: past THROUGH, the servo drives in
            // ★ clean58: 26+ min here at the phantom door_3 — this wait is bounded after the cycle (bound_offer_wait)
```

## `list_doors` / `cross_pre` / `corridor` / member fields / `target_rooms` / `kMaxCrossUnreachable`

```cpp
    /// common/world_query/door_query.h (2026-10-12)
    /// ★ R2 (D3 fix round 1) — the cross's OWN `pre:` clauses
    /// ★ NOT FROM THE DOOR NODE: its pose is the LEAF's, and an open leaf
    /// has swung beside the doorway — a corridor aimed from it ran diagonally into the wall (live 2026-10-11: no route,
    /// 72k expansions).
    std::optional<Eigen::Vector2f> robot_;          // note_robot (Live fix 1 review)
    bool clearing_ = false;        // Task 12 Fix E: crossing on past the room switch, on the anchor
    double p_through_ = -1.0;      // Task 3f r1 (M-1): the session's P(through) while clearing; < 0 = not computed (old chain)
    std::string target_ignored_logged_;   // Task 3f r1 (M-8): the non-target room a switch was last ignored for (log once)
    // ★ Task 3f r1 (M-8): THE ROOMS THIS DOOR LEADS TO.
    static constexpr int kMaxCrossUnreachable = 3;   // ⚑ flagged decision level (Task 9 fix round 1)
```
