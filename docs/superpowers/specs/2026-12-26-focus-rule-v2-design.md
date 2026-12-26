# Focus rule v2: the controller's clearance radius and the plan's next step (design, 2026-12-26)

Status: owner 12-26 proposed "the closest one within a radius or the next one in the list of objects to be reached in the plan",
then chose "go with the controller-margin radius". Not yet approved. Worktree view-information. Amends §3 of
`2026-12-26-focus-selection-design.md` (stage 1). Stage 1's §5 (publishing the focus, the committed publisher) stays later work.

## 1. Why the stage-1 rule changes

Measured on tourER (`results/2026-12-26-tourER-focus.txt`, rescore `…-focus-rescore.txt`):
- the path slot held the argmax of the contact probability r_k even when every r_k was 0, which was half the cycles; the choice
  there was a tie-break (F1 0.10, 9.7 switches/min, median hold 0.43 s);
- "empty when r = 0" fixes the noise (3.2 switches/min, median hold 8.8 s, 0.51 right on mapped objects) but answers the wrong
  question: r_k is "could the body touch it", ~0 at 0.4 m clearance, so the slot is empty while the robot drives 0.3–0.75 m past
  the bed in ~560 cycles;
- the target slot held only the final approach object. The door each leg crossed was never a candidate.

## 2. The rule

**Path slot: the nearest object inside the planner's clearance radius.**
- The radius is `Planner.ClearancePref` (0.9 m in the tour config, `grid_planner.h:89`): the distance from the robot's CENTRE below
  which the A* cost starts charging for an obstacle. Inside it, where the object is changes the route the robot plans; outside it
  the planner is indifferent. That is the radius at which an object's accuracy can change how the robot drives. It is an
  existing value, not a new one, and it is not tuned to tourER.
- For each object k and each swept pose on [s, s + L] (L = `Controller.BlockageLookahead`, as in stage 1):
  q_k(pose) = p_k · N(0, pos_cov_k)-mass of Z ⊕ (−O_k), with Z the disc of radius ClearancePref at the pose's centre.
  This is stage 1's exact formula with the robot body replaced by that disc: the probability that the object lies within the
  planner's radius of the robot at that pose.
- Object k is **in the zone** if q_k(pose) > ½ at some swept pose: more likely inside than outside. ½ is the same decision rule as
  the owner's 12-19 ruling for deletion (delete at p < ½), not a fitted cut. Flagged here as the one decision level in the rule.
- **Closest = the first one the robot reaches.** Among the objects in the zone, the slot holds the one with the smallest arc
  length s_enter at which q_k first exceeds ½. The slot changes when the robot passes an object or a nearer one enters the
  zone, not when two distances swap by a centimetre. (The other reading, smallest clearance anywhere in the window, was weighed:
  it lets an object 1.4 m ahead take the slot from one the robot is passing now.) Exact ties at s_enter: larger q_k, then lower
  node id.
- No object in the zone → the slot is **empty**.
- Doors are objects like any other here: a door frame the robot passes within the radius holds the path slot.

**Plan slot (was "target slot"): the target of the current mission step.**
- approach X → X; open / cross / close door D → the door node the passage drives to (the node behind `aff_<D>_approach`, the one
  `[door-passage]` resolves); explore, a panel waypoint, or no mission → empty.
- It changes only when the mission step changes.

The two slots can hold the same node; both are logged.

## 3. Still a shadow (no behaviour change)

As in stage 1: the controller computes both slots and logs them; nothing reads the log during the run. Stage 1's §5 (graph
publication, the committed publisher, task-frame accuracy) is designed once this rule passes its tour.

## 4. The log

`controller_focus.csv` gains columns (existing ones unchanged, so stage-1 tooling still reads it):

    q_zone        max over the swept poses of q_k (the zone probability)
    s_enter_m     arc length where q_k first exceeds ½ (NaN if never)
    plan_step     the running mission step as "<index>:<verb> <arg>" (empty if none)

`path_focus` is the new path slot; `target_focus` is the plan slot. r_touch keeps being logged.

## 5. The metric

Unchanged from stage 1 §6 (S and A side by side, never summed; F2–F4), except F1, which now scores the rule against the same rule
applied to the truth:
- F1, relevance: the TRUE path focus at a cycle is the GT object whose true footprint first comes within ClearancePref of the
  robot's actual centre over the next L of travel (gt_pose), or empty if none does. Hit = the slot maps to it, or both are
  empty. Report hits for filled-true and empty-true cycles separately.
- F1-plan: the plan slot against the step's true target (from the mission script and legs.tsv).
- A for the plan slot needs door footprints in the GT fixture (they are absent today). The builder adds them from the Webots world.

**Rules for this tour** (reported, owner decides): F4 holds and the tour completes (the only gates). Compared with tourER's
stage-1 log, the path slot should be right more often and switch less.

## 6. Approaches considered

- **A. Zone probability with the planner's radius (chosen).** The owner's "closest within a radius", with the radius the planner
  already uses and the uncertainty carried in.
- **B. Contact probability, empty when zero (rescored on tourER).** Stable, but empty while passing close to furniture.
- **C. Plain distance to the mean footprint.** Ignores uncertainty: a well-known object and one whose position is unknown by
  half a metre rank alike.

## 7. Cost

The disc has more vertices than the robot hull, so each Gaussian mass costs more. The stage-1 call was 863 µs, decimated to every
2nd cycle. The builder measures the new call. If it exceeds the cycle budget, objects whose mean distance from every swept pose
exceeds ClearancePref + 5σ (mass < 3·10⁻⁷) skip the integral. That is numerical pruning, not a decision. F4 is the gate.

## 8. Left to the builder

- The disc's polygon (a circumscribed regular polygon; enough sides that the zone radius is right to 1 cm).
- How the plan step's door node is reached from the mission executor.
- The door footprints in the GT fixture.

## 9. Amendment 12-26 after tourET (owner: "take progress as the robot's closest point", "log plan door")

tourET logged no progress in 371 of 749 cycles: every door open / cross step and the whole approach are driven by the local policy,
which installs no route tracker, so `tracker_arc_length()` is empty and §2's sweep never ran. Two changes, both still shadow-only.

**9.1 "Ahead" when no tracker runs.** The swept window keeps §2's definition, [s, s + L]; only s changes source:
1. a tracker is installed on the curve → s = its arc length (as now);
2. a curve exists (the driven curve, else the door route) but no tracker → s = the arc length of the curve sample nearest the
   robot's centre (ties → the smaller s). The robot may be off the curve; the sweep still runs along the curve from there;
3. no curve at all → the sweep is the robot's current pose alone (L = 0): the zone test of §2 at the one pose the robot occupies.
No new constant: L, the radius and the ½ level are §2's. A log column records which source gave s.

**9.2 The plan target's position.** `plan_cx, plan_cy` = the plan target node's position in the current room frame, read from the
graph RT (room → node, the same lookup the passage uses for `passage_door_centre_`); NaN when the lookup fails. This lets the
scorer map a plan door to its GT door (by the w/2 rule of §5) and report the plan slot's identity hit and position error.

**Log columns added** (appended, earlier ones unchanged): `progress_src` (`tracker` / `nearest` / `pose`), `plan_cx`, `plan_cy`.

**Scorer.** F1v2 reported per `progress_src`; the plan slot gains identity hit and e_xy against GT. Same rules for the tour as §5.
- The scorer: extend `focus_score.py` (F1 as in §5) rather than fork it.
