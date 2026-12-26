# One focus object, chosen by the controller: a tour experiment (design, 2026-12-26)

Status: requested by the owner 12-25 ("design a tour experiment introducing the focus element ... controller could decide which
object is the current focus according to its proximity to the current path and the target"; "yes, write the focus design"). Owner
12-26: "the metric has to reward the stability of the representation and the accuracy of the focused object." Not approved yet.
Worktree view-information.

Background:
- the owner's goal of 12-24 (memory `goal-stability-not-cartography-12-24`): "The robot is not a cartographer... accuracy is only
  needed when interacting. Stability when moving around is more important";
- the owner's focus idea of 12-24: one object in working memory is the current focus, kept stable AND accurate; the others only
  stable;
- the external review `CORTEX-synthesis-2026-12-25` §5 (focus selectors, shadow replay) and §7 (proposed contract).

## 1. Why

Today every object is published the same way: the fit's latest estimate, as soon as it changes. That makes the world "shake": the
census tours show 34 m of summed footprint travel over 41 long tracks (review §4, direct publisher). Most of it belongs to
objects the robot is not interacting with, so the precision they claim buys nothing. The focus idea splits the job in two:
- every object must be STABLE: its published pose moves only when the world moved;
- the one object the robot is dealing with must also be ACCURATE: in the frame of the task, while it matters.

The question this design answers first is the one everything else rests on: can the controller pick that object well, from what
it already knows, without new thresholds? Stage 1 measures the choice without acting on it. Stage 2, designed after stage 1's
result, acts on it.

## 2. What the controller already has

- The route ahead: `RouteFollower::path()` (the curve's samples), `progress()` (arc length), `remaining()`.
- The mission target, when the mission names one (approach missions; a panel tour of waypoints names none).
- Every object as the planner prices it (`ControllerObstacleTracker::soft_objects()`, `rc::ObjectObstacle`,
  `common/standpoint/standpoint_oracle.h:113`):
  - its footprint polygon at the published extent;
  - P(exists), as `risk_nats` = −log(1 − p);
  - the footprint's position covariance `pos_cov` (the RT edge's xy block, CS1).
- The model that already turns those into a contact probability (standpoint_oracle.h:122):
  P(body touches k) = p_k · max over the cells the body covers of q_c, with q_c = (footprint ∗ N(0, pos_cov))(c).
- The robot's real footprint (`controller_robot_body.h`, from `shadow_footprint.obj`).
- The obstacle tracker's labels, which carry the node name; its records carry the numeric node id.

## 3. The focus rule

Proximity to the path and to the target is the owner's proposal. The design makes it the probability that the object constrains
the motion, which is proximity weighted by what the robot knows.

**Two slots.**
- **Target slot:** the mission's target object, held for the whole mission. Empty on a waypoint tour.
- **Path slot:** the object most likely to constrain the route ahead. It can be empty.
  The review measured why one slot is not enough: a selector driven by the path alone found the right obstacle in 98 % of hazard
  ticks, but returned to the mission in only 1 of 15 clear stretches (review §5).

**The path score.** For each object k:

    r_k = P(the robot's body, swept along the route over [s, s + L], touches k)

- s = `progress()`; the sweep is the robot footprint placed along the curve's samples, heading along the tangent;
- the touch probability at one swept pose is EXACT for the convex shapes involved: the object, shifted by δ ~ N(0, pos_cov), touches
  the body B iff δ lies in the Minkowski difference M = B ⊕ (−O) (a convex polygon: the hull of all body-vertex − object-vertex
  differences; the robot footprint is already a convex hull, `robot_footprint.h`, and the object footprints are boxes or discs).
  So P(touch at that pose) = p_k · N(0, pos_cov)-mass of M. The controller's planner uses a comonotone lower bound of the same
  quantity (standpoint_oracle.h:122); the selector can afford the exact form because it evaluates few poses. r_k is the maximum
  over the swept poses (a lower bound of the union over the sweep, which shares one δ);
- L is the controller's existing look-ahead for path blockage, `Controller.BlockageLookahead` (1.5 m in the tour config,
  `trajectory_controller.cpp:812`): the stretch of route the controller already checks for something in the way. No new constant.
  (Amended 12-26: the first form named RouteFollower's LOCAL REPAIR window `ahead_m`; repair() has no live caller, so it is not a
  value the running controller holds.)

**The choice.** The path slot holds argmax_k r_k. In stage 1 nothing filters it: no hysteresis, no minimum dwell, no cut on r_k.
The switching rate is MEASURED (§6 F2) before any damping is designed.

**When is the path slot empty?** Not in stage 1. With a Gaussian position uncertainty every object has r_k > 0, so "empty" would
need a cut on r_k, i.e. a threshold. The model-level answer belongs to stage 2: refine an object only when the expected reduction
of the route's cost from refining it exceeds the cost of the look. That needs a focus that acts. Stage 1 logs the whole ranking
(every r_k), so the stage-2 rule can be checked against it.

**What focus is not.** It never replaces collision safety. The controller's LiDAR obstacle checks and its planner's pricing of
every object are unchanged. Focus decides only where precision is spent.

## 4. Stage 1: shadow (this design's build)

The controller computes both slots every control cycle and writes them to a per-run file. Nothing reads the file during the run,
and no agent changes behaviour.

`controller/src/focus_selector.h` (header-only, pure: Eigen + standpoint_oracle.h + robot_footprint.h):
- input: the route samples, `progress()`, L, the robot footprint, the soft objects with their node ids and names, the target
  name (or none);
- output: for each object: r_k, the arc length on [s, s + L] where its touch probability peaks, its P(exists), its pos_cov
  trace; and the two slots.

Log: `<run>/logs/controller_focus.csv`, written through `imbue(std::locale::classic())`, one row per object per cycle:

    stamp_ms, progress_m, robot_x, robot_y, robot_yaw, node_id, node_name, p_exist, pos_var_m2, r_touch, s_peak_m, path_focus, target_focus

(path_focus and target_focus are 0/1. node_id is the numeric DSR id, written as an integer string; room ids are 17-digit int64.)

Cost: about 20 objects × the swept poses in L, once per control cycle on the main thread. Rates come before features (memory
`feedback-rates-before-features`): the controller's cycle rate is measured with and without the selector.

Stage 1 shares the live tour that validates the envelope fix and the class-rule fix (spec `2026-12-25-shape-statistic-envelope-
design` §6). It only logs, so it cannot change that tour's results. It needs that fix live: today chairs, tables and toilets are
removed and re-born every few seconds, each newborn with a prior-wide covariance, and the selector would chase new ids of the same
chair (§7).

## 5. Stage 2 (outline; designed after stage 1, its own approval)

- The controller publishes the slots in the graph (an edge from the robot to the focused object; the attribute or edge type is
  chosen then).
- Each countable agent publishes its focused object DIRECTLY (the fit's latest estimate), and every other object through a
  committed publisher: the published pose holds still until the evidence that the object really moved has accumulated. The review
  replayed such a publisher on our four tours: footprint travel 34 → 9 m, every injected real displacement followed, single-frame
  glitches rejected (review §4).
- Accuracy for the focused object is read in the frame of the task, i.e. robot-relative with the full covariance J P Jᵀ, not the
  room-frame estimate (review §4; the review's proposed `estimate_for_action(task, frame, tolerance)`).
- Optionally, the focused object's mask is gated by the per-point model (envelope spec, option C).

## 6. The metric (fixed before any run)

The score has two parts, reported side by side. They are not added: a weight between them would be a free constant. A change
passes only if it improves one part without worsening the other.

**S. Stability of the representation** (all objects; `tour_stability_score.py`'s definitions, unchanged):
- S1, drift: summed |Δ centre| and |Δ w| + |Δ d| of the published pose, split moving / still, per metre travelled;
- S2, yaw flips: steps with |Δ yaw| > π/4 at the class period;
- S3, identity: births per real object, false removals (a real object re-born within 5 s), phantoms, held at end;
- each reported for focused and unfocused objects separately (an object counts as focused at the rows where it held a slot).

**A. Accuracy of the focused object** (rows where the object held a slot):
- A1, centre error e_xy, yaw error e_yaw and size error e_size of the published pose against the Webots truth, median and count
  of rows;
- A2, the task-frame error: the signed distance error of the focused object's face nearest the robot, in the robot frame. This
  is the quantity a stop, an approach or an avoidance acts on;
- reported next to the same errors at the scorer's existing "interaction view" rows (still robot, object within 2 m and ±30° of
  the heading), so the two definitions of "the object that matters" can be compared.

**F. The focus choice itself (stage 1):**
- F1, relevance: at each cycle, the true constraint is the object whose TRUE footprint (Webots truth) comes closest to the
  robot's ACTUAL swept body over the next L of travel. Report how often the path slot held it, as a curve against that true
  clearance (no cut on the clearance);
- F2, switching: path-slot switches per minute and the dwell times; separately, switches between two node ids of the same real
  object (a churn artefact, not a decision);
- F3, margin: the ratio of the top r_k to the second, per cycle (how clear the choice is; the input to stage 2's emptiness rule);
- F4, rate: the controller's cycle rate with the selector, against the previous tours (it must stay at its nominal rate).

**Stage 1's rules:**
- F4 holds, and the tour completes as the earlier tours did. These are the only gates: stage 1 changes no behaviour.
- S and A are recorded as the baseline for stage 2 (direct publication of every object).
- F1–F3 are reported, not gated. They decide whether stage 2 starts from this rule, from a damped version of it, or from a
  different rule. That decision goes back to the owner.
- Ground truth: the bench's GT objects mapped through the room fit, as `tour_stability_score.py` does; node ↔ object by numeric id
  and position.

**Stage 2's rule (stated now, applied then):** against stage 1 on the same route,
- S1–S3 improve for unfocused objects;
- A1–A2 do not worsen for focused objects;
- real motion is still followed (the review's injected-displacement check on the recorded tapes);
- F4 holds.

## 7. Dependency on the envelope fix

- The path score reads each object's footprint and position covariance. While chairs, tables and toilets lose their own masks,
  their nodes churn and are re-born with prior-wide covariances. r_k would then rank newborns as risky for a tracker reason, not
  a world reason, and F2 would count id changes as decisions.
- So stage 1 runs on the tour that has the envelope fix live. If the envelope fix fails its cross-object rule and falls back to
  option B, stage 1 waits for whichever fix passes.
- The two share their geometry: the oriented box the gate tests masks against is the footprint the selector sweeps against.

## 8. Approaches considered

- **A. Contact probability along the route ahead (recommended).** Reuses the controller's own soft-footprint model and its own
  re-plan window. Needs no new constant. It is the owner's "proximity to the path", weighted by the object's uncertainty and
  existence.
- **B. Nearest object to the path (plain distance).** Simplest. A well-known object close to the path and an uncertain object
  further away rank in the wrong order, and a distance cut would be a threshold.
- **C. One-step expected free energy (risk plus the information a look would gain).** The review tried it on a replay: hazard
  selection 99.0 → 90.1 % at 80 cm, 71.4 → 98.9 % at 50 cm, and predicted gain correlated only 0.26 with real improvement.
  Passive recordings cannot measure an action's result. It is a candidate for stage 2, once a focus can act.

## 9. Not in scope

- Stage 2's build (§5).
- A target-slot test on a waypoint tour: a panel tour names no target, so the target slot stays empty. Exercising it needs an
  approach mission at the end of the tour (for instance "go to the bed"). **Owner's call** whether stage 1 adds one.
- The armchair born as sofa; the P_D re-measurement (after the envelope fix).

## 10. Left to the builder

- The swept-pose spacing (the curve's own sample spacing).
- Where in the control cycle the selector runs: after `sync_world_state`, where the soft objects are fresh.
