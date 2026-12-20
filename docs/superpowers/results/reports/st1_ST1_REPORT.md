# ST1 — stall as contact (branch fix/st1-stall-as-contact, on integ/int11)

Status after round 3: the scenario suite is back to the base (see the counts below). The near wedge arrives on 7 of 10 seeds,
the far one on 3 of 10, with no hand-backs. The far wedge is NOT done. Nothing ran live.

## Round 3

### The 9 new scenario failures (29 -> 38), one cause each
Found by switching each change off in turn (temporary env toggles, now removed).
- turn_126_holds_position (open, chair), "never handed back": caused by the claim-prediction fix (hold1). The early phase
  switch made the reachability claim's D overshoot the realized yaw by 1-5 nats on a turn's last claims. Fix: the
  reachability claim grades the plan as PROMISED, as in base; only the stall witness uses the executed prediction.
- apt_phantom_strip, apt_goal_behind_close (open-space reverse travel): caused by the stall contact. Spurious contacts came
  from the executed prediction coasting at the claim's velocity over the latency, while the base was still executing the
  previous command. Fix: over the latency the prediction ramps toward the command actually in flight. The navigator knows
  it because it sent it.
- apt_ou_drift (reverse travel, retreat > 1 m): caused by the stall contact. The harness's localiser error is a rigid
  rotation of the frame, and its yaw drift moves the believed pose by ~10 cm over 1 s at 8.5 m lever. The stall model's
  sigma held only sigma_xy. Fix: the witness is the odometry (dead-reckoned from the measured speeds over the claim, never
  re-anchored). The localiser only PLACES the contact; the pose-drift term left the sigma.
- goal_behind_open_space (path ratio, OU reached, OU time): caused by the stall contact (same OU drift). Cleared by the
  odometry witness.
- apt_shut_door "contacts == 0" and "every seed ends": caused by the stall contact, through a defect in contact.cpp that
  ST1 exposed. The shared-offset truncation "nothing touches now" took the closest cell over ALL returns, hypotheses
  included. A stall contact of p_exist < 1e-3 inside the hull at a continuation's start truncated eps above +6 sigma, and
  log_p_no_contact returned P = 1 whatever its p_exist. Every continuation from there was ineligible. Fix (round-6
  ruling B1, extended): only the LiDAR cells (aggregate) truncate hard. A hypothesis conditions the offset by its own
  F_j(sd0_j + eps), so a believed one still says where the body cannot be and a doubtful one says nothing.
  Also, the stall contact had a chord problem: a back-up's coast followed by the plan's forward made the chord shrink and
  flip. Fix: only the part of the motion the CHOICE made is tested (u, c, d taken from the stop rollout), the same rule as
  reachability's D_stop.
- stake_s and partial refutation caused none of the nine.

### The shared 0.01, separated
- Contact place prior (stall_contact.h): UnseenContact::kPriorBlocked read per full-speed horizon of travel,
  pi(c) = 1 - exp(-rho c), rho = 0.01 / (v_max horizon), over the length the motion advanced its leading edge.
- Contact prior in the reachability claim's mixture: ReachabilityBelief::kPriorBlockedPerMotion = 0.01, which is the same
  figure read per commanded motion (UnseenContact's own wording).
- Reachability prior: ReachabilityBelief::kPriorUnreachable = 0.01, now its own constant. FLAGGED: it has no source. Its
  evidence would be a record of hand-backs judged right or wrong against the world, and none exists.
- risk_eps is untouched; it is the policy's preference.
- FLAGGED: the stated 0.01 is read two ways in the codebase (per motion, per horizon). Which one was meant is not
  recorded, and neither has a measurement.

### The far wedge
- The reachability count at the wedge tick graded the options' shortening on a field that did not yet hold the live
  contact. Every forward option was ineligible because of that contact, so "none shortens T" measured a route through the
  obstacle (+4.1 nats). Together with the claim, this handed the goal back at t 0.48 on 4/10 near seeds. Fix: the count is
  weighted by P(no live contact) = 1 - p_live.
- What remains: on 7/10 far seeds the robot dithers behind a p ~ 0.7 contact. It alternates short forward plans that are
  replaced and back-ups, and is not handed back. With the old hard truncation the far wedge arrived 8/10, but only because
  of the defect above (it treated an uncertain hypothesis as certain, which is optimistic near it). Tried and reverted:
  emitting the contact as K points along the edge, each with 1 - (1 - p)^(1/K) (one obstacle somewhere on the edge). That
  gave far 6/10 but near 0/10, so it was not kept. My reading, not verified: the field prices the contact softly
  (route_risk_weight x nats), while the policy needs P <= risk_eps. The field's route then hugs the contact where no
  motion is eligible.

### Acceptance numbers
- test_policy_scenarios: int11 base 29 failing; round 2 38; round 3 **27**. All 27 are base failures, so the set is a strict
  subset. Two base failures now pass: apt_unmapped_chair "open-space reverse travel" and dead_end_release "reached on every
  seed".
- Wedge, 10 seeds, as measured (not fitted): near arrived **7/10** (0 handed back); far arrived **3/10** (0 handed back,
  7 dither until the time limit). The far wedge does NOT meet the majority criterion.
- Free driving: 6/6 arrive, 0 committed contacts, max contact p 4e-5.
- test_unseen_contact, test_reachability_belief, test_local_policy, test_navigator_world, test_policy_contact,
  test_policy_reverse and test_goal_adapter all pass. test_stall_contact fails 2 checks: the single-seed far run hands
  back, and the "goes round and arrives" check.
- The full controller builds with mem_make (`-C controller/build controller`), in the foreground.

## Round 2 (coordinator items 1-5) — kept for the record; round 3 supersedes the status line
1. Committed contacts in the cost map. Navigator::build adds route_risk_weight x (-log P(no contact)) for the body at each
   cell. This uses the cheapest of 8 headings, the same as GridPlanner::body_risk_at, and calls the same contact model as the
   policy. The map is rebuilt whenever the set of committed contacts changes (StallContactBelief::version). It makes no
   difference in the wedge tests: the outcomes are identical with it switched off. The contacts there have q of about 0.01
   to 0.02, which prices at about 0.02 nats, roughly 1 cm of detour.
2. stake_s. On the door route, a hand-back of any point fails the whole route, so the stake is the route length still to run
   after the current point, divided by v_max (policy_stake_m_, set for that tick only). A mission waypoint that is handed
   back is skipped, so only that waypoint is lost: stake 0. The Doorway goal of the cross already covers the whole crossing:
   stake 0. Full controller target: mem_make -C controller/build controller OK (78 TUs, linked).
3. The two "p > 0.5" checks are restated in test_stall_contact.cpp, with the reason in a comment. 0.5 is the policy's RELEASE
   level (release_risk_max). The policy already refuses a motion above risk_eps, so the push ends long before 0.5. The new
   checks: a contact is committed at the wedge, and the first motion after it is a reverse or a turn.
4. test_policy_scenarios, before and after: see the end of this report.
5. kAccelRelSigma is now ReachabilityBelief::kDecelRelSigma (0.12). This is the model's own stated spread of its ramp rate;
   no command-noise figure is stated anywhere. It is still PROVISIONAL, because that value is itself a single measured
   discrepancy. Not tuned. With 0.14 (the earlier tour7 figure) both wedges passed on seed 1/2. With 0.12 the far one fails
   on seed 1/2. That is a sign of how fragile the closed loop is, not a reason to pick either value.

## Other model fixes found on the way
- The test plant was wrong. It moved v and w independently, but the model is differential drive: both wheels ramp at
  a_lin/d_lin (contact.cpp rollout). On every combined reversal the plant and the model disagreed, and those disagreements
  read as contacts nowhere near the obstacle (15 spurious committed places on one run). The earlier diagnosis, "the far
  wedge hands back through the COUNT term", was a symptom of this. I tried excluding the stall contacts from the COUNT and
  then reverted it: once the plant was fixed it made no difference.
- Partial refutation. When the hull covers part of a contact segment, the segment is trimmed to the uncovered part (uniform
  position) and E += log(uncovered fraction). Before, a segment half under the body survived untouched. The contact model
  conditions on "nothing touches now", so a q = 0.0002 return that the body overlapped read as P(contact) = 1, every release
  was blocked, and the goal was handed back as Stuck.
- test_navigator_world "hold (control)" is restated. Without the gate, a stationary commanded body is now read either as a
  failed prediction OR as a stall contact. Both are misreadings, which is the control's point.

## What is still open (the far wedge)
The robot wanders for 30 s near a contact it believes only weakly, at the policy's own risk level. One touch from rest gives
about 1 nat, so the committed q is about 0.01 to 0.02, the same as risk_eps (0.01). Sweeps through the contact therefore flip
between eligible and ineligible as the pose changes, and the policy keeps re-planning. This is the shared-0.01 finding below,
seen from the behaviour side: kPriorBlocked = the U-prior of reachability = risk_eps. Weak evidence lands exactly on the
eligibility boundary.

## Findings (kept from round 1)
- UnseenContact (the wheel channel) is blind to a wedge: v_meas is used as both the ramp start and the displacement.
- tour7: no wheel slip (the wheels slowed with the body). a_lin 0.5 against a realized maximum of 0.43.
- The hand-back bar was mispriced for route waypoints; stake_s addresses this on the door route.
- The old-code variant of test_stall_contact (-DST1_BASELINE) segfaults. Not investigated.
- No tour7 replay tool exists.

## test_policy_scenarios
REGRESSION. Baseline (integ/int11 snapshot): 29 failing. This branch: 38 failing. One fixed: dead_end_release now reaches
on every seed. Ten newly failing:
- turn 126 (open) and turn 126 (chair 0.4 m ahead): 3/20 seeds handed back at the very end of an in-place turn (8.3-8.8 s,
  where the bar is negative).
- apt_shut_door: contacts == 0, and every seed ends.
- goal_behind_open_space: path <= 1.5x geodesic; its OU variant reaches 17/20 with 3 unreachable.
- open-space reverse travel <= 0.5 m: apt_phantom_strip, apt_goal_behind_close, apt_ou_drift.
Not diagnosed. Full logs: scratchpad st1/sc_base.txt and st1/sc_new.txt.
