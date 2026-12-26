# Walls and neighbours as constraints in the one-shot joint solve (design)

Status: DRAFT for owner review (2026-12-22). Branch `feat/view-information`. Option 3 design paused until this is decided.

Owner, 2026-12-22: "If a bed is adjacent to a wall, it can't rotate. If there is a nightstand on one side it can't move. Objects
surrounding one object must enter the cost function as constraints." Then: "go with the one-shot joint solve, write the design".

## 1. Intent and why
The joint-solve gate (`results/2026-12-22-joint-solve-gate.md`) failed in two ways:
- **Synthetic:** from birth the solve stops in the wrong local minimum (19 of 20 free scenes).
- **Webots:** depth is nearly flat across several minima, because the back face is never seen.

The single frontal look measured width to about 2 cm with an honest σ, but its depth error was 15–19 cm. That depth error is the
"h 15 cm" of the synthetic arm: in θ = (cx, cy, H, w, h, yaw), h is the footprint depth.

For an object standing against a wall, the wall is where the unseen back face is. A neighbour bounds the object on its side. Neither
fact is in the energy the gate minimised: `JointProblem` removes the wall, room outline and room axis from every frame.

**The question.** Do the room's walls and the neighbours' solids, entered once as constraints in the one-shot joint solve, give the
attended look what the data cannot?
- depth;
- the basin (yaw and front);
- the lateral position against a neighbour.

If yes, they become part of the attended-look solve in the option 3 / precision-on-demand design. If no, that design goes ahead
without them.

## 2. Goals, non-goals, anti-goals
- **Goal:** a test with its rules fixed before running. It says whether wall contact and neighbour non-penetration fix depth, yaw and
  position for objects against a wall or beside neighbours, in the configuration where they would be used: the attended frontal look.
- **Non-goal:** no change to the per-frame engine. NI1 stays a projection of the published pose (ruling R12); CW1 and WF1 stay as they
  are in the recursion.
- **Non-goal:** no new contact model. The terms are the existing CW1 containment, the WF1 attachment mixture and the NI1 penetration
  depth, with the existing card values.
- **Anti-goals:**
  - a constraint counted once per frame (it is one fact, not N observations);
  - an attraction to neighbours that no prior states;
  - tuning the standoff or σ after seeing errors;
  - a free-standing object captured by a wall it is not against.

## 3. Approaches considered
- **A. Constraints in the one-shot joint solve (owner's choice).** There is no recursion, so a neighbour held fixed cannot ratchet:
  NI1 v1's defect came from re-centring the prior on the pushed mean every frame.
- **B. Constraints in the per-frame engine.** This reverses R12 and reopens v1's three defects. Rejected by the owner.
- **C. Projection only (today's NI1).** It leaves the estimate, and its σ, without the information. That is the problem being solved.

## 4. The model
The cost is the gate's energy plus the constraint terms, each entered **once**, at θ (the latents do not enter them):

    J_c(z) = J(z) + E_contain(θ) + E_attach(θ) + Σ_n E_nb,n(θ)

J(z) is exactly the gate's: data terms per frame, plus the shape-latent and per-view bias priors.

**How "once" is implemented (builder check, 12-22).** Each frame's θ-only term (`persistent_data_energy` → `accumulate_extra`)
already contains the WF1 attachment, CW1 containment, the legacy flush/parallel terms and the room axis. That is why `JointProblem`
clears `wall`, `room_axis_ok` and `room_polygon` on every frame.
- That clearing stays.
- The constraints are added as one separate θ-only term, computed on a copy of the look set's last frame (wall and outline kept):
  - E_attach = `CountableEngineModel::accumulate_wall_prior(s, f)` (the WF1 mixture, `countable_belief.cpp:1475`);
  - E_contain = `CountableEngineModel::accumulate_containment(s, f, wo)` (`countable_belief.cpp:1498`).
- No other θ-only term is added. The room-axis prior and the legacy flush/parallel terms stay out: they are not the owner's
  constraints, and the room axis is a yaw prior of its own that would blur what the walls do.
- Constraints off is the gate's code path unchanged, hence bit-identical.

**E_contain: CW1, the room's walls.**
- For every footprint corner and every outline edge, the profile hinge ½·min(0, d_k − δ̄)² / (σ_s² + v), as in
  `countable_containment.h`.
- The room outline and the staged wall come from the last frame of the look set; the room is static.
- `wo` = `WallOffset{}` (var −1: no wall latent). Every edge, the staged one included, sits at its staged line with the stand-in
  σ (2 cm, `kRoomCornerSigmaStandInM`). The engine's carried wall latent is not in the dump, and a replay-side copy of it would be
  a second estimator. (My call, 12-22.)
- It is zero while every corner is inside, so it cannot pull a free object.

**E_attach: WF1, the wall-attachment mixture.**
- It is −log of the bounded mixture in `common/ai_belief/wall_attachment.h`:
  - π: the back face stands off a wall segment by N(standoff, σ²), weighted by the face's share on the segment;
  - 1 − π: free, uniform over the room.
- It is evaluated with the existing `CountableBelief::attachment(s, f)` on the same frame.
- Values are the card's, unchanged:
  - sofa: π = 0.7, precision 400 (σ = 5 cm), mean 0;
  - armchair: its card's values.
- It is bounded, so it cannot buy a gap the data refuse, and it is two-sided only near a wall.

**Why this stops rotation (the owner's point) without a new parallel term:**
- With the back face held at the standoff by E_attach, a turn by ε about the back face moves its two corners by ±(w/2)·ε along the
  wall normal.
- One corner enters the wall, and E_contain forbids it.
- So yaw is pinned to within about 2·gap/w: for the 5 cm gap and a 1.8 m sofa, about 3°.
- It also settles the front: a back face against the wall faces the room. The two-front comparison of the gate now includes it.

**E_nb: NI1, the neighbours' solids.**
- ½ p² / (σ_s² + Var_a + Var_b) per part pair, with `penetration`, `outline_var` and `solid_of` from `countable_interpenetration.h`.
- This is the same F_o neighbour term as NI1's `project()`.
- Each neighbour is **held fixed** (NI1 v3's argument: no second yield).
- It is one-sided: a nightstand on one side bounds that side only. No attraction to a neighbour is added, since no prior states one.
- **Variance:** σ_s² + Var_a + Var_b exactly as NI1. Var is the outline-variant spread, 0 for box parts, so it is σ_s = 1 cm for a
  nightstand. The neighbour's pose error does not enter: it is held fixed, as in NI1 v3. A2s measures what that omission costs.

**σ (Laplace).**
- The gate's block Hessian, plus a θ-only 6×6 block for the constraint terms, by second differences at h = 3 mm / 3 mrad.
- At an active hinge the second difference straddles the kink and gives the average curvature (flagged; it is the curvature the
  solve actually sees).
- A non-PD Hessian counts as a miss, as in the gate.

**Start and fronts:** as in the gate. Birth state, both fronts, and the lower J_c is kept. No truth is used.

## 5. Data
- **S1, synthetic wall (existing dumps, `stationary/dumps_syn/syn_wall*_live.bin`).** 20 sofas, back face 5 cm off the wall
  (`multiview.cpp::draw_obj`), 5 looks, camera + LiDAR. The room is the harness's 8 × 8 m square.
- **S1f, synthetic free (existing).** 20 free-standing sofas: the control.
- **W, Webots TRUE masks (existing `dumps_webots/*_live.bin`).** 4 wall + 4 free per class (sofa, armchair), back 5 cm off the wall
  (`scenes.py`).
- **S2, synthetic with neighbours (new; harness extension).** 20 sofas against the wall: 10 with one nightstand-sized solid at one
  end, 10 with one at each end.
  - **Nightstand size:** 0.45 × 0.40 × 0.55 m, from the nightstand card's prior mean; the builder reads it from the card and records
    the source.
  - **Gap to the sofa's end:** drawn U(0.02, 0.10) m, fixed by seed before running.
  - **Rendering:** the neighbours are real in the data. They occlude the sofa in the camera, return LiDAR hits, and their pixels are
    not the sofa's mask.
  - **Dumps:** same 5 looks, same mask condition M0, `_live` only.

## 6. Arms
Each arm runs as **front** (look 0 alone: the attended frontal look) and as **all** (all looks).

| arm | terms | data |
|---|---|---|
| A0 | data only (the gate's solve; existing results reused where they exist) | S1, S1f, W, S2 |
| A1 | + E_contain + E_attach | S1, S1f, W, S2 |
| A2 | + E_contain + E_attach + E_nb, neighbours held at their TRUE pose (upper bound for the neighbour term) | S2 |
| A2s | as A2, each neighbour shifted 5 cm towards the sofa | S2 |

A2s needs one explanation. A neighbour's own estimate is not available in the synthetic harness. Its error size is taken from the
gate's measured median centre error (4.8 cm, rounded to 5), with the sign that hurts. This is a robustness reading, not a bound.

## 7. Rules (fixed now, before any constrained solve is run)
**Deciding: the attended configuration, `front`.**
- **R-S1:** A1-front on S1, |error| ≤ 2 cm on cx, cy, H, w, h and ≤ 2° on yaw (front counted) in ≥ 19 of 20. The gate's threshold
  is unchanged.
- **R-W:** A1-front on the 8 Webots wall scenes, scored as `tools/webots_masks/score.py`:
  - R2: mean (error / prior sd)² over w and d < 1, for sofa and for armchair (4 scenes each);
  - R3: truth within 2 sd in ≥ 7 of 8, for each of w, d and centre.
- **R-S2:** A2-front on S2, the S1 rule (≥ 19 of 20).
- **R-free (control, deciding):** A1 on S1f and on the 8 Webots free scenes. No scene's error on any coordinate grows by more than
  its own A0 Laplace sd. Any scene whose final attachment responsibility r exceeds ½ is listed.

- R-free scoring when A0 has no Laplace sd (non-PD): use A0's GN-metric sd; if there is none either, the scene is listed and
  counted as a failure of R-free (conservative).

**Reported, not deciding:**
- the `all` arms;
- A2s;
- R4 (bad look added) on the Webots `all` solve;
- yaw spread against the 2·gap/w argument of §4;
- run time per solve.

**Reading:**
- R-S1, R-W and R-free pass ⇒ wall contact goes into the attended-look solve.
- R-S2 passes and A2s holds ⇒ neighbours go in too.
- R-S2 passes but A2s fails ⇒ neighbours go in only with their own covariance carried, and that is a design question, not a variant
  to try here.
- R-free fails ⇒ the attachment mixture captures free objects. That is a finding about WF1, not a reason to tune it in this test.
- A1 fixes S1 but not W ⇒ on the real mesh the reclined back makes "back face" ill-defined (truth-stationary F2), and the card's
  back face is the next limit.

## 8. Constraints
- No engine change; replay tool only (`countable_concept/tools/replay/replay.cpp`, `JointProblem`).
  - A flag `--constraints wall|wall+nb` keeps the outline and wall of the look set's last frame instead of clearing them, and adds
    the terms once.
  - Neighbours are read from a side file `--neighbours FILE`: one line per neighbour, class manifest path and θ, parsed with
    `std::from_chars`.
- Constraints off is bit-identical to the gate's solve (checked before any scored run).
- Harness: `countable_concept/tools/multiview/multiview.cpp` gains the S2 neighbours (rendering, LiDAR, mask exclusion) behind a flag.
  Existing modes are unchanged (the S1/S1f dumps are regenerated bit-identical as the check).
- Builds -j8 in the capped scope; C++23; `and`/`or`/`not`; no thresholds beyond those stated in §7.
- One run, one scoring. Coding errors may be fixed only through checks that do not read errors against the truth.

## 9. Decided vs left to the builder
**Decided:**
- the terms, entered once;
- card values as they are;
- neighbours held fixed;
- the arms and rules above;
- frontal look as deciding.

**Left to the builder (recorded in the results doc):**
- how S2's occlusion is rendered in the harness's camera model;
- reading the nightstand size from its card;
- the side-file format;
- the first check: whether every W dump's last frame carries a room polygon (≥ 3 vertices) and a staged wall.
  - A dump without them is re-staged with `--outline` from the measured living-area walls (`scenes.py`).
  - Re-staged dumps are listed in the results; they are not dropped.
  - This is not truth leaking in: the robot's room agent publishes that outline live.

## 10. Effort
- Replay terms and flags: 0.5 day.
- S2 harness and dumps: 1 day.
- Runs, in parallel on 24 cores: a few hours (front solve median 37 s; all-looks about 4 min).
- Scoring and write-up: 0.5 day.
- About 2–2.5 days.

## Amendment 2026-12-22 (owner, before any constrained solve): neighbours as uncertain unknowns, not fixed solids
Owner: "Their RT has covariance and they could be used as constraints." Replaces A2/A2s of §6 and the "held fixed" of §4.

**The model.**
- Each neighbour n is a nuisance unknown θ_n (6 DOF) in the solve, with prior N(θ̂_n, Σ_n). E_nb is the NI1 penetration term at
  (θ, θ_n), and its variance stays σ_s² + Var_a + Var_b.
- Only θ is kept. θ_n is minimised over and its block enters the Laplace Hessian, so θ's σ is the marginal over the neighbours.
- The split of a penetration between the object and a neighbour then follows their precisions. No new constant enters.

**The neighbour's mean is its data-only estimate.**
- Live, this is `data_solid` (R16), never the published RT. The RT is already projected out of its own neighbours, and using it again
  would make that object yield twice (NI1 v3).
- No ratchet: every object reads the others' data-only states, which no constraint ever moves.

**The neighbour's Σ_n.**
- Centre and yaw: from the RT covariance, with the yaw taken WITHIN its front mode. The marginal yaw adds the mode entropy
  p(1−p)(π/2)², about 1.9 rad; that softened NI1 v1 a thousandfold. A box footprint is the same after a half-turn.
- Size: the class prior's σ from its card. The RT carries no size covariance.
- The robot-pose error shared by the two objects is ignored. That makes the constraint softer than it should be, which is the safe
  side.

**Synthetic (S2) neighbours.**
- The "estimate" is truth + an error drawn (seed fixed before the run) from Σ_n:
  - centre sd 3.4 cm per axis and yaw sd 0.53°: the medians of the gate's Laplace sds on its live solves (40 PD solves,
    `gate/run/*_live.csv`);
  - width and depth sd 0.06 m, height 0.10 m: the nightstand card's `[prior.size]` / `[prior.height]`.
- The nightstand's mean size is the card's, 0.51 × 0.51 × 0.62 m (replaces the 0.45 × 0.40 × 0.55 of §5).

**Arms (replace A2, A2s):**

| arm | neighbours | role |
|---|---|---|
| A2 | unknowns, prior N(drawn estimate, Σ_n) | deciding: R-S2 (≥ 19 of 20 within 2 cm / 2°) |
| A2s | unknowns, mean wrong by 5 cm towards the sofa, Σ_n's centre sd raised to 5 cm on that axis so it says so | reported: the truth within 2 sd of the sofa in ≥ 19 of 20 means the covariance does its job |
| A2f | held fixed at the truth (the old A2) | reported: what pretending certainty buys |

## Amendment 2026-12-23 (owner, after the constraints result bfea3380, before any face solve): the faces arm
Owner: "yes, run the faces arm with and without walls". The constraints failed because the frontal data energy pulls depth shallow
by more than the bounded attachment can resist. Until now every arm used the camera SDF point term and the per-ray LiDAR beam
term: `Model.FaceObservations` is off in every agent. The question here is whether the designed face form, whose hidden-face branch
is meant to leave unseen extents flat, lets the walls decide depth.

**Arms.** Same dumps, same solve, both flags on (`--face-obs --lidar-face-obs`: camera faces and LiDAR faces instead of the point and
beam terms, in the per-frame run and in the joint solve):

| arm | terms | data |
|---|---|---|
| F0 | faces only | S1, S1f, W, S2 |
| F1 | faces + E_contain + E_attach | S1, S1f, W, S2 |
| F2 | faces + walls + neighbours as unknowns (`neighbours_est.txt`) | S2 |

**Rules (as §7, on the faces arms):**
- R-S1 on F1 front;
- R-W on F1 front;
- R-S2 on F2 front;
- R-free: F1 front against F0 front on the 28 free scenes.

**Reported, not deciding:**
- F0 against A0 (faces against SDF + beam, no walls);
- the `all` solves;
- front-wrong counts;
- run time.

**Reading:**
- F1 passes ⇒ walls go into the attended solve, with the face likelihood.
- F0 depth ≈ the prior's error and F1 fixes it ⇒ the hidden-face branch works as designed.
- F0 still shallow ⇒ the face form also over-claims the hidden back, and the faces' m_k is the next item (the cut and hidden state
  is read from the estimate, Fable's item 1).

**Known before running (dev dump `sofa_dev1`, never scored):**
- The face energy at the minimum is about 4 nats for 4 frames, bounded as designed.
- The two fronts tie (3.976 against 3.977): the faces see only the outline, so the front is decided by a hair. Front-wrong counts
  are reported.
- The LiDAR faces' ray weights are computed by the engine around the belief's final state (`lidar_member_weights` reads `state_`).
  In the joint solve they act as a fixed association: a harness limit, stated here.
- Both synthetic sets carry the mask complement and the LiDAR sensor model (checked without reading any estimate).
