# Engine verdict — countable engine v2.1 after the 12-20 sofa run

Independent review, 2026-12-20. Read-only: no source edited, no process touched. Sources read in the
`view-information` worktree. Replays run with `countable_concept/tests/build/replay` on the 12-20 sofa dumps
(sofa_11, sofa_12, sofa_17); all three reproduce live bit-exact (`max dth_live 0, max dP_live 0`). Live logs read from
`concept-loop/sofa_concept/etc/{ai2_log,track_log}.csv`.

Each claim is marked **[V]** verified (replay, log or code line) or **[I]** inferred.

## 0. Verdict in five lines

1. The maths of the estimator core are not wrong. One factor has been missing from the observation model since the start:
   **which part of the object a frame can see**. Its absence is in four places (detection, birth, fit, merge), and it
   explains failures 1, 3, 6 and half of 2.
2. A second, independent fault is numerical and was not on the list: **on the sofa the solver does not converge**, and an
   unconverged update throws its information away. The "fixated" sofa was never a belief.
3. Failures 3 (which instance survives) and 5 (phantom never deleted) are two separate decision rules that are not
   posteriors. Each is a two-day fix.
4. The problem is not too hard for one box. The code has grown past the point where anyone can predict it
   (25 000 lines in `countable_concept/src`, plus a 2 658-line engine header), which is why three weeks went in circles.
5. **Repair, do not re-formulate the engine.** Re-formulate one layer: the measurement. About three weeks, with stop
   rules. The persistent engine, priors, existence maths, tracker, recall and the replay bench are kept.

## 1. What the replays show (new facts; some contradict the account of today)

### 1.1 The fixated sofa was never fixated [V]

`sofa_12`, replay, 1138 updates:

| cycles | view | GN | σ_w | state |
|---|---|---|---|---|
| 3–4 | whole, still, 22–35 k pts | converged (8–10 it) | 0.20 → 0.14 | w 1.76, d 0.81 |
| 5–592 | whole, still, 21–25 k pts, `rho_cam` = 1 | **iteration cap (25) on every update** | **0.15 → 0.69** | w 1.63–1.80, d 0.56–0.76 (unconverged iterate) |
| 595–596 | mask drops to 4.3 k pts, `trunc_frac` 0.030 (cut) | converged (6, 5 it) | 0.69 → 0.13 → 0.05 | **w 1.93, d 0.91** |
| 598–2703 | mixed | converged (1–3 it) | 0.05 → 0.014 | w 1.87–1.90, d 0.92–0.96 |
| 2704–2740 | robot turning, sofa at the image side | converged | 0.014 → 0.13 | w 1.94, d 1.08, yaw 92° → 77°, centre −21 cm in x |

- 589 of 1138 updates ended at the cap. During the whole still frontal stare the covariance **grew**. The rule is
  `common/ai_belief/persistent_engine.h:1636-1644`: an unconverged update keeps the θ it reached and sets
  `P = P̄ + d dᵀ`. With the predict's process noise each parked frame adds uncertainty.
- So "w 1.72, d 0.72, yaw 89, correct" was an unconverged iterate with σ_w 0.5–0.7 m. It had nothing to defend.
- The first frames the engine absorbed after the stare were the **cut** mask at cycle 595. They moved the state to
  w 1.93, d 0.91. The class prior is 1.95 × 0.92 (`sofa.concept.toml`, `[prior.footprint]`). **[I]** The confident
  shape of cycles 598–2703 is essentially the class prior; it was close to the truth (≈ 1.7 × 0.9) because the prior is.
- The LM damping `gn_lambda` on the capped frames ranges over many orders of magnitude between consecutive frames of an
  identical scene, with a camera information trace of 10⁶–10⁷. The solver is not near a mode.

### 1.2 The reshape was not done by camera points [V]

`ai2_log.csv`, column `Itr_cam` (trace of the camera channel's information at the accepted update,
`countable_fitter.cpp:1834-1840`): **exactly 0 on 536 of 1130 camera-point updates of sofa_12 — every update from
cycle 598 to the end**, including 2704–2740. `Itr_L` (LiDAR) on those frames is 10²–3·10⁵.

- The frames that turned the sofa (2717–2740) carry 220–365 mask-labelled LiDAR rays and `trunc_frac` 0.005.
- I did not resolve **why** the camera trace is 0 (the look tempering `cam_w_`, `persistent_engine.h:938`, or the
  point responsibilities). It needs one GnTrace replay. Either way: on this class, as configured
  (`LidarMeasuresOnGated = true`), the geometry is moved by LiDAR rays that the mask labels.
- Consequence for the proposal under review: its side-cut term is declared camera-only (§9, "LiDAR returns and the mask
  complement are unchanged"). As written it would not have stopped this reshape.

### 1.3 The fragments are unconverged seeds, and the engine says so [V]

- `sofa_11`: 420 of 421 updates capped. The predicted σ at every update is the class prior (0.30, 0.30, 0.35, 0.08):
  nothing was accumulated in 180 s. Published σ_w = 1.73 m = √(0.35² + (1.95 − 0.25)²): the prior's moment about a
  seed 1.7 m from the prior mean. The engine was reporting "w unknown ± 1.7 m" while the node showed w = 0.30.
- `sofa_17`: 405 of 406 capped, w 0.49, σ_w 1.50. Then **one** converged update: w 0.50, **σ_w 0.019**.
  One frame overturned a prior 4.1 σ away and claimed 2 cm.
- `sofa_11` and `sofa_17/18` lie inside sofa_12's footprint (y −3.5 and −2.2 against a span of −3.8…−1.9), and both were
  born with the robot at a spot where the sofa's centre is outside the camera's field of view. **[I]** From the logged
  robot poses and the frame convention (+y forward, CCW yaw), the sofa centre was ≈ 72° off-axis at sofa_11's birth and
  ≈ 64° at sofa_17's. On that reading failure 1 is not an end view of a whole sofa: it is the same case as failure 3,
  a sofa cut by the image side, with `trunc_frac` = 0.000. One saved image settles it.
- The mask that birthed sofa_17 has 26 875 points, not ~4 k: it is the same mask that fed sofa_12's last updates.
  The ~4 k mask is the earlier one at cycle 595.

### 1.4 The merge killed the sofa within 2 s of the fragment's birth [V]

`track_log.csv`: sofa_12's last row is at t = 1052 s, sofa_17's first at t = 1054 s. The newborn still had the prior
covariance (σ ≈ 0.3 m) and sat on the detection that birthed it.

### 1.5 Removal at float underflow, live [V]

sofa_17 lost its mask and its existence log-odds fell 16.9 → −88.6 over about four minutes before deletion. −88.7 is
where `exp` overflows a float. sofa_18 was born at the same place 2 s later. The rule is
`countable_existence_model.h:476-480` (`keep(p) = p > 0.0f`), applied at `specificworker_lifecycle.cpp:830`.

### 1.6 The freeze did not cover this case [V]

- The bench classes are bed, chair, hood, nightstand, refrigerator, table, toilet. **No sofa.** Old logs of those
  agents on main show the cap on 0 %, 3 % and 0 % of updates (bed, nightstand, toilet); the sofa: **49 %**.
- The sofa card is generated, "box-only test card: the draft's parts were dropped", with anchors "copied from toilet"
  (top precision 10 000, depth-observability precision 20 000).
- The bench scores the final shape and pose. It does not score convergence, σ under a stare, or stability on turning
  away. 4 of its 10 passes are marked untrusted in its own header.
- A side observation: the learned noise scale λ̂ of sofa_12 jumped to 2.7·10⁸ at its fourth update (innovation
  d² = 2.1·10¹⁰, on the frame where yaw relabelled −87° → 93°) and stayed above 10⁶ for 1300 updates. It is logged
  only (`Concept.NoiseScaleInR = false`), so it did no harm today, but the statistic does not respect the box's
  symmetry and must not be switched on or used to price looks as it is.

## 2. A — Foundations

**Sound:** a Laplace posterior on a 6-DOF box; a shared camera error carried across frames with a view kernel
(`common/ai_belief/viewpoint.h:68-72`); class priors counted once; existence as log-odds with a measured detection
probability; one-or-two as a model comparison (`countable_merge_explain.h:246-270`). None of this is wrong.

**Structural errors:**

1. **No visibility in the observation model.** The same omission appears four times.
   - *Detection.* A mask centroid is a Gaussian measurement of the box centre with a fixed R:
     `common/instance_tracker/instance_tracker.h:206-219` (`DetectionNoiseM = 0.35` for the sofa), χ² gate 9. For a
     1.9 m object the centroid of a cut mask can be 0.9 m from the centre, so the sofa's own mask falls outside its gate
     and births a second instance.
   - *Birth.* The seed of a cloud away from a wall is the cloud's moment centre and extents
     (`countable_birth_seed.h:597-607`). A cut cloud seeds a fragment box. Only the top is censored, and on a single
     flag (`countable_fitter.cpp:890`).
   - *Fit.* For the sofa the camera term is the nearest-face distance: every mask point must lie on the box surface
     (`countable_belief.cpp:177-183`, else-branch). `Model.CameraVisibility` is off for this class, so `camera_log_box`
     (`:102`) is not the term in use. The comment at `countable_fitter.cpp:882-885` states the assumption — a clipped
     view gives "fewer, not biased, surface points" — and sofa_4, 12 and 17 refute it. The engine itself notes that
     nothing says where the solid ends beyond the outermost points (`countable_belief.cpp:80-84`).
   - *Merge survivor.* The key is the likelihood of the latest mask centroids under each instance's centre, matched
     frames only as tie-break (`countable_merge_explain.h:34-58`, used at `countable_tracker_cycle.h:138-142`). The
     instance born from that centroid always wins, and a confident correct instance is penalised for being confident.
     The one-or-two test beside it does model parts (`part_offset_cov`, `:174-183`); the survivor rule does not.
   - `trunc_frac`, the only cut signal, read 0.000–0.006 on every cut frame above.
2. **Information is counted per point, absorbed all-or-nothing.** A frame has 4–45 k residuals, capped only by a rigid
   6-DOF additive shared error. "A piece of the object is missing" is not an additive Gaussian offset on θ, so the cap
   does not apply to it: sofa_17's σ_w went 0.35 → 0.019 in one frame. At the other extreme a capped update absorbs
   zero (the switch is flagged as a threshold by its authors, `persistent_engine.h:1614-1624`, with the root fix listed
   as open).
3. **Existence, shape and identity keep separate accounts.** Existence reads only hit or miss; the fit has no
   existence weight; the per-cell detection probability is learned from the same misses that test existence. For one
   instance "absent" and "this cell is blind" are not separately identifiable, so the blind explanation absorbs the
   evidence (failure 5; code read at `countable_existence.cpp:157-200`, bed_30's own log not inspected).
4. **Two decisions are not posterior decisions:** the survivor key (above) and `keep = p > 0.0f`.

## 3. B — Complexity

One box per object is adequate for an empty room and for furniture-scale pose and size. The problem is not beyond it.
Two things are beyond the *current likelihood*:

- A convex solid fitted with points-on-faces to a concave object (seat below the back). **[I]** This is the likely
  reason the whole frontal view never converges on the sofa while the parts-based classes do; not verified.
- Partial views (§2.1).

**Smallest adequate model:** the same state (one box + existence), with the measurement changed from thousands of
point residuals to **at most five face observations per frame, each with a visibility state**:

- a face that is facing the sensor and inside the image gives a Gaussian measurement of its position along its normal;
- an end cut by the image border, self-hidden or occluded gives a one-sided bound ("the box reaches at least here");
- a face not seen gives nothing.

The noise per face is the pixel noise at range over the cosine of incidence, plus the existing shared error across
frames. The fit is then close to linear, a frame's worth is bounded by construction, and "a frame changes only what it
saw" is a property of the measurement, not of tuning.

## 4. C — Root causes

| failure | mechanism | root |
|---|---|---|
| 1 sofa_11 | cut cloud → cloud-extent seed; 420/421 updates capped; mean frozen at the seed, σ_w 1.7 m; node published anyway | visibility (birth) + solver |
| 2 sofa_12 | the stare was never absorbed (589 caps, σ_w grew to 0.69); the belief was prior + cut frames + LiDAR; reshaped by mask-labelled LiDAR rays on side-cut frames | solver + visibility (fit, LiDAR labels) |
| 3 sofa_17 | sofa's own cut mask outside its centre gate → birth; survivor = whoever sits on the latest centroid | visibility (detection) + survivor rule |
| 5 phantom | removal only at float underflow; blindness learned from the misses that should remove | removal rule + identifiability |
| 6 sofa_4 | as 2 | visibility |

Three roots, not one: **visibility** (dominant), **solver non-convergence with all-or-nothing absorption**, and
**two decision rules**. They are independent; fixing one leaves the others.

## 5. The proposal under review (`2026-12-20-frame-information-by-view-design.md`)

Right: the principle (a frame is worth what it saw), one-sided treatment of a cut side, the rejection of gates and
scalar weights, Stage 0 as a hard gate, `trunc_frac` is blind to side cuts.

Wrong or insufficient:

1. **G0 rests on a premise the replay refutes.** "A well-seen belief outweighs poor views by itself" assumes the good
   view was absorbed. It was not (§1.1).
2. **Camera-only.** The reshape of sofa_12 carried zero camera information (§1.2).
3. **§9 names the wrong term.** `camera_log_box` is not active for the sofa (`Model.CameraVisibility` false).
4. **Fit only.** Failures 1 and 3 happen at detection, birth and merge, which the design does not touch. A hinge inside
   the fit does not stop a fragment from being born or from winning the merge.
5. Stage 2 (incidence covariance) has no evidence behind it yet. Drop it until a tape demands it.

Do not build it as written. Its Stage 1 idea survives as part of step 3 below.

## 6. D — Test regime

The owner's proposal is right: every failure today happened with effectively one object in view. One object alone
biases only what it cannot exercise (association between objects, occlusion, mask bleed, label confusion). Guard
against that by tuning no constant on the single-object stage and by holding the later stages out.

**Stage A — empty room, one object, three objects in turn** (never together): a convex box (nightstand or
refrigerator), the sofa (concave, long), a chair (small, parts). Eight scripted manoeuvres, each recorded once as a
tape and replayed for ever:

1. stare, frontal, still, 60 s
2. approach 3 m → 1 m, retreat
3. turn in place until the object leaves the image on each side, and back
4. drive past at 1 m, object sliding across the whole image
5. full circle at 2 m
6. birth from a cut view (object half in the image at start), then turn to face it
7. leave the room for 60 s, return
8. object removed while unseen, robot returns and looks

**Pass criteria — invariants, checked at every published step, not on the final state:**

- I1 one object ⇒ exactly one node from birth to the end; zero later births, zero merges.
- I2 error within 3 σ of ground truth on every DOF at every step (consistency, not accuracy).
- I3 σ never increases while parked on a whole view; no update ends at the iteration cap.
- I4 while any part of the object is outside the image, no DOF moves by more than its own σ, and no extent shrinks.
- I5 after manoeuvre 7 the same node id, pose within σ.
- I6 after manoeuvre 8 the node is deleted within twice the number of looks the model's own P_D predicts.
- I7 a node is published only when its σ is a posterior (never the prior moment of an unconverged fit).

"Every time" = zero violations in 60 consecutive replays per object (0 of 60 bounds the failure rate below 5 % at
95 %), then 10 live repeats.

**Clutter, in this order, each only after the previous stage is clean:** B two of the same class at 1.5 m then 0.5 m;
C a different-class neighbour touching (mask bleed); D the object against a wall; E the apartment. B–E are held out:
nothing is tuned on them.

## 7. E — Recommendation: one path

**Repair the engine; re-formulate the measurement layer around visibility. Freeze everything else, including the
concept-creation loop's use of this engine, until Stage A is clean.**

| step | what | size | go / stop |
|---|---|---|---|
| 0 | Instruments, no model change. Bench reports per class: cap rate, σ trajectory under a stare, channel attribution, births and merges per object. The 12-20 sofa tapes join the bench. Two GnTrace replays answer: why the frontal sofa caps; why `Itr_cam` is 0. Check failure 1's image. | 2 days | Go when both are explained and reproduced in a synthetic test. If the cap is not explained in 2 days, do not chase it: step 3 removes the term that caps. |
| 1 | Decisions. (a) Merge fuses instead of selecting: the survivor is the instance with more absorbed information, its extent grown to cover the other; an instance whose fit never converged cannot win and is not published (I7). (b) Removal by the existence posterior against the configured removal probability with the existing debounce — a decision boundary, flagged as an unavoidable threshold. (c) P_D is learned per class across instances, never per instance from its own misses. | 2–3 days | Go when sofa and bed tapes replay with the sofa kept and the phantom removed. |
| 2 | Record the Stage A tapes (three objects, eight manoeuvres) with ground truth. | 2 days | — |
| 3 | The visibility layer: one function `visible_part(box, camera, image, occluders)` and the face observations of §3, used in four places — predicted mask centroid and its spread for association; birth with censored extents (size from the class prior, never from a cut cloud); the fit, for camera points **and** mask-labelled LiDAR rays; P_D for existence. Per-side border contact comes from the mask pixels in the consumer. Box-only classes switch to face observations; classes with parts keep their point term until the face term matches them on the bench. | 7–8 days | Go on Stage A: zero violations, 60 replays, sofa and box. **Stop** if after 8 working days the sofa still violates I1–I4: report, add no terms. |
| 4 | Stage A live, then B–E. | 4–5 days | Each stage clean before the next. A violation in B–E is fixed by a model argument plus a synthetic test, never by a constant. |

Total: about three weeks. The steps are ordered so that each one removes a class of failure that would otherwise
hide the next.

**Salvageable (keep):** the persistent engine core (state, shared-error latents, view kernels, LM loop); manifests and
class priors; the existence update; the tracker skeleton and the one-or-two test; recall; and above all the replay
tooling and bench — bit-exact replay is what made this review possible in a day.

**Not salvageable (retire for box-only classes, do not patch):** points-on-faces as the shape measurement; the
capped-update switch as the way information is absorbed; the survivor key; `keep = p > 0`; the noise-scale statistic in
its present form; `trunc_frac` as a cut signal.

**What the three weeks bought:** a sound estimator for whole views of the seven bench classes, and the instruments.
What they did not buy is robustness outside those views, because each failure was patched in the channel where it
showed instead of in the factor that was missing.

## 8. Limits of this review

- Ground truth was not read; "true sofa ≈ 1.7 × 0.9" is the brief's figure.
- The off-axis angles in §1.3 depend on the frame convention and on sofa_12's own estimate.
- Why the frontal view caps, and why the camera trace is 0, are open (step 0).
- bed_30 was judged from code and from sofa_17's identical pattern, not from its own log.
- The per-class cap rates for bed, nightstand and toilet come from old logs on main (11-25, 12-05), not from v2.1.
- Replay summaries are in `/tmp/fv/` (`s11_*`, `s12_*`, `s17_*` `.csv` and `.err`); they are not kept with the report.
