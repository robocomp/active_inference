# EX1 — existence is ONE model (countable_concept)

Branch `fix/ex1-existence-one-model` (worktree `active_inference.worktrees/ex1`), base main 64985590. Review: 2026-12-10 Fable engine
review, finding 4 / §2 item 5 (existence) / §2 item 4 (birth admission) / §3.4 / §8.1.

## The model (`countable_concept/src/countable_existence_model.h`, pure math, ~150 lines)

A node is a Bernoulli `E` with log-odds `L` and **no clamp**.

- **Predict** (every look, scene time Δt since the node's previous look): an absorbing hazard from the class manifest's
  `[prior.permanence]`, `h = move_rate/86400 · exp(−R²/2s²)` (a move leaves the footprint when its isotropic Gaussian displacement,
  per-axis σ = `move_scale_m`, exceeds the inscribed radius R = class short side / 2; Rayleigh tail). `r ← e^{−hΔt} r`, computed in
  log space. After a predict the odds are ≤ p_S/(1 − p_S), so L is bounded by the physics of the class (chair: converges at 11.7 nats
  under continuous confirmation, analytic bound 13.1). This is the forgetting rate the ±4 clamp stood in for.
- **Update** (one look = one NEW mask frame): the observation is the tracker's association outcome Y (a mask of this class was
  associated to the node this frame, or not). The mask's position is the fitter's evidence and is not counted again. Under each
  hypothesis Y is a two-state chain with stationary `q1 = P_D + (1−P_D) p_f` (E) / `q0 = p_f` (¬E) and lag correlation ρ(Δt) from the
  class's measured detector ACF (pmb::p_det_given, the PMB's chain).
  - `P_D` = the measured P_D-by-visibility × range table (or the generic Jeffreys prior, `detection_table_or_generic`), **averaged over
    the node's pose belief** on the PMB's 3×3 Gauss–Hermite sigma points (`pmb::P_D_marginal`), line of sight through the room walls
    and the known furniture (this class's nodes except itself, other concepts' claims), the visible share reduced by the share of the
    silhouette covered by nearer masks of other classes. Occluded ⇒ P_D = 0 ⇒ LR = 1 exactly (occlusion HOLDS, no switch).
  - `p_f = 1 − exp(−κ A_gate)`, κ = λ_fa / A_view (the table's Jeffreys residual-clutter rate over the room area in view — the PMB's
    κ), A_gate = the tracker's association ellipse for this node (γ = GateMahalanobis on P + DetectionNoiseM²), capped by A_view.
  - This is exactly EG1's binary model (`existence_information.h`), and the offer now receives the node's own `p_f`
    (`SpecificWorker::existence_look`), so the gain prices the update that runs (review §3.4, the p_f half).
- **Decision**: consumers read p and price it (OX1). Keeping a node costs a consumer its expected cost p·C, which is right; deleting
  it changes that by p·C and throws away its geometry. They coincide only when **the published float p is 0** — it has underflowed
  (L ≲ −88.7). Rule: delete iff `p_exists() × in_room_mass == 0`, where in_room_mass is the share of the same 3×3 pose quadrature inside
  the room polygon (a node of this room whose whole pose belief lies outside it). No 0.12, no 15-look debounce, no out-of-room 1.5.

### What went and why
| removed | replaced by |
|---|---|
| constant pd 0.85 / pc 0.05 (`solid_delta`, `mask_evidence`, `contour_evidence`) | measured/generic table P_D, κ = λ_fa/A_view |
| `absence_range_conf = min(1,(2.5/r)²)` | the table's range axis |
| out-of-room `+1.5`/cycle + `continue` | in-room mass of the pose belief in the deletion rule |
| `observed` / `view_untrustworthy` / `admissible` 0/1 switches | Y itself is the outcome; P_D over the pose belief |
| `coverage = min(1, n/60)` | gone with the LiDAR existence channel |
| tanh `saturate` | one binary look per frame; frame correlation by the measured ACF |
| `clamp(L, ±L_max)` | the permanence hazard |
| `removal_prob 0.12` + `remove_frames 15` debounce (occupancy AND class factor) | delete iff published p × in-room = 0 |
| LiDAR carve as an existence channel | **not replaced**: class-agnostic; P(return \| not this class) is "something else solid is there", which no table measures (hood_30 held at p 0.95 by a cabinet's returns, review §4.1); its absence half needed the range law, coverage ramp, admissibility switch and tanh not to delete real objects through hollow/misregistered shapes. Still feeds geometry and exclusion. |
| RGB/depth contour as an existence channel | **not replaced**: its purpose (a detector blind up close) is now the table's range axis — a close miss is weighed by the measured close-range P_D instead of being overruled. The contour code stays (front detection uses the planes). |

## BirthModel: fold, do not switch

Decision: **fold** the PMB's Bernoulli into the one model, keep `Tracker.BirthModel = "base"` as the default.

- The node update is the PMB candidate's observation model carried past promotion: the same P_D function and quadrature
  (`pmb::P_D_marginal`, now with an `unoccluded` argument, default 1 ⇒ the PMB is bit-identical), the same line of sight, the same κ,
  the same Markov chain (`pmb::p_det_given`). Under `BirthModel = "pmb"` an object's whole life is one Bernoulli: undetected intensity
  → candidate r → node L = logit(r) (the birth clamp to ±4 is removed) → deletion when p underflows (its mass, then 0, returns to ρ_u).
- Not switched because switching changes BIRTH (review item 4, a separate defect with its own live pilot pending — the configs say
  "base until the live pilot proves pmb") and `pmb_calibration_known_failure` still records failing low-r bins. Least code: switching
  would add nothing to the existence model and would change every replay of births.
- Remaining divergence between candidate and node (flagged): the candidate's hit LR is the density form (it estimates its own
  position, so the mask position is its evidence) with clutter independent frame to frame; the node uses the association outcome
  (its position is the fitter's) with clutter persisting at the detector's ACF (borrowed, as the PMB borrows it for confusions).
- Birth admission (§2 item 4: `birth_admit_plausibility`, streak, `birth_evidence` factors) is **not** addressed here.

## Constants that remain
Physical / measured: permanence rate + scale (manifest, sourced), class prior short side (manifest), P_D table and λ_fa (measured,
in-sample; generic Jeffreys for unmeasured classes), detector ACF (measured).
Model choices, flagged: clutter persistence = the detector's ACF (borrowed shape, no clutter ACF measured); association region =
the tracker's own γ = `GateMahalanobis` and R = `DetectionNoiseM` (they ARE the association rule, but review item 4 flags them).
Numerical: 3×3 Gauss–Hermite (also the in-room "outside" resolution: beyond ±√3σ), `kViewRes = 1` (A_view grid at one cell per class
short side × kViewSub² = 16 points), `pmb::kPdMax`. Representation: float underflow is the deletion point.
Added in the follow-up, flagged: `kDetKappa = 2` (prior strength of the table for ONE view of ONE object — the table measures the
mean, not the between-view spread; measurable from per-(object, viewpoint) hit rates in the FD1 dumps), `kAspectSectors = 8`
(resolution), the 64-node logit quadrature on ±16 (numerical), `min(1, pd/m)` (numerical guard, bilinear range).
Flagged leftovers (not removed in this change):
- Ricoh confirm (`Concept.RicohConfirmEnabled`, OFF by default, left alone as instructed) still integrates a confirm-only constant
  into existence when switched on; it is outside the one model and must be re-derived as a ricoh look under it before anyone enables it.
- The class factor's `RemovalPolicy`/debounce still runs (its verdict is discarded; it no longer deletes).
- Ghost beliefs (`specificworker_consumers.cpp`, changed-object) keep their own clamped ExistenceBelief.
- Config keys no longer read by existence but still loaded (other readers in brackets): `ExistenceDetectionProb` [perception card],
  `ExistenceRemovalProb`/`ExistenceRemoveFrames` [class-factor policy, no longer deleting], `ExistenceAbsenceRange*` [tracker params],
  `LidarCoverageN0` [fitter LiDAR channel], `ExistenceSensorSigmaM` [fitter membership], `ExistenceOutOfRoomGain`,
  `ExistenceFrameCorrelation`, `ExistenceLogoddsMax` [ghosts only; the class factor no longer clamps], `ExistenceClutterProb` [none in countable: description now says UNREAD], `ContourCheckEnabled` [camera planes]. Retiring them
  touches every class config and the drift tests: a follow-up.
- `common/existence_belief/existence_belief.h` is untouched: the other agents (table/door/cabinet/fridge/bottle/residual) still use it.

## Behaviour changes to expect live
- A phantom dies only under camera looks; a chair phantom (p 0.5) stared at from 2 m at 10 Hz reaches p ≈ 0.004 after 1 s and is
  deleted (underflow) after 32 s. Consumers see the low p long before deletion.
- No more deletion by LiDAR pass-through or from behind (6 m, facing away); no "5-second" deletions while driving.
- Nodes argued against by the class factor, or never looked at, now LIVE with a low published p instead of being deleted at 0.12.
  The graph will carry more low-p nodes; LTOM's store policy should read p (review §3.6/§4.2), not node existence.
- A phantom seen from ONE place only is no longer deleted: with each view cell's detectability unknown, staring from one place cannot
  tell a blind view from absence, so p falls polynomially (consumers price it near 0) and the node is deleted once the robot has
  looked from enough cells (test 9: circled at 1.5 m, deleted after 73 s / 8 cells). The 32 s single-view deletion of round 1 is gone.
- The look gain now prefers standpoints the node is NOT known to be blind from (it prices E[d | cell] · table P_D there).

## Follow-up (coordinator items 1–4)
1. **Blind angle.** The measured table has NO viewpoint axis besides range: its axes are the visible share (fov bins 0/.25/.5/.75/
   .999/1.001) and range (0/2/3/4/6/8/99 m) — no aspect, lighting or background. Modelled as each VIEW CELL (8 bearing sectors of the
   camera around the node × the table's range bin) having its own unknown full-view detectability d_k ~ Beta(κ m_k, κ(1−m_k)),
   m_k = table at full view and the bin's range, the frame's P_D = d_k·(table P_D / m_k). d is marginalised exactly on a 64-node
   logit quadrature per cell (`look_log_lr_cell`, state `CountableInstance::ex_cells`); prior predictive = the table, so a cell's
   first look is the round-1 model (test 8: 6.3e-6 relative). No cheaper exact alternative: a two-point "blind/normal" mixture is
   cheaper but caps a cell's evidence at log π, which needs a new unmeasured π; the Beta needs κ and decays like N^(−κm) instead.
2. **Look gain = update's P_D and p_f.** `ExistenceLook` (common/existence_belief/existence_information.h) gained an optional
   `p_detect_at(x, y, yaw)`; `plan_countable` (common/nbv/countable_planner.h) prices the existence term with it at each face's
   standpoint (`OfferParts::face_p_exist`; the envelope P(detect) still weights the BELIEF part only). countable sets it to
   `CountableExistence::look_p_detect` (table over the pose belief, walls + last known furniture, × the cell's E[d]); p_f =
   the node's last-look p_f, before the first look `look_p_false` (same formula, clutter spread over the whole room). The
   `Model.ExistenceClutterProb` fallback is gone. Agents that do not set `p_detect_at` (hood, table, cabinet, fridge) are unchanged.
3. **Class factor clamp → hazard.** `class_belief` is unclamped (lifecycle: `set_max(inf)`, one line); on every look the existence
   update relaxes L_cls toward the class prior π by the same hazard (`predict_to_prior`: p ← e^(−hΔt)p + (1−e^(−hΔt))π — a move
   replaces the object, the newcomer's class is the prior). Measured cycles still re-derive L_cls from the shape evidence.
4. **Ricoh confirm** left alone (off by default); noted above.

## Files
- NEW `countable_concept/src/countable_existence_model.h` — the model.
- `countable_concept/src/countable_existence.{h,cpp}` — rewritten around it (648 → ~190 lines in the .cpp).
- `countable_concept/src/countable_pmb.h` — `P_D` / `P_D_marginal` take `unoccluded` (default 1: PMB bit-identical).
- `countable_concept/src/countable_instance.h` — the chain state (`ex_run`, `ex_last_ms/epoch`), `ex_p_false`, `ex_in_room`.
- `countable_concept/src/specificworker.cpp` — the camera View for existence, the new call, `existence_look` prices with the update's P_D (look_p_detect) and p_f.
- `common/existence_belief/existence_information.h` (`ExistenceLook::p_detect_at`), `common/nbv/countable_planner.h` (`face_p_exist`).
- `countable_concept/src/countable_config.{h,cpp}` — `ExistenceClutterProb` description: UNREAD.
- `countable_concept/src/specificworker_lifecycle.cpp` — MINIMAL (another agent edits lifecycle storage): PMB birth L unclamped,
  the per-cycle `existence.set_max(L_max)` removed, the class factor deletes on the one rule instead of its debounce.
- `CONCEPT_AGENT_LIFECYCLE.md` — §3 EX1 amendment + the countable row of the audit (⚠️, justified).
- NEW `countable_concept/tests/existence_model_test.cpp` + CMake entry.
Not touched: countable_belief.cpp, OF1 files, countable_fitter.cpp, persistent_engine.h, ltom, controller, existence_belief.h.

## Tests
`existence_model_test` written first against a stub header (all six sections red: 11 FAILED, e.g. "(1) p 0.900000 -> 0.900000
(expected 0.898612)", "(2) deleted after -1 frames; the model's own rate says 376", calibration one bin 0.500 vs 0.379), then green:
- (1) chair behind a cabinet 60 s: P_D 0.000, p 0.900000 → 0.898612 = 0.9·e^{−h·60} exactly (h = 2.571e-5/s from chair permanence).
- (2) phantom at 2 m (P_D 0.950, p_f 0.0002, ρ(0.1 s) 0.751): L after 1 s −5.428 = closed form (diff 2e-7, float chain); deleted at
  frame 320, the closed form's float-underflow frame is also 320.
- (3) 2 s of misses: near (P_D 0.974) ΔL −8.910 vs far (P_D 0.244) ΔL −1.467, each = its closed form.
- (4) calibration, 20 000 synthetic objects drawn from the model's generative process (hazard 0.02/s, Markov detector, clutter, moving
  viewpoints): all 10 bins inside their Wilson interval at family-wise α = 1e-3 (Bonferroni, z = 3.8906, fixed before running);
  e.g. bin 9 predicted 0.972 / empirical 0.972 [0.958, 0.981], bin 0 0.004 / 0.004 [0.002, 0.008].
- (5) 10 min of confirmation: L converges to 11.7133 ≤ analytic bound 13.1443 (log λ_hit + log p_S/(1−p_S)); no clamp.
- (6) in-room mass outside 0 / inside 1 / straddling a wall 0.833; outside ⇒ not kept.
Full suite (`LANG=es_ES.UTF-8 ctest -j4 --timeout 2400 -E pmb_calibration_known_failure`, all targets built via mem_make): 79/81 pass;
the 2 failures are the known `motion_weight_spin_known_failing` / `motion_weight_rho0_known_failing`. **No golden or replay changed**
(engine_golden_test, engine_golden_base_continuity, lidar_golden_test, replay_test, tracker_replay_test, fitter_self_test,
pmb_test --quick, elapsed_time_test all pass unchanged; nothing re-recorded). The agent binary (`countable_concept`) builds with
no warnings. Not run live.

### Follow-up tests (same file, sections 7–10)
Red evidence: (7) runs the round-1 chain on the same looks and asserts it DELETES the real chair (it does) — the scenario fails
the old model; the new sections were then made green.
- (7) chair confirmed 10 min from B (L 11.716), then 5 min of misses from A at 2 m in full view (table P_D 0.950, cell ref 0.997):
  L −7.001, p 0.0009, kept; cell A's E[d] fell to 0.0028; the plain chain deleted it. Then 1 s of hits from B: p 0.970.
- (8) a fresh cell's first look vs the plain model: worst relative LR difference 6.3e-6 (quadrature).
- (9) a phantom circled by the robot: deleted after 729 frames (73 s, 8 cells).
- (10) class factor relaxes to π = 0.7 by the hazard over 1 h from L −30 / 0 / +30: p 0.061892 / 0.517684 / 0.973475 = closed form.
Full suite re-run (no timeout wrapper): 79/81, only `motion_weight_spin/rho0_known_failing`; no golden/replay changed, nothing
re-recorded. Agent binary builds clean. `common/nbv/countable_planner.h` and `existence_information.h` are also included by
hood/table/cabinet/refrigerator; they do not set `p_detect_at`, so `face_p_exist` = the envelope P(detect) there (unchanged
numbers) — not rebuilt here.
