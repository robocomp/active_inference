# Fable plan steps 1–4 — working ledger (owner go 2026-12-20: "keep going", then "go after with steps 3 and 4")

Branch `feat/view-information`, worktree `active_inference.worktrees/view-information`. Spec = the Fable verdict
(`docs/superpowers/results/2026-12-20-fable-engine-verdict.md` §7 plan + §6 invariants I1–I7). Step 0 = c3515c68.

## Step 0 stop-gap (REMOVED)
- `CountableBeliefParams::stage_two_sided` (default true): two-sidedness evaluated once per update at the predicted mean.
  Replay A/B flag `--no-stage-two-sided`. First results: sofa_17 cap 100→0 %, armchair 20→0 %; but the bed (radiator) tapes
  grow toward the bed prior (b30 d 0.38→1.95). Judged on the full matrix: b29 91 % capped, s12 unchanged ⇒ removed.

## Step 1 (DONE, b281b387)
- (a) survivor key = `MergeKeepKey{absorbed, loglik, matched}` (`countable_merge_explain.h`); `CountableBelief::absorbed_updates()`
  counts measured updates whose GN converged. Ruling: extent FUSION ("grown to cover the other") deferred to step 3 — the
  fragment's extent comes from a cut cloud, which is exactly what step 3's censored birth fixes; fusing it now would import the
  fragment's error. Cost if wrong: a fragment outside the survivor's box is lost until re-seen.
- (a) I7: `step_write_model` writes geometry + RT covariance only when `absorbed_updates() > 0`. Ruling: the node is still
  CREATED at birth (node id = instance id; deferring creation is a restructure) and carries the birth defaults + p until the
  first converged update. Cost: consumers see the birth box for the unconverged period.
- (b) removal: `keep(p_room) = p_room >= 0.5` (owner ruling 12-19 option 2: L < 0 deletes; hazard + occlusion hold protect).
  Overrides Fable's "removal prob + debounce" (the owner's ruling is earlier and explicit).
- (c) detectability cells pooled per class: `CountableExistence::class_cells_` (was `CountableInstance::ex_cells`).
- Test update: wall_attachment_test (e) uses `.loglik`; new absorbed-first checks.
- TODO: existence_model_test semantics changed (deletion at underflow → at ½); update its expectations.
- TODO: replay go-criterion: "sofa and bed tapes replay with the sofa kept and the phantom removed" — the replay tool covers
  one instance's belief only; merge/existence need the tracker tape (`tracker_replay_test`). Check what it can show.

## Step 2 — Stage A tapes (live): 3 objects × 8 manoeuvres in an empty room. Needs the sim world + fleet. Not started.
## Step 3 — visibility layer (design: docs/superpowers/specs/2026-12-20-step3-visibility-design.md)
- 3a per-view-cell camera look history: DONE (b281b387).
- 3b face observations (`Model.FaceObservations`, default OFF; replay `--face-obs`, `--face-diag FILE`): DONE.
  Fault found on the replays and fixed by the model's own support: the SHEET and EDGE tail inversions saturated at their ±8
  bisection bracket when a face's points were crisper than σ_a (κ = qn/(ρσ_a) → 0), putting the face 8σ_a (~0.35 m) inside the
  data — sofa_12 depth 0.89→0.17, radiator w→0. A face holds at most all n points ⇒ 1 − Φ(z) ≥ q ⇒ z ≤ Φ⁻¹(1 − q) (and the
  edge's outer tail likewise u ≥ −Φ⁻¹(1 − q)); at the bound the smear is the one the observed density implies.
  8-tape matrix, capped updates base → fo: b28 28→0 %, b29 2→0, b30 14→0, s11 100→0, s12 52→0, s13 38→10, s16 20→0, s17 100→0.
  Radiator phantoms fit as what they are (w 0.17–0.19, d 1.93) — removal is the existence model's job, not geometry's.
- OPEN (not the face term): on sofa_12 the depth still drifts 0.82→0.63 during a static stare. --gn-trace: the LiDAR beam
  channel pulls it (−4…−220 nats per step) against faces + prior. Cause: the sofa card is ONE box part, so Helios rays
  above the seat (0.45 m) and below the box top read as free space inside a solid box (an L-shaped object as a box).
  A guessed seat+back split (unsourced fractions, /tmp only) ended at d 0.90 but wandered mid-tape (yaw 3.08, w 0.43) —
  the parts need sourced fractions and the yaw's front/back asymmetry; not done.
- 3c censored birth, 3d association by visible part: not started.
## Step 4 — live single-object runs, then clutter. Not started.
