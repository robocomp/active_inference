# Fable plan steps 1–4 — working ledger (owner go 2026-12-20: "keep going", then "go after with steps 3 and 4")

Branch `feat/view-information`, worktree `active_inference.worktrees/view-information`. Spec = the Fable verdict
(`docs/superpowers/results/2026-12-20-fable-engine-verdict.md` §7 plan + §6 invariants I1–I7). Step 0 = c3515c68.

## Step 0 stop-gap (in progress)
- `CountableBeliefParams::stage_two_sided` (default true): two-sidedness evaluated once per update at the predicted mean.
  Replay A/B flag `--no-stage-two-sided`. First results: sofa_17 cap 100→0 %, armchair 20→0 %; but the bed (radiator) tapes
  grow toward the bed prior (b30 d 0.38→1.95). Judge on the full matrix before keeping it.

## Step 1 (code done, building)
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
## Step 3 — visibility layer (`visible_part()` + face observations). Not started.
## Step 4 — live single-object runs, then clutter. Not started.
