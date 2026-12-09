# OF1: objects that rest on furniture, in the shared countable engine

Date 2026-12-09. Status: owner-approved design (approach (a)); plan in
`docs/superpowers/plans/2026-12-09-on-furniture-support.md`. Design draft with the code survey:
`active_inference.worktrees/shared-engine/.superpowers/sdd/2026-11-23-shared-engine/OF1-design.md`.

## Intent

Most small household objects (monitor, bottle, cup, glass) stand on a table, a worktop or a nightstand, not on the
floor. The countable engine refuses every support except `floor_anchored` and `hangs` (countable_config.cpp:650-667),
so the first generated on-furniture class (monitor, class-gen Task 6) stopped at the support check. OF1 lets a
countable class rest on a surface whose height is uncertain and whose identity is not known in advance, with that
uncertainty reaching the object as a precision and not as a constant.

## Goals

1. A new manifest support, `rests_on`. The body occupies z ∈ [b, H], where H is the top (the state's H, unchanged)
   and b is the base, a per-instance belief (b̄, σ_b²) instead of a class constant.
2. Which surface the object rests on is a soft mixture over candidates: every node of a supporting class, the floor,
   and one broad "unmodelled surface" component. Each candidate's responsibility is prior × soft footprint
   probability × class-height likelihood of H − μ_k. Responsibilities evolve as an HMM with a class switching hazard
   λ (switch probability 1 − e^(−λ·dt) per update). The span uses the moment-matched b̄ and σ_b².
3. Each support's top is read from the graph every update as a mean and a variance. The surface's σ flows into the
   object's height prior (variance σ_h² + σ_b²) and into the bottom-face channel.
4. The fleet settles on one size-σ attribute, `size_std_m`; table_concept publishes it.
5. The approach offer for an object on a table puts the robot at the nearest table edge.
6. Floor-anchored and hanging classes stay bit-identical (engine_golden_test, replay_test, tracker_replay_test, the
   nightstand and bed replay dumps).

## Non-goals

- Shelves, beds and chair seats as supports (later). Stacking on a non-floor support (a tray on a table) is covered
  only at the level of the pure mixture, not end to end.
- Publishing the association. No `on` edge, no `on_prob` attribute, no cortex reinstall.
- A held-by-person or held-by-arm hypothesis. A lifted object disappears and is reborn.
- Cutlery (camera-only, later).
- A joint estimate in which the object's base becomes evidence for the support's top (approach (c), later).
- Migrating bottle_concept to the mixture. bottle keeps `rc::support::decide` until a later plan; OF1 neither calls
  nor copies its thresholds.

## Approaches considered

- **(a) Support as an input, read from the graph each update. PICKED.** The object keeps its room RT parent; the
  support's top and σ enter as inputs to a per-instance mixture; no graph-structure change. A pushed table moves b̄
  at once, the object's xy only when it is seen again.
- (b) A parent-child RT edge from the furniture (bottle's way). Rejected: one edge holds one winner, so it needs a
  snap and a debounce (the thresholds this work removes), and every switch is an edge delete and insert, the churn
  behind the 11-23 dead-edge leak.
- (c) A joint estimate (object base as evidence for the support top). Deferred: it crosses ownership and needs a
  down-dated level-2 message to avoid counting the evidence twice.

## Owner decisions (2026-12-09, all accepted as proposed)

1. Supports now are table, counter/worktop, nightstand and desk. Shelves, beds and chair seats come later.
2. A broad "unmodelled surface" component is allowed, so an object can be born before its support is known, with
   honest σ. This matches the owner's prior-only-operation rule: act from the first sighting on class priors.
3. The "on" relation stays internal for now: no new DSR edge or attribute, and no cortex reinstall.
4. No held-by-person/arm hypothesis; disappearance and rebirth are enough.
5. table_concept publishes its size σ, and the fleet settles on one size-σ attribute (pick between size_std_m and
   object_size_variance, justify the pick, and plan the migration).
6. Cutlery is out of scope for the box engine (camera-only later).
7. To approach an object on a large table, stand at the nearest table edge.

## Decisions taken in this spec (for the owner to check)

- **`size_std_m` is the fleet attribute.** It is in metres like the extents it qualifies, ordered like them
  {width_m, depth_m, height_m}; the shared countable engine already writes it for every countable class and the
  countable fitter already reads it (countable_size_std.h). `object_size_variance` has one writer (cabinet_concept)
  and one reader (kitchen_metaconcept). Migration: cabinet writes `size_std_m`, kitchen reads it through the shared
  reader, then cabinet stops writing `object_size_variance`. The cortex registration stays (no reinstall); the
  attribute just has no writer.
- **One convention for the RT z-variance: the variance of the RT origin, which is the base.** The legacy table and
  the floor-anchored countables put the origin at z = 0 but publish var_H/4 there, a leftover of a mid-height origin
  (table_scene_graph.cpp:284, countable_scene_graph.cpp:335). With the base on the floor exactly, its variance is 0;
  the height's variance lives in `size_std_m`. A support's top is then μ = z_RT + height_m and
  σ² = var_z_RT + σ_height², for every publisher. Hanging classes keep var_z_RT = Σ(H,H) and σ_height = 0. A
  `rests_on` object publishes var_z_RT = σ_b² and σ_height² = Σ(H,H) + σ_b².
  Side effect on bottle: `rc::support::decide` read the table's var_z (var_H/4) as the top's variance. It now reads
  the top variance through the shared `top_belief`, so bottle sees var_H instead of var_H/4 (the ×4 understatement
  fixed). Its thresholds are untouched.
- **Counter/worktop is cabinet_concept's `cabinet_*` nodes; desk has no agent yet.** The manifest lists `desk` as a
  support class, so a desk agent is picked up when it exists, but nothing tests it live.
- **`counter_top` is retired.** No manifest uses it; its constant `z_base_m` is what `rests_on` replaces. A manifest
  that declares it is refused with a message naming `rests_on`.
- **The mixture's height term uses H's evidence without the class height prior**, so the prior shifted by b̄ is not
  counted twice. With no height evidence yet, the term is 1 and the responsibilities stay at their prior.

## What is left to the builder

- The numerical form of the soft footprint probability: a Gaussian integrated over an oriented rectangle (product of
  erf differences in the support frame) or over a disc (`obj_shape` round). The plan fixes the interface and the
  tests, not the quadrature.
- Where each span-reading site gets the instance span from (the plan lists the sites; their count and line numbers
  must be re-derived on the base the work starts from).
- How `CountableBelief` exposes H's data-only evidence (information form minus the height prior's precision).
- Generic priors for real classes (π_floor, λ, unmodelled mean and σ, own height) belong to each class's manifest,
  cited, never measured on graded objects. OF1 ships only a synthetic test class.
