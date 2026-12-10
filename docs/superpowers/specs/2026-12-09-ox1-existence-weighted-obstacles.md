# OX1 — object obstacles weighted by their existence belief (2026-12-09)

## The failure

Live tour 12-09: `bed_30`, a phantom bed born from a TV-stand sliver and inflated by the wall-flush birth mixture to a
1.75 x 2.10 m box, published `obj_exist_prob` 0.02 (the camera never confirmed it). The controller turned every `object`
node into a hard obstacle polygon (`controller_obstacle_tracker.cpp`, `kObjectTypes`) and never read `obj_exist_prob`, so the
box sealed the floor in front of the robot: "HOLDING — no route to 'aff_bed_30'" for over two minutes.

## The model

A modelled object `k` blocks lattice cell `c` when it exists and `c` lies in its footprint:

    P(c blocked by k) = P(k exists) · P(c ⊂ footprint_k | k exists)

The second factor is the footprint's rasterisation (1 for a cell whose centre is inside the polygon, exactly the rule every
obstacle polygon already uses). The cells of one object are **not** independent: they are all blocked iff `k` exists. So a
body placement that covers any cell of `k` touches `k` with probability `p_k`, whatever the overlap, and

    -log P(body clear of k) = -log(1 - p_k)        charged ONCE per object the body covers (common mode)
    -log P(body clear)      = Σ_k -log(1 - p_k)    over the distinct objects it covers (independent existences)

This is the quantity the planner's soft layer already prices for residual's cells (`residual_risk.h`: "the surprisal of
finding the body's cells free", `GridPlanner::Params::residual_risk_weight` metres per nat). Objects enter through that same
path — `state_risk` in the A*, `fit_nats_*` for the standpoint check, `body_risk_at` for the local policy's cost-to-go — and
not through a new special case. Summing per cell, as residual does, would count one Bernoulli once per covered cell: a body
over a p = 0.02 phantom would read P(contact) ≈ 0.5. The kernel instead ORs a per-object bit plane over the covered cells and
adds each object's nats once (`standpoint_oracle.h`, `detail::object_nats`).

**Why this is the inference and not a gate.** Nothing compares `p` with a level. The price is a continuous, strictly
increasing function of `p` (tested monotone); connectivity is still decided by hard occupancy alone, as for residual. What
decides whether the robot detours is the A*'s own comparison of path costs: a 2 % phantom across a corridor costs centimetres,
a 98 % object costs metres per metre crossed, so a confirmed object is avoided whenever a detour exists (tested).

## The three regimes

* **p = 1** — `-log(1 - p) = +inf`. The object is stamped as the hard polygon it always was: occupancy, `world_hash`,
  `last_failure`, `pose_free` and the soft density are bit-identical to passing it as a plain obstacle (tested). The tracker
  keeps such objects in `obstacle_polygons()`, so the trajectory controller's ESDF and every diagnostic see them as before.
* **p → 0** — the price goes to 0: the footprint is (almost) free floor, a route through it exists, and P(contact) at the worst
  pose of the route equals `p` (tested at 0.02).
* **p unknown** (no `obj_exist_prob` on the node, or an unusable value) — the object stays HARD. This is not an invented
  P(exists) = 1: it is `residual_risk.h`'s rule for a cell with no belief behind it, "keep the old, conservative behaviour exactly
  where we have nothing better to say", applied to the same soft layer. A missing statement is the absence of a belief, and the
  layer cannot price what nobody believes.

Who states `p` today (checked 12-09): every countable — chair, table (the default since TB1), refrigerator, hood, bed,
nightstand, toilet — publishes `obj_exist_prob` always (XP1); legacy `chair_concept` publishes `sigmoid(exist_logodds)`;
`door_concept` publishes `belief.p()` (1 while crossed, and the door being crossed is exempt anyway). `cabinet_concept`,
the legacy `table_concept` (`LEGACY_AGENTS=table_concept`), `bottle_concept`, and foreign `obstacle` nodes publish none: they
stay hard, as before.

## Live evidence inside a footprint

`residual_concept` collapses the cells a modelled object explains (soft collapse, existence not read), so a phantom's low `p`
would otherwise price away a real thing its box was inflated around — bed_30 sat on a TV stand. Each soft object therefore
carries this cycle's live LiDAR returns in the planner's body band (`kPlannerBodyZLo..Hi`, the sweep `harden_corroborated`
reads) that land in its footprint; their lattice cells are hard for this cycle and flagged live-only, exactly like a residual
cell a live return corroborates. So the stand is avoided, the rest of the phantom is a toll, and a near-certain object the LiDAR
sees is a wall again (tested: p = 0.999 with its face seen leaves no route).

## Every consumer

| consumer | reads | after OX1 |
|---|---|---|
| route planning (GridPlanner A*) | hard occupancy + `state_risk` | soft objects priced once per state, live hits hard |
| local policy cost-to-go | `distance_at` (hard) + `body_risk_at` (soft) | phantom absent from the hard field, priced in the density |
| local policy P(contact) | live LiDAR returns + unseen-contact hypotheses | unchanged: objects never entered it; the real thing inside a phantom is in the returns |
| standpoint check (Task 3c, `decide_standpoint`) | `fit_nats_turning/some_heading` | P(fits) = Π(1 - p_k) over objects under the turn; p = 1 hands back as before |
| footprint monitor (`monitor_footprint_orientation`), `pose_free`, `can_turn_here`, `nearest_*` | hard occupancy | soft objects are not hard; p = 1 / unknown unchanged |
| trajectory controller ESDF (`set_static_obstacles`) | `obstacle_polygons()` | hard objects only — soft ones leave it, as residual's soft cells never entered it |
| shared standpoint oracle (countables' p_stand) | `rasterise` | accepts objects (default none): the countables still pass boxes as hard |

## Not changed (open)

* `known_graph_obstacles_` still includes soft objects, so a phantom can still retire/adopt a controller temporary obstacle it
  overlaps. The live hits keep the real thing in the planner while it is in view.
* `write_grid` snapshots do not carry the object layer (an offline replay sees soft objects as free).
* The countables' own `Oracle` callers still pass object boxes as hard polygons.
* A near-certain object (p ≈ 0.98, the countable log-odds clamp times the class factor) that is NOT in the LiDAR's view is a
  steep toll, not a wall: with no detour the planner will route at it, and it becomes a wall when its face is seen.
