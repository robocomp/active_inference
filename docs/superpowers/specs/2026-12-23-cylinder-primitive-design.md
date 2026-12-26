# Cylinder primitive for countable objects — design (2026-12-23)

Owner decisions:
- 12-23: "fridge now, bottle later with the cylinder";
- 12-23: approach A, its own primitive and state.

Status: design, awaiting approval.

## Intent

Every measurement term of the countable engine knows only unions of upright boxes. A round object fitted as a box goes wrong in
two ways:
- its yaw follows the viewpoint (nothing in the data fixes it);
- its size is biased, because the box's corners stand outside the round surface.

The first class that needs a cylinder is the bottle. It is in the Webots world (six bottles), rests on tables, and is today
handled by a separate agent with its own cylinder model.

The cylinder also has a property a box lacks: its depth equals its width. A frontal view measures the whole footprint, and
there is no hidden-depth problem (`docs/superpowers/results/2026-12-23-frontal-depth-diagnostic.md`: a single box's frontal depth is flat).

## Goals

1. **The primitive.** A cylinder with state θ = (cx, cy, H, r), four DOFs and no yaw, run on the shared `PersistentEngine`.
   - H is the top, under the existing vertical span: floor-standing [0, H], or resting on a support [z0, H], as OF1 does for the
     cup.
2. **Exact cylinder geometry in every term that runs live today:**
   - the camera point term: SDF and its Jacobian, and the ray-entry (range) form where the box term uses it;
   - the camera top anchor;
   - the LiDAR beam term: the ray's closest approach to the solid, hit probability and crossing;
   - the θ-only terms: room containment, wall attachment, non-interpenetration.
3. **A synthetic test whose rules are fixed below:** bottles on tables and floor cylinders.
4. **Boxes bit-identical:** every existing test passes, and existing replay rows reproduce exactly.

## Non-goals (this design)

- **Live wiring into the countable agent:** tracker, fitter, DSR publishing, existence carve, dashboard. That is phase 2, after the
  synthetic test passes. It decides how a 4-DOF belief is published; DSR carries w, h, yaw today.
- **Replacing `bottle_concept`.** It keeps running.
- **The faces term for cylinders** (off live) and the combined likelihood.
- **Rounded boxes** (approach B).
- **Webots bottles.** These come as an amendment after the synthetic test passes. They need new recordings, and the simulator
  start is announced first.

## Anti-goals

- **A yaw or a w/h pair in disguise.** No penalty-tied DOFs (approach C, rejected).
- **A second implementation the agent will not run.** The test must solve with the same belief class the agent will use in
  phase 2 (lesson: the bench must run the agent's code).
- **Any change to a box path's numbers.**

## Approaches (owner picked A)

- **A. Own primitive, own 4-DOF state.**
  - Honest DOF count; every kernel is closed-form.
  - Cost: a second engine model and belief class.
- **B. Rounded box with card-set corner radius.**
  - The most general shape.
  - The hardest ray geometry, and a fully round one keeps an unobservable yaw.
- **C. Cylinder inside the 6-DOF box state, w = h and yaw held by priors.**
  - The least code.
  - A constraint imposed by penalty, and the reported yaw σ is the prior's.

## Model

**State and span.**
- θ = (cx, cy, H, r).
- z-span from `rc::countable::VerticalSpan`, unchanged: zc = (z0 + H)/2, hz = (H − z0)/2, with z0 = 0 or the support base.
- Support is declared per card as today. The bottle card says `resolved`: the support is chosen per instance.
  - For the test, a known table top is staged as the `rests_on` base.
  - Choosing the support per instance (the bottle agent's MAP over tables) is phase 2.

**Geometry kernels.** A new header next to `parts_geometry.h`, pure functions in double, each with an analytic Jacobian in θ:
- **SDF of a capped vertical cylinder.**
  - With q = (‖p_xy − c‖ − r, |z − zc| − hz), sdf = min(max(q₀, q₁), 0) + ‖max(q, 0)‖.
  - On the axis (‖p_xy − c‖ = 0) the radial direction is undefined. The Jacobian takes the radial component as 0 there, so the
    point informs r and not c. That is exact for the energy's symmetric minimum.
- **Ray entry.**
  - For o + t·u: the side surface by the xy quadratic, the caps by their planes, and the first valid t.
  - The camera range residual is t − ρ, as `camera_face_range` gives for boxes.
- **Beam ray.** What `beam_ray.h` needs per ray:
  - the signed closest approach d between the ray (up to its range) and the solid: d < 0 inside;
  - the along-ray crossing t;
  - their Jacobians in θ.
  - In xy this is a line–circle problem, combined with the z extent the way the box kernel combines its slabs.
- **Support function.** h(u) = c·u + r, for any horizontal unit u. This is what the θ-only terms read.

**Terms.**
- **Camera points.** The same mixture as boxes (box / clutter / wall, the same responsibilities and noise model), with the
  cylinder SDF. Where the box term uses the ray-entry range form, the cylinder uses its ray entry. The selection rule is the
  same.
- **Camera extras.**
  - The top anchor (2d) on H is unchanged.
  - The depth-observability boosts (`depth_unobs_precision`, flush and footprint boosts) do **not** apply. They exist because
    a box's depth can be unseen; a cylinder's cannot.
- **LiDAR.** The same beam model (hit probability Φ(−d/σ_s), Student-t crossing error, four-case mixture with membership m), on
  the cylinder kernel.
- **θ-only.**
  - Containment: per wall, the gap is the wall distance minus h(n), and the same one-sided hinge applies.
  - Attachment: the card's wall-flush prior, if the card declares one, with standoff = the wall distance of h(n). The bottle card
    declares none.
  - No room-axis term, no flush/parallel terms (there is no yaw).
- **Non-interpenetration.** The existing disc outline: NI1's rounded box with ρ = r and w = h = 2r. No new code beyond the
  mapping.
- **Priors.** The card's [prior.radius] (mean, std) and [prior.height]. Position as for boxes.
- **Latents.** Shape latents and per-view biases are 4-dimensional.
  - The chain common mode maps the robot's (x, y, yaw) error onto (cx, cy) only, by the same lever as `view::chain_B`, with the
    yaw and size rows removed.
  - No proportions (kProportions = 0).
- **Engine hooks.**
  - kYaw = −1, which the engine already supports ("−1 = none").
  - No mode period, no quarter permutation; canonicalize is the identity.
  - `in_support`: H − z0 > 0 and r > 0.

**Card.** [model] shape = "cylinder", state = ["cx", "cy", "H", "r"], [prior.radius] and [prior.height]. The bottle card
already states a radius (0.031 m) and height (0.20 m) as measured sim values. It gains std values with sources, written as the
concept loop writes cards; any std not sourced is flagged.

**Belief class.** `CylinderBelief` in `countable_concept/src/`:
- it holds `PersistentEngine<CylinderEngineModel>` and a `CylinderState`;
- it takes the same `CountableFrame` the box belief takes;
- it gives a persistent update per frame and the data energy the replay's joint solve uses.

In this phase it is driven by the replay tool and the synthetic harness, not by the agent.

## Data and test

**Dumps.** The multiview harness renders cylinders as well as boxes: camera depth, mask and LiDAR, all ray-cast exactly.
- Tables are rendered boxes: they occlude, return LiDAR hits and stay out of the mask.
- Frames are staged by the existing pipeline. Where staging reads the box belief's state (point band, staged rays), it is fed
  the cylinder's bounding box, so no measurement is lost to box-shaped selection.
- The replay runs `CylinderBelief` on the dumps.

**Sets** (perfect masks M0; looks V1 = frontal only, and V5):

| set | object | n | draws |
|---|---|---|---|
| B | bottle on a table (0.8 × 0.6 × 0.75 m) at a random point of its top | 20 | r ~ N(0.031, 0.005), H_own ~ N(0.20, 0.03) |
| C | floor cylinder, free placement | 20 | r ~ U(0.15, 0.30), H ~ U(0.40, 0.90) |

**Tolerances:**
- B: the bottle's published precision demand, σ\* = 1.29 cm, on cx, cy and r (bottle_dof.h). H is reported only, since the card
  publishes no σ\* for it.
- C: 2 cm on every DOF, the furniture tests' tolerance.

**Rules** (fixed before any run):
- **R1, truth is stationary (V5).** The data-energy minimum started at the truth stays within tolerance in at least 18/20 per
  set. (18/20 is a reporting rule that allows two draws; flagged.)
- **R2, solve accuracy.**
  - V5: the joint solve from birth is within tolerance in at least 18/20 per set.
  - V1 (frontal only): cx, cy and r are within tolerance in at least 18/20. This tests "no hidden depth" for cylinders.
- **R3, boxes untouched.**
  - Every existing ctest passes.
  - The frontal joint-solve rows of 4 existing dumps reproduce bit for bit: syn_wall00, syn_fridge00, sofa_wall1_true_live,
    armchair_free1_true_live.
- **R4, kernels.** Each kernel against a brute-force reference on 10⁴ random cases:
  - the SDF against dense surface sampling (|error| < 1e-5 m);
  - the ray entry against bisection;
  - the beam closest approach against dense sampling along the ray;
  - every Jacobian against central differences (relative error < 1e-4).

**After R1–R2 pass:** an amendment adds the Webots bottles (new recordings, simulator announced first) and phase 2 (live wiring).

## Calls made after the builder check (mine, for the owner to check)

1. **Beam term.** The beam kernels become generic over the primitive and the state width.
   - `BeamPart` is box-shaped with a 7×6 Jacobian today, and the templates assume NT = 6 plus proportions.
   - The cylinder gets its own per-ray kernel and an N-column Jacobian.
   - The builder may change the templates' signatures, provided the box instantiation computes exactly what it does today (R3).
     Embedding the cylinder in the 6-DOF layout is rejected (anti-goal).
2. **Engine fix.** `persistent_engine.h:2249` writes `Mo(kYaw) = 0` unguarded in the spike-and-slab outlier branch. That is an
   out-of-bounds write for kYaw = −1. It is guarded like the other yaw sites (`if constexpr (kYaw >= 0)`). Boxes are unaffected
   (R3).
3. **Frame.** The cylinder uses `CountableFrame` as is.
   - The fields with no meaning for it are ignored: room axis, chain yaw entry, flush/parallel.
   - The robot-chain common mode maps (x, y, yaw) onto (cx, cy) only.
   - The size common mode `chain_cov_size` (a scale error on size) maps onto (H, r), the cylinder's size DOFs, with the same
     variance the box puts on (H, w, h).
4. **Hooks.**
   - Process noise, `apply_constraints` and `class_prior_mean` are the box's rules restricted to (cx, cy, H), with r taking the
     box's footprint entries.
   - No constant process noise is added.
   - The planner's offer path (`HasOfferContext`) is not implemented in this phase. It belongs to phase 2.
5. **Staging and support.**
   - Staging reads the cylinder's *current estimate*, as box staging reads the box belief's state, never the truth. Its
     bounding box is w = h = 2r.
   - The table top is staged as OF1 stages a support, with a finite base variance. The synthetic table's top has σ = 1 cm, a
     stated stand-in for a table belief's RT z variance, so support error reaches H and r.
6. **Failing a rule.** Any failed rule stops the Webots amendment and phase 2 until the owner decides. That includes B failing on
   r at σ\* = 1.29 cm, which is tight on a 3.1 cm radius: the tolerance is the consumer's stated demand, not a fitted bound.

## Left to the builder

- File layout, and how `beam_ray.h` takes a second primitive. Options include a primitive tag on `BeamPart` or a per-primitive
  kernel template. Whatever is chosen must keep the box path bit-identical (R3).
- How the multiview harness gains cylinders and tables, and how staging gets the cylinder's bounding box.
- The replay flag that selects `CylinderBelief`.

## Amendment (owner 12-23): one primitive interface

The geometry kernels sit behind one primitive interface: SDF, ray entry with silhouette margin, and outline support, each with
its gradient in the primitive's own parameters. The object model maps its θ to them.
- The interface carries both the cylinder and an upright box, so a card can later mix primitives in a union.
- The LiDAR kernel works for any convex primitive through its SDF.
- Unions need the first-crossing order over parts, and stay with the separate design queued for the ray-based union term.
