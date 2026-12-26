# LiDAR beam kernel: find and remove the bias at the truth (design, 2026-12-24)

Status: draft for the owner. Worktree view-information. Follows the cylinder results
(`docs/superpowers/results/2026-12-23-cylinder-primitive.md`, open finding 1).

## 1. Why

The LiDAR beam kernel scores each ray against the object model. On noise-free rays its minimum is NOT at the true object:

- **Cylinder:** +5 mm along the (cy, r) valley on a 3 cm bottle, as measured by `beam_valley_min` in
  `countable_concept/tests/cylinder_belief_test.cpp`.
- **Box:** +1.5 cm through the same convex kernel. The T5 ruling in the cylinder ledger recorded this.

The valley is the direction that keeps the front surface fixed: the centre moves back and the body grows by the same amount. The rays fix
the front well and the depth only weakly, so a small pull in the kernel becomes a centimetre-scale error in depth and size. On the bottles,
that pull is the same size as the errors that fail rule R1 (probe 13/20).

The owner asked earlier whether the true configuration is a stationary point of our likelihood. For the LiDAR term, this measurement says
no. A likelihood whose minimum is off the truth on perfect data will bias every object that relies on it, whatever else we fix.

## 2. What the kernel assumes today

`common/ai_belief/beam_convex.h` (cylinder, any convex primitive) and `beam_ray.h` (the production box kernel the furniture runs) share
one model per ray (`beam_convex.h:5-9`):

- The surface the ray meets is the object's δ-level set, with **δ ~ N(0, σ_s) drawn independently for every ray**.
- σ_s = `Model.ModelSigmaM` = 0.010 m in every agent config ("residual model/surface std floor").
- The ray hits with probability π = Φ(−d/σ_s), where d is the smallest signed distance along the ray. Given a hit, it returns at the
  crossing t(δ), plus Student-t range noise.

So the model says each ray sees its own randomly inflated or shrunk copy of the object, 1 cm either way.

## 3. Three possible causes

Each cause predicts something different, and each can be tested offline without any tour or T9 data.

- **H1, numerical.** The quadrature (panels in δ, Gauss–Legendre nodes, the graded mesh toward d) misplaces the minimum. R4 measured the
  energy to about 1e-4 relative, but even a small systematic error moves the minimum of a nearly flat valley.
  - *Prediction:* a high-precision reference integral has its minimum at the truth, and the kernel's minimum moves when the node count
    changes.
- **H2, model–data mismatch.** The model is self-consistent: on rays drawn from the model itself (with the per-ray δ), the expected score
  at the truth is zero. But real rays, and our noise-free test rays, carry no independent per-ray δ. The object's shape error, when there
  is one, is shared by all the rays of a view.
  - Near the rim, a per-ray δ of ±1 cm makes the expected hit pattern of a curved or cornered body differ from its true silhouette. This
    is the same mechanism that sank soft silhouette Revision 1: a blurred boundary is asymmetric where the outline curves or has corners.
  - *Prediction:* the bias grows with σ_s / (size of the body), and it vanishes as σ_s → 0. That fits a large bias on a 3 cm bottle and
    a small one on a 25 cm floor cylinder.
- **H3, a derivation error.** The model is not self-consistent: the expected score at the truth is nonzero even on rays drawn from the
  model.
  - *Prediction:* that check fails.

## 4. Step 1: diagnose (the measurements come before any fix)

A standalone test, `common/ai_belief/tests/beam_bias_test.cpp`. Each check is run on three bodies:

- a bottle: r = 3 cm, H = 25 cm;
- a floor cylinder: r = 25 cm;
- a box: 0.8 × 0.5 × 0.7 m.

Each body is seen from the camera and LiDAR geometry of the existing cylinder tests, at ranges of 1.2, 2.4 and 4 m.

The checks:

- **D1, reference integral (tests H1).**
  - Compute the energy along the valley with an adaptive high-precision integral over δ, with a relative tolerance of 1e-10.
  - Compare its minimum with the kernel's.
  - Repeat with kConvexNodes = 24.
- **D2, self-consistency (tests H3).**
  - Draw 2000 ray sets from the model itself: δ per ray, a hit with probability π, the range from St.
  - Average the gradient at the truth.
  - It must be zero within 3 standard errors on every DOF.
- **D3, noise-free bias curve (tests H2).**
  - Find the valley minimum on noise-free rays for σ_s ∈ {2.5, 5, 10, 20} mm, on each body.
- **D4, production box kernel.**
  - Run D1 and D3 for the box through `beam_ray.h` (`accumulate_beam_rays`), the code every live furniture agent runs.
  - This answers whether the furniture's LiDAR depth is biased today, not only the cylinder's.

The test prints a table for each check. It asserts nothing until step 2 has been chosen.

## 5. Step 2: the fix, decided in advance by what step 1 shows

- **D1 shows a gap (H1):** fix the quadrature where D1 locates the error, for example panels at the rim or more nodes near d. The model is
  unchanged.
- **D2 fails (H3):** find the wrong term, against `beam_ray.h`'s derivation, and fix it. The model is unchanged.
- **D1 and D2 are clean and D3 shows the bias grows with σ_s (H2):** a model change, per approach B below.

### Approaches for H2

- **A. Shrink σ_s to the sensor's own noise.**
  - σ_s would become the LiDAR's real per-ray position noise, measured on the Webots LiDAR (the D3 curve says how far down it must go).
  - Shape error would be left to the shape DOFs, which are already estimated.
  - *Cost:* the hit probability becomes nearly hard. The kernel gains the pixel-scale ripple and the steep gradient at the rim that
    blocked silhouette Revision 2. It also drops the tolerance that keeps a slightly wrong model from being punished ray by ray.
- **B. Make the surface offset shared per view, not per ray (recommended).**
  - Split today's σ_s in two:
    - a small per-ray sensor noise σ_ray, measured on the Webots LiDAR as in A;
    - one offset δ_v per view, δ_v ~ N(0, σ_shape) with σ_shape = 1 cm (today's value), shared by all the rays of that view.
  - Marginalise δ_v by Gauss–Hermite quadrature over the whole view, so the term computed per view is
    E_v = −log ∫ Πᵢ p(ρᵢ | θ, δ) N(δ; 0, σ_shape) dδ.
  - This is the codebase's own pattern for correlated evidence: the common-mode term instead of independent per-point noise, as with
    Woodbury for mask points and the range-growing covariance for distant views.
  - On noise-free data the shared offset is fitted at δ_v ≈ 0, so the rim sees the true silhouette and the bias should vanish (to be
    shown by D3).
  - *Cost:* a per-view integral of ~8 nodes. Each node is the existing per-ray loop with σ = σ_ray, so it costs about 8× the current
    term. Over a frame's few hundred rays, that is an estimated few ms, to be measured.
- **C. Subtract the bias.**
  - Rejected: a correction fitted to the bias measured on noise-free data is a fitted bound in disguise, and it breaks as soon as the
    geometry differs.

## 6. Pass rules (fixed before any run)

1. **Zero bias.**
   - On noise-free rays, the valley minimum must be within **1.3 mm** of the truth for all 3 bodies at all 3 ranges.
   - Why 1.3 mm: it is 1/10 of the strictest tolerance the cylinder spec sets (bottle, 1.29 cm). A kernel bias below that cannot decide
     a rule on its own.
2. **No loss of gradient quality.** The existing FD checks in `beam_convex_test` and `primitive_test` (cylinder), and the box kernel's
   tests, still pass with the same bars.
3. **Boxes no worse.**
   - Rerun the noise-free box T5 case and the r3_rows check.
   - The ctest failure set must be the same 6 pre-existing failures.
   - If step 2 touches `beam_ray.h`, the box replay arms (S1/W/F/MPB, faces off) are rerun with the paired P2 rule against N2, and
     nothing may "hurt".
4. **Then, once:** rerun cylinder set B with its unchanged tolerance (1.29 cm on cx, cy, r) and report R1 and R2 V5. This is scored
   once, by the committed scorer.

If D1–D3 show no bias source that a step-2 branch removes, stop and report. No other fix is tried without coming back to the owner.

## 7. Separately: bottle height +16–19 mm

This is a report-only DOF, and the check runs before the set-B rerun:

1. Compare how the T9 truth defines H for set B with what the model's z1 is. Read `tools/cylinder/run.py`'s truth writer and
   `cyl_gen.sh` (or the generator in use) against `prim::Cyl`'s (z0, z1) and the card's support height.
2. If they differ, the fix is in the truth definition or the support plane, stated in the results, and the scorer is not changed after
   seeing data.
3. If they agree, the offset is a model finding and is reported, not fixed here.

## 8. Not in scope

- The frontal-only rule R2 V1: a single frontal look cannot observe depth (results doc, set C). That is recorded as a limit of a single
  view, not fixed.
- Live wiring (phase 2) of floor cylinders: it proceeds per the owner's call, independent of this design.
- Any tolerance change.

## 9. Left to the builder

- The integrator used for D1, as long as it reaches 1e-10.
- How the D2 draws are generated, as long as they come from the model of §2 exactly.
- The Gauss–Hermite node count for B, as long as it is shown converged at 1e-6 relative in E.
