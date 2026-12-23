# Soft silhouette — a symmetric mask likelihood (design, 12-23)

Owner 12-23: "yes, write the soft-silhouette design and run it", after P5
(`results/2026-12-23-complement-samples.md`) confirmed the mask complement's built-in shrink bias.

## The defect, stated as a model error

The mask complement (`countable_mask_complement.h`, LIKELIHOOD.md §3.1.3) sums over **samples on the model's own surface** and
charges each one c·(−log(1 − aκ)), where c = 1 − Φ(s/σ_px) is the probability that its pixel is outside the mask. Two things
make it biased:
1. **Only one half of the pixel likelihood is scored.** It charges "model says object, mask says not". The other half, "mask
   says object, model says not", is left to the point term. For a union of parts that term is the nearest-face SDF, which has no
   notion of silhouette coverage: a mask point just outside the model's outline sits near a face and is cheap.
2. **The scored set moves with θ.** Shrinking the box removes outline samples from the sum, which is cheaper by construction
   because every outline sample pays c ≈ ½.

Making only the model's coverage a soft (a → a·Φ(d/σ)) does not fix either: a shrinking box still stops paying. The fix has to
score both halves, over a pixel set that does not depend on θ.

## Approaches considered

- **A. Per-pixel Bernoulli over a fixed ROI, both labels (chosen).** The standard render-and-compare silhouette likelihood. It is
  a proper scoring rule: in expectation, it is minimised when the predicted coverage matches the true coverage, so a correct
  outline is not penalised.
- **B. Keep the surface samples, add a matching outward term on mask points near the outline.** Two halves on two different
  sample sets; their balance depends on sampling densities. Rejected: it fixes the symptom by tuning two densities against each
  other.
- **C. Drop the complement.** P2 showed it is what holds a single box's depth (fridge −17.5 cm). Rejected.

## The term (A)

For one frame, with the mask's camera (origin o, the recorded intrinsics and `zed_T_room`):

**Pixel set.** A grid at the mask raster's stride over the ROI = the bounding box of (mask pixels ∪ the model's projected
silhouette at the state the update is staged from), dilated by 8σ_px (the beam's `kBeamFarSigmas` numerical floor). Fixed for the
whole update, so every evaluation within it sums over the same pixels. Each pixel u stands for stride² pixels.

**Observed label** (as today): c_u = 1 − Φ(s_u/σ_px), s_u = `signed_px(u)`, σ_px = `projection_sigma_px` at the pixel's
predicted range (the model's entry range when the ray meets it, else the closest approach).

**Predicted coverage.** p_u(θ) = V_u · (1 − τ) · Φ(d_u(θ)/σ_px).
- d_u = f_px · max_b m_b(u)/ρ_b: the signed pixel distance from u to the model's silhouette, positive inside. m_b is the existing
  silhouette margin of the ray through u against solid box b (`parts_geometry.h camera_box_rays`, the EC1 ray form, which
  already iterates the parts of a union); the union's silhouette is the max over parts.
- The **same σ_px on both sides**: the model's outline and the mask's edge are uncertain through the same projection chain.
- V_u, τ, P_in as in the complement (occluders, transmission, disc outline), evaluated at the model's entry point on the ray.

**Energy**, the label's likelihood against "no object at this pixel", with ε = `Model.MaskPixelErrorRate`,
κ = (1 − 2ε)/(1 − ε), κ_in = (1 − 2ε)/ε, and a per-pixel constant so that E_u ≥ 0:

```
E = Σ_u  w · [ c_u · (−log(1 − p_u κ))  +  (1 − c_u) · log((1 + κ_in) / (1 + p_u κ_in)) ]        w = stride² / px_per_point
```

- The first half is today's complement, now over a fixed pixel set and a soft coverage.
- The second half rewards covering a pixel the mask marks as the object; it is what pushes outward.
- At a correct outline (c ≈ p ≈ ½) the two halves' derivatives cancel to O(ε): no shrink and no growth in expectation.
- w makes a pixel weigh what a camera point weighs, as the complement does.
- The constant (1 − c_u)·log(1 + κ_in) does not depend on θ; it only keeps each E_u ≥ 0, so the GN can use r_u = √(2E_u).

**No double counting with the point term.** With the term on:
- the complement is off (this replaces it);
- the ray form of the point term keeps its range residual and drops its silhouette factor log Φ(m/σ_lat), which this term now
  carries.
The nearest-face form is unchanged (it has no silhouette factor).

**Gradient.** As the complement: central differences of the residual vector over θ at `fd_eps`, Gauss–Newton on r_u.

**Flag.** `Model.SoftSilhouette` (default false); replay `--soft-silhouette`. Flag off ⇒ bit-identical (R3 rows 4/4, ctest).

## Test (rules fixed before running)

Arm **D3** = `--soft-silhouette`, `--front-diag`, on S1 (20 synthetic wall sofas), W (16 Webots), F (20 fridge boxes) and MPB
(20 backrest-less masks), compared with D0 (today) and D2 (complement off) from P2/P3, using P2's paired per-DOF rule
(helps / hurts / neutral: ≥ half the scenes and the median's sign).

**PASS** needs all of:
1. **The bias is gone** — S1: median camera depth offset at the truth (LT row) within ±2 cm (D0: −30.1 cm; 2 cm = the
   diagnostic's grid step and depth-wrong threshold).
2. **Box depth kept** — F: depth h is not "hurts" against D0.
3. **The sofa is better** — S1 and W: depth h "helps" against D0.

Report-only: all other DOFs vs D0 and D2; MPB height (D0: −5.8 cm 20/20); the per-frame cost of the term.

Unit tests with the code:
- FD check of the residual Jacobian;
- **zero-bias check**: an exact single box and a two-part union rendered from the model itself, at the truth: the gradient of E
  along the depth line is ≤ 1 % of the complement's on the same frame;
- flag off: bit-identical.

## Non-goals and constraints

No other term changes. The work goes on branch `probe/complement-union` (worktree `../mask-probe`), so the cylinder plan's work is
untouched; it is ported to `feat/view-information` only if it passes and the owner agrees. One run, one scoring.
