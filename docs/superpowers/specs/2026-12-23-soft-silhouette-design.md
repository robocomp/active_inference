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

---

## Revision 2 (12-23 evening): hard model silhouette, soft observed mask

Owner 12-23: "yes, revise the soft-silhouette design to the hard-model form". Two things forced the revision.

**What failed.** The first implementation (probe branch 07798775) failed this design's own zero-bias test. At the truth, its depth
gradient was 4–10 % of the complement's, not ≤ 1 %, and the residual sat at the box corners. The cause is the model side's blur. With
p_u = Φ(d_u/σ_px) and d_u the max of facet margins, the blurred model is not symmetric about its outline near a convex corner. A
score that is linear in p_u then puts its minimum off the outline. The external review (CORTEX-review, 12-23, §4 and
evidence/image-domain.md) reached the same conclusion independently. Its two-sided pixel score, with a HARD predicted union and a
soft observed mask, had zero depth bias on the exact sofa in both views. It was also identical for a box, two or four slabs, and a
coincident duplicate.

**What was wrong in the premise.** Every recorded tape was made with `Model.FaceObservations = true`. With faces on, the
complement was never in the objective of the D0 arm (camera_points_off → face term only), so P2/P3/P5's attribution of the sofa's
30 cm pull to the complement is withdrawn. The complement's own bias is still real as a property of the function (P5; the
review's direct evaluation: −300 mm frontal at 6×6 samples, +70 mm at 48×48, −240 mm at 30° at any density). The test arms below
therefore run with face terms OFF, so that the complement or its replacement is really in the objective.

### The term (replaces "The term (A)")

The pixel set, the observed label and the weights are as before:
- ROI fixed for the update;
- c_u = 1 − Φ(s_u/σ_px), the probability that pixel u is outside the mask;
- w = stride²/px_per_point.

**Predicted label, hard.** h_u(θ) ∈ [0, 1] is the fraction of the pixel's grid cell, a stride × stride square, that the model's
visible union covers. It is computed as the cell integral of the silhouette, not a blur: h_u = clamp(½ + d_u/stride, 0, 1), with
d_u = f_px·max_b m_b(u)/ρ_b the signed pixel distance to the union's outline, positive inside. This is the exact area fraction for
a straight outline, with an O(stride²) error at a corner cell. The clamp is the cell's own boundary, not a tuned threshold.
- The model's outline carries no σ.
- The observation's edge uncertainty stays in c_u, where it belongs.

**Energy.** Per pixel, the Bernoulli likelihood of the soft observed label given the predicted label p_u = V_u(1 − τ)·h_u, with κ
and κ_in as before:

```
E = Σ_u  w · [ c_u · (−log(1 − p_u κ))  +  (1 − c_u) · log((1 + κ_in) / (1 + p_u κ_in)) ]
```

**Zero bias by construction.** With V = 1 and τ = 0, a covered pixel costs D_u = (2c_u − 1)·L relative to an uncovered one, where
L = log((1 − ε)/ε). D_u changes sign exactly at c_u = ½, the mask's edge. So the minimum puts the model's outline on the mask's
edge, with no shrink and no growth, up to the O(stride²) corner-cell term. This is the property the first form lacked.

**Invariants this form must show (review §10.B):**
- **I-a, bounded information.** Halving the stride quarters w and quadruples the cell count, so E converges with resolution. A
  coincident duplicate part leaves max_b unchanged, so E is identical.
- **I-b, visibility.** Hidden parts don't change the union's outline. Each pixel is scored once, whatever the decomposition.

**Gradient.** As before: central differences of the residuals r_u = √(2E_u), with Gauss–Newton. Only the cells within one cell
plus fd_eps of the outline, and the cells whose V_u or τ change, have a non-zero derivative. The implementation may skip the
others as an exact optimisation, if it proves they are constant.

**Flags.** `Model.Silhouette` (default false), replay `--silhouette`. The soft form of revision 1 is removed (it stays in git
history). With the term on, the complement is off and the ray form drops log Φ(m/σ_lat), as before. With the flag off, the output is
bit-identical.

### Test (replaces the rules above; fixed before any of these arms is scored)

The arms all run with `--no-face-obs --front-diag` on S1, W, F and MPB:
- **N0** = complement, today's legacy camera path;
- **N2** = `--no-complement`;
- **N4** = `--silhouette`.

N0 and N2 were already running when this revision was written. Neither has been scored or looked at.

**Unit tests (must all pass before N4 runs):**
1. **FD Jacobian** of the residuals.
2. **Zero bias.** Exact single box and two-part union, mask rendered from the model. At the truth, |dE/d(depth line)| of the new
   term ≤ 1 % of the complement's on the same frame. Stride 2 and stride 4 both.
3. **Decomposition.** Box vs two depth slabs vs coincident duplicate: E equal to float rounding (relative 1e-6).
4. **Resolution.** E at stride 2 vs stride 4 on the exact box: reported, not gated. It converges as O(stride·perimeter/area).
5. **Flag off.** Bit-identical replay on syn_wall00, sofa_wall1_true_live and syn_fridge00.

**PASS for N4** needs all of:
1. S1: the median camera depth offset at T* (the LT row) is within ±2 cm.
2. F: depth h is not "hurts" against N0.
3. S1 and W: depth h is not "hurts" against N0.

Report only:
- "helps" against N0 and N2 on every DOF and set;
- MPB height;
- the per-update cost.

The bar is "not hurts" rather than "helps" for one reason: if the complement turns out unbiased once it is really in the objective,
an unbiased replacement cannot also be required to beat it. The bar is fixed before N0 is seen.
