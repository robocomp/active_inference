# Precision on demand: view on the owner's comment (Fable, 2026-12-22)

Read-only. Nothing run. I read the gate spec (`docs/superpowers/specs/2026-12-22-joint-solve-gate-design.md`) and its amendment.

## 1. Does it change the recommendation or the rules?

**The recommendation stands, and gets cheaper.** A joint solve over a few chosen looks is exactly "a precise fit under
attention". It runs once per approach, so run time matters much less, and no fixed-lag smoother is needed.

**The rules stay.** Under the owner's framing a different deciding rule would have been right, and I say so without proposing it:
- The gate asks for width, depth and centre from all looks. Precision on demand needs less: the faces towards the robot
  (near face, width, yaw) at the approach view.
- Depth from a frontal look is not in the data; the multi-view test found the same for ±45° (`multiview-mask-experiment`,
  last reading). So the gate is stricter than the task, and it can fail on depth while the frontal arm is good enough to dock.
- R3 (honest σ) and R4 (a bad look moves nothing by more than 1 sd) are right in either framing. R4 *is* the owner's
  asymmetry, stated as a test. The present engine fails it: 14 and 8 of 24 (`webots-masks-boxer`).

One correction to the comment: a frontal stop gives the best evidence for the near face, width and yaw, not for depth.
The best look depends on which quantity the task needs.

## 2. The asymmetry in the model, without gates

It is not about approaching or receding. It is about what each look can measure. It belongs in three places, each with one job.

**Likelihood precision: what one look is worth.** Mostly present already (`LIKELIHOOD.md` §3.1):
- range ρ: lateral σ grows in proportion to it;
- incidence ψ on each face, and the grazing factor 1/|sin β|;
- a cut or hidden side: a one-sided bound, read from the datum, not from the estimate (rethink §1.2);
- ego-motion: the variance already added to R.

**Latent structure: what a poor look may not do. This is the missing part.**
- Today a far look still brings thousands of LiDAR nats; only a per-look bias of fixed size bounds it.
- That bias's prior variance should be derived from the same covariates:
  - mask boundary error in metres = pixel error × ρ / f (measured: sd 2.1 px);
  - robot pose error × ρ (the lever arm);
  - shape misfit projected on the faces that look sees;
  - the cut fraction.
- Then a far, oblique or cut look adds at most 1/σ_look² to the geometry, however many rays it has, and that tends to
  zero smoothly. Its hit or miss still enters existence in full. "Counts only as existence" falls out; nothing is switched.
- No forgetting when the robot leaves: a good posterior simply outweighs poor looks.

**Action selection: getting the good look.**
- Run the same σ model forward. For a candidate pose, render the visible faces (`rc::vis::visible_part`), predict σ_look,
  and take the expected drop in uncertainty of the quantities the task needs.
- "Required precision" is the precision of the task's preference on the robot–object pose, for example a docking
  tolerance. With no interaction pending, the gain is worth less than the drive, and the robot does not go. No threshold.
- Attention grading the masks is the same prediction applied to a look already taken.

## 3. Minimal architecture

- **Always on:** existence, class, centre, yaw and front; size from the class prior with its own σ. This is option 3, and it is honest.
- **Under attention:** orient, approach, stop; one joint solve on the existing energy over that look, plus a second
  oblique look when depth is needed; write θ and σ; hold.
- **Estimator:** the joint solve, if the gate or its frontal arm supports it. A per-look box only as a starting point,
  if the solve fails from birth. Boxer only if the box is right and σ is not.

**What the frontal arm must show** (report-only; these are readings, not rules):
1. Width, cross-view centre, near face and yaw close to the all-looks solve, reached from birth with the right front.
2. Depth σ wide, near the prior's, with the truth inside. A tight, wrong depth means the unseen rear face is counted as measured.
3. All looks no worse than the frontal look alone. If adding looks hurts, the per-look error of §2 is the missing term,
   and that is the next design, not a new estimator.
4. Width without the camera's 6.5 cm shrink. With one look, the shape latent and the bias cannot be told apart, so this
   is the arm's weakest point.

## 4. Addendum: grading the masks (owner's second point)

Owner: the object's nominal epistemic affordance already drives the robot to the view; only the mask grading is missing.
I agree with the first half. On the second, most of the grading is already designed in this branch; three specific
pieces are missing (c).

### (a) A principled form

Do not centre a bump on the nominal pose. A bump needs a width, and the width would be fitted. Derive the grade from
the measurement geometry, per face k of each look:

    I_k = m_k / σ_k²      σ_k² = (σ_px · ρ / f)² / cos²ψ_k + ego-motion variance + the look's shared variance

- ρ is the range, ψ_k the incidence on face k, m_k the probability that the face's end is seen and not cut.
- Every term has a source: `sensor_var.h::camera_shared_var` (range and obliquity), the ego-motion variance, `LIKELIHOOD.md` §3.1.
- The peak needs no parameter. Closer is better (σ grows with ρ) until the object no longer fits the image, where
  P(cut), computed from the size prior and the pose σ, pulls m_k down.
- So the affordance's nominal pose should be the maximum of Σ I_k over the faces the task needs. If the two disagree,
  move the affordance; do not tune the grade.
- The grade is per face, not per frame. A side view is the best view of the side face, and is the only way to correct
  a depth the frontal view never saw.

### (b) Too sharp against too broad

- **Too sharp.** Existence is not lost: it reads only the association outcome (`frame-information-by-view-design` G0).
  The real costs are that a wrong fixation is never corrected, and that an object the robot cannot approach stays at
  the prior for ever.
- **Too broad.** σ collapses from views that carry little, and truth falls outside 2 sd.
- **The existing rules bracket it without a new number.** Too broad fails R3 (over-confident). Too sharp passes R3 and
  fails R2 (no better than the prior).
- **Warning.** "Width worse with 5 views than with 1" happened with perfect masks and five good, uncut viewpoints
  (`multiview-mask-experiment`, point 3). That is a bias with one sign entering afresh at each viewpoint, not an excess
  of information. Grading σ will not cure it. Diagnostic arm (a) of the gate tests exactly this.

### (c) Is the existing view-condition design already this?

In intent, yes. `specs/2026-12-20-frame-information-by-view-design.md` G0 ("fixation") is the owner's statement, with
still (ego-motion), uncut (per-side censoring) and frontal (face incidence) as the three factors. Missing:

1. **Cut is read from the estimate, not from the mask.** m_k is rendered from the current box, so a shrunken box
   declares its own cut edge fully seen (rethink §1.2). Masks also stop 1–3 px short of the border.
2. **The LiDAR is not graded.** It is still one term per ray: about 1900 nats on `sofa_25` against 2.5 for the camera
   faces (`LIKELIHOOD.md` §3.2, GAP). Grading the camera alone grades the minor channel.
3. **Nothing holds the error that is the same in every view.** The camera's 6.5 cm shrink belongs to the object and
   the mask, not to the viewpoint. The view kernel resets the bias at each new view, so each graded look re-enters it.
   The joint solve handles it with one shape latent for all looks.
4. Nothing ties the affordance's nominal pose to the grade's maximum (a).

Items 1 and 2 are the grading work. Item 3 is why I would still wait for the gate before building either.
