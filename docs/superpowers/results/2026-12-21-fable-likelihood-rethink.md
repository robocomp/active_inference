# Rethink after the LiDAR-faces negative result (Fable, 2026-12-21)

Decision document, no code. Branch `feat/view-information` at `10483cfd`; nothing in the worktree or in `replay_tapes` was changed.
All scratch code, replays and the pre-registration file are in `/tmp/fable_rethink` (`PREREG.md` holds every expectation written before its run).
**[M]** = measured today on the tapes or read from the code. **[I]** = inferred, not measured.

Truth used: `sofa_11, 12, 17, 25` = one sofa 1.80 × 0.92 m; `sofa_13, 16` = an armchair 1.10 × 1.00 m that the detector labels "sofa".
"Width" and "depth" are the box's two horizontal sizes (`w`, `h` in the code). σ is the posterior standard deviation the engine reports.
z = (estimate − truth) / σ. "Within 2σ" means |z| ≤ 2. "Mean |err|" is the mean absolute size error over the 12 numbers (6 tapes × 2 sizes).
"Arm" = a replay configuration: `base` (camera faces, old LiDAR terms) and `lf` (camera faces + LiDAR faces A1–A3).

## 0. The one number that reframes the result

The sofa card's prior alone (1.95 ± 0.35 × 0.92 ± 0.08, no data at all) scores **mean |err| 0.205 m, 10 of 12 within 2σ** [M, arithmetic on card and truth].

| configuration (all replayed today, same six tapes) | mean \|err\| | within 2σ |
|---|---|---|
| prior alone, no data | 0.205 | 10 / 12 |
| `base` as committed | 0.304 | 4 / 12 |
| `lf` as committed (the A3 result) | 0.207 | 5 / 12 |
| `base` + LS (sofa card given its missing shape spread, §1.1) | 0.376 | 7 / 12 |
| `lf` + LS | 0.234 | 6 / 12 |
| `base` + LS + AX (room-axis prior corrected, §1.5) | 0.321 | 7 / 12 |
| `lf` + LS + AX | 0.238 | 7 / 12 |
| `lf` + LS + AX + faces as lower bounds only | 1.535 | 4 / 12 |
| offline prototype 1 (polar silhouette, camera only) | 0.404 | 4 / 12 |

No variant that uses the data is better than not using them. A3's "0.207 against 0.304" is an improvement over a baseline that was itself
worse than the prior. The score sheet never carried the prior-only row; it should from now on.

## 1. Root causes, on data

### 1.1 The error budget has no term of the right size (hypothesis (a): right about size, wrong about mechanism)

- The engine holds per-sensor shared errors as latent variables, so repeated frames do not shrink σ below a floor. That part works [M]:
  σ reaches its floor in 1–3 updates (`sofa_17` update 0: σ_w 0.021; `sofa_11` update 1: 0.018) and stays there. Evidence is not "re-counted
  as fresh" in σ.
- The floor is 1/√(1/0.0289² + 1/0.02²) = **0.0165 m** [M, from `kZedYoloBoundaryStdM` and `common_mode_size_std`]; observed plateau 0.015–0.021 m
  on every long tape. The real gap between "where labelled data end" and "where the object ends" on these tapes is 0.1–0.9 m.
- The latent meant for exactly that gap, the shape misfit (variance Δ²/12, Δ = the card's `[shape].layer_spread_m`), was **zero on every sofa tape**:
  the generated sofa card has no `layer_spread_m` line [M, PARAMS dump: `0 0 0 0 0 0`; bed tapes have `0.015 0.015 0.1 0.2 0.03 0`].
- Counterfactual LS [M]: give the sofa card Δ = (0.16, 0.16, 0, 0.304, 0.325, 0) from `2026-12-20-sofa-part-dims.md` by the chair card's rule
  (2 × arm width 0.078 × 1.95; back depth 0.355 × 0.916), nothing else changed. σ rises to 0.05–0.10 m, whole views come within about ±2.5σ,
  accuracy does not improve, and the cut views stay at −14 to −22σ. An honest floor is necessary and nowhere near sufficient.
- The look weights (tempering) sum to 3179 "looks" over `sofa_17`'s static stare and 3780 over `sofa_12`'s [M]. Only the latents cap their effect.

### 1.2 A cut view is read as a whole view (hypothesis (c): true, and the largest error)

- m_k, the probability that face k's position is measured, is computed by rendering **the current estimate**, not from the datum [M, code].
  `sofa_11`: the mask spans columns 1042–1278 of 1280 (it runs out of the image) and m is 0.85–0.99 for that side. `sofa_17`: mask columns 0–404,
  m ≈ 0.59 (LiDAR 0.27). Once the box has shrunk to the fragment, the renderer says the fragment's edge is fully visible, and the answer confirms itself.
- Masks stop 1–3 pixels short of the border (column 1276–1278) [M], so any exact border test also misses them.
- The raw scan knew better [M]: in `sofa_11` the LiDAR surface through the labelled rays continues unbroken for **1.64–1.72 m**, to both ends of
  the staged ray window, while the labelled part is 0.66 m and the engine ends at 0.39–1.07 m (truth 1.80).
- Result: `sofa_11` and `sofa_17` are wrong by 0.6–1.4 m in every engine variant above, and carry most of every mean.

### 1.3 The same data give a moving answer

`sofa_17`, `base`: the mask is identical for all 406 updates (26 875 points each) [M]. Over them the width goes 0.585 → 0.439, the depth 0.977 → 1.194
and the yaw 1.55 → 1.84 rad, while σ stays near 0.017: a drift of 10–15σ on unchanged input. The face statistic is computed in the estimate's own
frame, so it changes when the yaw changes, and extreme statistics carry no restoring information about yaw (the armchair's one-view cloud has its
minimum-area box at about 35°) [M]. [I]: yaw creeps, the extents follow, the capped update turns a creep into hundreds of small confident steps.

### 1.4 The trimmed edge estimate is biased inward (hypothesis (b): true)

`sofa_12`, parked in front of the sofa, 21 239 mask points [M]: depth extent max − min 1.18 m (17 wall points), 0.1 % quantile 0.92 (the truth),
1 % 0.83, 2.5 % 0.75. The engine's face pair gives 0.67–0.73 with m = 1.00 and σ 0.04–0.05. The last 10 cm of the sofa's depth is held by 26 points
(0.12 %), fewer than the 2.5 % the statistic trims as clutter. Width is unaffected (1.77). Any estimate that survives a fixed clutter fraction is a
count, and a count follows sampling density; this is the price of robustness, not a coding error. The camera term also lacks the grazing-angle
factor 1/|sin β| that A1 gave the LiDAR (β ≈ 4° here).

### 1.5 The room-axis prior has a second minimum at 45° (a pre-existing error, not in A3)

`countable_belief.cpp` 746–759: the residual is r = ¼ sin(4Δ), Δ = yaw − room axis. Its energy ½λr² is zero at Δ = 0°, 90° **and 45°**, with full
curvature at each [M]. `sofa_16`, `lf` ends at yaw 0.78 then 2.37 rad, which are 45° and 135° from the axis [M]. Counterfactual AX
(r = ½ sin 2Δ): with LS, `sofa_16` `lf` becomes 1.14 ± 0.064 × 0.98 ± 0.052 at yaw 92°, within 2σ, as predicted before the run [M].
AX without LS makes `lf` worse (0.562), so this is one confound of the A3 result, not its cause.

### 1.6 What is common to all of it

Three formulations (points + complement, face quantiles, my polar prototype) turn "the labelled data end here" into "the object ends here" with a σ
that contains sensor noise only. Where labelled data end is decided by the image border, an occluder, the detector, the object's concavity and the
trimming. Only one thing in a sensor's data says that an object really ends: **something farther away is seen just beside it**.

## 2. Is the face idea right?

- **Right:** a few envelope numbers per look, not thousands of points. Where the whole object is seen with free space on both sides
  (`sofa_25`; `sofa_12` width; `sofa_13, 16` under LS + AX) the faces land within about ±2.5σ at σ 0.05–0.10 m [M].
- **Wrong as built:** (i) every face is two-sided evidence weighted by a probability taken from the hypothesis; (ii) the statistic lives in the
  estimate's frame; (iii) the noise is the sensor's. My verdict of 12-20 (§3) specified exactly this; see §6.
- **Lower bounds only** ("the object reaches at least to its labelled data") is not a safe fallback: with nothing pulling in, contaminated labels
  push the box out to 7.90 × 4.04 m on `sofa_16` and 3.28 × 1.52 on `sofa_12` [M; I expected the opposite and wrote so before the run].
  In `sofa_13`, 21 % of the labelled LiDAR rays end on the floor [M].
- **The owner's "render the model and compare":** it is the correct generative statement. Compared pixel by pixel it is the retired
  point + complement term (each pixel a datum, concave parts biased). Compared robustly it reduces to envelope statistics; prototype 1 was that
  reduction for the camera (silhouette bearings and near range, constants all sourced, pre-registered) and was **refuted: 0.404 m, 4 / 12**.
  The comparison space was never the problem. The part of the owner's idea that no formulation has used is the **depth of the region around the
  mask**: the render predicts background beside the object, and seeing it is the evidence of an edge. That part I recommend (§3).
- **A per-ray version** (each ray must end inside the box and never pass through its core) failed its own synthetic test (a cut view of a true
  1.80 box returned 1.14 ± 0.09) and was not run on tapes.
- **A repeated static view is worth one look.** Its information is bounded by 1/σ_view², σ_view being the error shared by every frame of that view
  (pose, timing, mask boundary, shape misfit), however many frames arrive. The engine's latents already say this for σ; its mean does not obey it (§1.3).

## 3. The one recommended path

**Size is held by the class prior until a likelihood earns its way in through a test fixed in advance; one candidate gets one attempt.**

### 3.1 Now, without a new term (corrections of errors, about 1.5 days with replays)

1. Sofa card: add the missing `layer_spread_m` (values in §1.1, sourced). Any generated card without one should be rejected by the card generator.
2. Room-axis prior: r = ½ sin 2Δ.
3. Turn the size coupling of the face terms off (`--face-obs` size rows and LiDAR faces): position and yaw keep their data, size keeps its prior.
   Expected score: the prior row of §0. **Not measured inside the engine** [I]; measuring it is the first replay of this step.
4. Add the prior-alone row to every score sheet.

The remaining failure of that state is the armchair's width (1.95 prior against 1.10, 2.4σ). That is a class error and belongs to the label
(retina top-3 classes, already on the owner's list), not to the size likelihood.

### 3.2 The candidate: an edge is an observed transition

Symbols. θ = (cx, cy, H, w, h, yaw) is the box. A **look** v is the set of frames the engine's view kernel already treats as one view.
In one LiDAR ring (one elevation), the rays are ordered by bearing φ (horizontal angle at the sensor). S is the run of consecutive rays lying on
one continuous surface that contains the labelled rays. For a side s ∈ {left, right}: φ_in is the bearing of the last ray of S on that side, r_in
its range, φ_out the bearing of the next ray, r_out its range. φ_s(θ, e_v) is the bearing at which the box's footprint ends on that side as seen
from the sensor (the extreme of the four corners' bearings), e_v the look's shared-error latents (pose, shape misfit; they exist today).
Φ is the standard normal cumulative function. σ_φ is one ray's white bearing noise, from the sensor model file.

    t   = P(the next ray returned from behind the object) = Φ( (r_out − r_in − d(θ)) / σ_r√2 )
    L_s = Φ( (φ_s − φ_in) / σ_φ ) · [ Φ( (φ_out − φ_s) / σ_φ ) ]^t

d(θ) is the largest range step the box itself can produce between adjacent rays (its diagonal, so no free constant); σ_r is the range noise from
the sensor model file. The first factor says the object reaches at least the last ray on it. The second says it ends before the next ray, and
counts only to the degree t that the next ray is seen behind. If there is no next ray (image or scan window ends), t = 0. One L_s per side, per
ring, per look; rings of one look share e_v, so they do not multiply the evidence. Depth along the viewing direction gets a term only from a look
that sees that side; otherwise it stays at the prior.

Why this one: it answers §1.2 (cutting is read from the datum: no ray beyond, no edge), §1.3 (φ_in, φ_out do not depend on θ), §1.4 (a pair of rays,
no quantile, and floor or wall rays are separated by the same range step), and §1.6. It has no threshold: t is continuous.

**It is untested, and so is the "continuous surface" run S**, which I only probed with a fixed 0.3 m step for feasibility. If S cannot be defined
by a likelihood ratio from σ_r alone, the candidate needs a constant I cannot source, and that counts as failing the synthetic gate.
My own estimate that it passes §3.3: about one in three [I].

Removed if it passes: the face quantile, SHEET/EDGE inversion, renderer-derived m_k, look-weight tempering for size. Kept: state, latents, view
kernel, the solver, existence, position terms. Camera edges need the depth of pixels outside the mask, which is not staged today
(`ComplementSource` has no depth); camera stays position-only until then.

### 3.3 The experiment that can refute it, fixed now

Offline, Python, no engine code. Data: the six sofa tapes. **Precondition:** the staged LiDAR window is 40–54° wide and ends where the labelled rays
end in `sofa_17` and where the surface is still continuing in `sofa_11` [M]. If the tapes hold the full scan, use it; if not, the six scenes need
one re-recording, and the experiment does not start before that.

- **Gate 0, synthetic, before any tape is opened:** a true 1.80 × 0.92 box and an L-shaped solid of the same envelope; whole, cut, against-a-wall
  and oblique views; 20 noise seeds each. Every case within 2σ in at least 19 of 20 seeds (the nominal 2σ rate). A failure ends the attempt.
- **Rule 1, calibration:** all 12 sizes within 2σ of truth (A3's rule, unchanged).
- **Rule 2, worth:** mean |err| below **0.205 m**, the prior alone. Not a fitted bound: it is the do-nothing score.
- **Rule 3, one look:** on `sofa_17` (406 updates of identical data) the estimate after the first update never moves by more than 1σ.

All three true = permission to port, nothing more: six tapes of two objects are in-sample, and acceptance needs a held-out object.
Any one false = refuted. No second variant, no amended rule.

## 4. Should this engine continue?

- For **size**: not on the present likelihoods. Five data-using configurations and two offline alternatives were measured today and none beats
  the prior; each fix moved the error from one tape to another (compare `base` + LS with `base`). That is the fix-after-fix pattern the owner fears,
  and the tables show it is real.
- For **the rest** (state with shared-error latents, view kernel, existence, the solver): today's evidence does not speak against it, and §1.1
  shows the latents doing their job on σ. I did not examine position accuracy.
- **Effort.** §3.1: 1.5 days. Tape check or re-recording: 0.5 day. Prototype, gate, tape run: 2 days. Then the decision.
  If it passes: port 4 days, independent review 1 day, regression replays 1 day (about 9 days in all). If it fails: nothing more, §3.1 is the product.
- **Stop rule.** Three working days from the start of §3.3 to a pass or a fail, one attempt. After a fail, size stays prior-held and the effort
  goes to the class label and to staging depth around the mask, which are where the missing information is.

## 5. Checks run today and their outcomes

| check | outcome |
|---|---|
| σ floor arithmetic against replays | 0.0165 m predicted, 0.015–0.021 observed [M] |
| PARAMS dump | sofa `layer_spread` all zero [M] |
| identical-data drift, `sofa_17` | 10–15σ [M] |
| m_k against mask bounding boxes | hypothesis-derived, wrong on `sofa_11`, `sofa_17` [M] |
| quantiles of the `sofa_12` frontal cloud | 0.19–0.25 m inward bias on depth [M] |
| LS counterfactual (both arms) | σ nearer to honest, accuracy unchanged [M] |
| AX counterfactual (both arms, with and without LS) | fixes `sofa_16` `lf` only with LS; alone worse [M] |
| faces as lower bounds only | refuted my expectation; boxes inflate [M] |
| prototype 1, polar silhouette (pre-registered) | synthetic passed; tapes refuted, 0.404 m [M] |
| prototype 2, per-ray constraints | failed synthetic gate; not run on tapes |
| transition feasibility on staged rays | surface 1.64–1.72 m seen in `sofa_11`; window too narrow for the test [M] |

Not done: a line-by-line review of the A3 member-weight code. I found no A3 bug that changes its negative conclusion; with LS + AX the `lf` arm is
still 7 / 12 and above the prior. That is evidence the conclusion is robust, not a review.

## 6. Errors found in our work, mine first

1. **My verdict of 12-20, §3.** I specified the face noise as pixel noise over the cosine of incidence plus the existing shared error (omitting the
   shape and boundary gap, the dominant term), put the statistic in the object's frame, and made visibility a model probability. §1.1–1.3 are
   the consequences. The face term as built follows that specification faithfully.
2. The sofa card has no `layer_spread_m`; the shape-misfit latents were off for every sofa run (§1.1).
3. The room-axis prior's 45° minimum (§1.5), pre-existing.
4. No prior-alone row in the scoring, so "better than base" was read as "better" (§0).
5. The staged LiDAR rays are a narrow window around the mask; free space beside the object is cut away before any likelihood sees it (§3.3).
6. Process: two alternatives died offline in hours at no engine cost, and a third idea was stopped by its synthetic gate. A3 cost a full engine
   step to learn the same kind of thing. Prototype offline, with a synthetic gate and a rule written first, before any engine code.
