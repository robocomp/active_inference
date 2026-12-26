# Frame information by viewing condition — design

Status: DRAFT for owner review (2026-12-20). Branch `feat/view-information` (from main `ada32e80`).
Touches the frozen shared engine (engine-v2.1) — owner approved the engine change on 12-20, design first.

## 1. Intent

Owner, 12-20, on a live sofa whose estimate was reshaped by a mask cut by the image border:

> "The mask is reaching the border of the frame and that should be a reason to degrade it severely. If the sofa was seen
> from the front and stabilised, we cannot take a partial mask and reshape it."
> "So frontal, static, non-cut masks should weight much more than the others."
> "Staring from a correct, still position must count much more than any other mask. It is the analogous to focusing on an
> object to catch it, once you fix it, the views moving away can only confirm its existence." (12-20, on `sofa_10`: correct and
> stable after the robot stayed still in front of it; "no mask coming from a rotation, partial mask reaching the edge of the
> image, etc can change that.")

A frame must change the belief only as much as it actually saw. A square, frontal, still, whole view of an object is worth a
lot; a cut, grazing or smeared view is worth little — and specifically little about the things it did not see (the far end of
a cut object, the depth and yaw of a face seen edge-on). This is an information statement, so it belongs in each frame's
**likelihood / covariance**, not in a gate or a hand-set weight (CLAUDE.md: no thresholds; find the Active-Inference solution).

## 2. Evidence (live, 12-20, `sofa_concept`, generated card, Webots apartment)

`sofa_4`, from its own `etc/ai2_log.csv` (57 real updates; the rest are point-less cycles):

| cycles | mask | range | w | depth h | yaw |
|---|---|---|---|---|---|
| 2–365 (47 updates) | whole (trunc 0) | ~1.2–2 m | 1.93 → 1.90 | 0.86 | 91° |
| 366–369 | cut (trunc ≈ 0.013) | 1.53 | 1.90 | 0.82 | 88° |
| 370–371 | cut (0.008), **points 8 k → 19 k** | 1.58 | 1.90 | 0.73 | 82° |
| 372 | cut (0.009) | 1.49 | 1.87 | **0.52** | **69°** |
| final (2657) | — | — | 1.84 | 0.49 | 68° |

- The 22° yaw change is entirely the **per-point camera channel** (`dyaw_points` −5.2°, −13.3°; `dyaw_moment` 0, `dyaw_flip` 0).
  The footprint-moment channel was already off (it skips any frame with `trunc_frac > 1e-3`).
- Two earlier cut frames (c21–22, range 1.1–1.25 m) moved nothing: the damage is not "any cut", it is cut **and** a new
  grazing viewpoint **and** (open) a doubled point count.
- In the persistent model a new viewpoint decorrelates the shared camera error (`rho_cam` of viewpoint separation), so the 8
  late frames counted as a fresh independent look against a belief worth ~1–2 looks (N_eff), not 47 frames. That is correct in
  principle — which is exactly why the new view's frames must carry their true, small information.
- `trunc_frac` (retina: fraction of silhouette pixels ON the border) read 0.008–0.015 while a whole side of the sofa was cut: a
  side cut touches one pixel column. As a measure of "how much is unseen" it is nearly blind.

## 3. Today (engine-v2.1, `countable_concept/src`)

| condition | handled? | where |
|---|---|---|
| still (ego-motion) | yes — motion smear is a fresh latent variance; a moving frame counts less, smoothly | `countable_fitter.cpp` `ego_motion_variances`, GF1 |
| cut — top | yes — top censored on any border contact | `top_censor` (`:890`), `accumulate_top` (`countable_belief.cpp:827`) |
| cut — sides | **no** — GF1 removed the truncation gate on the claim the point likelihood already carries it ("fewer, not biased, surface points", `countable_fitter.cpp:883`); sofa_4 contradicts the claim | — |
| frontal vs grazing | **no** on the persistent path — obliquity is computed (`dbg_obliquity_cos`) and only logged; `:1799` states the obliquity yaw term is "NOT in them" | — |
| absence channels at the border | yes — mask complement and the LiDAR persistent label treat off-image as unobserved | `countable_mask_complement.h:41,148`; `build_membership` ("nullopt off the image") |

## 4. Goals, non-goals, anti-goals

Goals
- G0 (owner, the governing principle — FIXATION). A belief established from a still, centred, frontal, uncut view is the anchor.
  Afterwards, masks from a rotating or moving robot, masks cut by the image border, and grazing views can only CONFIRM the
  object (existence), not reshape it. In the model: existence already reads only the association outcome (a mask of the class
  reached the node or not, `countable_existence_model.h` UPDATE), never the mask's geometry, so a degraded frame feeds existence
  in full; its GEOMETRIC information is the product of its viewing conditions — still (ego-motion smear, existing), uncut
  (per-side censoring, Stage 1), frontal (face incidence, Stage 2) — and is a small fraction of a look, so against a fixated
  belief it can only confirm. Only an equally good view (still, uncut, frontal to the face it measures) can move a fixated
  estimate — which keeps a wrong fixation correctable (e.g. depth that the frontal fixation could not see, measured later from a
  good side view).
  ⚠ Stated, not hidden: the persistent model counts repeated still frames from ONE spot as sharing one camera error, so a long
  stare is worth about one excellent look, not N frames (true physics; kept). G0 holds because each degraded frame is worth a
  small fraction of a look, not because staring accumulates.
- G1. A view that sees only part of an object cannot shrink or rotate what it did not see. The sofa_4 sequence replayed keeps
  w ≈ 1.9, h ≈ 0.86, yaw ≈ 91° (within its own σ).
- G1b. sofa_10 (live 12-20, fixated and correct) stays put through the same kind of drive-away that broke sofa_4.
- G2. A grazing view of a face carries less information about that face's position/orientation than a frontal one, smoothly.
- G3. What a cut or grazing view DID see still counts (position of the visible part, height, the visible face).
- G4. Same model for every countable class (bed, toilet, nightstand, chair, sofa, generated classes): it is the shared engine.

Non-goals
- Retina changes (per-side contact is computed in the consumer from the mask pixels it already has).
- The mask-contamination question (points doubling at c370, possibly the neighbouring armchair `sofa_5` or floor bleed) — it is
  diagnosed in Stage 0 and, if real, is a separate fix.
- Re-tuning any class constant.

Anti-goals (a fix that "works" but is wrong)
- A gate: "trunc > k ⇒ predict-only", or "obliquity < k ⇒ skip". Rejected by the modelling rule, and it throws away G3.
- A scalar frame weight on the whole frame (w·(1−trunc)·cos): it would also discard what the frame saw well, and `trunc_frac`
  is blind to side cuts anyway.
- Passing the bench by moving a pass bound (owner rule: no fitted bounds).
- "Protect the old belief" terms (inertia, capped step, frozen-after-N-frames): once frame information is right, a well-seen
  belief outweighs poor views by itself; an inertia term would also block legitimate correction (the robot finally seeing the
  real far end).

## 5. Approaches considered

| | approach | trade-off | verdict |
|---|---|---|---|
| A | restore a truncation gate (predict-only on contact) | simple; a threshold; discards position/height a cut frame does see; blind to side cuts as long as it reads `trunc_frac` | rejected |
| B | scale each frame's information by a covariate weight (1−trunc)·f(obliquity) | one line; ad hoc numbers; loses G3 | rejected |
| C | **model it**: (i) per-side censoring — a cut side's box face gets a one-sided likelihood (may extend past the border ray, never pulled inside it), the cabinet's "an observed span is a lower bound" applied per face; (ii) face-incidence covariance — the noise of a point along its face normal grows as the view of that face grazes | more work; each effect falls out of the likelihood; same idiom already in the codebase (top_censor, cabinet censored extent, ego-motion variance) | **chosen** (owner: "frontal, static, non-cut weigh much more", 12-20) |

## 6. Design (approach C)

### Stage 0 — reproduce before changing (gate for everything else)
1. Rerun the scene with `ReplayDump = true` on `sofa_concept` (and `ReplayDump` on the armchair's instance too) and drive the
   robot past the sofa the way it went at c366–373 (front, then close and oblique with the sofa's left end out of frame).
   Keep the tape as a bench tapeset (`tools/bench/tapesets`).
2. Replay must reproduce the collapse (h → ~0.5, yaw → ~70°) with the current engine. If it does not, stop: the cause is
   elsewhere (timing, association) and this design is revised.
3. Attribute: per-point residual / Jacobian split on the replay at c370–372 — which points pull yaw (visible arm seen edge-on?
   points at the cut edge? points the doubled mask added?). Record it in the results doc. The model terms below are the
   hypothesis; Stage 0 confirms or corrects them before Stage 1 is written.

### Stage 1 — per-side censoring of a cut mask
- **Contact per side**, computed in the consumer from the slice's own pixels (`MaskSlice::pixel_begin/end` into
  `MasksPacket::mask_pixels`, (col,row)): left / right / top / bottom contact = the mask reaches that image edge (the delivered
  image size is known, `rgb_frame_.cols/rows`). Contact is a fact, not a level (as `top_censor`). Kept alongside `trunc_frac`,
  which stays for diagnostics.
- **What a side contact means geometrically**: the image edge back-projects to a plane through the camera (the frustum side).
  The object may continue beyond that plane. For the box state, the faces (or the part of the envelope) lying beyond the
  frustum plane are unobserved in this frame.
- **Likelihood**: for an unobserved end, the observation is "the box extends at least to the frustum plane" — a one-sided
  (hinge) term on the box's extent along the cut direction, exactly zero once the box reaches past the plane; no pull inward.
  Camera points within the pixel-error band of the cut edge (σ_px, the same projection σ the complement uses) are not evidence
  of an end. This generalises `top_censor` from "the top" to "any side the frame cut", and is the cabinet's censored extent.
- `top_censor` becomes the top case of the same per-side computation (behaviour for the top unchanged).
- The footprint-moment channel's `trunc_frac <= 1e-3` skip (`countable_fitter.cpp:1524`) is the one remaining gate on
  truncation; it becomes per-side contact (the moment of a cut cloud is censored along the cut direction), or is left as is if
  Stage 0 shows the moment channel is irrelevant — the builder decides from the attribution and records why.

### Stage 2 — face-incidence covariance (frontal vs grazing)
- For each camera point, the measurement noise along its box-face normal grows with the incidence angle between the camera ray
  and that face's normal (foreshortening): a face seen edge-on constrains its own normal position, and the yaw it implies,
  weakly. The existing per-point anisotropic R ("Stage 1" anisotropic per-point R, `cam_origin_room` in
  `countable_fitter.cpp:1767`) is where it enters; the form follows the existing obliquity term (`1/cos − 1` growth,
  `kObliquityYawGain`) but per face and per point, on the persistent path.
- Horizontal incidence (camera ray vs the vertical face's normal) is the quantity, not the current `dbg_obliquity_cos` (which
  is the vertical incidence on the top face). Both are the same idea; the top keeps its own.
- No new tuned constant if avoidable: the growth is the geometric foreshortening of the pixel error (σ_px at range, divided
  by cos incidence), capped only by the numerical guard the codebase already uses for cos (0.05).

### Stage 3 — verify
- Bench: the six trusted stage-1 passes (tourEF/EG/EH, card `75c4d797`) — no regression beyond their own repeat spread.
- The new sofa tape: G1 holds (w ≈ 1.9, h ≈ 0.86, yaw ≈ 91° ± its σ) and its NEES stays inside the band.
- Synthetic: `staged_class_fit_test` (and the hand classes) at ±1.5 sd, half-arc — report before/after; a new synthetic case
  with the object partly outside the image on one side (extend the harness with a narrow-FOV / off-centre camera) must not
  shrink the hidden end.
- Live: the same drive past the sofa; the estimate holds.

## 7. Constraints

- Shared engine: `countable_concept` (+ `common/` engine parts it uses); every countable class changes at once.
- C++23, `and`/`or`/`not`, no `runtime_checked_*`, no `Qt::DirectConnection`, `std::from_chars` for parsing.
- Builds `make -j8` at most (check `pgrep cc1plus`).
- No thresholds / σ-floors / gates; any unavoidable numerical guard is flagged and justified in place.
- Bench pass bounds are not moved to fit results.

## 8. Decided vs left to the builder

Decided (owner, 12-20): change the engine; model it in the likelihood (approach C); design reviewed before code.
My calls (correct me): Stage 0 reproduction is a hard gate; per-side contact computed in the consumer (no retina change);
`trunc_frac` kept for diagnostics only; mask contamination out of scope unless Stage 0 implicates it.
Left to the builder: the exact hinge form and where it enters the persistent GN (alongside `accumulate_top`); how the
frustum plane is expressed in the box frame; the attribution tooling for Stage 0; the synthetic harness extension.

## 9. Builder-check answers (12-20)

- Stage 2 has no existing hook: the "anisotropic per-point R" at `countable_fitter.cpp:2149` is a comment with no code after
  it. The persistent camera term is `camera_log_box` (`countable_belief.cpp:102`): a ray-depth residual r²/R plus a silhouette
  term log Φ(m/σ_lat), σ_lat = pixel σ/f × range. The incidence noise enters THERE (R per point, from the facet the ray hits:
  `CameraBoxRay` already identifies it), alongside the shared latent b_cam (Woodbury), not replacing it. It is new code, sized as
  such in the plan. Sofa and bed both run the persistent path (`LidarMeasuresOnGated = true`).
- Stage 0 recording: I drive the robot by commands (controller/chat `move`/`turn`) with `ReplayDump = true`; the owner may drive
  instead. If replay does not reproduce the collapse: stop and report, no model change.
- Regression: per class, the six trusted passes (`docs/superpowers/results/2026-12-17-bench-stage1-6pass.txt`); a class worse
  than its own worst trusted pass is a stop-and-report, not a trade. No bound is moved.
- Freeze: all `countable_concept/tests` and the hand-class fit tests stay green; on acceptance the engine is re-tagged
  engine-v2.2.
- Channels: the side-cut hinge is CAMERA-ONLY. LiDAR returns and the mask complement are unchanged (both already treat
  off-image as unobserved); a LiDAR return beyond the frustum plane is real evidence and is not overridden.
- Contamination (points 8 k → 19 k at c370): diagnosed in Stage 0; if implicated, stop and report — it is a separate fix.
- Oblique cut edge: the hinge is on the box's support function along the frustum plane's outward normal n: the box must reach
  at least the plane (max over box corners of n·x ≥ plane offset), one-sided, zero once it does. No per-axis choice needed.

## 10. Open questions for the owner

None blocking. Separate, pending: the bed_30 phantom (removal at float underflow, consumers not reading p) — options 1/2/3
given in chat 12-20; not part of this design.
