# Step 3 — the visibility layer (design, 2026-12-20)

Implements step 3 of the Fable verdict (`docs/superpowers/results/2026-12-20-fable-engine-verdict.md` §3 "smallest adequate
model", §7 step 3), using the step-0 findings (`2026-12-20-step0-results.md`). Owner go: 12-20 "keep going" / "go after with
steps 3 and 4". Replaces the 12-20 frame-information-by-view design (Fable: "do not build it as written").

## Why

Every sofa failure on 12-20 came from the engine not knowing **which part of the object a frame can see**:
a cut mask seeded a fragment (birth), its centroid fell outside the sofa's gate (association), its points reshaped the box
(fit), and the merge kept the fragment (survivor). On top of that the per-point camera term caps (step 0: the footprint
boost's hard count makes the energy jump) and the camera weight latched to 0 for life (the LookHistory ratchet).

## Goals / non-goals

- Goal: a frame changes only what it saw. A cut side is a one-sided bound; a hidden face says nothing; a seen face is a
  Gaussian measurement whose noise is the pixel noise at range and incidence. One object, one node, from birth to the end
  (invariants I1–I7).
- Non-goal: new object shapes, concave models, parts. Box-only classes first (the sofa). Classes with parts keep their
  point term until the face term matches them on the bench (Fable).
- Anti-goal: no gates, no σ-floors, no tuned constants. Every number below is an existing sensor/model parameter or
  a posterior quantity.

## Parts (in build order; each replay-checked before the next)

### 3a. Look history per view cell (fixes step-0 fault 2)
`CountableInstance::fit_cam_w` + its `LookHistory` become per **view cell** (`existence::view_cell(cam, mean, pd)`: bearing
sector × range bin, the cells existence already uses). The detector ACF is a within-cell statistic; a capture from a new
cell starts a new history, so a new viewpoint counts as new looks. Within a cell the history is unchanged.

### 3b. Face observations replace the camera point term (box-only classes, `Model.FaceObservations = true`)
Per frame, at the camera channel's state s (so the shared camera error b_cam still applies), for each vertical face
direction d_k ∈ {±x, ±y} of the box (room frame, at s.yaw):
- **e_k(s)**: the cloud's extreme along d_k relative to the centre, a soft maximum (log-sum-exp) at temperature τ = the
  lateral pixel noise at the cloud's range (`pixel_sigma_over_f · range`). Smooth in s, so the energy has no jumps.
- **visibility v_k**: P(the face looks toward the camera) = Φ(α_k / σ_yaw), α_k the signed angle between the face plane
  and the ray from the camera to the face centre, σ_yaw the predicted yaw std (posterior quantity, not a constant).
- **border cut c_k**: the mask touches an image border AND the extreme's projection lies at that border:
  c_k = touch · Φ(−d_px / σ_px), d_px the projected extreme's distance to the touched border, σ_px the projection's pixel
  noise (`projection_sigma_px` inputs, already staged in `MaskComplement`). Uses `MaskComplement::project`, `cols/rows`
  and the mask pixels — all in the replay dumps.
- **energy**: E_k = m_k · ½ (r_k / σ_k)² + (1 − m_k) · (−log Φ(r_k / σ_k)), r_k = half_k − e_k, m_k = v_k (1 − c_k).
  A seen, uncut end is a Gaussian measurement of the face; a hidden or cut one says "the box reaches at least here".
- **noise**: σ_k² = σ_lat² sin²ψ_k + R̄ cos²ψ_k (ψ_k the angle between d_k and the view ray; σ_lat lateral pixel noise,
  R̄ the mean per-point range variance). Existing parameters only.
- The top stays the existing censored top anchor. The per-point term, the footprint boost and the mask complement are
  OFF for these classes (the face terms carry what they tried to). Engine: optional model hook `camera_points_off(f)` so
  the point loop is skipped while `camera_measured` stays true; absent ⇒ unchanged for every other class.
- A frame contributes ≤ 4 scalar measurements + the top, so its worth is bounded by construction.

### 3c. Birth with censored extents
The seed of a free-standing cloud: size from the class prior; position so the cloud's **uncut** visible ends sit on the
box faces (same e_k / c_k as 3b at the seed's yaw). Both x-ends uncut ⇒ width from the cloud; otherwise the prior width,
anchored at the uncut end. Never the extent of a cut cloud.

### 3d. Association by the part a mask can show
The tracker's mask-centroid likelihood adds the **part-offset covariance** of the instance's footprint (a mask of a part
has its centroid anywhere on the visible part: uniform over the footprint, variance w²/12, h²/12, rotated by yaw) to
S = P + R² I. merge_decide already models part offsets; the gate now does too. Per-track, default zero ⇒ other agents
unchanged.

### Deferred (stated)
- Occlusion by neighbours as a censoring cause (walls/neighbours in `MaskComplement::occluders`): v2.
- Mask-labelled LiDAR rays on cut frames: unchanged; revisit if the replays show LiDAR reshaping a well-seen box.
- Merge extent fusion (step 1 ruling): after 3c, a fragment's extent is no longer a cut cloud's, so fusion becomes safe.

## Verification
- Synthetic: a sofa box, a frontal uncut view, a left-cut view, an end view, a turn-away; check I-style properties per
  frame (a cut view moves no face it did not see; an uncut frontal view measures w to the pixel noise).
- Replays: the 8 live tapes, before/after, cap rate + final shape + σ (the step-0 matrix).
- Step 2 Stage A tapes (live, one object, 8 manoeuvres) and step 4 live runs grade I1–I7.
