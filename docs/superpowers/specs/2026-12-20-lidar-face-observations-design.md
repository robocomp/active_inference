# Step 3, LiDAR half — LiDAR face observations (design, 2026-12-20)

Owner decision 12-20: "go with LiDAR face observations, write the design first". Fable plan step 3
(`docs/superpowers/results/2026-12-20-fable-engine-verdict.md` §3, §7): the visibility layer measures the fit "for camera
points **and** mask-labelled LiDAR rays". The camera half is built (3b face observations, `countable_face_obs.h`; 3c–3d,
frame share). This document is the LiDAR half.

## 1. Why

- The persistent LiDAR channel (`common/ai_belief/beam_ray.h`, spec `2026-11-15-lidar-measures-design.md` §7c.8) scores
  every staged ray independently, E = Σ_i E_i (κ ≡ 1 since rev 3.3.11). The correlation between rays is left to the 6-DOF
  shared error b_L. Replay `sofa_25_1797777913_0001` (12-20): one frame, 2383 rays, the beam term −1900 nats against the
  camera face term's 2.5. The beam set the sofa's depth h to 1.06 m ± 2 cm (truth ≈ 0.92). [`gt.csv` trace; ledger.]
- The mechanism: the rays hit the backrest's FRONT, and the card's fixed seat/back split turns that into the box's back
  face (h·(1 − 0.355) ≈ 0.69 for every split tried). That error is shared by every ray and is not in b_L, so 2383 rays
  pin it. The wrong depth then makes the shape gate reject the sofa's own next mask: every newborn is matched once and
  never again (step-1 tape `tracker_sofa_1797791937`, 249 nodes, 33 deletions, all reproduced by the existence replay).
- Fable §3: "the measurement changed from thousands of point residuals to at most five face observations per frame, each
  with a visibility state … a frame's worth is bounded by construction". The camera has it; the LiDAR does not.

## 2. Goals, non-goals, anti-goals

Goals
- G1. One frame of mask-labelled LiDAR rays enters the fit as at most four face observations (the vertical faces ±x, ±y of
  the box at the state's yaw), with the same three states as the camera: measured (Gaussian), censored (one-sided "the box
  reaches at least here"), unseen (nothing).
- G2. A face's state comes from the model (the renderer), not from the cloud: what the LiDAR can range AND what the camera
  labels. A side the camera mask cuts is censored for the LiDAR too (labels exist only inside the mask).
- G3. The same likelihood code as the camera (`rc::face::accumulate`), with the LiDAR's own noise and visibility.
- G4. Behind a flag, `Model.LidarFaceObservations` (default false); flag off ⇒ bit-identical to today.

Non-goals
- The proportion latent for the sofa's seat/back split (owner 12-20: a card fact, revisit only if Stage A shows it).
- Changing the LiDAR's shared error b_L, the pose chain, existence, the tracker.
- The look-gain (offer) path's LiDAR information (`persistent_engine.h` ~2037) — see §6, stated limit L3.

Anti-goals (a failure even if it "works")
- A threshold on labels, ray counts or residuals. Every weight below is a probability from the model.
- A per-class switch. Every countable class with the flag gets the same term.
- Tuning anything on the step-1 or 12-20 tapes: they are diagnostic; the go rule is Stage A (§7).

## 3. Approaches (owner picked A)

- **A. LiDAR face observations** (picked): rays → ≤ 4 face observations per frame, visibility from the renderer. Bounded
  worth per frame; the backrest-front rays land inside the box and measure no face; same code and visibility as the camera.
  Cost: drops the beam's per-ray free-space evidence (§6 L1).
- B. Per-ray beam + visibility censoring only (Fable's sentence read literally). Cheaper; the depth stays over-determined.
- C. Per-ray beam + a shared shape-error latent (the proportion). Fixes the sofa alone, class by class: the patch path.

## 4. The model

### 4.1 Where it plugs in
`CountableEngineModel::accumulate_lidar_override(s, f, Id, bd, E)` (`countable_belief.cpp`), the engine's existing hook
that routes the LiDAR channel elsewhere (`persistent_engine.h` `lidar_override`). It is evaluated at the LiDAR-selected
state s_L = θ + B_chain e + b_L + u_L + s_L, so the face observations measure exactly what the rays measure today (the
shared errors keep their role across frames). With the flag on and a non-empty staged set with q_sum > 0, the hook
accumulates the LiDAR faces and returns true (the beam is not evaluated); `lidar_ready` then reports ready by the hook's
account, as it already does. The first-crossing test hook keeps priority (it is a test path).

### 4.2 The observations
Input per frame: the staged rays `f.beam` (origin o, endpoints p_i, labels m_i) — the same set the beam scores.
- Weights: the unfloored camera label q_i (π_mask·Φ(s/σ_px), the quantity `q_sum` sums). m_i carries the floor ε_px > 0
  for the beam's normaliser; here a background ray must weigh 0, not ε (2000 background rays × ε would act as a cluster).
  The builder stages q_i beside m_i (today only Σ q_i is kept).
- Per face direction d_k: e_k = the weighted soft upper q-quantile of x_i = (p_i − c)·d_k with weights q_i, the extension of
  `rc::face::soft_upper_quantile` from counts to weights (Σ w_i S((x_i − e)/τ) = q·Σ w_i). Same q = clutter_frac/4 and the
  same SHEET / EDGE tail inversions, with n replaced by Σ q_i (the effective count).
- Energy, as the camera's: E_k = m_k·½r_k² + (1 − m_k)(−log Φ(r_k)), r_k = (half_k − e_k)/σ_k, m_k held fixed in the
  Jacobian, read at the iterate.
- No cutoff on the effective count. With few labelled rays the target q·Σq_i is below one ray and e_k sits at the extreme
  ray, which the SHEET/EDGE inversion already prices through κ = q·Σq_i/(ρσ). The only exclusion is exact: Σ q_i = 0
  (no labelled ray at all) ⇒ the frame has no LiDAR face term (it is also not "measured" by today's q_sum rule).
- The frame's FX2 power (`frame.lidar_look_weight`, the LiDAR's own look ACF) tempers the LiDAR face energy exactly as
  it tempers the beam today.

**Amendment A3 (owner 2026-12-21: "try A3", ONE attempt; found by the Task 5 replays).** The label q_i is P(the PIXEL the endpoint
projects to belongs to the object). It says nothing about range: an endpoint BEHIND the object, hidden from the camera but not
from the LiDAR, projects into the same pixel and gets q_i ≈ 1. Checked on the endpoints (first 40 updates of each tape): on the
sofa / armchair tapes 9–31 % of Σq lies more than 0.15 m behind the camera's own surface at that pixel, up to 3.6 m from the
object. The quantile fraction is clutter_frac/4, so that share sets the extreme. The weight of endpoint i is therefore

  w_i = P(the endpoint is a return from this object | ρ_i, q_i) = m'_i A_i / p_i,   m'_i = (1 − ε) q_i,

the beam's own member responsibility (`beam_ray.h`: p = (1−π)a + m'A + aB, a = (1−m')·p_f, the staged foreign density p_f included)
on the box ENVELOPE, with
- m'_i, not m_i: q_i = 0 must weigh exactly 0 (§4.2), and ε = mask_error_rate keeps m' < 1. No new constant;
- evaluated at the update's PREDICTED state θ̄ (`state()`) and held fixed over the update, as every responsibility of this model is.
  Re-weighting at the iterate would let a box shed its evidence by moving off it (Σw → 0 ⇒ E → 0);
- the surface uncertainty MARGINALISED over the prediction: σ_i² = σ_s² + J_i P̄ J_iᵀ, J_i = ∂s(p_i; θ)/∂θ the gradient of the box's
  signed distance at the endpoint, P̄ = `covariance()` (the predicted Σ during an update). With σ_s alone (~cm) a newborn box
  would reject every return that disagrees with it and could never grow or move.
Σ w_i replaces Σ q_i as the effective count; Σ w_i = 0 ⇒ no term. Rays that land inside the envelope (a seat, a backrest's front)
get w ≈ 0: they measure no face (L4).

**Pass rule, fixed before the run.** Truth from the Webots world: s11, s12, s17, sofa_25 are the same sofa (1.80 × 0.92); s13, s16
the armchair (1.10 × 1.00). A3 passes when, over those six tapes' final states, (1) every |w − w_true| and |d − d_true| is within
2σ of its own reported σ, AND (2) the mean absolute size error of `lf` is below `base`'s. Otherwise it is a negative result:
flags stay off, no further term, report to Fable. b28–b30 are the RADIATOR (camera cloud 0.42 × 0.18 × 0.80 m), not beds:
reported against that, not part of the rule.

### 4.3 Noise σ_k
σ_k² = σ_lat² sin²ψ_k + σ_rng² cos²ψ_k + σ_s², ψ_k the angle between d_k and the ray from o to the face centre:
- σ_rng: the sensor's advertised range noise at the face's range, σ_r(r) = hypot(range_sigma_floor_m, range_k_rel·r)
  (`common/media_transport/sensor_model.h`, the `helios` node's SensorModel), a Gaussian σ — not the beam's Student-t;
- σ_lat: range × the angular sample spacing ACROSS the face's edge / √12, the uncertainty of where between two rays the face
  ends: a vertical face ends at a vertical edge ⇒ the azimuth step (`azimuth_step_deg`); a plane reached through a top's far
  edge ends at a horizontal edge ⇒ the local ring gap (`ring_elev_deg`, the Helios's per-ring table; ring order in the
  SENSOR frame, mounted inverted — ROBOT_GEOMETRY.md);
- σ_s: the model surface's σ (`BeamRays::sigma_s`, model_sigma_m), as the beam has it.
No new constant. The camera uses σ_lat = pixel σ / f × range and R̄ along the ray: the same form.

**Amendment A1 (owner 2026-12-21; found by Task 4's L-shape test).** The angular spacing must be projected onto the surface
that ends at the edge. Between two consecutive samples the edge can lie anywhere on that surface, not anywhere in angle. For
surface j ending at plane k, seen at grazing angle β_jk (the angle between the ray to the band and surface j's plane):

  s_jk = ρ · Δang_j / |sin β_jk|.

- Δang_j is the ring gap for the top (j = top, a horizontal edge) and the azimuth step for a vertical face (a vertical edge).
- σ_lat,k² = Σ_j w_jk · s_jk² / 12, where w_jk is face j's share of plane k's measurement (top_share generalised to every j).
- |sin β| carries a NUMERICAL floor (1e-6) only to avoid 0/0. A ray parallel to the surface gives an unbounded spacing:
  "no information", which is the honest limit.

Worked case (the test): the LiDAR is at 1.075 m and the backrest top at 0.81 m, about 2.4 m away, so β ≈ 6.3°. With 2° rings,
s ≈ 0.76 m and σ_lat ≈ 0.22 m. The unprojected form gave 0.027 m, 8× too small, and that pinned the depth.
The camera's pixel σ has the same omission. Projecting it is deferred (limit L5); only the LiDAR uses A1 here.

### 4.4 Visibility m_k (the renderer)
m_k = P(the position of face plane k is measured by labelled rays this frame), from `rc::vis::visible_part` with two
viewpoints:
- the **ranger** = the LiDAR origin o: a face j is ranged when it faces o (Φ(α_j/σ_yaw)) and lies inside the LiDAR's
  vertical field (the advertised span; the Helios hangs inverted, ROBOT_GEOMETRY.md);
- the **labeller** = the camera whose mask gave the rays their q_i (the same capture: the mask stamp the rays were labelled
  against): a sample is labelled when it is inside that image, uncut by a border the mask touches, and (with FaceOcclusion)
  unoccluded — the camera renderer's in·unocc probability for that sample.
- **No labeller on the frame** (a LiDAR-only update whose camera projection was not staged, `f.complement` absent): the
  mask's extent is unknown, so no face can be known to be uncut: every face is censored (m_k = 0, one-sided). Owner-visible
  consequence: such frames bound the box from below and never pull a face inward.
A sample counts when both hold; m_k = 1 − Π_j (1 − ranged_j · labelled_j(band k) · resolved_j(k)) as in the camera
renderer, with the new factor below.

**resolved_j(k)** — the face must actually receive samples (found on the sofa_25 replay for the camera: the back plane was
"measured" through a backrest top seen at a grazing angle that no point resolved; e_py sat 9.8σ inside). The expected
number of rays landing on surface j's band of plane k is N_jk = (its solid angle from o) / (the LiDAR's solid angle per
ray); for a Poisson count P(at least one) = 1 − exp(−N_jk). This is a model quantity (geometry and the sensor's sampling),
not a threshold. Solid angle per ray = azimuth step × the local ring gap. The same factor with the pixel solid angle belongs
in the camera renderer; it is part of this work under its OWN flag `Model.FaceResolved` (default false), so the replays
report the camera change and the LiDAR change separately (§7).

**Amendment A2 (owner 2026-12-21; supersedes the Poisson count above).** The samples form a LATTICE, not a Poisson
scatter: LiDAR rings × azimuth columns, and for the camera, pixel rows × columns at the raster stride. A band seen across many
azimuth columns but thinner in elevation than one ring gap is hit only if a ring falls inside it, however many columns it
spans. So the factor is a product over the two lattice axes:

  resolved_jk = (1 − exp(−N_el,jk)) · (1 − exp(−N_az,jk))

- **LiDAR:** N_el = the band's elevation span seen from o / the local ring gap; N_az = its azimuth span / the azimuth step.
  A span is max − min over the band's samples, plus one sample's own angular extent.
- **Camera (`Model.FaceResolved`):** N_row and N_col = the band's projected row and column spans / stride_px.
- (1 − e^{−N}) per axis is the probability that a randomly phased lattice line falls inside a span N gaps wide. It is a model
  quantity, not a threshold.
- In the test, the backrest top spans 0.71° of elevation against 2° rings, so N_el ≈ 0.36 for the whole top and far less
  for its far-edge band. The 2-D count had called the rear plane measured (m 0.88).

### 4.5 What it does to the sofa (prediction to verify, not a target)
LiDAR at 1.075 m above a 0.81 m sofa: the front, the arms' outer faces and the backrest top are ranged. Rays on the seat
and the backrest's front are inside the box: no face extreme. The back plane is measured only through the backrest top's
far edge, with resolved_j from its grazing solid angle; when that is small the back is censored (lower bound) and the depth
is held by the camera, the class prior and the wall prior — honestly wide instead of 1.06 ± 0.02.

## 5. Interfaces (for the builder)
- `Model.LidarFaceObservations` (bool, default false) → `CountableBeliefParams::lidar_face_observations`; recorded in the
  replay dump's params (an older dump lacks it ⇒ false, as `face_observations`).
- `BeamRays`: add the per-ray unfloored label `q` (vector<double>, empty ⇒ the term is not used); filled where `m` is.
- `rc::face::Input`: per-point weights (empty ⇒ 1 per point, today's behaviour bit for bit) and per-face σ_k supplied by the
  caller (the LiDAR form of §4.3). Its camera fields (project, cols, rows, touch) feed only the legacy no-renderer fallback;
  the LiDAR caller always sets `measured`, with a lambda over the new renderer entry below.
- `rc::vis`: a NEW entry `visible_part(box, ranger, labeller, uncertainty)` (the existing camera-only one unchanged): the
  ranger = origin + vertical field + angular sampling; the labeller = today's `Camera`. Both sensors gain a NEW per-sample
  solid-angle-per-sample function for `resolved` (it does not exist today).
- The SensorModel numbers (azimuth step, ring table, range σ) staged onto the frame next to the rays and written in the
  replay dump (an older dump lacks them ⇒ the term is not used on it, reported, unless `--lidar-sensor-model FILE` supplies them).
- `Model.FaceResolved` (bool, default false): the camera renderer's resolved factor.
- `CountableBelief::accumulate_lidar_faces(s, f, Id, bd, E)`; a `last_lidar_face_diag_` like `last_face_diag_`.
- `replay`: `--lidar-face-obs` (forces the flag on a dump) and `--lidar-face-diag FILE`, as `--face-obs` / `--face-diag`.

## 6. Stated limits
- L0. Camera and LiDAR face terms measure the same planes with independent sensor noises; what the two share (the box-vs-
  object model error) is carried by b_cam and b_L as independent floors (spec 11-15 R3-I4, unchanged). Not re-tempered here;
  the replays report NEES per channel arm so an over-confidence shows.
- L1. Free-space evidence dropped: a labelled ray that passes through where the model predicts a face is no longer
  evidence against that face (the beam's "a miss is evidence", rev 3.3). Under the face model a face is bounded only from
  below by what is seen. The camera's face term already dropped its complement the same way (3b). Measured on the bed tapes
  (b28–b30), where the beam's misses held the bed; reported, not compensated.
- L2. Occlusion by neighbours censors only with FaceOcclusion (as the camera; off by default, no P(wall solid) yet).
- L3. The offer/look-gain path keeps pricing LiDAR information with the beam: what a look is predicted to give and what the
  update takes differ for the LiDAR until the gain path is moved (follow-up, flagged in the ledger).
- L4. Parts classes are measured on the box envelope only (as the camera's face term); interior part surfaces measure nothing.
- L5. (A1) The camera's across-edge pixel σ is not yet projected onto the surface (1/|sin β|); a grazing top seen by the camera
  stays over-confident along its far edge until that is done (follow-up, same model argument).

## 7. Verification and go / stop
1. Unit (synthetic, before code is wired): a box seen by a ray fan — measured faces recover the plane within σ_k; a face
   with no rays (grazing top, solid angle < one ray) is censored; the weighted quantile equals the unweighted one at unit
   weights; flag off ⇒ the existing face_obs_test, beam and replay goldens bit for bit.
2. Replays, four arms (base · FaceResolved · LidarFaceObservations · both), flags forced: the 8-tape matrix of the step-3 ledger (b28, b29, b30, s11, s12, s13, s16, s17) and
   `sofa_25_1797777913`: per tape the cap rate, final θ vs Webots truth, σ, NEES; reported side by side with today.
   Expectation, not a gate: the sofa's h leaves 1.06 ± 0.02.
3. Step-1 tape `tracker_sofa_1797791937` through `tracker_replay` built with the flag: births and existence removals
   (counterfactual — pass 1 geometry is the recorded one, so this is indicative only).
4. The go/stop is Fable's, on Stage A (`docs/superpowers/results/2026-12-20-fable-engine-verdict.md` §6 lists I1–I7 and
   the eight manoeuvres; the tapes are the Stage A recordings of step 2): invariants I1–I4, zero violations in 60 replays per object, then 10
   live repeats. **Stop** at the step's budget if the sofa still violates I1–I4: report, add no terms.

## 8. Left to the builder
The soft-quantile temperature τ for weighted points (same rule as the camera's), the exact staging site for q_i, the
renderer's grid for the LiDAR's vertical field, test fixture shapes.
