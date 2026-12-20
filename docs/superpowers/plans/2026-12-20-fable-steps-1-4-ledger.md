# Fable plan steps 1–4 — working ledger (owner go 2026-12-20: "keep going", then "go after with steps 3 and 4")

Branch `feat/view-information`, worktree `active_inference.worktrees/view-information`. Spec = the Fable verdict
(`docs/superpowers/results/2026-12-20-fable-engine-verdict.md` §7 plan + §6 invariants I1–I7). Step 0 = c3515c68.

## Step 0 stop-gap (REMOVED)
- `CountableBeliefParams::stage_two_sided` (default true): two-sidedness evaluated once per update at the predicted mean.
  Replay A/B flag `--no-stage-two-sided`. First results: sofa_17 cap 100→0 %, armchair 20→0 %; but the bed (radiator) tapes
  grow toward the bed prior (b30 d 0.38→1.95). Judged on the full matrix: b29 91 % capped, s12 unchanged ⇒ removed.

## Step 1 (DONE, b281b387)
- (a) survivor key = `MergeKeepKey{absorbed, loglik, matched}` (`countable_merge_explain.h`); `CountableBelief::absorbed_updates()`
  counts measured updates whose GN converged. Ruling: extent FUSION ("grown to cover the other") deferred to step 3 — the
  fragment's extent comes from a cut cloud, which is exactly what step 3's censored birth fixes; fusing it now would import the
  fragment's error. Cost if wrong: a fragment outside the survivor's box is lost until re-seen.
- (a) I7: `step_write_model` writes geometry + RT covariance only when `absorbed_updates() > 0`. Ruling: the node is still
  CREATED at birth (node id = instance id; deferring creation is a restructure) and carries the birth defaults + p until the
  first converged update. Cost: consumers see the birth box for the unconverged period.
- (b) removal: `keep(p_room) = p_room >= 0.5` (owner ruling 12-19 option 2: L < 0 deletes; hazard + occlusion hold protect).
  Overrides Fable's "removal prob + debounce" (the owner's ruling is earlier and explicit).
- (c) detectability cells pooled per class: `CountableExistence::class_cells_` (was `CountableInstance::ex_cells`).
- Test update: wall_attachment_test (e) uses `.loglik`; new absorbed-first checks.
- TODO: existence_model_test semantics changed (deletion at underflow → at ½); update its expectations.
- TODO: replay go-criterion: "sofa and bed tapes replay with the sofa kept and the phantom removed" — the replay tool covers
  one instance's belief only; merge/existence need the tracker tape (`tracker_replay_test`). Check what it can show.

## Order after the 12-20 live tour (owner 12-20: "do not skip steps")
The live tour (sofa re-birth loop) was a step-4 run before steps 1-close and 2. Replay of sofa_25 upd 0: the LiDAR beam term
(-1900 nats, 2383 rays) sets the depth through the card's FIXED seat/back split (h·(1−0.355) ≈ 0.69 for every split tried);
the face term is ~2.5 nats. Not fixed: noted as a card fact (back-fraction spread 0.355 ± 0.069 unmodelled) to revisit only if
Stage A shows it. Order now:
1. Instrument: existence inputs on the tracker tape; tracker_replay re-decides removals (no model change).
2. Close step 1 on a fresh tape of the sofa + bed/radiator scenes (sofa kept, phantom removed).
3. Step 2 Stage A tapes (living world emptied but one object; sofa, box object, chair; 8 manoeuvres; GT from the world file).
4. Step 3 LiDAR half (mask-labelled rays through visible_part), then step 3 go/stop on Stage A (I1–I4, 60 replays).
5. Step 4 live.

## Item 1 — existence tape instrument (12-20 evening)
- Pass 2 of CountableExistence::update_and_remove moved VERBATIM into `ex::step` (countable_existence_step.h), called by the agent
  and by tracker_replay. Pass 1 (look geometry: P_D, p_f, cell, predicted centroid) is recorded as `ExistEv` (tape event 3; older
  readers skip it, older tapes replay with ex_frames 0). `existence_p` (countable_class_evidence.h) is the one P(exists) both read.
- tracker_replay carries occupancy L, the chain and the class's pooled cells; the class factor's L is read per frame from the tape
  (another channel moves it). Reports removals live/replay, removal decisions that differ (DECISIONS), L after bit for bit and
  carried-state drift (VALUES). A node the replay removes is dropped from its later steps; a node only the live run removed has
  no further inputs on the tape (stated limit). Pass 1 is the recorded geometry: exact for decision-rule changes, approximate
  for engine changes.
- existence_tape_test: reproduction, phantom removed / real kept in both, teeth on a recorded value and a recorded input, older tape.
  Finding while writing it: with the class factor at 0 (P 0.5) the PRODUCT never reaches ½, so even a well-seen node is deleted;
  the agent starts it at logit(π_cls) (Concept class_p_label_true) — a newborn's keep needs p_occ·p_cls ≥ ½.
- ★ STEP 1 DEFECT (found by the test, confirmed live): (b) was implemented as keep ⇔ p·in-room ≥ ½, read as "L ≥ 0". But p is
  occupancy × class (existence_product); with p_label_true 0.8 a newborn (L_occ 0) starts at p 0.40 < ½ — on the deletion side at
  birth. Live 12-20 tour: "removing sofa … L=0.3" (σ(0.3)·0.8 = 0.46). The owner's 12-19 ruling says "delete when L < 0"; the code
  deletes at L_occ < logit(0.5/0.8) = +0.51 when the class factor is 0.8. Needs the owner's reading: which L (occupancy, or the
  product's log-odds) and whether the class factor enters the delete decision.
- OWNER RULING 12-20 (on the defect above): delete on OCCUPANCY only, p_occ·in-room < ½ (L_occ < 0); the class factor removes on
  its own evidence (apply_class_factor). Done in ex::step; existence_tape_test (e) pins the newborn case (kept at 0.5, product 0.4).
- Ruling: no tape version bump (a new event type, no field changed meaning) — cost if wrong: none, readers skip unknown types.

## Step 2 — Stage A tapes (live): 3 objects × 8 manoeuvres in an empty room. Needs the sim world + fleet. Not started.
## Step 3 — visibility layer (design: docs/superpowers/specs/2026-12-20-step3-visibility-design.md)
- 3a per-view-cell camera look history: DONE (b281b387).
- 3b face observations (`Model.FaceObservations`, default OFF; replay `--face-obs`, `--face-diag FILE`): DONE.
  Fault found on the replays and fixed by the model's own support: the SHEET and EDGE tail inversions saturated at their ±8
  bisection bracket when a face's points were crisper than σ_a (κ = qn/(ρσ_a) → 0), putting the face 8σ_a (~0.35 m) inside the
  data — sofa_12 depth 0.89→0.17, radiator w→0. A face holds at most all n points ⇒ 1 − Φ(z) ≥ q ⇒ z ≤ Φ⁻¹(1 − q) (and the
  edge's outer tail likewise u ≥ −Φ⁻¹(1 − q)); at the bound the smear is the one the observed density implies.
  8-tape matrix, capped updates base → fo: b28 28→0 %, b29 2→0, b30 14→0, s11 100→0, s12 52→0, s13 38→10, s16 20→0, s17 100→0.
  Radiator phantoms fit as what they are (w 0.17–0.19, d 1.93) — removal is the existence model's job, not geometry's.
- OPEN (not the face term): on sofa_12 the depth still drifts 0.82→0.63 during a static stare. --gn-trace: the LiDAR beam
  channel pulls it (−4…−220 nats per step) against faces + prior. Cause: the sofa card is ONE box part, so Helios rays
  above the seat (0.45 m) and below the box top read as free space inside a solid box (an L-shaped object as a box).
  A guessed seat+back split (unsourced fractions, /tmp only) ended at d 0.90 but wandered mid-tape (yaw 3.08, w 0.43) —
  the parts need sourced fractions and the yaw's front/back asymmetry; not done.
- 3c censored birth: done 278c00c9. 3d association by visible part: done (below).
## Step 4 — live single-object runs, then clutter. Not started.

## Step 3 — visible_part, the renderer (12-20, owner: "build visible_part as the renderer in step 3")
- `countable_visible_part.h`: rc::vis::visible_part(box, camera, uncertainty) renders the box surface forward through the camera's own
  `project` (8×8 samples per face, bottom never). Per sample: facing Φ(α/σ_yaw) (top Φ((z_cam−H)/σ_H)), in-image (cut only on borders
  the MASK touches, soft by the projection σ), unoccluded (walls + neighbours, a neighbour never hides a sample inside it; prior then
  conditioned on the mask with ε). Out: m_k per face plane = 1 − Π_j (1 − facing_j·vis_j(band_k)); predicted mask area / centroid /
  covariance (px) via the projection's finite-difference Jacobian; visible fraction A/A_uncut. Test `visible_part_test` (8 cases).
- The face term reads m_k from the renderer (Input::measured); legacy (1 − cut)·seen kept when unset.
- `Model.FaceOcclusion` (default false; replay `--face-occ`): occluders in the renderer. OFF because walls of the estimated polygon
  censored measured planes (b30 slab 1.93 → 0.18, s11 parts caps 0 → 13 %; neighbours not containing the box: s13 caps 39 %), and a
  certain wall (prior P(occ) = 1) cannot be overturned by the mask — the model has no P(wall/neighbour solid along the ray) (doors,
  openings, neighbour existence). Open question for the owner.
- Replays (default, renderer cut only), fo3 → vp3 / fo3p → vpp3: box-only unchanged except b29 slab d 1.93 → 1.62; parts: s12
  1.73×0.91 → 1.69×0.90, s17 1.45×0.82 (4 % caps) → 1.76×0.81 (0 %), s13 0.85×0.86 σ_w .159 → 1.11×0.73 σ_w .032, s11 0.81×0.88 →
  0.60×1.11, s16 (armchair) 1.09×0.76 → 1.01×0.98.
- ctest: all pass except the 5 registered known failures (class_mixup_armchair, motion_weight_spin/rho0, pmb_calibration,
  instability_sigma_parked); all changed code is behind face_observations = true, which none of them set.
- Not yet wired: predicted mask → association (3d), visible fraction → P_D, the canvas overlay.

## Step 3 — door openings + 3c (12-20, owner: "use the door nodes for wall openings, then continue with 3c")
- Doors: the worker reads the working room's doors (rc::world::doors_of_room: door_concept `object` nodes, local x along the wall,
  width_m, height_m, door_open_prob; missing P(open) ⇒ 1/2) into rc::vis::Opening on the nearest outline edge; staged through the
  fitter into every frame's MaskComplement (`openings`, dumped; older dumps lack it ⇒ every wall solid). The renderer's wall term is
  now P(solid at the crossing) = Π_doors (1 − p_open·Φ(span)·Φ(below lintel)) and occlusion is a PRODUCT over every crossing in front
  of the sample (a ray through an open door can still hit the wall behind). Test: open / closed / low-lintel door. Model.FaceOcclusion
  stays default OFF until a live run with doors shows it (the tapes carry no doors); neighbours still lack an existence probability.
- 3c: `countable_birth_censored.h` rc::censored_extent — per end P(cut) (fitter birth_end_cut: projection past a border the slice's
  mask touches, 1 off-image), mixture over the four cut cases; a cut end gives E[w | w ≥ seen] under the class prior, anchored at the
  uncut end; never the cut cloud's extent. In the free cold-start seed under Model.FaceObservations (log "[birth censored width (3c)]").
  Test birth_censored_test (6 cases). Wall-seeded classes unchanged (already class means).
- Replays with defaults identical to vp3 (births and doors are not re-run from tapes): verification is live.

## Step 3d — association by the visible part (12-20)
- Renderer: VisiblePart gains `centroid_xy` (room XY, pixel-area weighted — what a mask's cloud centroid measures) and
  `centroid_xy_var`: the delta-method variance of that centroid from the uncertain visibility (one Bernoulli per face for facing, one
  per sample for in-image·unoccluded). ⚑ flagged: samples independent given the faces (a cut line is one random line ⇒ under-stated).
- Shared tracker (common/instance_tracker): `rc::PredictedDetection {xy, cov}` and `DetectionView::predict(track)`; when set and
  non-null the innovation is det.xy − pred.xy with S = P + pred.cov + R²I. Empty ⇒ unchanged (every other agent).
- countable: `CountableFitter::predicted_detection(inst, slice)` renders the instance at the slice's stamp, cut on the borders that
  slice's mask touches (ZED slices only, no occluders: FaceOcclusion's default); `predicted_detection_frame(inst, stamp)` the same
  before any mask (every border may cut) for existence's association shares and p_false, so existence and the tracker agree.
  run_cycle attaches the hook when the Hooks has `predict_detection` (the agent's does; the tracker replay's does not, so a tape
  recorded with FaceObservations on will not replay association byte-exact — stated). All of it only under Model.FaceObservations.
- Test (visible_part_test §6): uncut frontal centroid on axis, in front of the centre; right-border cut moves it to x −0.64 (seen part
  [−0.975, −0.13]); σ_yaw 0.6 raises the variance 10⁵×; the tracker rejects the sofa's own cut mask by its centre (m² 9.9) and keeps it
  with the prediction; a mask on the unseen side is rejected with the prediction (accepted by the centre gate before).

## Step 3 — visible fraction → P_D (12-20, owner: "wire the visible fraction first, then the tour")
- Renderer: `frame_share` = Σ facing·P(in)·Ω / Σ facing·Ω over every facing sample on or off the image (Ω the sample's solid angle,
  one measure everywhere; occlusion excluded). The pixel-Jacobian `area_px_uncut` counts on-image samples only, so it is not used.
- P_D (countable_pmb.h): optional `frame` replaces the angular fov_share (a horizontal circle of radius max(w,h)/2) as the detection
  table's FOV covariate; range = centre distance; the occlusion share (visible_share, unoccluded) unchanged ⇒ no double count.
  ⚑ flagged: rendered at the mean, held over the P_D_marginal quadrature nodes.
- Existence's look uses `fitter.frame_share(inst, mask_stamp)` (every border cuts) under Model.FaceObservations; look_p_detect (a
  HYPOTHETICAL standpoint for planning, no camera pose at a stamp) keeps the angular share.
- Test §7: whole 1.000, right-border cut 0.546 (front face left of x −0.13 + the nearer left end), behind the camera 0.
- ctest: only the 5 known failures.
