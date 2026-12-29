# The countable object's generative model — one likelihood for every class

Updated 2026-12-26. The camera and LiDAR terms (§3.1–3.2) are unchanged. Detection and association (§3.4) changed twice: the shape
statistic scores against the envelope, and a detection the gate rejects is asked the merge's question before it can be a birth
(§3.4.1). Live results are in §3.4, §4 and §7 (R2, R3).

Status 2026-12-23 (branch feat/view-information). The engine's likelihood is unchanged since 12-20. What changed is the
measurement of it: §3.1 now lists every camera term the default path actually runs, including the mask complement (§3.1.3),
which this page had omitted. The 12-21…12-23 experiments that rule on its terms are in §7.

Corrected 12-25 (external synthesis review, `CORTEX-synthesis-2026-12-25`):
- **§3.1.3 / P2.** The 30 cm shallow sofa pull was attributed to the mask complement. It belongs to the FACE-TERM path: every P2
  tape had `Model.FaceObservations = true`, so P2's D0 never ran the complement. The corrected rerun with faces off
  (`2026-12-23-complement-faces-off`) is the reference.
- **§3.4.** The predicted visible centroid ẑ(θ) is labelled as intended, not executed: countable_concept never sets it.

This page is the **target**: every term the engine uses should appear here
with its code location and status. Each change to the observation model must name the term it implements or corrects. A
change that matches no term is a patch, and is refused, or the page is amended first.

Status legend: **LIVE** in the code and in use · **FLAG** in the code, off by default · **DESIGNED** spec approved, not
built · **GAP** missing, or the code does something else.

## 1. State

- Box θ = (cx, cy, H, w, h, yaw), room frame. H is the height; w and h are the extents along the box's x and y.
- A hanging object spans [H − e, H]. Its own height e is a constant of the class, or, when the class states a spread
  (`extent_std_m`, the mirror, 12-28), a Gaussian learned per object beside θ (`countable_own_height.h`).
- What is GIVEN OUT (graph, viewer, controller) is θ's place and yaw as they come, with the object's own width, depth and height
  as they were the last time the robot stood still (owner's rule 12-28, `countable_given_shape.h`). θ itself keeps learning.
- Existence e ∈ {0, 1}, with two factors:
  - occupancy log-odds L_occ;
  - class log-odds L_cls.
- Latents carried across frames (`common/ai_belief/persistent_engine.h`):
  - b_cam, b_L: the shared 6-DOF errors of the camera chain and of the LiDAR. Each has a viewpoint kernel ρ: they are
    correlated across frames by viewpoint, and reset when the view changes (`viewpoint.h`).
  - u_c: the ego-motion share (rev 3.3.13).
  - q: optional proportion latents (parts classes), with per-channel b_q,c.
  - δ, φ: an optional wall latent.
  - Volatility: "moved vs stayed", a jump model (`learn_volatility`, `jump_evidence`).

## 2. The joint

```
p(Z_1:T, θ, b, e) = p(θ | class) · Π_t p(b_t | b_t−1, ρ_t) · Π_t p(Z_t | θ, b_t, e)
```

The class prior is counted **once**: at the first update, at the class mean, with the birth spread
(`persistent_engine.h:1148`, `CountableEngineModel::accumulate_extra` size mixture). It is never re-entered.

## 3. One frame, given e = 1

```
log p(Z_t | θ, b, e=1) = log p(D_t | θ)                       detection / association  (§3.4)
                       + w_cam · log L^cam(Z_cam | c)                   camera, c = θ + s_cam + b_cam  (§3.1)
                       + w_L   · log L^L(Z_L | l)                       LiDAR,  l = θ + s_L + b_L     (§3.2)
                       + log p_struct(θ | room)                          structure, θ only             (§3.3)
```

- The three channels are evaluated at three different states: the camera at c, the LiDAR at l, the structure at θ. s_cam,
  s_L are the per-channel shape latents (prior variance layer_spread²/12), b_cam, b_L the common-mode latents. Each channel
  can therefore prefer its own box; θ is their compromise through the latent priors. This is what the 12-23 channel-state
  measurement reads (§7).

- w_cam and w_L are the per-frame tempering weights FX1 and FX2 (`FrameLatents::camera_weight`, `lidar_weight`).
- Reference: `persistent_engine.h::accumulate_channels` and `data_energy` (≈ l. 924–1035).

### 3.1 Camera

The camera channel has two alternative data terms and a set of extras that run with the default one:

```
log L^cam(c) = Σ_points log u(p | c)                     point term (§3.1.1)        — LIVE, the default
             − E_top(c) − E_footprint(c)                 extras (§3.1.2)            — LIVE with the point term
             − E_complement(c)                           mask complement (§3.1.3)   — FLAG; off in every agent since 12-24
or, with Model.FaceObservations (default false):
log L^cam(c) = Σ_{k=1..4} log L_k(c)                     face term (§3.1.4)         — FLAG; failed its tests (§7)
```

Live configuration since 12-24 (`<agent>/etc/countable.toml` or `config.toml`, `[Model]`, for bed, chair, hood, nightstand,
refrigerator, table and toilet): `FaceObservations = false`, `MaskComplement = false`. The camera channel is the point term and
its extras. The code default of `Model.MaskComplement` is still true; a config without the key runs it. Tapes recorded before
12-24 ran with `FaceObservations = true`, i.e. the face term and no complement.

Dispatch: `CountableEngineModel::accumulate_camera_extra` (`src/countable_belief.cpp:1182`). `camera_points_off` selects the
face term; then neither the footprint boost nor the complement runs.

#### 3.1.1 Point term — LIVE

Each mask point p is a mixture of box / clutter / wall (`countable_belief.cpp:174`, `mixture_unnormalized`):

```
u(p | c) = (1 − ε − π_w) · ℓ_box(p | c) + ε · clutter + π_w · wall(p)
```

ℓ_box has two forms, chosen per frame:
- **Ray form** (`Model.CameraVisibility` and the frame carries rays; `camera_log_box`, `countable_belief.cpp:105`):
  log ℓ_box = log Φ(m / σ_lat) − (t − ρ)² / 2R. t is where the ray from the camera through p enters the box, ρ the point's
  range, m the signed lateral margin of the ray inside the silhouette, σ_lat = (pixel σ / f) · ρ. Box-only: it refuses a
  union of parts (EC1).
- **Nearest-face form** (otherwise, and for every parts class): ℓ_box = N(sdf(p; c); 0, R), the signed distance to the
  nearest face of the union of parts.

**GAP:** information grows with the point count, bounded only by b_cam (Fable §2.2: "counted per point").
**Measured 12-23:** on the synthetic sofas the point term alone is unbiased in depth (§7, row P2). The earlier suspicion that
the nearest-face form on a union pulls depth is refuted.

#### 3.1.2 Extras — LIVE

- **Top anchor** on H (`accumulate_top`).
- **Footprint / depth-unobservability boosts** (`accumulate_footprint`, `Model.DepthUnobsPrecision`): skipped when the size
  comes from the prior. Measured 12-23 (§7, P1): switching them off changes nothing in the sofa depth error.

#### 3.1.3 Mask complement (the rendered-mask term) — FLAG (`Model.MaskComplement`; off in every agent's config since 12-24)

Code: `src/countable_mask_complement.h` (owner 12-13), `CountableBelief::accumulate_mask_complement`
(`countable_belief.cpp:1218`). Staged by the fitter when `lidar_measures_on_gated` and a camera is present
(`countable_fitter.cpp:2286`); replays rebuild it from the dump.

The point term scores only "the object is HERE" (mask pixels). The complement is the other half of the mask's likelihood:
"the object is NOT here". The model's camera-facing faces are rendered as quadrature samples x (grid per face, each solid part),
and each sample's pixel is scored against the mask:

```
E_complement(c) = Σ_x  w_x · c_x · (−log(1 − a_x κ))          κ = (1 − 2ε)/(1 − ε)
```

- w_x: the sample's image area over the image area one camera point stands for (a complement pixel weighs what a mask pixel
  weighs in §3.1.1).
- c_x = 1 − Φ(s/σ_px): probability that the sample's pixel is OUTSIDE the mask (s the signed pixel distance to the mask
  boundary, σ_px the projection σ of `countable_mask_membership.h`).
- a_x = V · (1 − τ) · P_in: probability that the object is visible there. V = Φ((t_o − ρ)/σ_o), occlusion by walls and the
  other objects' boxes (`first_room_crossing`); τ the part's transmission (no class sets one); P_in the box/disc outline
  mixture (round tables).
- ε = `Model.MaskPixelErrorRate`, the mask's per-pixel error rate. An outside label costs at most −log(ε/(1−ε)), never ∞.
- **Stated limits** (in the header): self-occlusion among the object's own parts is not modelled; image-border samples give
  nothing; the proportions' derivative is not taken.

**Measured 12-23, corrected (§7, P2c = `2026-12-23-complement-faces-off`).** The first P2 (12-23) credited this term with
holding the fridge's depth and blamed it for the sofa's ~30 cm shallow pull. Both effects belonged to the face term (§3.1.4):
P2's tapes ran `FaceObservations = true`, which skips the complement. With faces off, complement on (N0) against off (N2),
median depth |error|:

```
                      N0 complement   N2 none
synthetic sofas (S1)      0.6 cm       0.2 cm     no 30 cm pull in either arm
Webots sofa/armchair      8.8 cm       6.5 cm
fridges (F)              30.7 cm      30.8 cm     ~30 cm deep in BOTH: the point path does not bound a box's depth
backrest-less (MPB)      24.4 cm       3.4 cm     N0 flips yaw by 180° in 20/20 scenes, H +25.7 cm
```

- With the complement really in the objective, it never helps on any set or DOF that matters, and it is catastrophic on a mask
  that is missing a part. Hence off in every agent since 12-24 (live A/B, `2026-12-24-tour-ab-faces-complement`; that A/B
  changed faces and complement together, and EN ended early, so it is a reference, not a per-term ruling).
- No current camera configuration is right on both classes: the face term gives a good fridge and a bad sofa; the point path
  without the complement gives a good sofa and a bad fridge. **The fridge's depth is an open regression case.**
- **GAP (open, P3/P5 diagnostics of the term itself):** the complement alone prefers a shallower box on every set, single
  boxes included. Self-occlusion, the supporting wall and (on synthetic data) proportions are
  refuted. The drop sits on faces seen edge-on or grazing (side ends, backrest top), whose image is a strip along the mask
  outline. **Confirmed by P5 (per-sample):** with an exact model and a perfect mask, 95 % of the term's energy at the truth is
  on outline samples (|s/σ_px| ≤ 2), none on samples truly outside; the drop toward a shallower box is entirely theirs, on
  head-on faces as much as grazing ones. Cause: c = 1 − Φ(s/σ_px) charges the label's outline uncertainty while the model's own
  coverage a is taken as certain, so a correct outline pays ½ per sample and the term prefers a silhouette ~2σ_px inside the
  mask — a built-in shrink bias. Fix direction (design pending): a symmetric, soft predicted silhouette.
- **Missing parts (P3; P2c):** a mask missing the backrest costs 5.8 cm of height in 20/20 scenes with the complement, none
  without (P3, energy probe). In the full solve with faces off (P2c) it flips yaw by 180° in 20/20 scenes.
- P3 and P5 measure where the term's energy sits; they establish its outline bias, not the cause of any live error.

#### 3.1.4 Face term — FLAG (`Model.FaceObservations`, default false)

Code: `src/countable_face_obs.h::accumulate`.

Recorded tapes before 12-24 ran with this term ON (and so without the complement). The P1/P2 depth results of 12-23 belong to it
(corrected 12-25, §3.1.3): the ~30 cm shallow camera state on the sofa, and the good fridge depth (−0.1 cm), which the point
path does not reproduce.

For each vertical face k with outward direction d_k, the term is a two-state mixture:

```
L_k = m_k · exp(−r_k²/2) + (1 − m_k) · Φ(r_k)          r_k = (half_k(θ) − e_k) / σ_k
```

- **Seen face.** A Gaussian measurement of the face plane.
- **Cut or hidden face.** "The box reaches at least here": a one-sided bound.
- **e_k**, the measured extreme along d_k:
  - It is the soft upper q-quantile of the mask points, plus the sheet or edge correction.
  - q = clutter_frac / 4 (stated, not fitted).
- **σ_k² = σ_lat² sin²ψ + R̄ cos²ψ + σ_lat²** (the last term is the smoothing). ψ is the angle between d_k and the ray.
  - σ_lat = range · √(pixel σ/f)² + (stride/f)²/12 ).
- **m_k = P(face k's plane is measured).**
  - Source: the renderer `rc::vis::visible_part`, run on the model's own surface, with occluders and door openings.
  - Otherwise, the legacy cloud estimate (1 − cut_k)·seen_k.
- **Resolved factor** (a grazing face that no ray resolves): **DESIGNED**, `Model.FaceResolved`, spec
  `docs/superpowers/specs/2026-12-20-lidar-face-observations-design.md`.

**Fallback when the flag is off** (all classes except the box-only ones): the point term.
- Each mask point is a mixture of box / clutter / wall: u = (1−ε−π_w)·N(d; 0, R) + ε·clutter + wall
  (`countable_belief.cpp::mixture_unnormalized`).
- **GAP:** information grows with the point count, bounded only by b_cam. This is Fable §2.2: "counted per point".

### 3.2 LiDAR — GAP (DESIGNED)

**Today.** The beam term `common/ai_belief/beam_ray.h::accumulate_beam_rays`:

```
E_L = Σ_i E_i(θ)        (κ ≡ 1, rev 3.3.11)
```

- There is one term per mask-labelled ray, with membership m_i (hit / pass / front share).
- It is bounded across frames only by b_L.
- On sofa_25 it gives ≈ −1900 nats from 2383 rays, against ≈ 2.5 for the camera faces. It pins the depth through the card's
  fixed seat/back split.
- This is the term that violates "a frame's worth is bounded by construction".

**Target.** The same face form as §3.1, with:
- weights q_i (unfloored membership, from m_i = ε + (1−2ε)·q_i);
- σ_k² = σ_lat² sin²ψ + σ_rng² cos²ψ + σ_s², with σ_lat = (sample spacing projected on the ending surface, ρΔang/|sin β|) / √12
  (spec amendment A1), and σ_rng from the
  Helios SensorModel;
- m_k = 1 − Π_j(1 − ranged_j · labelled_j · resolved_j), resolved per lattice axis (1−e^{−N_el})(1−e^{−N_az}) (amendment A2).

Flag `Model.LidarFaceObservations`. Spec: as for §3.1.

**Status 12-23.** Built behind the flag and FAILED its rule (12-21, A3: sizes not within 2σ); with the camera faces it failed
every rule of the faces arm (12-23: faces leave the hidden depth free; walls then fix depth but width/yaw/front are lost). The
beam term stays the LiDAR channel. Measured 12-23 on the synthetic sofas: the LiDAR state holds the true depth (§7, P2), so
the "pins depth through the card's seat/back split" concern above is not what biases the sofa.

**Generic primitives (in progress, cylinder plan 2026-12-23).** `common/ai_belief/primitive.h` (Cyl, Box: sdf, ray entry +
margin, support, gradients in each primitive's parameters) and `common/ai_belief/beam_convex.h` (the same per-ray beam
likelihood for any convex primitive through its sdf; W mirrors `accumulate_beam_rays`). Not wired into any box model; the
cylinder (θ = cx, cy, H, r) uses them through the engine's optional `beam_accumulate` hook. Unions of primitives need the
first-crossing order over parts, not yet designed.

### 3.3 Structure (class and room priors that enter every frame) — LIVE

The terms are in `CountableBelief::accumulate_extra` (legacy path) and the θ-only channel (persistent path).

| term | form | code |
|---|---|---|
| room-axis alignment | ½λ(¼ sin 4(yaw − room axis))² | `accumulate_room_axis` |
| wall flush | flush posterior × ½λ gap² | `accumulate_wall` |
| no-cross | one-sided hinge on gap < margin | `accumulate_no_cross` |
| top, short height | one-sided | `accumulate_top`, `accumulate_short_height` |
| support | hard domain (energy +∞ outside): the extents of θ, and of what each channel measures, θ + B b (12-27) | `in_support` |

Two caveats:
- On LiDAR-only frames the Gaussian class anchors are skipped, so they are not counted as measurements (lidar-measures §7b).
- ⚠ The `fd_eps` Jacobians are slope-clamped (`jac_slope_clamp`). This is a stated numerical clamp, not a model term.

### 3.4 Detection and association — LIVE, partial

Code: `common/instance_tracker/instance_tracker.h::update`, with `countable_tracker_cycle.h:178`.

```
p(D_t | θ) = N(z_det ; ẑ(θ), P_θ + P_pred + R_det)  ·  shape statistic
```

- **ẑ(θ)**, INTENDED: the **predicted centroid of the visible part**: `CountableFitter::predicted_detection` renders the instance
  through the camera, with the mask's border contact (step 3d).
  EXECUTED (checked 12-25):
  - LIVE, the hook is wired: `run_cycle` sets `DetectionView::predict` (`countable_tracker_cycle.h:176`) to the fitter's
    `predicted_detection` (`specificworker_lifecycle.cpp:401`). It returns ẑ only when the ZED image and the slice's mask pixels
    are present and the render succeeds; otherwise nullopt ⇒ ẑ = the track's centre (cx, cy), P_pred = 0.
  - REPLAY: the tracker replay has no such hook, so every replayed pair is centre-only (the gate CSVs: `predicted` = 0 on all
    pairs). Yet on the census tapes (chair, table, toilet, hood, four tours) the replay reproduces every live assignment (0
    mismatching cycles), so ẑ changed no recorded assignment there. Whether it was computed live is not on the tape.
  - The census note's "ẑ is never set in countable_concept" is a replay fact; it is corrected here.
  With no covariance yet (a newborn) the centre gate is the metric fallback, `gate_fallback_m` (0.4 m for the chair).
- The gate is χ² on m² (+ shape statistic) ≤ `gate_mahalanobis`. ⚠ This is a hard gate: a decision rule, not a likelihood.
  Since 12-26 its rejection is no longer final where `Tracker.OneQuestion` is on (§3.4.1).
- **GAP 1.** ẑ is only as good as θ. A wrong depth (§3.2) moves ẑ off the mask, and the gate rejects the object's own mask,
  which then births a duplicate. This is the step-1 live failure (2026-12-20).
- **GAP 2.** R_det is a fixed per-class constant (`DetectionNoiseM`), not derived from the mask's visibility. A cut or oblique
  mask's centroid noise should come from the same σ_k as §3.1.
- **GAP 3 (Fable §2.1).** The merge survivor key is the likelihood of the latest centroid. It is not the posterior evidence.
- **GAP 4 (measured 12-25, `2026-12-25-removal-census`).** On four live tours, almost no chair, table, toilet or hood mask is
  assigned to its own node, although it lands next to it. Unassigned detections with a node alive lie within 0.5 m of one in
  81–87 % (chair), 46–74 % (table), 96–100 % (toilet) and 77–92 % (hood) of cases, at a median of about 0.1–0.2 m. tourEQ chair:
  43 of 2410 detections assigned. Each such frame is a MISS for existence (§4). Suspects:
  - the shape statistic (`shape_gate`, on for every agent, `specificworker_lifecycle.cpp:207`);
  - ẑ(θ) (GAP 1).
  **Separated 12-25: it is the shape statistic.** All these failures pass the centre test, at median m² 0.1–0.6 against 9, and fail
  on the shape term, at median 150–530 against a joint gate of 12.5. The bottom and top terms dominate.
  - `shape_gate.h` scores each point against the part nearest in plan, using that part's top and bottom.
  - A thin part (a 2 cm leg, a 3 cm back) misplaced by a few cm sends its points to a neighbouring part at another height. The
    result is a vertical excess of 16–55 cm against a 2.9 cm allowance (`var_bot` = 0 for a floor body).
  - Once a node has a covariance, its own masks are rejected, existence counts misses, and the node is removed and re-born through
    the metric fallback gate.
  **Envelope switch, 12-26** (03454c9a, d8d8b9db, ee2ad4c0). `CoreParams::shape_envelope_bbox` (on in the agent, recorded on the
  tape, replay override `--shape-envelope-bbox`) scores the points against box ∪ back panel instead of the nearest part. Box classes
  are bit-identical; chair, table (top only), toilet and sofa change. Replay A/B on the four census tours (c70560d1, note
  `2026-12-26-shape-envelope-ab`): chair assigned 1.3 % → 77.7 % (median shape t 169 → 5.4), table 13.6 % → 78.7 %, toilet
  0 % → 22.7 % but its median t is still 15.9 against 12.53 (rule R3 FAILS for the toilet). The far-assignment proxy R5 fails for
  sofa and table; against ground truth (82c843f3) the sofa's far assignments are the same object, the table's are mostly
  ungradable, and no cross-object assignment caused by the envelope was found.
  LIVE since tourER (12-26, `2026-12-26-tourER`): births on real objects 79–85 → 32 per tour, false removals about 41 → 4.
  - ẑ plays no part in the REPLAYED failures (no hook in the replay, which reproduces every live assignment; see ẑ above).
  Tools: `tracker_replay --dets-csv/--gate-csv`, `tools/existence/det_fates.py` and `gate_why.py`; results `2026-12-25-removal-census`.

#### 3.4.1 Explain before birth — LIVE per agent (`Tracker.OneQuestion`, default false)

On: bed, nightstand, chair, hood, refrigerator, table. Off: toilet (below), sofa (armchairs are detected as sofas; waits for
retina's top-3 classes). Code: `instance_tracker.h` (`TrackerParams::one_object`), `countable_tracker_cycle.h`
(`seed_merge_track`, `p_one_seed`). Spec `2026-12-26-one-question-same-object-design` §4.1.

The gate and the merge used to answer "is this the same object?" with different models. A misplaced node with a small σ rejected
its own detection on shape; the detection was born as a new node; the merge then said "one object" and dropped it. That loop made
bursts of duplicates (`2026-12-26-births-bursts`). Now a detection d that no gate assigned is asked the merge's question:

```
P(one | d, n) = one_or_two( node n , seed(d) ; look = the cycle's other detections )
seed(d):  μ = z_d,  P = R² I (or the detection's own variance),  size = class mean and spread,  yaw unknown
n* = argmax_n P(one | d, n)   over the nodes the z-gate does not reject
P(one | d, n*) > ½  ⇒  d belongs to n*: it is assigned (a hit for §4, a frame for the fit) and is not a birth
```

½ is the MAP boundary of two hypotheses, the one the merge already uses. d is left out of the look, so it is not counted twice.

- **It changes association, not the frame likelihood.** An explained detection enters §3.1 as any other frame, and the fit then
  weighs it by its innovation (`rc::fe::weigh_frame`). A frame far from a confident belief gets a weight near 0.
- **GAP 5 (misplaced node).** So this step stops the duplicates but probably does not move a misplaced node, while existence
  still counts the hit. Not tested live: the refrigerator, the case that
  showed the loop, was well placed on tourEU (0.05 m).
- **GAP 6 (shape mismatch now reaches the fit).** Detections that failed only on shape used to be ignored. Where the class
  geometry is wrong they now pull the size: on tourEU, 126 such detections shrank the toilet's depth from 0.71 to 0.54 m (0.70–0.72 m
  on the three tours without it). Hence off for the toilet, until its shape is corrected (GAP 4).
- **Not built: a Student-t scale on the prior**, s = (ν + T)/(ν + k). On recorded T and k, ν sits at or near its bound of 2 in every
  class, and s would rescale settled nodes on every cycle, because T also carries the shape mismatch (`2026-12-26-one-question-go-check`).

Live, tourEU against tourET (same route): births 74 → 37, bursts under 1 s 29 → 2, no detection given to a wrong object (177 table
detections ungradable). Part of the drop is variation between tours: tourER had 38 births without it (`2026-12-26-one-question-live`).

#### 3.4.2 The room's say in a birth (`rc::wall_birth_support`)

Each look's birth evidence is multiplied by what the room says of the detection's centre, at signed distance δ from the nearest wall
(inside positive), with r = `AI2WallReachM`:

```
free(δ)    = 1 − exp(−δ² / 2r²)  inside,  0 outside                                   every class
mounted(δ) = exp(−(δ − μ)² / 2v),  μ = standoff + ¾h̄,  v = h̄²/48 + σ_h² + σ_wall² + σ_look²
factor     = 1 − (1 − free)(1 − p_flush · mounted)                                     a class that HANGS and attaches to a wall
```

A hanging, wall-attached body's seen points lie between half its depth (a side, the underside) and its front face, hence μ and h̄²/48.
Until 12-29 every class had `free` alone: a mirror's centre 1.1 cm inside the wall line kept 0.001 of its evidence and was never born
(ncMirror2, about 4700 looks); now 0.885. A deep body (the hood) seen ON the wall line is still the wall's.

§4's P(in room) has the same form for such a class: in ← 1 − (1 − in)(1 − p_flush · exp(−(δ_c − standoff − ½h̄)² / 2(¼σ_h² + σ_wall² + nᵀPn))),
δ_c the belief centre's distance: a mirror's centre is centimetres off a line known to centimetres, so its side of the line says nothing.
Tested in `wall_birth_support_test`; not yet run live.

## 4. Existence — LIVE

Code: `src/countable_existence.cpp`, `countable_existence_step.h`.

```
p(hit | e=1, θ) = P_D(view cell) · LOS(θ, walls, occluders) · frame_share(θ)
p(hit | e=0)    = clutter
L_occ ← L_occ + log-LR(hit/miss), predicted with the hazard
keep  ⇔  σ(L_occ) · P(in room) ≥ ½          (owner ruling 12-20: occupancy only)
```

- The class factor L_cls removes on its own evidence: keep ⇔ σ(L_cls) ≥ ½ (owner 12-25). The product occupancy × class × in-room is
  NOT the removal test (a newborn is 0.5 × 0.8 = 0.4 and would be deleted at birth).
- **GAP (Fable §2.3).** P_D is learned from the same misses that test existence, so "absent" and "blind cell" are not
  separately identifiable for one instance.
- **GAP.** Existence reads only hit / miss. Face evidence (§3.1–3.2) does not enter it: the fit carries no existence weight.
- **GAP (measured 12-25, miss memory).** The look likelihood conditions each outcome on the previous one only:
  `p_det_given(q, prev, ρ(dt))`, a first-order chain, plus a per-class view-cell rate `vd`. On present objects the measured hit/miss
  correlation is 0.85 at 0.1 s, 0.70 at 1 s, 0.52 at 2.5–5 s and 0.31 at 10–20 s. It is the same within one view cell and across
  cells. The chain decorrelates in about 1 s, so a multi-second miss run counts as many near-independent looks. The false
  occupancy removals are about 40 misses of −0.05 nats each over about 6 s, while the robot moves about 0.9 m.
- **GAP (measured 12-25, P_D calibration).** The predictive P_D of a look overstates detection on present objects in tour
  conditions. Predicted → measured: chair 0.24 → 0.026, table 0.22 → 0.022, toilet 0.42 → 0.030, hood 0.48 → 0.21. The fridge,
  sofa and nightstand are near calibrated. Part of this is GAP 4 of §3.4: an unassigned mask is scored as a miss.
- **Census (12-25):** 163 of 210 removals on four tours were of real objects re-born within 5 s; one was a phantom.
  - 90 of the false removals were newborns removed by the old class product rule (fixed 12-25, above).
  - 73 were occupancy falls carried by the two gaps above.
- **Census after §3.4's changes (12-26):** false removals per tour: 4 (tourER, envelope), 16 (tourET, envelope, with bursts),
  5 (tourEU, envelope and §3.4.1; none by occupancy, all five by class). P_D and the miss memory have not been re-measured since.
- **The five class removals (12-27, `2026-12-27-class-flips`):** each was one update. Two defects, both fixed:
  - a channel's shared size offset carried the extent the LiDAR reads through 0, where the beam's gradient is undefined; the move
    statistic read a jump and reset the size to the class prior (3 of the 5);
  - an update that stops at the iteration cap keeps its moved mean but no information, and the size summary read that move as data.
    It is now booked as not data (`book_capped_update`).
  Replayed on four tours, recordings with a class removal go from 24 to 11. Not yet run live.
- **GAP (12-27).** The size summary is still a division of two Gaussians. In the first updates of an object, a posterior far from the
  class mean with little information implies an impossible size (hood_29: depth −6 m). Most of the 11 that remain are of this kind.

### 4.1 A person's answer (ask when unsure, 2026-12-27) — built, nothing asks yet

An answer does not change the likelihood. It replaces what the belief holds: a stated size or pose becomes that DOF's marginal and is held
(the masks' word against it goes to a ledger, one entry per view), and a stated class or existence is its prior log-odds ± the answer's nats
(`countable_answers.h`, `common/ask/answers.h`). The class footprint pull (§3.1.2) no longer acts on a stated side.

A confirmed pose has the same ledger, and is released when it is probably no longer true. **Open:** on A1's sofa tape the views do not argue
against a wrong width (1.00 m for a sofa of 1.85 m) more than against the right one, so the ledger of a stated size is not yet a usable reason to
ask again. It has to be solved before a person is connected (step 4).

## 5. Invariants the likelihood must satisfy

These are Stage A, Fable §6. Each is a property of the terms above, not of tuning.

- **I-a.** One frame's information is bounded by construction: at most 4 face terms per sensor. True for the camera (§3.1);
  false for the LiDAR (§3.2) and for the point fallback.
- **I-b.** A frame changes only what it saw. Hidden or cut faces are one-sided (Φ), unseen faces contribute nothing.
- **I-c.** Repeated similar views do not accumulate. b_c is shared within the viewpoint kernel and marginalised (Woodbury).
- **I-d.** The same σ model in every term: pixel/ring quantisation, range noise, and incidence ψ. It is not yet used by
  §3.4 (GAP 2).

## 6. Order of work implied by the gaps

Revised 12-23 (the 12-20 order put LiDAR faces first; they failed, §3.2). The sofa depth bias was then traced to §3.1.3; that
attribution was wrong (corrected 12-25: it was the face term, §3.1.4), and the complement is off live.

1. §3.1.3: a symmetric soft predicted silhouette (P5 confirmed the shrink bias) is a candidate, no longer a fix for a live error.
   Any challenger is compared against the live camera path (points, faces and complement off), on P2c's sets (S1, W, F, MPB),
   with the fridge's depth kept as a visible regression case.
2. §3.4 GAP 2: R_det from the face σ. This is small, but needed so that association reads the same model.
3. §4 identifiability of P_D vs absence, and §3.4 GAP 3 (survivor key). These are the decision rules of Fable step 1.
4. Unions of primitives (first-crossing order over parts) for the camera ray form and the beam, after the cylinder.

Added 12-25 (goal: stability, not cartography; removal census). These come before items 1–4 for the live fleet, in this order:

5. §3.4 GAP 4: the shape statistic. Score the mask against the object's envelope (its oriented bounding box), not its parts
   (spec `2026-12-25-shape-statistic-envelope-design`). The 3D distance outside the union of parts was the first proposal; it is
   the fallback arm, because a mask fills the gaps between parts (18 % of the census chair's points lie under the seat).
   Built 12-26 behind `shape_envelope_bbox`; replay result in GAP 4 above. Live since tourER; §3.4.1 followed on tourEU.
   Open: the toilet's remaining excess, which also keeps §3.4.1 off there.
6. §4 P_D calibration, to re-measure now that 5 is live, because an unassigned mask counted as a miss.
7. §4 miss memory: a long-memory term for the detector outcomes (a per-object detectability latent, the common-mode pattern).

## 7. Experiments that rule on these terms (12-21 … 12-26)

All under `docs/superpowers/results/`. Rules fixed before each run; one run, one scoring.

| id | question | result |
|---|---|---|
| T1 | is the truth a stationary point of the joint energy? (`2026-12-21-truth-stationary`, follow-ups 12-22) | with the exact geometry yes (39/40), but the engine leaves it by ~6 cm in width (inference, not likelihood); the mask term alone is biased small (w −6.5, h −4 cm); on Webots a ~5.5 cm depth offset comes from geometry vs card — the same ~6 cm residual P2 finds in both sensors |
| G1 | joint solve from birth over all frames (`2026-12-22-joint-solve-gate`) | FAIL (synthetic 8/20, 0/20); a frontal look measures width to 2 cm |
| C1 | walls and neighbours as constraints (`2026-12-22-contact-constraints`) | FAIL: frontal depth 15 → 6 cm synthetic, unchanged on Webots |
| C2 | camera + LiDAR faces, ± walls (`2026-12-23-contact-faces`) | FAIL every rule (§3.1.4, §3.2) |
| P1 | where does the frontal depth error come from? (`2026-12-23-frontal-depth-diagnostic`) | sofa: latent compromise between a camera state ~30 cm shallow and a LiDAR state at the truth; fridge box: depth flat; footprint boosts not the cause. ⚠ Tapes ran the FACE term (corrected 12-25): the camera state is the face path's |
| P2 | what does the mask complement contribute? (`2026-12-23-mask-complement-probe`) | ⚠ SUPERSEDED by P2c: its D0 ran the face term, not the complement. It reported: box, the complement holds depth; parts union, it causes the 30 cm shallow pull |
| P2c | P2 rerun with faces off, complement on (N0) vs off (N2) (`2026-12-23-complement-faces-off`) | the complement never helps on any set; sofa 0.6 / 0.2 cm, Webots 8.8 / 6.5 cm, fridge 30.7 / 30.8 cm (deep in both), backrest-less 24.4 / 3.4 cm with yaw flipped 20/20 under N0. The 30 cm pull and the good fridge depth were the face term's |
| P3 | where does the complement's pull come from; what do part-missing masks do? (`2026-12-23-complement-union-probe`) | not self-occlusion, not the wall: edge-on/grazing faces, on every set; backrest-less masks: −5.8 cm height 20/20 with it |
| P5 | which complement samples carry the pull? (`2026-12-23-complement-samples`) | outline strip: 95 % of the energy at the truth, 132 % of the drop (synthetic), fridge alike; Webots also a third truly outside |
| P4 | beam gradient at edges (`2026-12-23-beam-gradient-edges`) | analytic = FD on 153k rays, edges included (worst 6.7e-6) |
| R1 | why are real objects removed on live tours? (`2026-12-25-removal-census`, counter in the same note's follow-up) | 163/210 removals false, 1 phantom; class product rule killed newborns (fixed); occupancy falls = long miss runs + P_D 10× high; chair/table/toilet/hood masks land 0.1–0.2 m from their node but are not assigned |
| R2 | does scoring the shape against the envelope restore association? (`2026-12-26-shape-envelope-ab`, live `2026-12-26-tourER`) | yes for chair (1.3 → 77.7 % assigned) and table (13.6 → 78.7 %), not for the toilet (22.7 %); live births on real objects 79–85 → 32 |
| R3 | does asking the merge's question before a birth stop the duplicate bursts? (`2026-12-26-one-question-replay`, `-live`) | yes: bursts 29 → 2 live, 0 wrong-object assignments; the toilet's depth shrank, so off there; the Student-t prior scale was rejected on recorded data |
| R4 | why does the class factor flip in one update? (`2026-12-27-class-flips`) | channel offset past the support, and the mean a capped update keeps; both fixed; replay 24 → 11 recordings with a class removal |
