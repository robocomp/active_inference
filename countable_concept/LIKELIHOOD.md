# The countable object's generative model — one likelihood for every class

Status 2026-12-20 (branch feat/view-information). This page is the **target**: every term the engine uses should appear here
with its code location and status. Each change to the observation model must name the term it implements or corrects. A
change that matches no term is a patch, and is refused, or the page is amended first.

Status legend: **LIVE** in the code and in use · **FLAG** in the code, off by default · **DESIGNED** spec approved, not
built · **GAP** missing, or the code does something else.

## 1. State

- Box θ = (cx, cy, H, w, h, yaw), room frame. H is the height; w and h are the extents along the box's x and y.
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
                       + w_cam · Σ_{k=1..4} log L^cam_k(θ + B_cam b)    camera faces (§3.1)
                       + w_L   · Σ_k        log L^L_k(θ + B_L b)        LiDAR faces  (§3.2)
                       + log p_struct(θ | room)                          structure    (§3.3)
```

- w_cam and w_L are the per-frame tempering weights FX1 and FX2 (`FrameLatents::camera_weight`, `lidar_weight`).
- Reference: `persistent_engine.h::accumulate_channels` and `data_energy` (≈ l. 924–1035).

### 3.1 Camera faces (the face term) — LIVE when `Model.FaceObservations` and a complement is staged

Code: `src/countable_face_obs.h::accumulate`. Selected by `CountableEngineModel::camera_points_off`.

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

### 3.3 Structure (class and room priors that enter every frame) — LIVE

The terms are in `CountableBelief::accumulate_extra` (legacy path) and the θ-only channel (persistent path).

| term | form | code |
|---|---|---|
| room-axis alignment | ½λ(¼ sin 4(yaw − room axis))² | `accumulate_room_axis` |
| wall flush | flush posterior × ½λ gap² | `accumulate_wall` |
| no-cross | one-sided hinge on gap < margin | `accumulate_no_cross` |
| top, short height | one-sided | `accumulate_top`, `accumulate_short_height` |
| support | hard domain (energy +∞ outside) | `in_support` |

Two caveats:
- On LiDAR-only frames the Gaussian class anchors are skipped, so they are not counted as measurements (lidar-measures §7b).
- ⚠ The `fd_eps` Jacobians are slope-clamped (`jac_slope_clamp`). This is a stated numerical clamp, not a model term.

### 3.4 Detection and association — LIVE, partial

Code: `common/instance_tracker/instance_tracker.h::update`, with `countable_tracker_cycle.h:178`.

```
p(D_t | θ) = N(z_det ; ẑ(θ), P_θ + P_pred + R_det)  ·  shape statistic
```

- **ẑ(θ)** is the **predicted centroid of the visible part**: `CountableFitter::predicted_detection` renders the instance
  through the camera, with the mask's border contact (step 3d).
- The gate is χ² on m² (+ shape statistic) ≤ `gate_mahalanobis`. ⚠ This is a hard gate: a decision rule, not a likelihood.
- **GAP 1.** ẑ is only as good as θ. A wrong depth (§3.2) moves ẑ off the mask, and the gate rejects the object's own mask,
  which then births a duplicate. This is the step-1 live failure (2026-12-20).
- **GAP 2.** R_det is a fixed per-class constant (`DetectionNoiseM`), not derived from the mask's visibility. A cut or oblique
  mask's centroid noise should come from the same σ_k as §3.1.
- **GAP 3 (Fable §2.1).** The merge survivor key is the likelihood of the latest centroid. It is not the posterior evidence.

## 4. Existence — LIVE

Code: `src/countable_existence.cpp`, `countable_existence_step.h`.

```
p(hit | e=1, θ) = P_D(view cell) · LOS(θ, walls, occluders) · frame_share(θ)
p(hit | e=0)    = clutter
L_occ ← L_occ + log-LR(hit/miss), predicted with the hazard
keep  ⇔  σ(L_occ) · P(in room) ≥ ½          (owner ruling 12-20: occupancy only)
```

- The class factor L_cls removes on its own evidence.
- **GAP (Fable §2.3).** P_D is learned from the same misses that test existence, so "absent" and "blind cell" are not
  separately identifiable for one instance.
- **GAP.** Existence reads only hit / miss. Face evidence (§3.1–3.2) does not enter it: the fit carries no existence weight.

## 5. Invariants the likelihood must satisfy

These are Stage A, Fable §6. Each is a property of the terms above, not of tuning.

- **I-a.** One frame's information is bounded by construction: at most 4 face terms per sensor. True for the camera (§3.1);
  false for the LiDAR (§3.2) and for the point fallback.
- **I-b.** A frame changes only what it saw. Hidden or cut faces are one-sided (Φ), unseen faces contribute nothing.
- **I-c.** Repeated similar views do not accumulate. b_c is shared within the viewpoint kernel and marginalised (Woodbury).
- **I-d.** The same σ model in every term: pixel/ring quantisation, range noise, and incidence ψ. It is not yet used by
  §3.4 (GAP 2).

## 6. Order of work implied by the gaps

1. §3.2 LiDAR faces + resolved factor. This is the dominant term, and the root of the depth error and of §3.4 GAP 1.
2. §3.4 GAP 2: R_det from the face σ. This is small, but needed so that association reads the same model.
3. §4 identifiability of P_D vs absence, and §3.4 GAP 3 (survivor key). These are the decision rules of Fable step 1.
4. Point fallback → faces for the parts classes (§3.1 fallback). After Stage A.
