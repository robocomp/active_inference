# Cylinder Primitive Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A 4-DOF cylinder (cx, cy, H, r; no yaw) runs on the shared `PersistentEngine` with exact geometry in the camera,
LiDAR and θ-only terms. A synthetic test (bottles on tables, floor cylinders) is scored by the spec's rules R1–R4, with every
box path bit-identical.

**Architecture:**
- **Geometry kernels.** Closed-form kernels behind one primitive interface (`common/ai_belief/primitive.h`: Cyl and Box, gradients
  in each primitive's own parameters), plus a beam kernel for any convex primitive built on the beam file's generic 1-D
  likelihood: `quantile_nodes_z` and `ray_likelihood`.
- **Engine model.** A `CylinderEngineModel` with N = 4 and kYaw = −1. The engine gains one optional model hook so the LiDAR
  channel can bypass the box-only `BeamPart` path.
- **Belief.** `CylinderBelief` reuses the box belief's per-point camera mixture. The mixture is extracted into a shared component
  first, so nothing is implemented twice.
- **Data and scoring.** The multiview harness renders cylinders and tables. The replay tool runs `CylinderBelief` for the
  truth-stationary probe and the joint solve.

**Tech Stack:** C++23, Eigen, CMake, header-only engine; Python 3 runner and scorer.

**Spec:** `docs/superpowers/specs/2026-12-23-cylinder-primitive-design.md` (approved 12-23).

## Global Constraints

**Coding:**
- C++23; `and` / `or` / `not`; no `runtime_checked_*`; no `Qt::DirectConnection`.
- Parse numbers from files with `std::from_chars` only. Write data files through `imbue(std::locale::classic())`.
- No `-march=native` and no `-DEIGEN_MAX_ALIGN_BYTES=0` in anything linked to libdsr.
- No thresholds, clamps or σ floors without a model argument. Any stated stand-in is flagged in a comment, as the spec flags
  them: 18/20, the 1 cm table-top σ, the bottle's radius std.

**Builds:**
- Check `pgrep -a cc1plus` first.
- Build inside `flock /tmp/cc_build.lock systemd-run --user --scope --quiet --collect -p MemoryHigh=40G -p MemoryMax=44G make -j8 <targets>`,
  from `countable_concept/tests/build` or `common/ai_belief/tests/build`.
- Run ctest as `/usr/bin/ctest -j16`.
- Don't edit headers while a build runs.

**Commits:**
- On `feat/view-information` only.
- Each message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- No push.

**Spec rules:**
- **Boxes bit-identical (R3).** Every existing ctest passes. The frontal joint-solve rows of syn_wall00, syn_fridge00,
  sofa_wall1_true_live and armchair_free1_true_live reproduce bit for bit against
  `~/replay_tapes/webots_masks/frontdiag/run/D0/<stem>.csv` (row `E`, columns 5–10).
- **Kernel tolerances (R4):** SDF |error| < 1e-5 m against dense sampling; every Jacobian within relative 1e-4 of central
  differences; 10⁴ random cases per check.
- **Staging never reads the truth.** The cylinder's current estimate drives it, as a box with w = h = 2r and yaw 0.
- **The bottle's tolerance** is σ\* = 0.0129 m on cx, cy and r. Floor cylinders use 0.02 m on every DOF.

## Review Focus

1. **A ray grazing the cylinder's rim** (closest approach on a cap edge). The beam crossing and its derivative must stay finite
   and continuous. Test in Task 3.
2. **A camera point on the cylinder axis** (‖p_xy − c‖ = 0). The SDF Jacobian's radial part is 0, not NaN. Test in Task 2.
3. **A cylinder resting on a support with base variance > 0.** H and r must still converge, with the base error carried. Test
   in Task 5.
4. **An engine model with kYaw = −1 and the outlier volatility on.** No out-of-bounds write. Test in Task 1.
5. **A frame with LiDAR rays but no camera points** (LiDAR-only). The cylinder update must not divide by zero points. Test in
   Task 5.

---

### Task 1: Engine — yaw guard and an optional LiDAR hook

**Files:**
- Modify: `common/ai_belief/persistent_engine.h`:
  - the line `Mo(kYaw) = 0.0;` (~2249);
  - the beam sites at ~959, ~964, ~1031, ~1817 and ~2075.
- Test: `common/ai_belief/tests/engine_no_yaw_test.cpp` (new), registered in `common/ai_belief/tests/CMakeLists.txt` the way
  `engine_no_beam_test` is.

**Interfaces:**
- Produces an optional model hook that the engine prefers over `beam_parts` + `BeamChannel` when present:
  `void beam_accumulate(const State& s_L, const Frame& f, Eigen::Matrix<float,N,N>* I, Eigen::Matrix<float,N,1>* b, double* E) const`.
  - It must feed every place the engine reads the LiDAR channel: the GN build, the energy, the information-only build and the
    gap-ray count. The gap-ray count becomes 0 when the hook is present.
  - The offer path (`offer_parts`) is untouched.
- Produces `if constexpr (kYaw >= 0) Mo(kYaw) = 0.0;`.

- [ ] **Step 1: Write the failing test.** `engine_no_yaw_test.cpp` builds `toy_model.h`'s model variant with kYaw = −1 and a
  `beam_accumulate` hook that adds a known quadratic, ½ Σ (θ_i − 1)². It runs one update with
  `VolatilityConfig{outlier_rate = 0.1, outlier_spread_m = 0.5}`. Assertions:
  - `CHECK(updated state is finite)`;
  - `CHECK(|θ − 1| < 1e-3)` after convergence, which proves the hook's energy entered;
  - `CHECK(engine.last_gap_rays() == 0)`.
- [ ] **Step 2:** Build and run it. Expect a compile failure (no hook path) or an AddressSanitizer / Eigen assert on
  `Mo(kYaw)`.
- [ ] **Step 3: Implement.**
  - The guard.
  - A concept `HasBeamHook<M>` (`requires` on `beam_accumulate`), checked with `if constexpr` at each beam site. The box branch's
    code stays textually what it is today.
- [ ] **Step 4:** Run the new test, then the full ai_belief and countable ctest (`/usr/bin/ctest -j16`). All pass.
- [ ] **Step 5: Commit** with the message "engine: kYaw guard in the outlier branch; optional model LiDAR hook (box path
  unchanged)".

### Task 2: Primitive interface and its first two primitives (cylinder, box)

Owner 12-23: the kernels sit behind one primitive interface, so a card can later mix primitives in a union.

**Files:**
- Create: `common/ai_belief/primitive.h` (namespace `rc::ai::prim`).
- Test: `common/ai_belief/tests/primitive_test.cpp`.

**Interfaces (Produces):**
- **The parameter vector.** Each primitive has a fixed parameter vector p in the room frame and `static constexpr int P`.
  - The object's model owns the map from its θ to p as a `Eigen::Matrix<double, P, N>` J, the way `BeamPart::J` maps θ today.
  - Primitives know nothing about θ.
- `struct Cyl { double cx, cy, z0, z1, r; static constexpr int P = 5; };` with p = (cx, cy, z0, z1, r).
- `struct Box { double cx, cy, z0, z1, yaw, hx, hy; static constexpr int P = 7; };` with p = (cx, cy, z0, z1, yaw, hx, hy).
  - Box is an upright box with half extents (hx, hy). It is not wired into any model in this plan. It exists to prove the
    interface on a second shape, and for later unions.
- `struct RayHit { double t; double m; };`
  - t is the first entry along the unit ray.
  - m is the signed lateral margin of the ray inside the silhouette, positive inside: what `CameraBoxRay::m` is for boxes.
- Free functions, overloaded per primitive (ADL), each with an optional gradient in p:
  - `double sdf(const Prim&, const Eigen::Vector3d& x, Eigen::Matrix<double, Prim::P, 1>* d_dp = nullptr)`.
    - The Cyl form is the spec's capped-cylinder SDF.
    - On the axis, the radial part of the gradient is 0.
  - `bool ray_entry(const Prim&, const Eigen::Vector3d& o, const Eigen::Vector3d& u, double t_max, RayHit&, Eigen::Matrix<double, Prim::P, 1>* dt_dp = nullptr, Eigen::Matrix<double, Prim::P, 1>* dm_dp = nullptr)`.
  - `double support(const Prim&, const Eigen::Vector2d& n, Eigen::Matrix<double, Prim::P, 1>* d_dp = nullptr)`.
    - Cyl gives c·n + r.
    - Box gives c·n + hx·|n·e_x| + hy·|n·e_y|, with e_x and e_y its yaw axes.
- `template <class T> concept Primitive = requires(...) { T::P; sdf(...); ray_entry(...); support(...); };`
- `template <Primitive Pr> bool is_convex_v = true;` Both primitives are convex. Unions are not primitives.

- [ ] **Step 1: Write the failing tests.** Run them on both `Cyl` and `Box` through one templated test body: 10⁴ random shapes,
  points and rays, seeded `std::mt19937_64(1223)`.
  - `sdf_matches_dense_sampling`: |sdf − brute| < 1e-5 m. The brute value is the min over a dense surface grid (2000 × 400 for
    Cyl; 400 per edge per face for Box), plus the inside/outside sign.
  - `box_sdf_matches_parts_geometry`: Box `sdf` equals `rc::ai::parts::box_sdf` on the same box in local coordinates to 1e-6.
  - `ray_entry_matches_bisection`: |t − t_bisect| < 1e-9 on hitting rays; `false` on missing rays.
  - `grads_fd`: each gradient of sdf, t, m and support within relative 1e-4 of central differences, h = 1e-6.
  - `cyl_sdf_on_axis_finite`: finite gradient with radial part 0 (Review Focus 2).
  - `concept_holds`: `static_assert(Primitive<Cyl> and Primitive<Box>)`.
- [ ] **Step 2:** Run. Expect a FAIL (header missing).
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expect a PASS.
- [ ] **Step 5: Commit** "primitive interface (sdf, ray entry + margin, support; gradients in p) with Cyl and Box, brute-force and
  FD tests (R4)".

### Task 3: Beam kernel for any convex primitive

**Files:**
- Create: `common/ai_belief/beam_convex.h` (namespace `rc::ai::beam`).
- Test: `common/ai_belief/tests/beam_convex_test.cpp`.

**Interfaces:**
- Consumes: `rc::ai::prim::Primitive`, `sdf` (Task 2). From `beam_ray.h`: `quantile_nodes_z`, `ray_likelihood`, `StudentT`,
  `GaussLegendre01`, `kBeamZMax`, `kBeamZStep`, `kBeamN`, `kBeamFarSigmas`, `BeamRays`, `BeamConfig`.
- Produces:
  - `template <prim::Primitive Pr> double convex_ray_energy(const Pr&, const BeamRays&, std::size_t i, const BeamConfig&, Eigen::Matrix<double, Pr::P, 1>* grad = nullptr)`;
  - `template <prim::Primitive Pr, int N> void accumulate_beam_rays_convex(const Pr&, const Eigen::Matrix<double, Pr::P, N>& J, const BeamRays&, const BeamConfig&, Eigen::Matrix<double, N, N>* W, Eigen::Matrix<double, N, 1>* g, double* E)`.
  - W follows exactly the information rule `accumulate_beam_rays` uses for a box (`beam_ray.h:1319-1345`: read it and reproduce
    it for one part), stated in a comment with the line it mirrors.
  - One convex primitive per call. A union needs the first-crossing order over parts, which is the separate design the owner
    queued (the ray-based term for unions).

**The model** is the box's, on one convex solid, through `sdf` only:
- d = min over t ∈ [0, ρ_max] of sdf(o + t·u). The SDF along a ray into a convex solid is convex in t, so a 1-D convex minimum.
- π = Φ(−d/σ_s).
- Node levels z = {kBeamZMax, stepping down by kBeamZStep, …, d/σ_s} into `quantile_nodes_z`, which gives δ_k and w_k.
- t_k = the smallest root of sdf(o + t·u) = δ_k in [0, t\*].
- `ray_likelihood(st, ρ, m, π, ρ_max, t_k, w_k, dE_dt, &dE_dpi, dE_dw)`.
- The gradient in p by the chain rule:
  - ∂t_k/∂p = −∂_p sdf / ∂_t sdf at the root;
  - plus the nodes' and weights' dependence on d through ∂d/∂p = ∂_p sdf at t\*.
- A ray with d > kBeamFarSigmas·σ_s gives exactly 0.

- [ ] **Step 1: Write the failing tests**, templated over `Cyl` and `Box`, with 2000 random rays near each shape.
  - `energy_matches_reference`: relative error < 1e-4 against an independent evaluation of the spec's p(ρ|θ) integral: a
    20 000-point trapezoid in δ over the upper tail, with t(δ) by bisection on `sdf`.
  - `grad_fd`: relative error < 1e-4 against central differences, including rays grazing a rim or edge (Review Focus 1).
  - `far_ray_zero`: E == 0.0 exactly for d > 8σ_s.
  - `pi_zero_zero`: E == 0.0 when π underflows.
  - `box_vs_existing_report`: for 200 rays on one Box, print the existing `beam_rays_energy` (one `BeamPart`) next to
    `convex_ray_energy`: the median and maximum relative difference. Report-only, no assertion. The two quadratures place their
    nodes differently, and the number goes into Task 9's results doc.
- [ ] **Step 2:** Run. Expect a FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expect a PASS. Confirm that `beam_ray.h` is unchanged (`git diff --stat` shows only new files).
- [ ] **Step 5: Commit** "beam kernel for any convex primitive on the generic 1-D beam likelihood; reference + FD tests on Cyl
  and Box".

### Task 4: Extract the camera point mixture from CountableBelief (box bit-identical)

**Files:**
- Create: `countable_concept/src/countable_point_mixture.h`.
- Modify:
  - `countable_concept/src/countable_belief.cpp`: `mixture_unnormalized`, `wall_component_frac`, `wall_component`, `responsibilities`,
    `point_energy`, around lines 174–260;
  - `countable_concept/src/countable_belief.h`: members `point_wall_`, `point_polygon_`.
- Test: the existing ctest, plus the R3 rows script from Task 8 (run it here on the 4 stems with the current replay binary).

**Interfaces (Produces):**
- `class PointMixture` holding `const CountableBeliefParams&`, the staged `WallRef` and the room polygon. Methods:
  - `void stage(const WallRef& true_wall, const std::vector<Eigen::Vector2f>& polygon)` and `void clear()`;
  - `float unnormalized(const Eigen::Vector3f& p, float R, double log_box, std::array<float,3>& u) const`. The box term enters as
    its log density: −d²/2R for the SDF form, or `camera_log_box` for the soft-silhouette form, chosen by the caller.
  - `std::array<float,3> responsibilities(...)` and `double point_energy(...)`, with the same inputs.
- CountableBelief keeps its public methods. They forward to a `PointMixture` member.

- [ ] **Step 1:** Record the baseline. Run `/usr/bin/ctest -j16` and the 4 R3 replay rows into `/tmp/r3_before/`.
- [ ] **Step 2:** Move the code verbatim into `PointMixture`. The float operation order must be unchanged: same expressions,
  same types.
- [ ] **Step 3:** Rebuild and run ctest. All pass. The 4 rows are `cmp`-identical to `/tmp/r3_before/`.
- [ ] **Step 4: Commit** "countable: camera point mixture as a shared PointMixture (bit-identical)".

### Task 5: CylinderEngineModel and CylinderBelief

**Files:**
- Create: `countable_concept/src/cylinder_belief.h`, `countable_concept/src/cylinder_belief.cpp`.
- Test: `countable_concept/tests/cylinder_belief_test.cpp`. Register it like `headboard_sdf_test`, adding `cylinder_belief.cpp`.

**Interfaces:**
- Consumes: Task 1's hook; Task 2's `prim::Cyl` + `sdf` / `ray_entry` / `support`; Task 3's `accumulate_beam_rays_convex<prim::Cyl, 4>`; Task 4's `PointMixture`;
  `CountableBeliefParams` (span, priors, mixture params, beam config); `CountableFrame`.
- Produces:
  - `struct CylinderState { float cx, cy, H, r; Eigen::Matrix<float,4,1> vec() const; static CylinderState from_vec(const Eigen::Matrix<float,4,1>&); };`
  - `struct CylinderEngineModel`. It satisfies `PersistentModel` with N = 4 and kYaw = −1, has no kYawModePeriod or
    kQuarterPerm, and has kProportions = 0. Its hooks:
    - camera points: `sdf_prim` / `sdf_jacobian` from `prim::sdf(Cyl)`, or from `prim::ray_entry(Cyl)` when
      `params.camera_visibility and frame.has_rays` (the same selection as the box). The mixture comes via `PointMixture`.
    - `accumulate_extra`: the top anchor on H, as the box does.
    - **No** `depth_unobs_precision` boosts.
    - `accumulate_containment` via `prim::support(Cyl)`. `accumulate_wall_prior` (attachment) only when the card declares one.
    - `beam_accumulate`: Task 1's hook, via Task 3. The cylinder's J (5 × 4) maps θ = (cx, cy, H, r) to p = (cx, cy, z0, z1, r): z0's row is 0 (the support base is held), and z1 ← H.
    - `chain_jacobian`: the (cx, cy) rows of `rc::ai::view::chain_B(lever)`.
    - `class_prior_mean`: seed (cx, cy), the class H and r.
    - `prior_cov_diag` / `process_noise_diag`: the box's (cx, cy, H) entries, with r taking the box's w entry divided by 4
      (w = 2r). No new constant process noise.
    - `in_support`: H − z0 > 0 and r > 0. `canonicalize`: identity.
  - `rc::interp::PartBox ni_part(const CylinderState&, double z0)`: NI1's disc. It is {c, yaw 0, hw = hh = r, z0, z1 = H,
    rho = r, pd = 0}, so `rc::interp::penetration` works unchanged.
  - `class CylinderBelief`:
    - `CylinderBelief(const CylinderState&, const CountableBeliefParams&)`;
    - `float update(const CountableFrame&)`;
    - `double data_energy(const CylinderState& s_cam, const CylinderState& s_L, const CylinderState& s_th, const CountableFrame&) const`;
    - `const CylinderState& state() const`;
    - `Eigen::Matrix<float,4,4> covariance() const`;
    - `rc::ai::engine::FrameLatents<4> frame_latents(const CountableFrame&) const`. It maps the frame's 6-arrays:
      - cx, cy, H take indices 0, 1, 2;
      - r takes index 3 (w), with variances divided by 4 (w = 2r);
      - `chain_cov_size` is applied to (H, r), with r's variance divided by 4;
      - `chain_cov_yaw` is ignored.
- `update` stages `PointMixture` from `frame.wall` / `frame.room_polygon` and sets the camera origin when
  `camera_visibility and has_rays`. It then runs the engine's update and clears both, as
  `CountableBelief::update_persistent_cycle` does (`countable_belief.cpp:1879-1907`). The box-only steps are omitted:
  `resolve_front_geometric`, size summary, axis prior.

- [ ] **Step 1: Write the failing tests.**
  - `converges_noise_free_floor`: truth θ = (1.0, 2.0, 0.8, 0.25).
    - Frames hold 400 points sampled on the surface visible from a camera at (1.0, −0.5, 1.2), and 200 LiDAR rays ray-cast
      from (1.0, −0.6, 0.4) with m = 0.9.
    - Seed (1.08, 1.95, 0.7, 0.3).
    - After 20 updates: |θ − truth| < 1e-3 on every DOF.
  - `converges_resting_with_base_var` (Review Focus 3): a bottle (0.031, H_own 0.20) on a base at 0.75 m with base_var (0.01)².
    After 20 updates, |cx, cy, r error| < 1e-3 and H within 2σ of the reported sd.
  - `lidar_only_frame` (Review Focus 5): a frame with rays and no points updates without NaN, and the state moves toward the
    truth.
  - `ni_disc_penetration`: two cylinders of r = 0.2 with centres 0.3 m apart have penetration 0.1 m (to 1e-9); at 0.5 m apart,
    0.
  - `containment_zero_inside`: the containment energy is 0 for a cylinder 0.1 m inside a square room, and > 0 when it crosses
    a wall.
- [ ] **Step 2:** Run. Expect a FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expect a PASS. Full ctest passes.
- [ ] **Step 5: Commit** "CylinderBelief: 4-DOF cylinder on the persistent engine (camera mixture shared, cylinder beam,
  support-function walls)".

### Task 6: Card — shape "cylinder"

**Files:**
- Modify:
  - the manifest loader that reads `[model]`: find it with `grep -rn "\[model\]" common/concept_manifest`;
  - `countable_concept/src/countable_config.cpp` (`load_countable_config`, line ~37), to carry `shape` and `[prior.radius]`
    into `CountableBeliefParams`: new fields `bool cylinder = false; float prior_radius_m = -1, prior_radius_std = -1;`;
  - `common/concept_manifest/bottle.concept.toml`: add `[model] shape = "cylinder"` and `state = ["cx","cy","H","r"]`;
    `[prior.radius] std_m = 0.005`; `[prior.height]` with mean_m = 0.20 and std_m = 0.03.
    - Each new number carries `from = "nominal"` and a `why` stating that it is the synthetic test's draw spread, ⚠ flagged
      as not sourced.
- Test: `countable_concept/tests/cylinder_card_test.cpp`.

- [ ] **Step 1: Write the failing tests.**
  - `bottle_card_loads_cylinder`: the params have `cylinder == true`, radius 0.031 ± 0.005 and height 0.20 ± 0.03.
  - `box_cards_unchanged`: every other `*.concept.toml` loads with `cylinder == false`, and its params equal the pre-change
    load field by field. Record that load as a fixture first.
- [ ] **Step 2:** Run. Expect a FAIL.
- [ ] **Step 3:** Implement. A card with `shape = "cylinder"` and no `[prior.radius]` throws `std::runtime_error` naming the
  card.
- [ ] **Step 4:** Run. Expect a PASS. Full ctest passes.
- [ ] **Step 5: Commit** "card: shape = cylinder, [prior.radius]; bottle card (test spreads flagged)".

### Task 7: Multiview — cylinders, tables, staging from the cylinder

**Files:**
- Modify:
  - `countable_concept/tests/test_scene.h`: add `struct SceneCyl { Eigen::Vector2f c; float r, z0, z1; };` and
    `first_hit_cyl(origin, d, std::span<const SceneCyl>)`. Then extend `first_hit` with an overload that also takes cylinders.
    The existing signature is unchanged.
  - `countable_concept/tools/multiview/multiview.cpp`.
- Test: the bit-identity check below, plus `countable_concept/tests/test_scene_cyl_test.cpp` (`first_hit_cyl` against
  bisection, 10⁴ rays, |Δt| < 1e-6).

**Interfaces:**
- Env `MV_CYL=bottle|floor`, together with `MV_DUMP_DIR`. These are the spec's sets B and C: 20 draws each, seeded `key({11, id})`.
  - **B:** a table, a rendered `SceneBox` 0.8 × 0.6 × 0.75 m, against a wall; the bottle at a uniform point of its top, at
    least r inside the edges; r ~ N(0.031, 0.005); H_own ~ N(0.20, 0.03).
  - **C:** free placement; r ~ U(0.15, 0.30); H ~ U(0.40, 0.90).
- Looks V5 (frontal look 0 first), M0, live only.
- Mask labels:
  - the cylinder is label 1;
  - the table is 100+ (an occluder that returns LiDAR hits and stays out of the mask, as the S2 neighbours).
- Names `syn_bottleNN_live` / `syn_cylNN_live`.
- `truth.txt` lines: `STEM cx cy H r z0`. This is 6 numbers, distinct from the box truth's 6 by name; the replay's cylinder
  reader takes this format.
- Staging and the cylinder update:
  - In `run_engine`, when MV_CYL is set, a `CylinderBelief` runs beside the box instance.
  - Before each `f.observe_slice(*inst, 0)`, the box belief's state is set from the cylinder estimate: cx, cy, H,
    w = h = 2r, yaw 0. Staging thus reads the cylinder's current estimate, never the truth.
  - The resulting frame goes to `cylinder.update(frame)`. `f.run_inference` is not called for the box.
  - The rests_on base is staged with `set_support_base(0.75, 0.01²)`, ⚠ the spec's flagged stand-in.
  - The dump records the frames as today.

- [ ] **Step 1:** Write `test_scene_cyl_test.cpp`. Run it: FAIL.
- [ ] **Step 2:** Implement `SceneCyl` and `first_hit_cyl`. Run: PASS.
- [ ] **Step 3:** Implement MV_CYL in `multiview.cpp`.
- [ ] **Step 4: Bit-identity.** With MV_CYL unset, regenerate shard 0 (`MV_DUMP_DIR`, as `frontdiag/gen.sh` does). The
  syn_wall00/05/10/15 live and cam dumps are `cmp`-identical to `~/replay_tapes/webots_masks/stationary/dumps_syn/`.
- [ ] **Step 5:** Generate sets B and C (10 shards each) into `~/replay_tapes/webots_masks/cylinder/dumps_{bottle,cyl}`.
  40 dumps plus the truth files exist.
- [ ] **Step 6: Commit** "multiview: MV_CYL bottle/floor sets, cylinder render + LiDAR, staging from the cylinder's estimate".

### Task 8: Replay — the cylinder probe and joint solve

**Files:**
- Modify: `countable_concept/tools/replay/replay.cpp`:
  - template `JointProblem` and `joint_solve` on the belief type B and its N;
  - the box instantiation must be textually the same computation.
- Create: `tools/cylinder/r3_rows.sh`, which reruns `--front-diag` (`FRONT_DIAG_LAT_ONLY=1`) on the 4 R3 stems and compares
  row E columns 5–10 with `frontdiag/run/D0`.

**Interfaces:**
- `--cylinder TRUTH OUT`. The dump's seed builds a `CylinderBelief` from the seed state (cx, cy, H, r = (w + h)/4) and the
  dump's params, with the cylinder card from `--card FILE`. Every frame updates it. On the kept frames (every 12th, as the
  joint solve):
  - **probe:** the Nelder–Mead minimum of Σ data_energy started at the truth (`nelder_mead` generalised to 4 DOFs);
  - **joint solves:** `front` (look 0) and `all` (5 looks) from the birth state; one start, since there is no front ambiguity.
- One CSV row per stem: `stem, truth4, probe4, front4, all4, front_sd4, all_sd4, J values`.

- [ ] **Step 1:** Run `tools/cylinder/r3_rows.sh` before the change. It prints `4/4 identical`.
- [ ] **Step 2:** Template `JointProblem` / `joint_solve`. Add `--cylinder`.
- [ ] **Step 3:** Run `r3_rows.sh` again: `4/4 identical`. Run ctest.
- [ ] **Step 4:** Smoke-run `--cylinder` on one B dump. A row appears, all finite. Don't read errors against the truth.
- [ ] **Step 5: Commit** "replay: --cylinder probe + joint solve (JointProblem templated on the belief); R3 rows identical".

### Task 9: Run, score, report

**Files:**
- Create: `tools/cylinder/run.py` (B and C, `-j16`) and `tools/cylinder/score.py`.
- Create: `docs/superpowers/results/2026-12-2x-cylinder-primitive.md` and `.score.txt`.

The scorer applies the spec's rules exactly:
- **R1:** probe within tolerance in ≥ 18/20 per set.
- **R2 (V5):** `all` within tolerance in ≥ 18/20.
- **R2 (V1):** `front` cx, cy and r within tolerance in ≥ 18/20.
- **Tolerances:** B uses 0.0129 m on cx, cy and r, with H report-only; C uses 0.02 m on every DOF.
- **R3:** the `r3_rows.sh` result plus ctest.
- **R4:** the Task 2 and 3 test results.
- It prints per-scene errors, the rule lines and the verdict.

- [ ] **Step 1:** Write `run.py` and `score.py`. Score once, after the whole run.
- [ ] **Step 2:** Launch the run under `systemd-run --user --scope --quiet --collect --unit=cl-cyl-run … nohup setsid …`.
- [ ] **Step 3:** Score. Write the results doc with the verdict per rule. If any rule fails, the doc says that phase 2 and the
  Webots amendment wait for the owner.
- [ ] **Step 4: Commit** "result: cylinder primitive synthetic test (R1–R4)".
