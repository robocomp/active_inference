# LiDAR Face Observations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the per-ray LiDAR beam term with at most four face observations per frame, using the camera's face likelihood
(`countable_concept/LIKELIHOOD.md` §3.2). Add the "resolved" visibility factor to both sensors.

**Architecture:**
- The camera face code `rc::face::accumulate` gains per-point weights and a caller-supplied noise model.
- The renderer `rc::vis::visible_part` gains a ranger + labeller overload and a resolved factor.
- The LiDAR rays enter through the engine's existing `accumulate_lidar_override` hook, behind `Model.LidarFaceObservations`.
- The camera's resolved factor is behind `Model.FaceResolved`. Both flags are off by default; off means bit-identical behaviour.

**Tech Stack:** C++23, Eigen, CMake/ctest (`countable_concept/tests`), the `replay` tool, Python 3 for the matrix report.

**Spec:** `docs/superpowers/specs/2026-12-20-lidar-face-observations-design.md` (owner-approved 12-20).
Model page: `countable_concept/LIKELIHOOD.md`.

## Global Constraints

- Worktree `/home/pbustos/robocomp/components/active_inference.worktrees/view-information`, branch `feat/view-information`.
  Commit per task. No push, no merge.
- **Flags.** `Model.LidarFaceObservations` and `Model.FaceResolved` are both bool, default `false`. Flag off ⇒ every existing
  test, golden and replay is bit for bit unchanged.
- **No thresholds, no cutoffs.** Every weight is a model probability. The only exclusions are exact:
  - Σq_i = 0 ⇒ no LiDAR face term;
  - no SensorModel on the frame ⇒ the beam is used, and this is reported.
- **Noise:** σ_k² = σ_lat² sin²ψ + σ_rng² cos²ψ + σ_s² (+ the smoothing σ_lat², as the camera), where:
  - σ_rng = hypot(range_sigma_floor_m, range_k_rel·ρ);
  - σ_lat = ρ·spacing/√12;
  - σ_s = `params_.model_sigma_m`.
- q = clutter_frac/4 (as the camera). n → Σq_i.
- **No labeller** (`f.complement` absent or not ok) ⇒ every LiDAR face m_k = 0, i.e. censored.
- **Coding rules (CLAUDE.md):**
  - `and`/`or`/`not`;
  - no `runtime_checked_*`;
  - parse numbers with `std::from_chars` only, and write files with `imbue(std::locale::classic())`;
  - test harnesses that parse files call `std::setlocale(LC_ALL, "")`.
- **Build:**
  - check `pgrep -a cc1plus` first;
  - `cd countable_concept/tests && cmake -B build && systemd-run --user --scope --quiet --collect -p MemoryHigh=40G -p MemoryMax=44G make -C build -j8 <targets>`;
  - test with `/usr/bin/ctest --test-dir countable_concept/tests/build -j16` (never `/usr/local/bin/ctest`);
  - known failures that stay failing: class_mixup_armchair, motion_weight_spin, motion_weight_rho0, pmb_calibration,
    instability_sigma_parked.
- Never `kill -9`. Ask the owner before starting Webots or the fleet.

## Review Focus

1. **A LiDAR-only frame** (labelled rays, no staged complement) must censor every face, never pull one inward. Test in Task 4.
2. **Old dumps** lack `beam.q` and `lidar_sensor`:
   - q is reconstructed from m with the frame's ε;
   - a missing sensor falls back to the beam with a stderr note, unless `--lidar-sensor-model` supplies it.
   - Tests in Tasks 3 and 4.
3. **The Helios is mounted inverted.** Ring elevations must be the ROOM-frame ones (r22 flip), and the ring order in the table
   must not matter. Tests in Tasks 2 and 3.
4. **Energy-only and readiness calls** (`Id`/`bd` null) must give the same E as the full call and must not crash. Test in
   Task 4.
5. **A sofa-like L shape:** rays on the backrest front lie inside the box and must not make the depth prefer the over-deep
   1.06 m. Test in Task 4.

---

### Task 1: Weighted points and a caller noise model in `rc::face`

**Files:**
- Modify: `countable_concept/src/countable_face_obs.h`: `Input` (~l. 27), `soft_upper_quantile` (l. 110), `accumulate` (l. 166).
- Test: `countable_concept/tests/face_obs_test.cpp`.

**Interfaces:**
- Produces, in `rc::face`:
  - `struct FaceNoise { double sig_lat = 0.0, sig_rng = 0.0; };`
  - New `Input` members:
    - `const std::vector<double>* weights = nullptr;` (null ⇒ weight 1 per point);
    - `std::function<FaceNoise(int k, const Eigen::Vector3d& at)> noise;` (unset ⇒ today's camera σ);
    - `double sigma_s2 = 0.0;`
  - `soft_upper_quantile(x, q, tau, w, density, const std::vector<double>* weight = nullptr)` solves
    Σ weight_i·S((x_i − e)/τ) = q·Σ weight_i, and its density is Σ weight_i·S′/τ.

- [ ] **Step 1: Write the failing tests** in `face_obs_test.cpp` (reuse its synthetic sofa fixture):
  - `unit_weights_bit_identical`:
    - the same Input with `weights` = all 1.0 gives Id, bd, E bit-equal (`std::memcmp`) to `weights = nullptr`;
    - the camera path keeps its `points.size() < 4` guard only when `weights == nullptr`.
  - `zero_weight_points_ignored`: append 500 points 3 m outside the box with weight 0 (others 1). The result equals the run
    without them: |ΔE| < 1e-9, ‖ΔId‖ < 1e-6.
  - `all_zero_weights_no_term`: every weight 0 ⇒ E unchanged, Id and bd zero.
  - `noise_hook_sets_sigma`:
    - `noise` returns {0.02, 0.01} for every k, `sigma_s2 = 1e-4`;
    - then `diag.sigma[k] == sqrt(0.02²(1−c²) + 0.01²c² + 0.02² + 1e-4)·sqrt(1 + 1/max(1, q·Σw))`, with c = |ray·d_k| at the
      quantile point. Recompute c in the test from `diag` (store `cpsi` in `Diag`) to 1e-9.
- [ ] **Step 2: Run and see them fail.** `make -C build -j8 face_obs_test && ./build/face_obs_test` ⇒ compile errors / FAIL.
- [ ] **Step 3: Implement.** n becomes W = Σw everywhere it appears: `q·n` in κ, `z_max`'s bound, and σ's `1/max(1, q·n)`.
- [ ] **Step 4: Fix the noise rule when `noise` is set.** The quantile needs τ before p* is known, so:
  - τ_k = noise(k, weighted mean point).sig_lat·√3/π;
  - then σ_a² = sig_lat²(1−c²) + sig_rng²c² + sig_lat² + sigma_s2, with noise(k, p*) at the quantile point p*;
  - unset ⇒ exactly today's expressions (sig_lat global, sig_rng² = R̄).
  - Add `std::array<double,4> cpsi{}` to `Diag`.
- [ ] **Step 5: Run.** `./build/face_obs_test` ⇒ ALL PASS. Also run `/usr/bin/ctest --test-dir build -R "face|chair_face|table_face"` ⇒ pass.
- [ ] **Step 6: Commit.** `feat(face): weighted points + caller noise model (LiDAR faces, task 1)`.

### Task 2: Renderer — ranger + labeller overload, resolved factor, `Model.FaceResolved`

**Files:**
- Modify: `countable_concept/src/countable_visible_part.h` (`Camera` l. 62, `VisiblePart`, `visible_part` l. 117).
- Modify for the flag:
  - `countable_config.h/.cpp` (next to `Model.FaceObservations`, cpp l. 388);
  - `countable_belief.h` (params, next to `face_observations` l. 285);
  - `countable_belief_params.h` l. 40;
  - `countable_replay.h` l. 131 (dump);
  - `tools/replay/replay.cpp` (l. 162 flags, l. 619 missing-allowed list).
- Modify: `countable_belief.cpp::accumulate_faces` (~l. 1000). Extract the labeller camera into
  `rc::vis::Camera CountableBelief::labeller_camera(const CountableFrame& f, const rc::face::Input& in) const`, and set
  `vc.resolved = params_.face_resolved`.
- Test: `countable_concept/tests/visible_part_test.cpp`.

**Interfaces:**
- Produces, in `rc::vis`:
  - `struct Ranger { Eigen::Vector3d origin = Eigen::Vector3d::Zero(); std::vector<double> ring_elev_rad; double az_step_rad = 0.0; };`
    The ring elevations are in the ROOM frame, in any order.
  - `Camera::resolved` (bool, default false).
  - `VisiblePart::top_share` (`std::array<double,4>`): the top face's share of each plane's measurement, 0 when nothing
    measures it.
  - `double ray_solid_angle(const Ranger&, double elev_rad)` = az_step × local ring gap. The local gap is half the distance
    between the two neighbouring rings of the sorted table; at either end of the table it is the single adjacent gap.
  - `double pixel_solid_angle(const Camera&)` = (stride_px / f_px)².
  - `VisiblePart visible_part(const Box&, const Ranger&, const Camera& labeller, const Uncertainty&, bool keep_samples = false)`.
- Model of the new overload. Per sample x of face j:
  - facing_j is from the RANGER origin (same Φ rules);
  - in_field = Φ((el − el_min)/s)·Φ((el_max − el)/s), where el is x's elevation from the ranger, el_min/el_max are the
    table's extremes, and s = local gap/√12;
  - labelled = the labeller camera's pin·pun for x (today's code, unchanged);
  - v = in_field·labelled.
- Resolved, per (j, k):
  - N_jk = Σ over the band-(j,k) samples of ω_s / ray_solid_angle(el_s), where ω_s = A|n·d|/ρ² from the ranger;
  - resolved_jk = 1 − exp(−N_jk);
  - measured_k = 1 − Π_j(1 − facing_j·mean_band(v)_jk·resolved_jk).
- The camera overload with `resolved = true` uses the camera's ω and `pixel_solid_angle`.
- Implement both overloads on one core: `detail::render(box, labeller, const Ranger* r, u, keep)`. With the ranger null and
  `resolved` false the old overload must be bit-identical.

- [ ] **Step 1: Write the failing tests** in `visible_part_test.cpp`:
  - `old_overload_unchanged`: the existing 8 cases still pass untouched.
  - `ranger_front_measured`:
    - box 1.0×0.9×0.8 at (0, 2), yaw 0;
    - ranger at (0, −1, 1.075), rings −15°…+15° every 2°, az 0.2°;
    - labeller = an in-image camera with no border touch;
    - assert `measured[kNY] > 0.95`.
  - `back_needs_resolution`: same box seen across its top:
    - ranger at z 0.85, 3 m away ⇒ `measured[kPY] < 0.2`;
    - ranger at z 2.5 ⇒ `measured[kPY] > 0.8`.
  - `labeller_cut_censors_lidar`: labeller touches the right border and the box extends past it ⇒ the right plane's
    `measured < 0.05` under the ranger overload.
  - `ring_order_irrelevant`: an ascending and a descending table give equal `ray_solid_angle` and equal `measured` (1e-12).
  - `camera_resolved`: `resolved = false` equals the old overload bit for bit; `resolved = true` lowers `measured[kPY]` for a
    camera at z 0.82 over a 0.8 m top.
- [ ] **Step 2: Run and see them fail.** `make -C build -j8 visible_part_test && ./build/visible_part_test` ⇒ FAIL / compile error.
- [ ] **Step 3: Implement** the core, the overload, `ray_solid_angle`, `pixel_solid_angle` and `top_share`.
- [ ] **Step 4: Wire `Model.FaceResolved`:**
  - config `getb("Model.FaceResolved", false, …)` → `cfg.face_resolved` → `params.face_resolved`;
  - dump `v("face_resolved", x.face_resolved)`, and an older dump that lacks it is allowed in replay's missing list;
  - replay `--face-resolved` forces it on.
- [ ] **Step 5: Run.** `./build/visible_part_test` ⇒ ALL PASS. Full `/usr/bin/ctest --test-dir build -j16` ⇒ only the 5 known failures.
- [ ] **Step 6: Commit.** `feat(vis): ranger+labeller renderer, resolved factor, Model.FaceResolved (task 2)`.

### Task 3: Stage the unfloored labels and the Helios SensorModel on the frame and in the dump

**Files:**
- Modify: `common/ai_belief/beam_ray.h` (`BeamRays`, l. 452): add `std::vector<double> q;` (the unfloored label; empty in
  older dumps).
- Modify: `common/lidar_select/lidar_select.h`: clear `out.q` at l. 186, and `out.q.push_back(lb->second)` beside `out.m` at l. 247.
- Modify: `countable_concept/src/countable_belief.h` (next to `mask_error_rate`, l. 611):
  `struct LidarSensor { std::vector<double> ring_elev_rad; double az_step_rad = 0.0, range_sigma_floor_m = 0.0, range_k_rel = 0.0; bool ok() const; };`
  - `ok()` ⇔ ≥ 2 rings, az_step > 0 and floor > 0.
  - New member `LidarSensor lidar_sensor;` on `CountableFrame`.
- Modify: `countable_replay.h`: `fields()` for `LidarSensor`; `v("q", x.q)` in BeamRays (l. 190); `v("lidar_sensor", …)` in
  the frame (l. 226).
- Modify: `countable_fitter.h/.cpp`:
  - store `helios_range_sigma_floor_m_` and `helios_range_k_rel_` at the SensorModel lookup (l. 236–262);
  - add `std::optional<LidarSensor> CountableFitter::lidar_sensor_now() const`, holding the room-frame ring elevations
    asin(r22·sin e) moved out of `offer_lidar` (l. 2734–2741). `offer_lidar` calls it;
  - fill `frame.lidar_sensor` beside `frame.mask_error_rate` (l. 2156);
  - print once: `[lidar-measures] sensor-model-file: azimuth_step_deg=…; range_sigma_floor_m=…; range_k_rel=…; ring_elev_room_deg=a,b,…`.
- Modify: `tools/replay/replay.cpp`:
  - `--lidar-sensor-model FILE` reads `key = value` lines with the keys above (`ring_elev_room_deg` comma-separated, ROOM
    frame), using `std::from_chars`;
  - it applies to frames whose `lidar_sensor` is not ok;
  - `lidar_sensor` and `beam.q` are added to the missing-allowed list.
- Test: `countable_concept/tests/beam_staging_test.cpp`, `replay_test.cpp`.

**Interfaces:**
- Produces: `BeamRays::q`, `CountableFrame::lidar_sensor`, `CountableFitter::lidar_sensor_now()`, and the replay option
  `--lidar-sensor-model FILE`. Task 4 consumes all of these.

- [ ] **Step 1: Write the failing tests:**
  - `beam_staging_test` case (d): the staged `out.q[i]` equal the labeller's `second` for every staged ray;
    `Σ out.q == out.q_sum` to 1e-12; `out.q.size() == out.m.size()`.
  - `replay_test`, a new case `lidar_sensor_roundtrip`: a frame with `beam.q = {0, .5, 1}` and a 4-ring sensor
    writes and reads back equal.
  - `replay_test`, a new case `sensor_file_parse_es_locale`:
    - call `std::setlocale(LC_ALL, "")` with LANG es_ES set by ctest;
    - parse a file with `azimuth_step_deg = 0.2`, `ring_elev_room_deg = 15.0,-15.0,1.5`;
    - expect az = 0.2·π/180 exactly as `from_chars` gives it, and 3 rings.
  - Set `ENVIRONMENT "LANG=es_ES.UTF-8"` on `replay_test` if it is not set already.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement** the staging, the dump fields, `lidar_sensor_now` (with the `offer_lidar` refactor), the file reader
  and the log line.
- [ ] **Step 4: Run.** The two tests pass. Full ctest ⇒ only the 5 known failures. `replay` on `sofa_25_1797777913_0001.bin`
  (concept-loop `sofa_concept/etc/replay/`) gives the same state columns as before the task (diff the CSVs ignoring timing columns, e.g. `*_ms`).
- [ ] **Step 5: Commit.** `feat(lidar): stage unfloored labels + Helios SensorModel on the frame and the dump (task 3)`.

### Task 4: `accumulate_lidar_faces` through the override hook, `Model.LidarFaceObservations`

**Files:**
- Modify:
  - `countable_config.h/.cpp`, `countable_belief.h` (params `lidar_face_observations`), `countable_belief_params.h`,
    `countable_replay.h` (dump field);
  - `replay.cpp` (missing-allowed list; `--lidar-face-obs` forces it on; `--lidar-face-diag FILE` writes, per update, the
    t, update, k, e, r, m, sigma, top_share, Σq and n_rays, like `--face-diag` l. 381).
- Modify: `countable_belief.cpp`: the new function, and the override at l. 1450.
- Create: `countable_concept/tests/lidar_face_test.cpp`; a CMake target copying `existence_tape_test`'s (l. 382–388:
  sources `../src/countable_belief.cpp ../src/countable_mask_membership.cpp`, the same include directories, LANG env).

**Interfaces:**
- Consumes:
  - Task 1's `Input::weights`, `noise`, `sigma_s2`;
  - Task 2's `visible_part(box, Ranger, Camera, u)`, `top_share`, `ray_solid_angle`, `labeller_camera(f, in)`;
  - Task 3's `BeamRays::q` and `CountableFrame::lidar_sensor`.
- Produces:
  - `void CountableBelief::accumulate_lidar_faces(const CountableBeliefState&, const CountableFrame&, Eigen::Matrix<float,6,6>& Id, Eigen::Matrix<float,6,1>& bd, double* E) const;`
  - `bool CountableBelief::lidar_faces_apply(const CountableFrame&) const` ⇔ the flag is on, `f.beam` is non-empty with
    `q_sum > 0`, and `f.lidar_sensor.ok()`.
  - `std::vector<double> CountableBelief::lidar_q(const CountableFrame&) const`:
    - `beam.q` if its size matches the endpoints;
    - else the reconstruction max(0, (m − ε)/(1 − 2ε)) when ε = `f.mask_error_rate` is in (0, ½);
    - else empty, and then `lidar_faces_apply` is false.
  - `const FaceDiag& last_lidar_face_diag() const` (the same type as `last_face_diag_`).
- The override becomes:
  - the first-crossing test hook first, unchanged;
  - else, if `lidar_faces_apply(f)`: accumulate into `*Id`/`*bd` when they are non-null (otherwise into local zero
    matrices) and add to `*E` when it is non-null; return true;
  - else return false.
- The function body:
  - points = the endpoints as float; weights = `lidar_q(f)`; `in.cam` = `beam.origin`; q = clutter_frac/4;
    `sigma_s2` = model_sigma_m²; the σ_yaw and σ_H come from `covariance()` as in `accumulate_faces`;
  - noise(k, at):
    - ρ = |at − o|;
    - sig_lat = ρ·sqrt(s_k·gap(el)² + (1 − s_k)·az²)/√12, with s_k = `top_share[k]` at the iterate and gap(el) the local
      ring gap at at's elevation;
    - sig_rng = hypot(floor, k_rel·ρ);
  - measured: a lambda over the ranger overload with the labeller `labeller_camera(f, in)`. When `f.complement` is absent
    or not ok it returns {0,0,0,0}.

- [ ] **Step 1: Write the failing tests** in `lidar_face_test.cpp`. The fixture is a box-only countable class; the frame has a
  ray fan from (0, −1.5, 1.075) and a staged complement whose camera sees the whole box. Cases:
  - `flag_off_beam_unchanged`: flag false ⇒ the override returns false; the energy equals the beam's.
  - `zero_q_no_term`: every q = 0 ⇒ `lidar_faces_apply` is false.
  - `no_sensor_falls_back`: an empty `lidar_sensor` ⇒ false.
  - `q_reconstructed_from_m`: `beam.q` empty, ε = 0.001 ⇒ `lidar_q` equals the original q within 1e-9.
  - `no_labeller_all_censored`: no complement ⇒ `last_lidar_face_diag().m` is all 0, and E(h = 0.9) ≥ E(h = 1.3) − 1e-9
    (a censored face never prefers a smaller box).
  - `energy_only_equals_full`: E from the call with `Id = bd = nullptr` == E from the full call (bit-equal).
  - `lshape_backrest_does_not_pin_depth`:
    - truth: an L-shaped sofa (seat H 0.45 over depth 0.92; back H 0.81, 0.25 deep at the rear; w 1.8);
    - endpoints are the true first hits of a 0.2° × 2° fan;
    - state: a box with the front fixed and depth h ∈ {0.92, 1.06};
    - assert E_face(0.92) ≤ E_face(1.06) + 0.5 (half a nat: the faces must not prefer the over-deep box);
    - print E_beam for both, as information only.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement** the params, the config and dump flag, `lidar_q`, `lidar_faces_apply`, `accumulate_lidar_faces`,
  the override and the diag.
- [ ] **Step 4: Run.** `./build/lidar_face_test` ⇒ ALL PASS. Full ctest ⇒ only the 5 known failures. The agent builds
  (`countable_concept/build`, -j8).
- [ ] **Step 5: Commit.** `feat(lidar): LiDAR face observations behind Model.LidarFaceObservations (task 4)`.

### Task 5: Four-arm replay matrix and report

**Files:**
- Create: `tools/step3/lidar_face_matrix.sh`. Arguments: tape list, sensor file, out directory. It runs every tape × arm
  in parallel (`xargs -P 16`).
- Create: `tools/step3/lidar_face_report.py`.
- Create: `docs/superpowers/results/2026-12-20-lidar-face-replays.md` and its directory for the CSVs.
- Create: `countable_concept/etc/helios_sensor_model_webots.txt`.

**The four arms** (replay flags, on top of today's `--face-obs`):
- base;
- `--face-resolved`;
- `--lidar-face-obs`;
- both.

All arms also get `--lidar-sensor-model FILE` and `--lidar-face-diag`.

**Tapes:**
- `/tmp/concept_live/ov/cwt/bed_concept/etc/replay/bed_28_1797700181_0001.bin`
- `/tmp/concept_live/ov/cwt/bed_concept/etc/replay/bed_29_1797703666_0001.bin`
- `/tmp/concept_live/ov/cwt/bed_concept/etc/replay/bed_30_1797703666_0002.bin`
- `…/active_inference.worktrees/concept-loop/sofa_concept/etc/replay/sofa_{11,12,13,16,17}_1797723723_000{1,2,3,6,7}.bin`
- the same directory's `sofa_25_1797777913_0001.bin`

Copy the files into `/home/pbustos/replay_tapes/lidar_face/` first, because /tmp is not durable.

- [ ] **Step 1: Produce the sensor file.**
  - Ask the owner, then start Webots (threerooms-piso-living), the bridge and robot_concept (systemd-run scopes as in the
    ledger).
  - Run `webots-shadow/components/shadow-bridge-dds/tools/check_plane.py` and write the four keys. The ring elevations must
    be in the ROOM frame: device values × the r22 sign (−1, mounted inverted).
  - Stop everything with SIGTERM.
- [ ] **Step 2: Write the matrix script.** It calls `countable_concept/tests/build/replay TAPE --face-obs --lidar-sensor-model F <arm flags> --lidar-face-diag OUT/<tape>_<arm>.faces > OUT/<tape>_<arm>.csv 2> …err`.
- [ ] **Step 3: Write the report script.** Per tape × arm it reads the CSV with the `gn_cap` column, as in
  `docs/superpowers/results/2026-12-20-step0/summ.py`, and gives:
  - n updates and cap %;
  - final w, d, H, std_w, std_d;
  - for sofa_25, |d − 0.92|;
  - NEES via `tools/step0/nees_persistent.py` where the tape has truth.
  Output: one markdown table per tape.
- [ ] **Step 4: Run all 36 jobs.** Check every `.err` for "FAIL" and for the "sensor absent" note. Expected:
  - zero FAIL;
  - the base arm equals step 3d's vp3 numbers in the ledger.
- [ ] **Step 5: Write the results doc.**
  - The tables, then for each tape one line on what changed and why, citing `--lidar-face-diag` (m, top_share, Σq).
  - Expectation, NOT a gate: sofa_25's d leaves 1.06 ± 0.02.
  - Report L1 (free space dropped) on b28–b30 explicitly.
- [ ] **Step 6: Step-1 tape.** Check whether `tracker_replay` re-runs the fit. If it does, run `tracker_sofa_1797791937` with
  the flag and report births and removals as indicative. If it does not, say so in the doc and skip.
- [ ] **Step 7: Commit.** `results: LiDAR face observations, four-arm replays (task 5)`. Commit the CSVs only if they are
  < 5 MB in total; otherwise commit the tables and leave the CSVs in the durable directory.

### Task 6: Ledger, model page, full suite

**Files:**
- Modify: `docs/superpowers/plans/2026-12-20-fable-steps-1-4-ledger.md`. Add a step-3 LiDAR section:
  - what was built;
  - the matrix headline;
  - L3 still open: the offer path prices LiDAR with the beam.
- Modify: `countable_concept/LIKELIHOOD.md`:
  - §3.2 status → FLAG (built, off by default);
  - §3.1 resolved → FLAG;
  - §5 I-a stays true for the LiDAR under the flag.

- [ ] **Step 1:** Full `/usr/bin/ctest --test-dir countable_concept/tests/build -j16` ⇒ only the 5 known failures. Paste the
  summary line into the ledger.
- [ ] **Step 2:** Edit both documents. The defaults stay OFF: turning the flags on in a class config is the owner's call after
  Stage A.
- [ ] **Step 3: Commit.** `docs: ledger + LIKELIHOOD status after LiDAR faces (task 6)`.
