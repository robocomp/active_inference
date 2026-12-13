# Objects Do Not Interpenetrate (NI1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The shared countable engine's persistent path adds CW1-style profile energy E = ½p²/(σ_s² + v_j) for the penetration depth p of this object's solid parts into each cross-class neighbour's solid parts.

**Architecture:** Pure geometry goes in a new header, `countable_interpenetration.h`: upright part boxes, a separating-axis penetration test, and the neighbour variance pushed through the geometry. The fitter's existing neighbour read (`refresh_neighbours` → `neighbours_` → `frame.foreign_boxes`) gains each neighbour's solid, taken from its class manifest. `CountableEngineModel::accumulate_containment` adds the new term next to CW1's walls. So it gets CW1's exact treatment: it is in the GN energy and the move statistic, it stays out of the posterior covariance, and it is a prior on own θ only. No engine-template change.

**Tech Stack:** C++23, Eigen, the countable_concept tests (CMake, ctest).

**Spec:** `docs/superpowers/specs/2026-12-11-object-non-interpenetration-design.md` (owner-approved 12-11; profile form per CW1 / the 11-24 ruling).

## Global Constraints

- **CLAUDE.md is binding.** No thresholds, gates, clamps, σ-floors or fitted constants. Use and/or/not. Use `std::from_chars` for any parsing, and type-attributed DSR only. Never `Qt::DirectConnection`.
- **The energy is exactly** `E = ½·p²/(σ_s² + v_j)`:
  - σ_s = `params_.model_sigma_m` (Model.ModelSigmaM).
  - v_j = J_j·diag(std_j²)·J_jᵀ, with J_j = ∂p/∂θ_j over the neighbour's θ_j = (cx, cy, H, w, h, yaw).
  - p ≥ 0. While the solids are apart or touching, p = 0, and value, gradient and curvature are all exactly 0.
- **Treatment, as CW1:** the term adds to Id, bd and E inside `accumulate_containment`. It never enters the posterior covariance, and it never moves the neighbour.
- **Pairs:**
  - cross-class only (`neighbour.cls != own concept_class`);
  - skip a neighbour whose node id is among this instance's OF1 support candidates (`support_cands_`, `Candidate::id`);
  - a neighbour with an empty solid (an old replay dump, or a class with no manifest) is inert.
- **Solid of a class:** `parts_geometry.h`'s table for that class (`[shape] solid = "parts"` → the `[[shape.part]]` solid boxes; `kind = "region"` rows are NOT solid; "box" → the whole box over its body band, ∪ the back panel).
- **Builds:** `~/.local/bin/mem_make -C <dir> [one target]` only, in the foreground. Tests: in countable_concept/tests/build run `LANG=es_ES.UTF-8 /usr/bin/ctest -j4 --timeout 2400 -E pmb_calibration_known_failure`, with no `timeout` wrapper. The only allowed failures are class_mixup_armchair_known_failing, motion_weight_spin_known_failing and motion_weight_rho0_known_failing.
- **Goldens:** the legacy (flag-off) path is untouched and stays bit-identical. Do not re-record goldens. No pass bound may be set just above a measured value.
- **Commits:** by explicit paths, message ending with the two attribution lines (Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com> / Claude-Session: https://claude.ai/code/session_019DrdF9mYWK8PSUvLWeSAW1). No push, no merge. Never kill -9.

## Review Focus

1. **A chair tucked under a table** (seat below the top's underside, legs under the top) must have p = 0 exactly. Task 1, test `tucked_chair_zero`.
2. **A yaw at 45° and at multiples of 90°:** the SAT axes from both footprints are each other's face normals, so the axis set must not degenerate. Task 1, test `rotated_pairs`.
3. **A neighbour with zero std on some components** (only position std published) must give finite v_j and no NaN. Task 1, test `partial_std`.
4. **The hood (hanging, z0 > 0) over a worktop:** the z-interval axis must use each part's absolute [z0, z1]. Task 1, test `hanging_over_base`.
5. **Same-class neighbours** (two chairs): no term. Task 2, test `same_class_skipped`.

---

### Task 0: Step 0 — diagnose the live chair-into-table case (no code)

**Files:** none. Write the finding to the ledger.

- [ ] **Step 1:** In `/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing/tourNw_p2/logs/chair_concept.log`, follow chair_321 around t_ms 1796982832169–1796982852670. LTOM keyframes in `crossing/tourNw/repertory_after_p2.json` put it 0.02 m from TABLE_ROUND's centre once, between visits to CHAIR_0. Use room_1's own-frame fit: yaw −0.0023, t (−4.234, +4.639). TABLE_ROUND world is (−6.3845, 2.2724); CHAIR_0 world is (−6.7027, 1.66876).
- [ ] **Step 2:** Decide which it is: (a) the chair's mask or cloud took in the table top, so the centroid moved; (b) a table-top detection was associated to the chair track; (c) a merge or resurrection moved the node. Quote the log lines.
- [ ] **Step 3:** Record a ledger line `Task 0: <a|b|c> — <evidence>`. If (b) or (c), add `Ruling: NI1 proceeds; association/merge item opened separately`.

### Task 1: Pure geometry — penetration of two unions of upright boxes

**Files:**
- Create: `countable_concept/src/countable_interpenetration.h`
- Test: `countable_concept/tests/interpenetration_test.cpp` (+ `add_executable`/`add_test` in `countable_concept/tests/CMakeLists.txt`, following `containment` or `parts_geometry_test`)

**Interfaces:**
- Produces, in `namespace rc::interp`:
  - `struct PartBox { Eigen::Vector2d c; double yaw, hw, hh, z0, z1; };` (room frame, upright, half extents along local x/y)
  - `double penetration(const PartBox& a, const PartBox& b);` → the smallest overlap over the 5 SAT axes (z and the 4 footprint face normals); 0 when any axis separates or touches
  - `std::vector<PartBox> solid_of(const Eigen::Matrix<double,6,1>& theta, const rc::ai::parts::Table& T, double z0);` (θ = cx, cy, H, w, h, yaw), built on `parts_geometry.h`'s carve/solid layout. Solid rows only, never `kind = "region"`.
  - `struct Term { double E; Eigen::Matrix<double,6,1> grad; Eigen::Matrix<double,6,6> hess_gn; };`
  - `Term interpenetration_term(const Eigen::Matrix<double,6,1>& theta_own, const rc::ai::parts::Table& own, double own_z0, const Eigen::Matrix<double,6,1>& theta_nb, const Eigen::Matrix<double,6,1>& std_nb, const rc::ai::parts::Table& nb, double nb_z0, double sigma_s);`
- **The term:** sum over own-part × neighbour-part pairs with p > 0 of ½p²/(σ_s² + v), where v = Σ_k (∂p/∂θ_nb,k · std_k)².
  - Use the GN form: residual r = p/√(σ_s²+v), J = ∂p/∂θ_own/√(σ_s²+v). hess_gn = JᵀJ, grad = Jᵀr.
  - v is held fixed per evaluation, as CW1 holds v.
  - The Jacobians may be analytic or central differences. Whichever is used, the test compares it with the other within 1e-6 relative.

- [ ] **Step 1: Write failing tests**
  - `tucked_chair_zero`: a table top of 1.2 × 0.8 at z [0.70, 0.73] and a chair (chair manifest table) under it, seat at 0.45 and backrest top at 0.85, with the backrest outside the top's footprint. Assert `E == 0.0` and `grad.isZero(0)`.
  - `chair_through_top`: the same chair centred under the top's centre. Assert E > 0, and that one GN step `θ − hess_gn⁻¹·grad` (on cx, cy) increases the min footprint separation.
  - `rotated_pairs`: yaws 0, π/4 and π/2 on either box. Penetration is symmetric in a↔b and continuous in yaw (max jump < 1e-9 across a 1e-6 rad step).
  - `partial_std`: std_nb = (0.05, 0.05, 0, 0, 0, 0). Assert finite E and grad.
  - `hanging_over_base`: a hood box over [1.99, 2.28] above a worktop over [0.02, 0.76]. Assert E == 0.
  - `soft_in_sigma`: E with std_nb = s·(0.05, 0.05, 0.02, 0.02, 0.02, 0.05) is strictly decreasing in s over {0, 0.5, 1, 2, 4}, with no step.
- [ ] **Step 2:** `~/.local/bin/mem_make -C countable_concept/tests/build interpenetration_test`. It fails to compile (no header): red.
- [ ] **Step 3:** Implement the header.
- [ ] **Step 4:** Run `countable_concept/tests/build/interpenetration_test`. All pass.
- [ ] **Step 5:** Commit.

### Task 2: Neighbour solids reach the frame

**Files:**
- Modify: `common/ai_belief/foreign_box.h` (add `std::vector<rc::interp::PartBox> solid;`, or the parts table key: the implementer picks whichever lets the engine model evaluate `interpenetration_term`; it is the neighbour's solid at its published θ, plus its θ and std)
- Modify: `countable_concept/src/countable_fitter.cpp` (`refresh_neighbours`: load each neighbour class's parts table once per class from `rc::countable_manifest_path(cls)` and cache it, like `neighbour_size_std_`; attach it)
- Modify: `countable_concept/src/countable_replay.h` (`fields(ForeignBox)`: the new member. Confirm an old dump without the key still loads and leaves it empty; if the reader rejects a missing key, make it tolerant)
- Test: `countable_concept/tests/interpenetration_test.cpp` (append)

**Interfaces:**
- Consumes: Task 1's `PartBox`, `solid_of`, `rc::ai::parts::Table`.
- Produces: `ForeignBox::solid` (or the table key), filled for every usable neighbour. Empty means inert.

- [ ] **Step 1: Failing tests**
  - `neighbour_solid_from_manifest`: a ForeignBox of class "table" at a known θ yields exactly one solid part (the top) with z0 = top_under·H and z1 = H.
  - `same_class_skipped`: with own class "chair", a chair neighbour contributes no term. Test this through the selection function `bool ni_pair(const std::string& own_cls, const ForeignBox& nb, std::span<const std::uint64_t> support_ids, std::uint64_t nb_id)`, declared in `countable_interpenetration.h`.
  - `support_pair_skipped`: `ni_pair` is false when nb_id is in support_ids.
  - `old_dump_loads`: a replay record without the new key loads with an empty solid.
- [ ] **Step 2:** Build the test target. It is red.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Green, and `replay_test` and `tracker_replay_test` still pass.
- [ ] **Step 5:** Commit.

### Task 3: The term in the persistent engine

**Files:**
- Modify: `countable_concept/src/countable_belief.cpp` (`CountableEngineModel::accumulate_containment`: after the walls, for each `f.foreign_boxes` entry with `ni_pair(...)`, add `interpenetration_term(...)` to Id, bd and *E, cast to the float/double types the function uses)
- Modify: `countable_concept/src/countable_belief.h` (`set_interpenetration_for_test(bool)`, member `interpenetration_off_for_test_ = false`; the frame carries the instance's support candidate ids if it does not already)
- Modify: `countable_concept/src/countable_config.cpp`, plus every `*_concept/etc/config*` that runs the countable binary: a new key `Model.NonInterpenetration` (bool, required, no default, the CLAUDE.md config convention), set `true`
- Test: `countable_concept/tests/interpenetration_test.cpp` (append belief-level cases; use `test_scene.h` and the persistent-belief fixtures that `persistent_belief_test.cpp` uses)

**Interfaces:**
- Consumes: Task 1 `interpenetration_term`, Task 2 `ForeignBox` solid and `ni_pair`.

- [ ] **Step 1: Failing tests** (the spec's tests 1–5, persistent path):
  - `engine_tucked_chair_unmoved`: a clean chair cloud under a table neighbour. The fitted θ is bit-identical with the term on and off.
  - `engine_chair_pulled_out`: the chair cloud plus table-top points, so with the term off the fitted backrest crosses the slab (assert p > 0 off: red). With it on, p ≤ 3·σ_s at the fixed point, and |θ_on − θ_true| on (cx, cy) is within 2σ of the fit's own marginal.
  - `engine_soft_in_table_std`: the push |θ_on − θ_off| is monotone non-increasing as the table's std scales over {0.5, 1, 2, 4}.
  - `engine_not_in_covariance`: two updates with the same violation give a posterior covariance equal (1e-9) to the run with the term off but the same mean path (call the covariance with the term-off model at the same states, or compare P's increment against the no-term information, whichever the engine's API allows; document the choice).
  - `engine_unrelated_untouched`: a nightstand beside a bed with a 2 cm gap, and a hood over a worktop. θ and P are bit-identical with the term on and off.
- [ ] **Step 2:** Build. The pulled-out case fails: red.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the full ctest (Global Constraints line). Only the three known_failing tests fail, and `engine_golden_test` and `lidar_golden_test` pass unchanged.
- [ ] **Step 5:** Commit.

### Task 4: Build the fleet and verify live

**Files:** none in source. Write the results to the ledger.

- [ ] **Step 1:** Build countable_concept and chair_concept and table_concept if they compile the shared sources (check each's CMakeLists), each with `mem_make`, in the foreground.
- [ ] **Step 2:** Report the build results and the ctest line. The live tour is the coordinator's step, not the implementer's: the coordinator pins the bins and runs a two-pass tour, then grades it with `CALIB_GT=…/three_rooms_objects_live1212/gt_objects.tsv` on the SAME command line as `calib_report.py`.
