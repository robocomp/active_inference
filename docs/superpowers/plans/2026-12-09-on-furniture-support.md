# OF1 On-Furniture Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Execution method: subagent-driven** (owner's choice, 2026-12-09).

**Goal:** Let a countable class rest on a table, worktop, nightstand or desk whose top is uncertain and whose identity is a soft mixture, with floor-anchored and hanging classes bit-identical.

**Architecture:** Approach (a) of the spec. Each update the agent reads every support candidate's top (mean, variance) and footprint from the graph, runs a pure per-instance mixture (prior × soft footprint × class-height likelihood, HMM with switching hazard λ), and stages the moment-matched base (b̄, σ_b²) into a per-instance `VerticalSpan`. Every z-band site reads the instance span. The object keeps its room RT parent.

**Tech Stack:** C++23, Eigen, DSR/cortex (installed, no reinstall), countable_concept test project (`countable_concept/tests`, CTest), standalone g++ tests for `common/` headers.

**Spec:** `docs/superpowers/specs/2026-12-09-on-furniture-support-design.md`. Design survey: `active_inference.worktrees/shared-engine/.superpowers/sdd/2026-11-23-shared-engine/OF1-design.md` (its line numbers were taken on the shared-engine worktree; re-derive them on main).

## Base, branch and conflicts

- Base: `main` (df976713 at planning time). Work in a worktree on branch `feat/of1-on-furniture` (superpowers:using-git-worktrees).
- **Unmerged `feat/ec1-engine-convergence` (5 commits) will conflict.** It adds `countable_concept/src/countable_belief_params.h` ("one builder of the belief params") and rewrites `countable_belief.cpp/.h`, `countable_config.cpp/.h`, `countable_fitter.cpp`, `countable_replay.h`, `tests/CMakeLists.txt`, `engine_golden_test.cpp`, and **re-records `tests/golden/engine_golden.bin`**. Conflict points: Task 6 (the span moves into the belief params, which EC1 now builds in one place), Task 7 (height prior and bottom-face variance in `countable_belief.cpp`), Task 5 (config keys), and the golden. If EC1 merges first, rebase, put the span plumbing in `countable_belief_params.h`, and re-run the bit-identity proof against EC1's golden, not main's. If OF1 merges first, EC1 must re-record nothing for floor-anchored classes; say so in the OF1 merge note.
- **Unmerged `feat/xp1-exist-recall` (3 commits) will conflict** in `countable_birth_seed.h` (Task 6: the seed reads the span), `countable_scene_graph.cpp` (Tasks 2 and 8: RT z, height_m, size_std_m publish), `countable_config.cpp/.h` (Task 5), `countable_sections.h`, `specificworker_consumers.cpp` (Task 9: approach), `specificworker_lifecycle.cpp` (Task 6: occluder band), `tests/birth_seed_rule_test.cpp` and `tests/config_load_test.cpp`. XP1 touches the wall-flush birth prior and `obj_exist_prob` publishing, not the span; the conflicts are textual, resolve them by keeping both.
- Do not start Task 6 or Task 7 while either branch is mid-merge; check `git log main..feat/ec1-engine-convergence` before each.

## Global Constraints

- No thresholds, gates, clamps, σ-floors or magic cutoffs. The hard cutoffs in `rc::support::decide` (support_parent.h footprint margin and `decision_margin`) and bottle's 8-cycle commit (bottle_fitter.cpp) are NOT copied anywhere. A truly unavoidable one is flagged in the commit message with the reason no model term works.
- No fitted values. Priors are generic, never measured on graded objects. A fix is accepted on a model argument plus a synthetic test whose truth is not the prior.
- Floor-anchored and hanging classes stay bit-identical: `engine_golden_test`, `replay_test`, `tracker_replay_test`, `bed_replay_pin`, and the replay of every dump in `room_concept/estimation_scripts/crossing/objects_replay1/replay/` (bed_1, nightstand_1..4) diffed byte-for-byte before vs after.
- Type-attributed DSR access only (`get_attrib_by_name<foo_att>`); never `runtime_checked_*`. No new DSR attribute or edge; no cortex reinstall.
- Parse numbers with `std::from_chars`; data files written through `imbue(std::locale::classic())`; any test that parses a file calls `std::setlocale(LC_ALL, "")`.
- Graph signals, if any, connected Queued; always check `get_transformation_matrix`/`transform` optionals.
- `and`/`or`/`not`, C++23 containers and algorithms.
- Build with `cbuild` (≤ `-j8`); check `pgrep -a cc1plus` first. Tests: `cd countable_concept/tests && cbuild <target> && cd build && ctest -R <name> --output-on-failure`.
- Never read `worlds/heldout/`.
- Stop agents with SIGTERM, never `kill -9`.

## Review Focus

1. A support node with no `size_std_m`, no `object_size_variance` and no RT covariance (a fresh legacy node): `top_belief` must still return a finite top with an honest (not zero) variance, or no candidate; it must never return variance 0 for an unknown height. Pinned in Task 1.
2. A support node deleted between two updates while it holds most of the responsibility: the instance must renormalise over the remaining candidates in the same update and keep a finite span, never index a stale id. Pinned in Task 4.
3. The object's centre covariance is huge at birth (one partial view): the soft footprint must fall smoothly toward the candidate's area fraction, not divide by zero or return NaN, and the unmodelled component must carry the mass. Pinned in Task 4.
4. The locale: a manifest `[model.support]` with decimal points loaded under `LANG=es_ES.UTF-8` must parse 0.75, not 0. Pinned in Task 5.
5. A floor-anchored class's published RT z-variance changes from var_H/4 to 0 (Task 2); a consumer that read var_z as a height uncertainty would silently lose it. Only bottle's `decide` and kitchen read it; both are switched to `top_belief` / the shared reader in Tasks 1 and 3. Pinned by the grep in Task 2.

---

## File Structure

- Create `common/support_parent/support_top.h` — pure: the size-σ reader and the support-top belief from published numbers. No DSR.
- Modify `common/support_parent/support_parent.h` — graph wrapper `top_belief(...)`; `decide` reads the support σ through it.
- Create `countable_concept/src/countable_support_mixture.h` — pure mixture + HMM + moment match. No DSR.
- Create `countable_concept/src/countable_support_stager.h/.cpp` — graph → candidate list; per-instance stage step.
- Modify `countable_concept/src/countable_vertical_span.h` — base (b̄, σ_b²) and the `rests_on` band.
- Modify `common/concept_manifest/concept_manifest.h` (+ `manifest_toml.h` if the block is parsed there) — `rests_on`, `[model.support]`, `counter_top` retired.
- Modify the span-reading sites (Task 6 list), `countable_belief.cpp/.h`, `countable_scene_graph.cpp`, `specificworker_consumers.cpp`, `countable_config.cpp/.h`, `countable_instance.h`.
- Modify `table_concept/src/table_scene_graph.cpp`, `cabinet_concept/src/specificworker_lifecycle.cpp`, `kitchen_metaconcept/src/specificworker.cpp`.
- Create test fixture `countable_concept/tests/fixtures/of1_cup/` (a synthetic class manifest + config) and tests `support_top_test.cpp` (common), `support_mixture_test.cpp`, `vertical_span_test.cpp`, `of1_belief_test.cpp`, `of1_end_to_end_test.cpp` (countable tests).

---

### Task 1: The support-top belief and the shared size-σ reader

**Files:**
- Create: `common/support_parent/support_top.h`
- Create: `common/support_parent/support_top_test.cpp`
- Modify: `common/support_parent/support_parent.h` (add `top_belief`; in `decide`, replace the room→support RT var_z read with `top_belief(...).var`)

**Interfaces:**
- Produces:
  - `struct rc::support::SizeVar { std::array<float,3> var; bool published; };` — variances of {width_m, depth_m, height_m} in m²; `published=false` when neither attribute is usable.
  - `std::optional<SizeVar> rc::support::size_var_from(const std::optional<std::vector<float>>& size_std_m, const std::optional<std::vector<float>>& object_size_variance)` — `size_std_m` first (squared), else `object_size_variance`; nullopt if neither has 3 finite non-negative entries.
  - `struct rc::support::TopBelief { float mean; float var; };`
  - `std::optional<TopBelief> rc::support::top_from(float rt_z, float height_m, std::optional<float> rt_var_z, std::optional<SizeVar> size)` — mean = rt_z + height_m; var = rt_var_z (0 if absent) + size.var[2]. With no size σ and no RT var: nullopt (an unknown height is not a certain one).
  - `std::optional<TopBelief> rc::support::top_belief(DSR::DSRGraph& G, DSR::InnerEigenAPI* ie, std::uint64_t room_id, const DSR::Node& support)` — reads `height_m`, `size_std_m`, `object_size_variance`, the room→support RT translation z and `rt_covariance[14]`.

- [ ] **Step 1: Write the failing test** `support_top_test.cpp` (standalone, header is pure): `size_var_from` prefers `size_std_m` {0.01,0.02,0.03} → var {1e-4,4e-4,9e-4} even when `object_size_variance` is present; falls back to `object_size_variance`; rejects size 2, NaN, negative. `top_from(0, 0.75, 0, size σ_h 0.03)` → {0.75, 9e-4}; `top_from(0.85, 0.70, 4e-4 , σ_h 0.02)` → {1.55, 8e-4}; `top_from(0, 0.75, nullopt, nullopt)` → nullopt; `top_from(0, 0.75, 2.25e-4, nullopt)` → {0.75, 2.25e-4}.
- [ ] **Step 2: Run it, expect a compile failure** (`g++ -std=c++23 -O1 -I../.. support_top_test.cpp -o support_top_test`).
- [ ] **Step 3: Implement `support_top.h`, then `top_belief` in support_parent.h, and switch `decide`'s `sz2 +=` term to `top_belief(...)->var`** (nullopt ⇒ add nothing, as today when there is no RT covariance).
- [ ] **Step 4: Run `support_top_test` and the existing `support_parent_test`; both pass.**
- [ ] **Step 5: Build bottle_concept** (`cd bottle_concept && cbuild`) — compiles.
- [ ] **Step 6: Commit** `common/support_parent/support_top.h common/support_parent/support_top_test.cpp common/support_parent/support_parent.h` — "OF1 (1): support top belief (mean, var) from size_std_m / object_size_variance + RT z; decide reads it".

### Task 2: One RT z-variance convention; table publishes size_std_m

**Files:**
- Modify: `countable_concept/src/countable_scene_graph.cpp:335` (vz), `countable_concept/src/countable_size_std.h` (add `rt_var_z`)
- Modify: `table_concept/src/table_scene_graph.cpp:284` (vz) and its node-publish path (add `size_std_m`)
- Test: `countable_concept/tests/size_std_test.cpp` (extend)

**Interfaces:**
- Consumes: Task 1's `top_from`.
- Produces: `float rc::rt_var_z(const Eigen::Matrix<float,6,6>& S, rc::countable::VerticalSpan span)` in countable_size_std.h — the variance of the RT origin (the base): 0 floor-anchored, S(2,2) hanging, `span.base_var` for `rests_on` (Task 6 adds the field; until then the two existing cases).

- [ ] **Step 1: Extend `size_std_test`:** `rt_var_z(S, floor span) == 0`; `rt_var_z(S, hood span) == S(2,2)`; round-trip: for a floor-anchored S with S(2,2)=9e-4, `top_from(0, H, rt_var_z(S,span), size_var_from(published_size_std(S,span), nullopt))->var == 9e-4` exactly (was 9e-4 + 9e-4/4 under the old convention).
- [ ] **Step 2: Run, expect FAIL (no `rt_var_z`).**
- [ ] **Step 3: Implement `rt_var_z`; use it at countable_scene_graph.cpp:335. In table_scene_graph.cpp set vz from the same rule (floor-anchored: 0) and publish `size_std_m = {σ_width, σ_depth, √S(2,2)}`** on the covariance-publish cadence, axes in the SAME order the table publishes `width_m`/`depth_m` (verify the table's w/h → width_m/depth_m mapping in its publish code before writing).
- [ ] **Step 4: Run `size_std_test`, `engine_golden_test`, `replay_test` — pass (engine untouched).**
- [ ] **Step 5: Grep consumers of the z-variance:** `grep -rn "\[14\]\|2 \* 6 + 2" --include=*.cpp --include=*.h --include=*.py .` (excluding build dirs). Expected readers: controller (comments only), kitchen_metaconcept (wall-unit `var_z0`, cabinet's own convention, unchanged), rt_covariance.h. Update the rt_covariance.h header comment ("a table's z comes from H/2 so var_z = var_H/4") to the new convention. Any other reader: stop and report.
- [ ] **Step 6: Build table_concept and countable_concept (`cbuild` in each).**
- [ ] **Step 7: Commit** — "OF1 (2): RT var_z is the base's variance (0 when floor-anchored); table publishes size_std_m".

### Task 3: Retire object_size_variance (cabinet writes size_std_m, kitchen reads the shared reader)

**Files:**
- Modify: `cabinet_concept/src/specificworker_lifecycle.cpp:672,701`
- Modify: `kitchen_metaconcept/src/specificworker.cpp:609-616` (and the warning at :452)

**Interfaces:**
- Consumes: `rc::support::size_var_from` (Task 1).

- [ ] **Step 1: Add to `support_top_test`:** cabinet's write mapping `{√var_w, √var_d, √var_h}` read back by `size_var_from(that, nullopt)` equals {var_w, var_d, var_h} to 1e-7 relative, for var_h = 0 too.
- [ ] **Step 2: Run, expect PASS for the reader; the test pins the mapping the cabinet change must use.**
- [ ] **Step 3: cabinet writes `size_std_m_att` = the √ of its three variances in both places and stops writing `object_size_variance_att`. kitchen reads via `size_var_from(get<size_std_m_att>, get<object_size_variance_att>)`** (object_size_variance kept as fallback for one release so a stale node from an older cabinet run still reads), using `var[1]` for depth and `var[2]` for the worktop as today.
- [ ] **Step 4: Build cabinet_concept and kitchen_metaconcept; run `cabinet_concept/tests` kitchen tests (`kitchen_room_test`, `kitchen_selftest`) — pass.**
- [ ] **Step 5: Commit** — "OF1 (3): fleet size σ is size_std_m; cabinet writes it, kitchen reads the shared reader".

### Task 4: The pure support mixture

**Files:**
- Create: `countable_concept/src/countable_support_mixture.h`
- Create: `countable_concept/tests/support_mixture_test.cpp` (+ CMake target `support_mixture_test`)

**Interfaces:**
- Produces (namespace `rc::countable::support`):
  - `enum class Kind { floor, unmodelled, node };`
  - `struct Candidate { Kind kind; std::uint64_t id; float top_mean; float top_var; Eigen::Vector2f centre; float yaw; Eigen::Vector2f half_extent; bool round; float prior; };` — floor: top 0, var 0, footprint = everywhere; unmodelled: top/var from the manifest, footprint = everywhere; node: from `top_belief` + RT + width_m/depth_m + `obj_shape`.
  - `struct ClassHeight { float mean; float var; };` — the object's own height prior (H − b).
  - `struct Evidence { Eigen::Vector2f centre; Eigen::Matrix2f centre_cov; std::optional<std::pair<float,float>> H_data; };` — H's data-only (mean, var); nullopt ⇒ height term is 1.
  - `struct State { std::vector<std::pair<std::uint64_t /*key*/, float /*r*/>> r; };` keyed by candidate id (floor and unmodelled have reserved keys).
  - `double footprint_prob(const Candidate&, const Eigen::Vector2f& c, const Eigen::Matrix2f& Sc)` — Gaussian mass over the oriented rectangle (or disc) of the candidate; 1 for floor and unmodelled.
  - `double height_lik(const Candidate&, const ClassHeight&, const Evidence&)` — N(H − μ_k; h̄, σ_h² + σ_k² + σ_H²) truncated to own height > 0 (normalised over (0, ∞)); 1 when `H_data` is nullopt.
  - `State step(const State& prev, std::span<const Candidate> cands, const ClassHeight&, const Evidence&, double dt_s, double hazard_per_s)` — predict r⁻_k = (1−p) r_k + p π_k with p = 1 − e^(−λ·dt), new candidates enter at π_k, vanished ones are dropped and the rest renormalised; update r_k ∝ r⁻_k · footprint · height.
  - `struct Base { float mean; float var; };` `Base moment_match(const State&, std::span<const Candidate>)` — b̄ = Σ r_k μ_k; σ_b² = Σ r_k (σ_k² + μ_k²) − b̄².

- [ ] **Step 1: Write `support_mixture_test` cases** (prior on table cup: candidates floor π 0.05, unmodelled π 0.15 at 0.8 ± 0.4, table π 0.80 at 0.74 ± 0.03 with 1.8 × 0.8 footprint; class height 0.10 ± 0.03):
  - `cup_on_table`: centre at table centre, Sc = 0.01²·I, H_data = (0.855, 0.01²) ⇒ r_table > 0.99 after one step.
  - `cup_on_floor_open`: centre 2 m from the table, H_data = (0.085, 0.01²) ⇒ r_floor > 0.99, b̄ < 1e-3.
  - `cup_on_floor_under_table`: centre inside the table footprint, H_data = (0.085, 0.01²) ⇒ r_floor > 0.99 (a footprint snap fails this).
  - `tray_on_table`: add a node candidate (tray) at top 0.77 ± 0.005, 0.4 × 0.3, inside the table; H_data = (0.87, 0.005²) ⇒ argmax is the tray and |b̄ − 0.77| < 0.01.
  - `negative_own_height`: a candidate whose top is above H_data ⇒ its `height_lik` is 0.
  - `no_height_evidence`: H_data nullopt ⇒ r equals the prior times the footprint, renormalised.
  - `huge_centre_cov` (Review Focus 3): Sc = 25·I ⇒ all r finite, sum 1, the table's footprint prob within 1e-3 of the Gaussian mass of its rectangle computed by brute 2-D quadrature.
  - `candidate_vanishes` (Review Focus 2): r_table 0.99, next step without the table ⇒ finite, sums to 1, b̄ moves to the floor/unmodelled mixture.
  - `hazard_switch_timing`: steady r_table ≈ 1, then H_data = (0.085, …) and centre off the table each step at dt 0.1 s, λ = 0.05 /s ⇒ number of steps until r_floor > 0.5 equals the count predicted from the closed-form prediction-update recursion to ±1 step (the test computes the prediction itself from p and the likelihood ratio; no fitted number).
  - `moment_match`: two candidates r = {0.5, 0.5}, μ {0, 0.75}, var {0, 9e-4} ⇒ b̄ 0.375, σ_b² = 0.5·9e-4 + 0.140625.
- [ ] **Step 2: Run, expect compile failure.**
- [ ] **Step 3: Implement the header.** Rectangle: rotate c and Sc into the support frame and use the product of erf differences on the two marginal variances of (Sc + Σ_k) (Σ_k = the support's own xy covariance from its RT; exact when the rotated sum is diagonal). Disc: isotropic σ² = trace/2, mass = 1 − Q₁(d/σ, R/σ) (Marcum Q, series). Work in double, log-sum-exp for the normalisation.
- [ ] **Step 4: Run `support_mixture_test` — all pass.**
- [ ] **Step 5: Commit** — "OF1 (4): pure support mixture: soft footprint × class height, HMM hazard, moment-matched base".

### Task 5: Manifest `rests_on` + `[model.support]`; the synthetic class

**Files:**
- Modify: `common/concept_manifest/concept_manifest.h` (Support enum, parse, `adopt_span`, retire `counter_top`), `common/concept_manifest/manifest_toml.h` if the block parse lives there, `common/concept_manifest/z_span_test.cpp`, `common/concept_manifest/hood.concept.toml:35` comment
- Modify: `countable_concept/src/countable_config.cpp:650-680`, `countable_config.h` (support decl + `Model.SupportContactSigmaM`)
- Create: `countable_concept/tests/fixtures/of1_cup/of1_cup.concept.toml`, `countable_concept/tests/fixtures/of1_cup/etc/config.toml` (copy of the ub1-style one-box fixture shape: no parts, no headboard)
- Test: `countable_concept/tests/manifest_load_test.cpp`, `countable_concept/tests/config_load_test.cpp`

**Interfaces:**
- Produces:
  - `rc::manifest::Support::rests_on` (string `"rests_on"`); `"counter_top"` throws `CountableConfigError` naming `rests_on`.
  - `struct rc::manifest::SupportBlock { std::vector<std::string> on; float floor_prior; float switch_hazard_per_s; float unmodelled_mean_m; float unmodelled_sd_m; float own_height_mean_m; float own_height_sd_m; };` from `[model.support]` — `on` names classes; the node match is `name.starts_with(cls + "_")`. Node prior π for each `on` class = (1 − floor_prior − unmodelled_prior) / |on|, with `unmodelled_prior` also a key. All keys required for `rests_on` (missing ⇒ throw); ignored otherwise.
  - `CountableConfig::support_block` (`std::optional<SupportBlock>`), `CountableConfig::support_contact_sigma_m` (`Model.SupportContactSigmaM`).
- Fixture values (synthetic, the test's prior, not a real class): `on = ["table","cabinet","nightstand","desk"]`, floor_prior 0.05, unmodelled_prior 0.15, switch_hazard_per_s 0.05, unmodelled 0.80 ± 0.40, own height 0.10 ± 0.03, SupportContactSigmaM 0.005.

- [ ] **Step 1: Tests:** `manifest_load_test` loads `of1_cup` under `LANG=es_ES.UTF-8` (`std::setlocale(LC_ALL, "")`) and asserts unmodelled_mean_m == 0.80f exactly (Review Focus 4); a manifest with `support = "counter_top"` throws with "rests_on" in the message; `rests_on` without `[model.support]` throws. `config_load_test`: the of1_cup config loads with `support_block` set and every existing class (nightstand, bed, toilet, hood fixture) loads with `support_block` empty. `z_span_test`: `rests_on` has no class-level z_base.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Parse floats with `std::from_chars` (or the existing manifest_toml path if it already does).
- [ ] **Step 4: Run `manifest_load_test`, `config_load_test`, `countable_card_test_*`, `engine_golden_test` — pass.**
- [ ] **Step 5: Commit** — "OF1 (5): manifest support rests_on + [model.support]; counter_top retired; synthetic of1_cup fixture".

### Task 6: Per-instance VerticalSpan, read at every z-band site

**Files:**
- Modify: `countable_concept/src/countable_vertical_span.h`
- Modify: `countable_concept/src/countable_belief.h:211` (params carry a span value, not only `vertical_extent_m`), and every site that builds the span from config. Re-derive the list with `grep -n "vertical_extent_m\|span()\|VerticalSpan" countable_concept/src/*`; on main it covers countable_belief.cpp (SDF, parts, birth height evidence), countable_projection.cpp/.h (silhouette, bottom-face classification), countable_lidar_range_channel.cpp (select box), countable_beam_staging.h (`z_base`), countable_existence.cpp (carve), epistemic_planner.cpp (NBV target, face samples), specificworker_lifecycle.cpp (occluder band), countable_birth_seed.h (seed), countable_fitter.cpp, countable_model.cpp/.h, countable_support_bank.h, countable_shape_parts.h, countable_card.h, countable_replay.h, countable_scene_graph.cpp.
- Create: `countable_concept/tests/vertical_span_test.cpp`

**Interfaces:**
- Produces: `VerticalSpan { float extent_m = -1; bool rests = false; float base_m = 0; float base_var = 0; }` with `rests_on()`; for `rests_on`: `z0(H) = base_m`, `z1(H) = H`, `zc(H) = (base_m + H)/2`, `half(H) = (H − base_m)/2`, `height(H) = H − base_m`, `dzc_dH() = 0.5`, `dhalf_dH() = 0.5`. Floor and hanging branches unchanged expression for expression.
- Every site reads the INSTANCE span: `inst.ai2_belief.params().span()` (or the span passed in), never `cfg_.vertical_extent_m`. The config value only seeds the instance span at birth.

- [ ] **Step 1: Record the before-state:** on the untouched base, build `replay` and run it on each dump in `objects_replay1/replay/` with the flags `bed_replay_pin.py` uses (`--allow-defaults --sig2-cam-measured --neighbour-size-std DIR --standoff DIR --permanence DIR`), saving stdout to `$SCRATCH/of1_before_<stem>.txt`.
- [ ] **Step 2: Write `vertical_span_test`:** floor and hood spans equal the old struct's outputs bit-for-bit over H ∈ {0.1, 0.5, 0.75, 2.0} (float and double); a `rests_on` span with base 0.75, H 0.85 gives z0 0.75, height 0.10, zc 0.80; base 0 `rests_on` equals the floor span's z0/z1/height.
- [ ] **Step 3: Run, expect FAIL.**
- [ ] **Step 4: Implement the struct, then move each site to the instance span, one file at a time, rebuilding `engine_golden_test` after each.**
- [ ] **Step 5: Bit-identity proof:** `engine_golden_test`, `replay_test`, `tracker_replay_test`, `bed_replay_pin`, `hanging_box_test` pass; rerun the replays of Step 1 to `of1_after_<stem>.txt` and `cmp` each pair — identical.
- [ ] **Step 6: Commit** — "OF1 (6): per-instance VerticalSpan with a base belief; every z-band site reads the instance span (golden + replays bit-identical)".

### Task 7: The belief reads the base

**Files:**
- Modify: `countable_concept/src/countable_belief.cpp/.h` (height prior, bottom-face variance, birth plausibility, data-only H evidence)
- Create: `countable_concept/tests/of1_belief_test.cpp` (renders clouds of a box on a box with the countable test renderer used by `tb1_table_test`/`face_on_extent_test` style fixtures)

**Interfaces:**
- Consumes: `VerticalSpan` (Task 6), `SupportBlock` own-height prior (Task 5), `support_contact_sigma_m`.
- Produces:
  - Height prior on H: mean `base_m + own_height_mean`, variance `own_height_sd² + base_var` for `rests_on`; unchanged otherwise.
  - Bottom-face point variance += `base_var + support_contact_sigma_m²` for `rests_on`.
  - `std::optional<std::pair<float,float>> CountableBelief::height_evidence() const` — H's mean and variance from the data alone (the information on H minus the height prior's precision); nullopt when the data carry no information on H.
  - Birth plausibility (the H-evidence term, countable_belief.cpp ~1834 on the design's base) marginalises over the support mixture's candidates instead of one floor-based span.

- [ ] **Step 1: Write `of1_belief_test`** (truth ≠ prior: table publishes 0.74 ± 0.03, true table top 0.77, cup prior 0.10 ± 0.03, true cup 0.085; `std::setlocale(LC_ALL, "")`): with the span staged at the table's (b̄, σ_b²), after 20 rendered views the H error is within 2σ and the published base error |b̄ − 0.77| is within the table's 0.03; `height_evidence()` is nullopt before any frame and its mean is within 2σ of 0.855 after 20 frames; a floor-anchored instance's height prior is unchanged (compare against the base-0 `rests_on` instance with base_var 0: identical posterior).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run `of1_belief_test`, `engine_golden_test`, `replay_test` — pass.**
- [ ] **Step 5: Commit** — "OF1 (7): rests_on belief: height prior shifted by the base with its variance; bottom face carries σ_b; data-only H evidence".

### Task 8: Agent wiring: stage the mixture each update, publish the base

**Files:**
- Create: `countable_concept/src/countable_support_stager.h`, `countable_concept/src/countable_support_stager.cpp` (add to `src/CMakeLists.txt`; nuke `build/CMakeCache.txt` once after)
- Modify: `countable_concept/src/countable_instance.h` (per-instance `support::State`, last stage time), `countable_concept/src/countable_fitter.cpp` (stage before each belief update), `countable_concept/src/countable_scene_graph.cpp` (RT z = b̄, `height_m` = H − b̄, `size_std_m` height² = S(2,2) + σ_b², RT var_z = σ_b² via `rt_var_z`)
- Test: extend `countable_concept/tests/support_mixture_test.cpp` with the pure staging function

**Interfaces:**
- Consumes: Tasks 1, 4, 5, 6, 7.
- Produces:
  - `std::vector<support::Candidate> collect_support_candidates(DSR::DSRGraph&, DSR::InnerEigenAPI*, std::uint64_t room_id, const SupportBlock&)` — every `object` node whose name starts with an `on` class + "_", with `top_belief`, RT xy/yaw, `rt_covariance` xy block, width_m/depth_m, `obj_shape`; plus floor and unmodelled. A node with no `top_belief` is skipped (it states no height).
  - `VerticalSpan stage_support(support::State& st, std::span<const support::Candidate>, const support::ClassHeight&, const support::Evidence&, double dt_s, double hazard, VerticalSpan proto)` — pure; returns `proto` with `base_m`, `base_var` set from `moment_match`.
- Only `rests_on` classes call either function; floor-anchored and hanging instances never reach the stager.

- [ ] **Step 1: Test `stage_support`:** for the Task 4 `cup_on_table` inputs, the returned span has base_m within 1e-3 of 0.74 and base_var within 1e-6 of the moment-matched variance; with `proto` floor-anchored the function is not called (assert in the fitter path by a config check, covered by Task 6's golden).
- [ ] **Step 2: Run, expect FAIL; implement; run, PASS.**
- [ ] **Step 3: Build countable_concept (`cbuild`); run `engine_golden_test`, `replay_test`, `tracker_replay_test` — pass.**
- [ ] **Step 4: Commit** — "OF1 (8): countable stages the support mixture each update and publishes base, height and σ".

### Task 9: Approach at the nearest table edge

**Files:**
- Modify: `countable_concept/src/specificworker_consumers.cpp:72-77` (`best_view_distance(b.w, span.height(b.H))`)
- Test: `countable_concept/tests/approach_affordance_test.cpp` (add a case)

**Interfaces:**
- Consumes: instance span (Task 6). The support node is already in `in.others` through `rc::nbv::collect_graph_obstacles`.

- [ ] **Step 1: Add `cup_on_large_table`:** a 0.08 × 0.08 cup at the centre of a 1.8 × 0.8 table, robot 2 m off the table's long side; the approach standpoint lies outside the table footprint, on the side facing the robot, its distance to that long edge equal to the body clearance (`circumscribed_radius`) within the approach's own σ, and the best-view distance is computed from the cup's height 0.10, not from H = 0.85.
- [ ] **Step 2: Run, expect FAIL** (today H = 0.85 is passed as the height).
- [ ] **Step 3: Pass `span.height(H)`;** if the standpoint is still not on the nearest edge, fix it in the approach's own scoring (a symmetric class with no front: uniform front probabilities), not with a special case for tables.
- [ ] **Step 4: Run `approach_affordance_test` and `engine_golden_test` — pass.**
- [ ] **Step 5: Commit** — "OF1 (9): approach a resting object from the nearest support edge; view distance from its own height".

### Task 10: End-to-end synthetic suite, conformance row, result note

**Files:**
- Create: `countable_concept/tests/of1_end_to_end_test.cpp` (+ CMake target), `docs/superpowers/results/2026-12-09-of1-on-furniture.md`
- Modify: `CONCEPT_AGENT_LIFECYCLE.md` §6 (a row for the `rests_on` countable path: CREATE via tracker with the mixture-marginalised plausibility, UPDATE via the staged span, no new process noise, ownership unchanged)

**Interfaces:**
- Consumes: everything above. Graph-free: candidates built directly, clouds rendered, the tracker core (`countable_tracker_core.h`) driven with the rendered detections.

- [ ] **Step 1: Write the eight spec cases** with the Task 7 truth (table 0.74 ± 0.03 published, true 0.77; cup prior 0.10 ± 0.03, true 0.085): (1) on table: r_table > 0.99, H error within 2σ, NEES over 50 seeds inside the χ²(1) 95 % interval for the 50-sample mean, base error within the table σ; (2) floor in the open: r_floor dominates, base < 1e-3; (3) floor under the table: r_floor dominates; (4) table top republished 0.74 → 0.78 mid-run: b̄ follows within one update, H moves by no more than its posterior σ; (5) cup moved table → floor: switch within the hazard-predicted number of updates ±1 and exactly one tracker track (no duplicate birth); (6) tray on table: base is the tray top (mixture level); (7) ambiguous overhang (centre on the table edge): σ_b grows then shrinks as views from the side add up; (8) bit identity: the Task 6 Step 5 replay `cmp` re-run on the branch head.
- [ ] **Step 2: Run, fix failures by model argument only** (no tuning of the fixture's prior to the truth).
- [ ] **Step 3: Full test run:** `cd countable_concept/tests/build && ctest --output-on-failure`; `support_top_test`; `support_parent_test`; cabinet kitchen tests. All pass.
- [ ] **Step 4: Write the result note** (numbers inline: NEES mean, switch steps measured vs predicted, cmp result) **and the lifecycle row.**
- [ ] **Step 5: Commit** — "OF1 (10): end-to-end synthetic suite (8 spec cases), lifecycle row, result note".

---

## After the plan

The monitor class on `feat/class-gen` (family `on_furniture`) rebases on this and fills its own `[model.support]` with generic, cited priors. bottle_concept's migration from `rc::support::decide` to the mixture is a separate plan.
