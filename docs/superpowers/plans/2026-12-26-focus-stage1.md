# Focus selection, stage 1 (shadow log) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The controller computes, every control cycle, each object's probability of touching the robot along the route ahead and the two focus slots, and logs them to a per-run CSV; nothing acts on them.

**Architecture:** A pure header `controller/src/focus_selector.h` (Eigen only) computes the exact Gaussian mass of a Minkowski-difference polygon per swept pose; the session calls it after `sync_world_state` with the route, the robot hull and `obstacle_tracker.soft_objects()`, and appends rows to `logs/controller_focus.csv` (the run's controller log directory).

**Tech Stack:** C++23, Eigen; standalone g++ unit test (as the other `controller/tests/test_*.cpp`).

**Spec:** `docs/superpowers/specs/2026-12-26-focus-selection-design.md` (owner "yes to all", 12-26; §3 amended 12-26: exact Minkowski form, L = `Controller.BlockageLookahead`).

## Global Constraints

- Worktree `/home/pbustos/robocomp/components/active_inference.worktrees/view-information`. Commit with a pathspec (`git add` new files first); messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Builds: `pgrep -a cc1plus` first; `flock /tmp/cc_build.lock systemd-run --user --scope --quiet --collect -p MemoryHigh=40G -p MemoryMax=44G make -C controller/build -j8`. Never edit headers while a build runs.
- C++: `and`/`or`/`not`; no `runtime_checked_*`; no `Qt::DirectConnection`; parse numbers with `std::from_chars`; data files written through `imbue(std::locale::classic())`; no `-march=native`.
- No thresholds, no hysteresis, no cut on r_k (spec §3). The controller's behaviour must not change: the selector only reads.
- Node ids are int64: written as integers, never via float.

## Review Focus

1. A non-positive-definite `pos_cov` (zero, the default for an object with no belief): the mass degenerates to the indicator of 0 ∈ M — pinned by a test.
2. No active route (robot parked, door crossing, before the mission starts): rows are still written for the target slot, with `r_touch` NaN, and nothing throws — pinned by a test of the empty-path call.
3. An object with `risk_nats` = +inf (hard object, P(exists) = 1): p_k = 1, not NaN — pinned by a test.
4. The control loop's rate: the selector must not lower the controller's cycle rate (measured in Task 2).
5. The CSV under LANG=es_ES: decimal points, not commas — pinned by Task 2's check.

---

### Task 1: `focus_selector.h` (pure) and its test

**Files:**
- Create: `controller/src/focus_selector.h`, `controller/tests/test_focus_selector.cpp` (standalone; build line in its header comment: `g++ -std=c++23 -O2 -I/usr/include/eigen3 controller/tests/test_focus_selector.cpp -o /tmp/test_focus_selector`)

**Interfaces:**
- Produces (namespace `rc::focus`):
  - `double gaussian_polygon_mass(const std::vector<Eigen::Vector2d>& convex_ccw, const Eigen::Matrix2d& cov)` — N(0, cov)-mass of a convex polygon. Algorithm (not determined by the signature): whiten with the Cholesky factor (z = L⁻¹δ); the standard normal mass of the polygon is the signed sum over its edges a→b of the triangle (0, a, b) masses, each = (1/2π) ∫ from θ_a to θ_b of (1 − exp(−ρ(θ)²/2)) dθ, ρ(θ) = d / cos(θ − φ) the distance along θ from 0 to the edge's line (d, φ its normal distance and angle), θ swept counter-clockwise with sign; 16-node Gauss–Legendre per edge. If `cov` has no Cholesky factor (LLT fails), return 1 if 0 is inside the polygon else 0.
  - `std::vector<Eigen::Vector2d> minkowski_difference(const std::vector<Eigen::Vector2d>& body, const std::vector<Eigen::Vector2d>& object)` — convex hull (CCW) of {b − o}.
  - `struct ObjectIn { std::int64_t node_id; std::string name; std::vector<Eigen::Vector2f> polygon; float risk_nats; Eigen::Matrix2f pos_cov; };`
  - `struct ObjectOut { std::int64_t node_id; std::string name; double p_exist, pos_var_m2, r_touch, s_peak_m; bool path_focus, target_focus; };`
  - `std::vector<ObjectOut> select(const std::vector<Eigen::Vector2f>& route_samples, double progress_m, double lookahead_m, const std::vector<Eigen::Vector2f>& body_hull_robot_frame_at_origin /* placed by the caller-supplied placer */, const std::function<std::vector<Eigen::Vector2f>(const Eigen::Vector2f&, float)>& place_body, const std::vector<ObjectIn>& objects, const std::string& target_name)` — swept poses = the route samples whose arc length lies in [progress, progress + lookahead], heading = the tangent; p_k = 1 − exp(−risk_nats) (1 for +inf); r_k = max over poses of p_k · mass(M_pose); `s_peak_m` = the arc length of that max; `path_focus` on the argmax (ties: lower node_id); `target_focus` on the object named `target_name`. Empty route window ⇒ r_k = NaN, s_peak NaN, no path focus.
  - Drop the unused `body_hull_robot_frame_at_origin` parameter if `place_body` alone suffices — record the final signature in the report.

- [ ] **Step 1: Write the failing tests:**
  - square [−a, a]², cov = I, a ∈ {0.5, 1, 2}: mass = (2Φ(a) − 1)² within 1e-6;
  - a triangle and a pentagon (origin inside and outside), cov = [[0.04, 0.015], [0.015, 0.02]]: within 2e-3 of a 10⁶-sample Monte Carlo with a fixed seed;
  - cov = 0: indicator (inside ⇒ 1, outside ⇒ 0);
  - `minkowski_difference` of two axis-aligned squares = the summed square;
  - `select`: a straight route along +x, a box object centred on the route 1 m ahead (σ 0.05) and one 1 m off the route: the on-route object holds the path focus, r ≈ p; with lookahead 0.5 m and the object 1 m ahead its r is small but > 0; risk_nats = +inf ⇒ p_exist = 1; an empty route window ⇒ r NaN and no path focus; `target_focus` set by name.
- [ ] **Step 2: Build and run; verify they fail** (header missing).
- [ ] **Step 3: Implement** `focus_selector.h`.
- [ ] **Step 4: Build and run; all PASS.**
- [ ] **Step 5: Commit** (`feat(controller): focus_selector.h — exact touch probability along the route ahead (pure, unused)`).

### Task 2: Wire the shadow log into the controller

**Files:**
- Modify: `controller/src/controller_session.h/.cpp` (call after `sync_world_state`, where `soft_objects()` is fresh), the place that knows the active route and the mission's approach target (find it: the RouteFollower the robot is driving, and the target name of an approach mission; none ⇒ empty / "").
- Modify: `controller/src/specificworker.cpp` (config key `Controller.FocusLog`, bool, default false; read like `Controller.BlockageLookahead` at :1270) and `controller/etc/config` (`FocusLog = true`).

**Interfaces:**
- Consumes: Task 1's `rc::focus::select`, `ObjectIn`, `ObjectOut`.
- Inputs: route = the active RouteFollower's `path()` and `progress()`; L = `path_controller_.params.blockage_lookahead_m`; body = the session's `RobotFootprint` `at_pose_yaw(pos, yaw, /*with_margin*/ false)`; objects = `obstacle_tracker.soft_objects()` zipped with `soft_object_labels()` (`"object:<name>"`; keep only `object:` entries), node id via `G->get_node(name)->id()`.
- Produces: `<controller log dir>/controller_focus.csv` with header `stamp_ms,progress_m,robot_x,robot_y,robot_yaw,node_id,node_name,p_exist,pos_var_m2,r_touch,s_peak_m,path_focus,target_focus`, one row per object per control cycle, opened once, `imbue(std::locale::classic())`, flushed at most once per second. The log dir: where `controller.log` goes for a crossing run (`<run>/logs/`); if the controller has no run dir, beside its etc (find the existing per-run file convention, e.g. how other controller CSVs are placed, and follow it).

- [ ] **Step 1:** Implement, with `FocusLog = false` ⇒ the selector is not called at all (no cost).
- [ ] **Step 2:** Build the controller (`-j8`, capped). Run the controller's existing self-tests that build in `controller/build` (list them in the report).
- [ ] **Step 3: Locale check:** a standalone harness that calls `std::setlocale(LC_ALL, "")` with `LANG=es_ES.UTF-8`, writes three rows through the same writer function, and reads them back with `std::from_chars`; the values must round-trip.
- [ ] **Step 4: Rate check:** cost per call measured in the unit harness with a realistic load (20 objects, 8-vertex hull, 4-vertex boxes, 1.5 m of route at the curve's sample spacing): report µs per call. It must be below 1 % of the controller's nominal control period (read the period from the config).
- [ ] **Step 5: Commit** (`feat(controller): focus shadow log (Controller.FocusLog)`).

### Task 3 (controller, not a subagent): the tour

- [ ] **Step 1:** Build fresh agent binaries from the branch HEAD (countable_concept, chair_concept, table_concept, controller) into a new pinned dir `live-bins/vi-<sha>-envfocus` with SHA256SUMS and NOTE.txt.
- [ ] **Step 2:** A new runner `tourER_runner.sh` from `tourEN_EO_common.sh` arm B (same route, start D04, legs room_2 room_3 room_1, same frozen trees), with the new bins, `FocusLog = true` in the controller config, and an approach mission to the bed after the last leg (owner 12-26: yes); the exact command found in the controller's mission interface.
- [ ] **Step 3:** Run it (owner 12-26: "Run the live tour without checking with me"), score with `tour_stability_score.py`, the census and the focus metrics F1–F4 (spec §6), and report.
