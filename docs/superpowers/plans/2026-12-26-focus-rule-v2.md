# Focus rule v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the stage-1 focus rule with the owner-approved v2 rule (path slot = first object the robot reaches inside the
planner's clearance radius, else empty; plan slot = the current mission step's target), still as a shadow log, and score it on
a live tour.

**Architecture:** The pure selector (`controller/src/focus_selector.h`) gains a zone probability per object and the new path-slot
choice; the log (`focus_log.h`) gains columns; the session passes the plan target (active door passage or approach order) and the
mission step string. The Python scorer (`tools/existence/focus_score.py`) gains Webots door ground truth, a rigid
log-frame → world map, and an F1 scored by the same rule applied to the truth.

**Tech Stack:** C++23 header-only + Eigen (standalone g++ tests), the controller's CMake build, Python 3 + pandas/numpy.

**Spec:** `docs/superpowers/specs/2026-12-26-focus-rule-v2-design.md` (approved 12-26). Base spec:
`docs/superpowers/specs/2026-12-26-focus-selection-design.md`.

## Global Constraints

- C++23; `and`/`or`/`not` instead of `&&`/`||`/`!`; no `runtime_checked_*`; no `Qt::DirectConnection`.
- Data files written through `imbue(std::locale::classic())` / `std::format`; numbers parsed only with `std::from_chars`.
- No new thresholds. The one decision level is ½ (spec §2, flagged). The zone radius is `Planner.ClearancePref`
  (`params.planner_clearance_pref_m`, 0.9 m in the tour config), read from params, never a literal in the selector.
- The zone disc: circumscribed regular polygon with **N = 24** sides of circumradius R/cos(π/24) (inradius exactly R; max
  over-reach 0.86 % of R = 7.7 mm at 0.9 m).
- Shadow only: nothing reads the slots during a run; no control state changes.
- Builds: check `pgrep -a cc1plus` first; `flock /tmp/cc_build.lock systemd-run --user --scope --quiet --collect -p MemoryHigh=40G
  -p MemoryMax=44G make -C controller/build -j8`. No `-march=native`, no `-DEIGEN_MAX_ALIGN_BYTES=0`. Don't edit headers while a build runs.
- Python: `python3 -E -s -m tools.existence.<mod>` from the worktree root; node and room ids are str/Int64, never float.
- Commits on `feat/view-information` with a pathspec (`git commit … -- <paths>`); message ends with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never touch the main checkout's crossing scripts.
- Existing columns of `controller_focus.csv` keep their names and order; new columns are appended at the end.

## Review Focus

1. A door node named `door_1@robot` while the plan target is `door_1` → target_focus on that row; `door_10` must NOT match `door_1`.
2. An object whose mean is just outside the radius but with large covariance → q stays < ½ → not in the zone (uncertainty never
   pulls an object in by itself crossing ½ unless the mass really exceeds ½).
3. p_exist < ½ object sitting on the route → q ≤ p < ½ → never in the zone.
4. Route absent / progress past the end → q_zone and s_enter NaN, no path slot, plan slot still filled from the plan.
5. Plan target that is not among the soft objects (an open door is not an obstacle) → `plan_target`/`plan_target_id` columns still
   carry it; no row has target_focus.

---

### Task 1: Zone rule in the selector

**Files:**
- Modify: `controller/src/focus_selector.h` (ObjectOut, `select()`)
- Modify: `controller/tests/test_focus_selector.cpp`

**Interfaces:**
- Produces:
  - `struct ObjectOut` gains `double q_zone; double s_enter_m;` (after `s_peak_m`; NaN when there are no poses).
  - `std::vector<Eigen::Vector2d> zone_disc(double radius_m)` — the N = 24 circumscribed polygon centred at the origin.
  - `bool plan_matches(std::string_view node_name, std::string_view plan_target)` — true iff `not plan_target.empty()` and
    (`node_name == plan_target` or `node_name.starts_with(std::string(plan_target) + "@")`).
  - `select(route_samples, progress_m, lookahead_m, place_body, objects, std::string_view plan_target, double zone_radius_m)`
    (the last parameter is new; `target_name` renamed `plan_target`; `target_focus = plan_matches(name, plan_target)`).

Rule (spec §2), per object, over the same swept poses stage 1 uses (pose centre = the route sample):
q(pose) = p_exist · `gaussian_polygon_mass(minkowski_difference(zone_disc(R) + pose.pos, object), cov)`; `q_zone` = max over poses;
`s_enter_m` = s of the FIRST pose (poses are in increasing s) with q(pose) > 0.5, NaN if none. Path slot: among objects with a
finite `s_enter_m`, the smallest `s_enter_m`; ties → larger `q_zone`, then lower `node_id`; none → no path slot. r_touch and
s_peak_m are computed exactly as now. Reuse the existing 9σ bounding-box cull for the zone integral with the disc's box (q there
is < 1e-18).

- [ ] **Step 1: Update the tests** in `test_focus_selector.cpp`. Keep every r_touch / Gaussian-mass check. Replace the
  argmax-path-slot assertions (`"focus"`, `"tie"`) with the new rule and add (route: 41 samples along +x, 0.1 m apart; place =
  the file's existing body; boxes 0.2×0.2 m unless stated; σ = 0.02 m isotropic unless stated; R = 0.9):

```cpp
// in-zone vs out-of-zone, single object each
//   box centred (1.0, 0.6): q_zone > 0.99, s_enter finite, path_focus
//   box centred (1.0, 1.2): q_zone < 1e-6, s_enter NaN, NO path_focus (slot empty)
// first reached wins: A (1.2, 0.3) and B (0.4, 0.75): both in zone, B.path_focus, not A.path_focus
// uncertainty does not pull in: box centred (1.0, 1.05) with sigma 0.3: q_zone < 0.5, s_enter NaN
// existence: box centred (1.0, 0.0), p_exist 0.4 (risk_nats = -log(0.6)): q_zone <= 0.4 + 1e-9, s_enter NaN, no path_focus
// s_enter: box centred (2.0, 0.0), lookahead 1.5, progress 0: s_enter within 0.1 of (2.0 - 0.1 - 0.9) = 1.0
// empty window (progress 9.0): q_zone NaN, s_enter NaN, no path_focus
// plan_matches("door_1@robot","door_1") true; plan_matches("door_10","door_1") false; plan_matches("door_1","door_1") true;
//   plan_matches("x","") false; select(... plan_target "table" ...) marks only the "table" row target_focus
// zone_disc(0.9): 24 vertices, every vertex at distance 0.9/cos(pi/24) from 0, every edge midpoint at 0.9 (1e-12)
```

- [ ] **Step 2: Run, expect compile failure / FAILs**
  `g++ -std=c++23 -O2 -I/usr/include/eigen3 controller/tests/test_focus_selector.cpp -o /tmp/test_focus_selector && /tmp/test_focus_selector`
- [ ] **Step 3: Implement** in `focus_selector.h`.
- [ ] **Step 4: Run the same command → no FAIL lines, exit 0.** Also build and run `test_focus_log.cpp` (it calls `focus_cycle`;
  it may fail to compile until Task 2 — if so, note it in the report and leave it to Task 2).
- [ ] **Step 5: Commit** `controller/src/focus_selector.h controller/tests/test_focus_selector.cpp`.

### Task 2: Log columns, session wiring, cost

**Files:**
- Modify: `controller/src/focus_log.h`, `controller/src/controller_session.h`, `controller/src/controller_session.cpp:5840-5915`,
  `controller/src/specificworker.cpp` (`finish_why_cycle`, ~line 1814)
- Modify: `controller/tests/test_focus_log.cpp`, `test_focus_log_locale.cpp`, `test_focus_cost.cpp`

**Interfaces:**
- Consumes: Task 1's `select(..., plan_target, zone_radius_m)`, `ObjectOut::q_zone/s_enter_m`.
- Produces (log header, exact):
  `stamp_ms,cycle,progress_m,robot_x,robot_y,robot_yaw,node_id,node_name,p_exist,pos_var_m2,r_touch,s_peak_m,path_focus,target_focus,q_zone,s_enter_m,obj_cx,obj_cy,plan_step,plan_target,plan_target_id`
  - `obj_cx, obj_cy`: the vertex mean of the object's polygon, same frame as robot_x/robot_y (ObjectOut gains `double cx, cy`).
  - `plan_step`: the running mission step, `interpreter_.progress()` up to the first `'|'` (the `leaf` finish_why_cycle already
    builds), "" if none; a `','` or newline in it is written as `'_'` (as node names are).
  - `plan_target`: `door_passage_.view().door` if `door_passage_.active()`, else `approach_order_.view().object` if
    `approach_order_.view().active`, else "".
  - `plan_target_id`: the graph node id of `plan_target` (resolved through the existing `focus_ids_` cache), 0 if absent or "".
  - `focus_cycle(curve, progress, lookahead, place_body, objects, std::string_view plan_target, double zone_radius_m)` replaces the
    affordance-name argument; `target_object()` is deleted with its test (no caller remains).
  - `ControllerSession::set_focus_plan_step(std::string)`; SpecificWorker calls it every cycle from `finish_why_cycle` with `leaf`.
  - `write_rows(os, stamp_ms, cycle, progress_m, rx, ry, ryaw, rows, std::string_view plan_step, std::string_view plan_target,
    std::int64_t plan_target_id)`.
- Zone radius at the call site: `params_->planner_clearance_pref_m`.

- [ ] **Step 1: Tests.** `test_focus_log.cpp`: header string equals the exact header above; a written row has 21 fields; plan
  fields appear on every row of the cycle; a plan step `"2:cross room_2, now"` is written `2:cross room_2_ now`; delete the
  target-parse tests. `test_focus_log_locale.cpp`: q_zone, s_enter_m, obj_cx, obj_cy read back with from_chars under es_ES.
  `test_focus_cost.cpp`: time the new path (zone integral included) with the file's existing load; print µs per call.
- [ ] **Step 2: Run the three tests (commands in each file's header) → compile failures / FAILs.**
- [ ] **Step 3: Implement** focus_log.h, the session, the SpecificWorker call.
- [ ] **Step 4: Run the three tests → pass.** Set `kFocusEveryCycles` to the smallest integer k with (measured µs per call)/k <
  500 µs (the file's stated budget); write the measured number and k in its comment.
- [ ] **Step 5: Build the controller** (Global Constraints command) → 0 errors; run `/usr/bin/ctest -j16 --test-dir controller/build`
  if the build dir registers tests, else report that none are registered.
- [ ] **Step 6: Commit** the eight files.

### Task 3: Scorer — door ground truth, world map, F1 by the same rule

**Files:**
- Modify: `tools/existence/focus_score.py`, `tools/existence/test_focus_score.py`

**Interfaces:**
- Consumes: the Task 2 log columns (a log without them — tourER — keeps today's F1 and gets the new section skipped, with a line
  saying so).
- Produces (module-level, tested):
  - `read_wbt_doors(path) -> dict[str, (cx, cy, yaw, width)]` from `DEF DOOR_<k> Door { translation … rotation 0 0 ±1 θ … size t w h }`
    in `/home/pbustos/robocomp/components/webots-shadow/worlds/piso/threerooms-piso-living.wbt` (the scorer's existing LIVING
    world). Yaw = θ·sign of the axis z. Verify the translation is the opening's centre: each leg's gt_pose path in tourER must cross
    the segment of width w at (cx, cy, yaw) for exactly one door; if not, find the offset from the Door PROTO and say so in the report.
  - `door_posts(door) -> list[polygon]`: the two jamb squares t×t (t = the door's size x) centred at ±(w/2 + t/2) along the opening
    axis. These are the door's obstacle footprint for F1 truth (the robot passes through the opening, it can hit only the frame).
  - `log_to_world(row, gt_pose_at_stamp) -> callable`: the rigid map taking the logged robot pose (robot_x, robot_y, robot_yaw) onto the
    gt pose at the same stamp. Pin the yaw convention from data (gt yaw is the body yaw with forward = +y; find the logged one by
    the direction of travel) and report the median residual of mapped object centroids against their mapped GT objects.
  - Door node → GT door: the GT door whose centre is nearest the median mapped centroid of the node, mapped only if that distance
    < w/2 (inside the opening's extent: a geometric fact of the door, not a fitted cut). door_22-type nodes with no door there stay
    unmapped and count as misses.
  - `true_focus(placements, arcs, footprints, R=0.9) -> name or ""`: over the actual next L of travel (the existing sweep), the GT
    object (or door, via its posts) whose true footprint first comes within R of the robot CENTRE, smallest arc length; ties →
    smaller distance, then name; "" if none.
  - F1v2 per cycle: hit = (slot maps to true_focus) or (slot empty and true_focus == ""). Report: overall, filled-truth cycles,
    empty-truth cycles, the clearance curve as today, door-slot cycles mapped / unmapped.
  - F1-plan: per leg (legs.tsv) and for the final approach: cycles with plan_target non-empty / cycles in the step, the
    plan_target name(s), and whether its node maps to the GT door the robot actually crossed in that leg.
  - A for plan-slot doors: e_xy of the mapped door centroid vs the GT door centre, median and rows.
  - R is read from the run's overlay controller config (`<crossing>/<name>_ov/fleet/controller/etc/config.toml`, key
    `ClearancePref` under `[Planner]`); if absent, 0.9 with a printed note.
- [ ] **Step 1: Tests** in `test_focus_score.py`: `read_wbt_doors` on a 2-door synthetic wbt snippet (exact values);
  `door_posts` vertices for a door at (0,0,yaw 0,w 1,t 0.1); `log_to_world` round-trip on a synthetic pose pair;
  `true_focus` on a straight synthetic path with objects at 0.6 m and 1.2 m lateral (→ the 0.6 one), an empty case (→ ""), and
  first-reached ordering (as Task 1's A/B); door node mapping inside vs outside w/2. Existing 15 tests still pass.
- [ ] **Step 2: Run** `python3 -E -s -m pytest tools/existence/test_focus_score.py -q` → new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run → all pass.** Then `python3 -E -s -m tools.existence.focus_score tourER` → identical stage-1 output (diff against
  `docs/superpowers/results/2026-12-26-tourER-focus.txt` tourER section) plus the "no v2 columns" line.
- [ ] **Step 5: Commit** the two files.

### Task 4: Live tour tourES and its scoring (controller session, not a subagent)

- [ ] **Step 1: Pin bins** `live-bins/vi-<head7>-focusv2`: controller from the branch build; every other binary copied from
  `live-bins/vi-3ee62827-envfocus`; SHA256SUMS + NOTE.txt.
- [ ] **Step 2: Runner** `crossing/tourES_runner.sh` = tourER_runner.sh with `NAME=tourES` (same common file, same route, same
  approach hook), `LIVEBINS=vi-<head7>-focusv2`. The common file's config checks also confirm `ClearancePref = 0.9` in the overlay.
- [ ] **Step 3: Run** the tour (systemd-run launch convention), 3 legs + the approach.
- [ ] **Step 4: Score**: `tour_stability_score.py` (→ `score_stability/tourES/`), the census, `focus_score tourES tourER`.
- [ ] **Step 5: Results note** `docs/superpowers/results/2026-12-26-tourES.md` + `…-tourES-focus.txt`; commit; stop the stack (SIGTERM).
