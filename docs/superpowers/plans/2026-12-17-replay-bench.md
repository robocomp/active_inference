# Object Replay Bench (stage 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Re-run recorded countable-agent tapes through any build of the object stack, then score every class against the
world's ground truth (error, NEES, phantoms, misses), per tour and pooled, for one build or as a paired comparison of two.

**Architecture:** C++ changes only inside the existing replay: `replay_tape` gains a per-update belief callback, and the
`tracker_replay` tool writes it as a CSV. Everything else is Python under `tools/bench/`: a self-check against the live
track log, a GT loader, per-room frame fits, an assignment-and-scoring core, and a driver that writes the score card.

**Tech Stack:** C++23 (Eigen, the countable_concept test CMake); Python 3 with numpy, pandas, scipy; pytest 8.

**Spec:** `docs/superpowers/specs/2026-12-17-replay-bench-design.md` (owner-approved 2026-12-17). Read it first,
including "Decisions after the builder check".

## Global Constraints

- C++: C++23 containers and algorithms; `and`/`or`/`not` (never `&&`/`||`/`!`); `std::from_chars` for any text number.
  Anything parsing agent data calls `std::setlocale(LC_ALL, "")` (agents run under es_ES).
- Python: parse numbers with `float()`; no locale-dependent parsing.
- Builds: `~/.local/bin/mem_make -C <build dir> -j8`, in the foreground. Never `-march=native`.
- countable tests: `/usr/bin/ctest -j12 -E pmb_calibration_known_failure` in `countable_concept/tests/build`. The only
  allowed failures are class_mixup_armchair_known_failing, motion_weight_spin_known_failing and
  motion_weight_rho0_known_failing.
- The bench needs no Webots, GPU, DSR or running agent. It is deterministic: the same tapes and the same build give a
  byte-identical report.
- Never read anything under `worlds/heldout/`. GT comes from the living world only:
  `/home/pbustos/robocomp/components/webots-shadow/worlds/piso/threerooms-piso-living.wbt`, its protos, and
  `room_concept/estimation_scripts/crossing/fixtures/three_rooms_objects_live1212/gt_objects.tsv`.
- No pass/fail bounds fitted to measured values. The bench reports; it does not gate.
- Commit by explicit paths, ending the message with the line
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. No push. Branch: `feat/replay-bench` off main 99ddec81, in
  the worktree `/home/pbustos/robocomp/components/active_inference.worktrees/replay-bench`.
- State ↔ track-log names: the engine state θ = (cx, cy, H, w, h, yaw) (`CountableBeliefState`,
  countable_belief.h:161). The track log calls these cx, cy, **h** (= H, height), w, **d** (= state h, depth), yaw.
  Use the track-log names in every CSV.
- Tape sets live in `room_concept/estimation_scripts/crossing/<run>/replay/<agent>/` (a `tracker_<class>_<t>.bin` plus
  per-belief `<node>_<t>_<serial>.bin`). Live track logs are in `<run>/tracklogs/`. GT robot poses are in
  `<run>/gt_error.csv`. Stage-1 set: tourED_p1, tourEDw_p2, tourEE_p1, tourEEw_p2.

## Review Focus

- A tape whose per-belief dump is missing or truncated: rows for that track come from the recording (`recorded`), are
  never silently dropped, and are counted. Test in Task 1.
- A pass-2 track-log directory holding both the rotated pass-1 file and the pass-2 file: each is assigned to its own pass,
  never concatenated. Test in Task 2.
- A room the robot visited too briefly to fit, or with a bad fit residual: its objects are listed UNGRADED with the reason,
  never scored in another room's frame. Test in Task 4.
- A GT object with yaw symmetry (round table, 180° chair): yaw error is taken modulo the symmetry. Test in Task 3.
- Two builds whose tracks diverge: divergent tracks are scored apart and kept out of the paired difference, and their
  share is printed. Test in Task 6.

---

### Task 1: Replayed beliefs out of `tracker_replay`

**Files:**
- Modify: `countable_concept/src/countable_tracker_replay.h` (`replay_tape`, about line 110)
- Modify: `countable_concept/tools/replay/tracker_replay.cpp`
- Test: `countable_concept/tests/tracker_replay_test.cpp` (extend)

**Interfaces:**
- Produces: `struct rc::tracker_replay::BeliefRow { std::uint64_t node_id; std::string node; std::uint64_t capture_ms; double t_s; bool replayed; float cx, cy, h, w, d, yaw; Eigen::Matrix<double,6,6> cov; }`. Here `cov` is the θ block of `CountableBelief::joint_covariance()`, reordered to (cx, cy, h, w, d, yaw). It is NaN when `replayed == false` (a recorded track with no usable dump), in which case the position comes from the recorded footprint.
- Produces: `replay_tape(..., const std::function<void(const BeliefRow&)>& on_belief = {})`, a new last parameter. It is called once per instance per cycle, after the instance is stepped.
- Produces: the CLI `tracker_replay TAPE [DUMP_DIR] [--csv OUT.csv] [--verbose]`. The CSV header is
  `node_id,node,capture_ms,t_s,replayed,cx,cy,h,w,d,yaw,c00..c55` (36 covariance columns, row-major), written with
  `imbue(std::locale::classic())`. The tool also prints the wall time and the scene seconds replayed per wall second
  (it already prints speed; keep it).

- [ ] **Step 1: Write the failing test.** In `tracker_replay_test.cpp`, the synthetic closed-loop section collects the live
  beliefs, then replays with `on_belief`. Assert:
  - one row per (instance, cycle) the live run produced;
  - live and replayed cx, cy, h, w, d, yaw are bit-identical (`==`), and so is `cov`;
  - every row has `replayed == true`;
  - with one dump file deleted, that track's rows have `replayed == false` and a NaN `cov`, and the row count is unchanged.
- [ ] **Step 2: Run the test and see it fail.** `mem_make -C countable_concept/tests/build -j8 tracker_replay_test && ./countable_concept/tests/build/tracker_replay_test`. Expected: a compile error (no `BeliefRow`).
- [ ] **Step 3: Implement.** In `replay_tape`, after the `replayed` decision for each `ri`, build a BeliefRow from `sp->belief()` (replayed) or `ri.fp` (recorded) and call `on_belief`. Check `joint_covariance()`'s θ index layout against the engine (common/ai_belief/persistent_engine.h) and assert it in the test rather than assuming the first 6×6 block. Add `--csv` to the tool.
- [ ] **Step 4: Run the test and see it pass,** then run the full countable ctest (Global Constraints). Then run `tracker_replay --csv` on every tape of tourEE_p1 and record each one's wall time in the commit message.
- [ ] **Step 5: Commit** the three files.

### Task 2: Self-check against the live track log

**Files:**
- Create: `tools/bench/selfcheck.py`, `tools/bench/tracklogs.py`, `tools/bench/__init__.py`
- Test: `tools/bench/tests/test_selfcheck.py`, `tools/bench/tests/test_tracklogs.py`

**Interfaces:**
- Consumes: Task 1's CSV.
- Produces: `tracklogs.pass_logs(run_dir: str) -> dict[str, str]`, mapping agent to the live track-log path for THIS run's
  pass. Look in `<run>/tracklogs/`. In a pass-2 dir, the rotated `*.csv.<stamp>` file is pass 1 and the plain `*.csv` is
  pass 2. Choose by comparing the file's first `wall_ms` with the pass start, which is the first `ts_ms` in
  `<run>/gt_error.csv`.
- Produces: `selfcheck.compare(replay_csv: str, live_csv: str) -> SelfCheck`, a dataclass with n_rows, n_matched,
  max_abs_diff per column, and ok (true only when every matched row agrees exactly on cx, cy, h, w, d, yaw and on sd_x,
  sd_y, sd_yaw, sd_w, sd_d, sd_h derived from the cov diagonal, and n_matched == n_rows on both sides). Join on
  (node, capture_ms), using live rows with measured == 1 only.

- [ ] **Step 1: Write the failing tests.**
  - `test_pass_logs_splits_rotated`: a temp dir with `bed_concept_track_log.csv.20261216_100000` (first wall_ms 1000) and
    `bed_concept_track_log.csv` (first wall_ms 5000), and gt_error first ts 4000. Expect the plain file for pass 2 and the
    rotated file for pass 1.
  - `test_compare_exact`: identical synthetic rows give `ok`.
  - `test_compare_one_ulp_off`: one cx changed by 1 ulp is not `ok`, and its max_abs_diff is greater than 0.
  - `test_compare_missing_row_not_ok`.
- [ ] **Step 2: Run** `python3 -m pytest tools/bench/tests -q`. Expected: import errors.
- [ ] **Step 3: Implement** the two modules. Note: the live log writes sd_* as the sqrt of the diagonal in the same
  order. Read `common/track_log/track_log.h` for the exact formula and match it, including float vs double.
- [ ] **Step 4: Run the tests and see them pass.** Then run the self-check on tourEE_p1 with the recording build (the
  v2.6 countable sources at 882164b0 plus Task 1's change). Report per agent ok / not ok in the commit message. If any is
  not ok, stop and report: the spec makes this the precondition for everything else.
- [ ] **Step 5: Commit.**

### Task 3: Ground truth

**Files:**
- Create: `tools/bench/gt.py`, `tools/bench/gt_symmetry.toml`
- Test: `tools/bench/tests/test_gt.py`

**Interfaces:**
- Produces: `gt.load(gt_tsv: str, world_wbt: str) -> list[GtObject]`, where
  `GtObject(name: str, cls: str|None, x: float, y: float, yaw: float, w: float|None, d: float|None, h: float|None, size_source: str)`.
  - Pose comes from gt_objects.tsv (name x y z qx qy qz qw; yaw from the quaternion).
  - Size comes from the object's node in the .wbt, or its proto's size fields, as found. `size_source` names the field it
    came from, or "none" when the size is not found; that object's size error is then ungraded, never filled from a
    prior.
- Produces: `gt.class_of(name: str) -> str|None`. Use calib_report.py's prefix map (FRIDGE→refrigerator, plus the
  CHAIR/TABLE/BED/NIGHTSTAND/TOILET/HOOD prefixes). Any other prefix gives None, meaning not a bench class.
- Produces: `gt.yaw_period(cls: str) -> float` (2π, π or 0 for "any yaw"). It comes from `[prior.symmetry]` in
  `common/concept_manifest/<cls>.concept.toml` if that encodes it, otherwise from `gt_symmetry.toml`, which has one
  commented line per class.
- Produces: `gt.yaw_error(a: float, b: float, period: float) -> float`: the smallest absolute difference modulo the
  period, and 0 when the period is 0.

- [ ] **Step 1: Write the failing tests.**
  - `yaw_error(0.1, 0.1 + math.pi, math.pi) ≈ 0`;
  - `yaw_error(0.1, 0.4, 2*math.pi) ≈ 0.3`;
  - `yaw_error(x, y, 0) == 0`;
  - `class_of("FRIDGE_0") == "refrigerator"` and `class_of("SOFA_0") is None`;
  - loading the real living GT gives every bench-class object a pose, and no object of a bench class with
    `size_source == "none"` goes unreported (print them).
- [ ] **Step 2: Run, and see it fail.**
- [ ] **Step 3: Implement.** Parse the .wbt as text (a minimal VRML field reader is enough). Do not open anything under
  worlds/heldout/.
- [ ] **Step 4: Run, and see it pass.** Paste the table of loaded GT objects (name, class, size, source) into the commit
  message.
- [ ] **Step 5: Commit.**

### Task 4: Per-room room→world fits

**Files:**
- Create: `tools/bench/room_fit.py`
- Test: `tools/bench/tests/test_room_fit.py`

**Interfaces:**
- Consumes: the live track log (robot_x, robot_y, robot_yaw, room_id and wall_ms per row) and `<run>/gt_error.csv`
  (ts_ms, gt_x, gt_y, gt_theta).
- Produces: `room_fit.fit_rooms(track_rows: pandas.DataFrame, gt_error_csv: str) -> dict[int, RoomFit]`, where
  `RoomFit(room_id, theta, tx, ty, n, resid_median_m, resid_p90_m, gradable: bool, reason: str)`.
  - Pair each track-log row with the gt_error row nearest in time. Reject a pair when the time gap is larger than that
    room's median gt_error tick spacing; this is a matching rule, not a model threshold.
  - Then do a 2-D Procrustes per room_id, the same maths as calib_report.fit_room1.
  - `gradable` is false, with a reason, when n < 3 or the fit is degenerate (all points collinear). The residuals are
    reported, never used to gate.
  - `RoomFit.to_world(x, y, yaw) -> (X, Y, YAW)`.

- [ ] **Step 1: Write the failing tests.**
  - a synthetic rigid transform (θ = 0.7, t = (−3, 4)) applied to 50 random poses, plus 1 cm noise, is recovered to
    1e-2 rad / 2 cm;
  - 2 rows gives `gradable == False` with the reason "n=2 < 3";
  - two rooms with different transforms are fitted independently.
- [ ] **Step 2: Run, and see it fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, and see it pass.** Then fit tourEE_p1 and paste each room's n and residuals into the commit message.
- [ ] **Step 5: Commit.**

### Task 5: Assignment and per-object scores

**Files:**
- Create: `tools/bench/score.py`
- Test: `tools/bench/tests/test_score.py`

**Interfaces:**
- Consumes: Task 1 rows (or live rows, through the same columns), Task 3 `GtObject`s, and Task 4 `RoomFit`s.
- Produces: `score.assign(beliefs: DataFrame, gt: list[GtObject], fits: dict[int, RoomFit]) -> Assignment`.
  - Work per node, using the node's final belief in world coordinates.
  - The candidate GT objects are those of the same class.
  - The cost is the negative log-likelihood of the GT centre under N(belief centre, Σ_pos + R_fit), where
    R_fit = diag(resid_median_m²)·I₂. The covariance carries the fit's error; there is no distance cutoff.
  - Solve with `scipy.optimize.linear_sum_assignment`. Add one "phantom" column per belief, costing −log of the class's
    phantom density: a uniform density over the room's area, from the room polygon in the track log's room or from the
    fit's convex hull. Add one "miss" row per GT object, costing −log of the same density.
- Produces: `score.object_scores(assignment, beliefs) -> DataFrame`, one row per matched node per update. Columns:
  e_xy_m, e_yaw_rad (modulo symmetry), e_w, e_d, e_h, and nees_pos (2 dof), nees_yaw (1 dof), nees_size (3 dof) from the
  full covariance; plus node, gt_name, class, room_id, t_s, replayed.
- Produces: `score.summary(object_scores, assignment) -> DataFrame`, one row per class. Columns: n_objects, mean and
  final e_xy, e_yaw, e_size, median and p90 of each NEES, n_phantom, n_miss, n_ungraded, ungraded_reasons.
- An object with no gradable room fit, or with GT size_source "none" (size columns only), is UNGRADED for the
  affected columns, with the reason recorded.
- A live track-log node with no replayed rows (e.g. a warm-start instance restored from memory whose birth is not on
  the tape; spec decision 4) is UNGRADED with the reason "not on tape", never silently dropped. Test:
  `test_restored_not_on_tape_listed`.

- [ ] **Step 1: Write the failing tests.**
  - two chairs, two beliefs swapped in order, are assigned correctly;
  - a belief 5 m from any GT object of its class becomes a phantom;
  - a GT object with no belief is a miss;
  - a perfectly calibrated synthetic stream (errors drawn from the stated covariance, 2000 rows) gives a median nees_pos
    within the χ²₂ median ± 3 standard errors of that median (a model statement, not a tuned bound);
  - an object in an ungradable room is listed UNGRADED with its reason;
  - the yaw error of a round table is 0 whatever the yaws.
- [ ] **Step 2: Run, and see it fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, and see it pass.**
- [ ] **Step 5: Commit.**

### Task 6: Driver, manifest, score card, two-build mode

**Files:**
- Create: `tools/bench/bench.py` (CLI), `tools/bench/tapesets/stage1.tsv`
- Test: `tools/bench/tests/test_bench.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces: `stage1.tsv`, with columns `run_dir	world_wbt	gt_tsv	recorded_build`, one line per pass (the four stage-1
  passes).
- Produces: the CLI.
  - `python3 tools/bench/bench.py --set tools/bench/tapesets/stage1.tsv --build A=/path/tracker_replay [--build B=/path2] [--out DIR]`
  - For each pass, each agent tape, and each build: run `tracker_replay --csv`, then the self-check when the build is the
    recording build, then score.
  - Write `DIR/bench_report.txt` and `DIR/objects.csv`. DIR defaults to `$BENCH_OUT` or `./bench_out`.
- The report's sections, in order:
  1. the builds and their build ids;
  2. the self-check per pass and agent; any failure is printed at the top in capitals, and that pass's scores are marked
     UNTRUSTED;
  3. per-class summary per build, pooled over passes, with bootstrap 95% CIs over passes (seed fixed in the file);
  4. with two builds, paired per-class differences (B − A) with bootstrap CIs, computed only over tracks whose replay
     verdict AGREES in both builds. The DIFFERS share per class is printed beside it;
  5. phantoms and misses per pass;
  6. every ungraded object with its reason;
  7. the stage-1 limits paragraph from the spec, verbatim.
- Divergence: a track counts as DIFFERS for a build when `tracker_replay` reports a decision mismatch involving it. Add
  the per-track verdict to the Task 1 CSV as a `verdict` column if the report does not already expose it; extend Task 1's
  test if so.

- [ ] **Step 1: Write the failing tests.**
  - `test_deterministic`: run bench twice on a tiny synthetic set (pytest fixtures: a fake `tracker_replay` script that
    emits fixed CSVs) and expect byte-identical reports;
  - `test_two_build_excludes_differs`: a track marked DIFFERS in build B is absent from the paired differences, and the
    printed share is 1/N;
  - `test_selfcheck_failure_marks_untrusted`.
- [ ] **Step 2: Run, and see it fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, and see it pass.** Then run the real stage-1 set with one build, the recording build:
  - every self-check must be ok (otherwise stop and report);
  - commit `bench_out/bench_report.txt` as `docs/superpowers/results/2026-12-17-bench-stage1-baseline.txt`;
  - record the total wall time.
- [ ] **Step 5: Commit.**
