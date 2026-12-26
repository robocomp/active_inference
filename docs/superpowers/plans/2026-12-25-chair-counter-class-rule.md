# Chair detection-fate counter + class removal rule Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:**
1. Settle whether chair masks exist but go unassigned, or the detector is silent.
2. Make the class factor remove a node only on its own evidence (σ(L_cls) < ½).

**Architecture:**
1. The tracker tape replay gains a per-detection CSV (fate + nearest node). A Python summary pools it.
2. A pure `class_keep(float L_cls)` in `countable_class_evidence.h` replaces the product test in `apply_class_factor`.

**Tech Stack:** C++23 (countable_concept, header-only replay), Python 3 + pandas.

**Spec:** `docs/superpowers/specs/2026-12-25-class-removal-rule-design.md`

## Global Constraints

- The engine's occupancy decision, L_cls's computation and the published p are unchanged.
- Number parsing: `std::from_chars` only; CSVs written with `std::format` (locale-free) or a `classic()`-imbued stream.
- Use `and`/`or`/`not`; C++23; no `runtime_checked_*`, no `Qt::DirectConnection`.
- Builds:
  - check `pgrep -a cc1plus` first;
  - build with `flock /tmp/cc_build.lock systemd-run --user --scope --quiet --collect -p MemoryHigh=40G -p MemoryMax=44G make -C build -j8 <targets>`;
  - don't edit headers while a build runs;
  - run ctest as `/usr/bin/ctest -j16`.
- Read-only on `room_concept/estimation_scripts/crossing/tour*_p1/`. Outputs go under `/tmp`.
- Python runs as `python3 -I <script> <args>`.
- Commit on feat/view-information with a pathspec (`git add` new files first). The message ends with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Detections on a cycle that is NOT a new mask frame (`points_repeat`, or `new_observation == false`) must not be counted twice.
   Count only `in.new_observation` cycles. Test: `dets rows == sum over new-observation cycles of slices`, on one tape (Task 1).
2. A detection with no node of its class alive has nearest distance NaN, not 0. Checked in the Task 1 smoke.
3. `class_keep` at exactly L_cls = 0 keeps (σ = ½, as `existence::keep` uses ≥ ½). Test in Task 2.
4. A non-finite L_cls (NaN) must not delete silently. Use `existence::keep` semantics, and test that NaN keeps.
5. Nodes with `label_in_occupancy` carry L_cls in the same units (`class_factor_step` computes it identically). No branch on it.

---

### Task 1: detection-fate CSV + summary

**Files:**
- Modify: `countable_concept/src/countable_tracker_replay.h` (a new optional sink, like `on_exist_row`)
- Modify: `countable_concept/tools/replay/tracker_replay.cpp` (flag `--dets-csv FILE`)
- Create: `tools/existence/det_fates.py`

**Interfaces:**
- CSV header: `stamp_ms,cycle,det,label,x,y,assigned_id,cand_id,nearest_id,nearest_m,n_nodes`.
  - One row per detection (slice) of a cycle with `in.new_observation`. Use the LIVE outcome from the tape (`rec.out.assignment`,
    `cand_of_det`), not the replay's.
  - `x,y` is the slice centroid in the tracker's frame, i.e. the frame the tracks' footprints are in. Check `DetectionView` construction
    in the replay.
  - `assigned_id` is the track id or 0.
  - `nearest_*` is the nearest live instance in `rec.insts` with `initialized`, measured to its footprint centre `fp.cx, fp.cy`.
  - `n_nodes` is the number of those instances.
- `det_fates.py CENSUS_DIR tour...` reads `<CENSUS_DIR>/<tour>/dets_<class>.csv` and the existence CSVs `tracker_<class>.csv`. Per class
  and tour it prints:
  - mask frames (distinct stamp_ms in the existence CSV with any looked row);
  - frames with ≥ 1 detection;
  - detections assigned / fed a candidate / neither;
  - for unassigned detections, the nearest_m quartiles and the share within 0.5 m and within 1.0 m of a node.

- [ ] **Step 1:** Add the sink and flag. Build `tracker_replay` only.
- [ ] **Step 2:** Run it on `tourEQ_p1/replay/chair_concept/tracker_chair_*.bin` with `--dets-csv /tmp/census/tourEQ/dets_chair.csv`.
  Check:
  - the existence/removal lines are unchanged against the Task 1 run of the census (same `removals live 18 replay 18`);
  - the rows equal the total slices over new-observation cycles (print both counts).
- [ ] **Step 3:** Write `det_fates.py`. Run it on the four tours after generating `dets_<class>.csv` for every tape. Use
  `tools/existence/run_census.sh`'s job list pattern (xargs -P 16).
- [ ] **Step 4:** Commit the C++ and the script: `feat(replay): per-detection fate CSV + det_fates summary (chair counter)`.

### Task 2: class factor removes on its own evidence

**Files:**
- Modify: `countable_concept/src/countable_class_evidence.h` (add `class_keep`)
- Modify: `countable_concept/src/specificworker_lifecycle.cpp` (`apply_class_factor`: the `doom` line and the comment above it; the log
  line text)
- Modify: `countable_concept/LIKELIHOOD.md` (state the rule: keep ⇔ σ(L_cls) ≥ ½, owner 12-25)
- Test: `countable_concept/tests/class_factor_test.cpp`

**Interfaces:**
- Produces: `inline bool class_keep(float L_cls)`. It returns `rc::countable::existence::keep(σ(L_cls))`. In other words it keeps at
  σ ≥ ½ and keeps a NaN L_cls; if `existence::keep` doesn't keep NaN, keep it explicitly.
- `apply_class_factor`:
  - `const bool doom = not class_keep(inst.class_belief.logodds());`
  - the result of `apply_class_step` stays discarded (it still updates `class_belief`, `class_lambda` and the debounce);
  - the removal log line reads `[<cls>-class] removing id=<id>: P(class) < 1/2 (L_cls=<v>)`, printed with `std::print`.

- [ ] **Step 1: Failing tests** in `class_factor_test.cpp`:
  - `class_keep(logit(0.8f))` is true; this is a newborn at the prior;
  - `class_keep(0.0f)` is true;
  - `class_keep(-0.1f)` is false;
  - `class_keep(NAN)` is true.
- [ ] **Step 2:** Build `class_factor_test` and run it; it fails.
- [ ] **Step 3:** Implement `class_keep` and change `apply_class_factor`.
- [ ] **Step 4:** Build `class_factor_test` and the `countable_concept` agent binary (the agent's own `build/`). The test passes. Run the
  full ctest in `countable_concept/tests/build`. Record the failure list before (from `.superpowers/sdd/2026-12-25-removal-census/task-1-report.md`:
  7 known) and after; they must be the same.
- [ ] **Step 5:** Commit: `fix(countable): class factor removes on its own evidence, P(class) < 1/2 (owner 12-25; census ca0dc1a2)`.
