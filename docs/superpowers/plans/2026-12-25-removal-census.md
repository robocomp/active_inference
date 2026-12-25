# Removal census (step 1 of removal and permanence) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** List every removal in tours EN/EO/EP/EQ, mark the false ones (a real object re-born within 5 s), decompose why each one
happened, and answer the spec's Q1–Q4, so the step-2 branch is chosen by the data.

**Architecture:** The tracker tape replay (`tracker_replay --existence-csv`) already re-runs `ex::step` bit for bit. Tested on tourEQ's
toilet tape: 2/2 live removals reproduced, 0 values differ. It gains the four columns the decomposition needs (wall stamp, ρ, run state,
L after the predict). A read-only Python tool joins those rows with:
- the live logs, for removal paths and births;
- the track logs, for the robot pose and the class factor at removal;
- the stability scorer's node → GT table.
It writes per-removal tables and a Q1–Q4 summary. The class-path removals are decided in `apply_class_factor`, which the tape does not
record, so they come from the logs and track logs only.

**Tech Stack:** C++23 (header-only replay, `countable_concept/tests` CMake), Python 3 + pandas (`python3 -I`), unittest.

**Spec:** `docs/superpowers/specs/2026-12-24-removal-permanence-design.md` (a6bc11e6, approved by the owner 12-25). This plan covers
its §4 (step 1) only. Branch (a) of §5 gets its own plan after the census, because its ρ(dt, Δstandpoint) is fitted to the persistence
the census measures. Branches (b) and (c) stop for the owner.

## Global Constraints

- Read-only on the runs: never write inside `room_concept/estimation_scripts/crossing/tour*_p1/`.
- Behaviour-neutral engine change: `ex::step`'s decisions and `L` must not change. Every replayed tape must still print `REPRODUCED`,
  with the same live/replay removal counts as before the change.
- CSV columns are APPENDED at the end of `existence_csv_header()`; existing columns keep their order.
- Number parsing in C++: `std::from_chars` only. Data files are written through `imbue(std::locale::classic())` or with `std::format`.
- Use `and`/`or`/`not`; C++23; no `runtime_checked_*`.
- Builds: check `pgrep -a cc1plus` first, then
  `flock /tmp/cc_build.lock systemd-run --user --scope --quiet --collect -p MemoryHigh=40G -p MemoryMax=44G make -C build -j8 <target>`.
  Don't edit headers while a build runs. ctest: `/usr/bin/ctest -j16`.
- Python is run as `python3 -I`; tour data paths are passed as arguments.
- Fixed conventions from the spec, not to be tuned:
  - **false removal:** the removed node maps to a real GT object, and a node of the same agent mapping to the same GT is born within
    **5 s** after the removal;
  - **phantom:** the node's GT is empty (`gt == ""` in the scorer's nodes table);
  - nodes with `gt` starting `?` (`?unposed_gt`, `?ungradable`) are reported apart, as neither false nor phantom.
- **Fixed standpoint (Q3):** two consecutive looks of the same node in the same view cell (`cell` column, bearing sector × range bin,
  `view_cell()` in `countable_existence_model.h`). This is the engine's own unit, not a new threshold.
- Room ids are int64. Read them as `Int64`/str, never as float, when joining.
- Commits: view-information branch, with a pathspec, `git add` first for new files. Message ends with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Time bases differ.** Tape `t_s` is scene seconds from the tape's first packet. Logs and track logs use wall seconds/ms. All joins
   must use the new `stamp_ms` column (wall ms of the mask capture), never `t_s`. Test: `test_join_uses_stamp_ms` (Task 2).
2. **A node id can appear on two tapes or never on a tape** (RESURRECT gives a new id; class-path removals of nodes never looked at).
   Census rows for such removals must say `no_tape_rows`, not crash or invent a decomposition. Test: `test_removal_without_tape_rows`
   (Task 2).
3. **The last local maximum may not exist** (L falls monotonically from birth). The fall then starts at the node's first look. Test:
   `test_fall_start_monotone` (Task 2).
4. **Re-birth search must not match the removed node itself, or a birth before the removal.** Test: `test_false_needs_later_birth`
   (Task 2).
5. **First looks** carry `rho = 0` and no predict (`first = 1`). Their ΔL_predict must be 0. Test: `RhoAndPredictColumns` (Task 1).

---

### Task 1: Replay exposes ρ, run state, L after predict and the wall stamp

**Files:**
- Modify: `countable_concept/src/countable_existence_step.h` (`LookOut`, `step`)
- Modify: `countable_concept/src/countable_tracker_replay.h:209-210` (header), `:330-335` (row)
- Test: `countable_concept/tests/existence_tape_test.cpp`

**Interfaces:**
- Produces: `LookOut` gains `double rho = 0.0; int run0 = 0; double L_pred = 0.0;`
  - `rho`: the ρ that `step` applied (0 on a first look or without a valid ACF);
  - `run0`: the run state `step` passed to `look_log_lr_assoc` (0 on a first look);
  - `L_pred`: L after the predict and before the look term (equal to `L0` on a first look).
  - For a looked node, `L - L_pred` is the look's log-likelihood ratio, and `L_pred - L0` is the hazard predict.
- Produces: `existence_csv_header()` gains, appended: `,stamp_ms,rho,run0,L_pred`. Each row prints `fr.stamp_ms` (uint64, wall ms of
  the mask capture) and the three fields.

- [ ] **Step 1: Write the failing test** `RhoAndPredictColumns` in `existence_tape_test.cpp`. Build two frames of one node with a valid
  `LookAcf` and hazard > 0:
  - frame 1: `first = true`, a hit. Assert `out.rho == 0.0`, `out.run0 == 0`, `out.L_pred == out.L0`.
  - frame 2: `first = false`, `dt = 0.1`, a miss with `pd > 0`. Assert:
    - `out.rho == (*acf)(0.1)`;
    - `out.run0 ==` the run state left by frame 1;
    - `out.L_pred == predict(out.L0, hazard, 0.1)`;
    - `out.L - out.L_pred == look_log_lr_assoc(...)` with the same arguments, to 1e-12.
- [ ] **Step 2: Run it and see it fail** (no such members): build `existence_tape_test`, then `/usr/bin/ctest -R existence_tape`.
- [ ] **Step 3: Implement.** Set the three fields in `step` where `rho`, `*st[n].run` (before `next_run` overwrites it) and the predicted
  `L` are already computed. Add the columns to the header and the row format.
- [ ] **Step 4: Run tests.** `existence_tape_test` passes. The full ctest has the same failures as before the change (record the
  failing list before and after).
- [ ] **Step 5: Replay fidelity is unchanged.** Rebuild `tracker_replay`. Run it on all 8 tapes of `tourEQ_p1/replay/`. Each must print
  `REPRODUCED`, with the same `removals live N replay N` line as the pre-change binary (keep a copy of the old binary at
  `/tmp/tracker_replay.pre`). The CSV has 25 columns.
- [ ] **Step 6: Commit** `feat(replay): existence CSV carries stamp_ms, rho, run0, L_pred (removal census, spec 2026-12-24 §4)`.

### Task 2: `tools/existence/census.py`

**Files:**
- Create: `tools/existence/__init__.py`, `tools/existence/census.py`, `tools/existence/test_census.py`

**Interfaces:**
- Consumes: the Task 1 CSV columns. Live logs `<run>/logs/<agent>.log`, with lines starting `<wall_s> <agent>: ...`:
  - births: `[tracker] BIRTH '<name>' id=<id> at room (x,y)`;
  - occupancy removals: `[existence] removing <cls> id=<id>`;
  - class removals: `[<cls>-class] removing id=<id>`;
  - resurrections: `[tracker] RESURRECT`.
- Consumes: track logs `<run>/tracklogs/*_track_log.csv`, with columns `wall_ms, node_id, exist_L, exist_p, robot_x, robot_y, robot_yaw,
  room_id`. Here `exist_L` is the occupancy log-odds and `exist_p` = p_occ × p_cls.
- Consumes: the stability scorer's `<tour>_nodes.csv`, with columns `agent,name,id,t,gt,end,t_end`.
- Produces: CLI
  `python3 -I -m tools.existence.census --run <tour>_p1 --nodes <tour>_nodes.csv --exist-dir <dir of tracker_<class>.csv> --out <dir>`,
  writing:
  - `removals.csv`, one row per removal. Columns: `agent,id,name,path(occupancy|class),t_wall,age_s,gt,kind(false|phantom|other|kept_gt),
    reborn_id,reborn_gap_s,L_occ,L_cls,in_room,n_fall_looks,fall_span_s,fall_dL,fall_dL_misses,fall_dL_predict,
    robot_disp_m,robot_rot_rad,n_cells_in_fall,no_tape_rows`.
    `kept_gt` is a real object, not re-born within 5 s.
  - `fall_looks.csv`, one row per look in each occupancy fall. Columns: `id,stamp_ms,hit,pd,pd_cell,m_cell,cell,rho,run0,absent_q,dL_predict,
    dL_look,robot_dx_m,robot_drot_rad`.
  - `persistence.csv`: over present objects (kind ≠ phantom, `gt` real), consecutive looked, not-first look pairs of one node. Columns:
    `agent,same_cell,n_pairs_after_miss,n_miss_after_miss,p_miss_after_miss,mean_rho_applied`.
  - `summary.txt`, answering Q1–Q4 with counts. Q4 compares phantom falls with false falls on n looks, cells, robot motion and mean pd.
- Functions (pure, tested):
  - `fall_start(L: list[float]) -> int`: the index of the last local maximum (`L[k] > L[k-1]` and `L[k] >= L[k+1]`) before the end;
    0 if none.
  - `classify(removal, births_same_agent, gt) -> (kind, reborn_id, gap)`;
  - `robot_pose_at(traj, t_ms) -> (x, y, yaw)`: nearest track-log row in time, same rule as `tour_stability_score.py`.
  - The class factor at a class removal: the last track-log row of the node before the removal gives `L_occ = exist_L` and
    `p_cls = exist_p / sigmoid(exist_L)`. Λ is not in the logs (`FilterLog = false` in the tours); write it as unavailable, don't
    estimate it.

- [ ] **Step 1: Write the failing tests** in `test_census.py` (unittest, synthetic frames, no tour data):
  - `test_fall_start_last_local_max`: `fall_start([0,1,3,2,4,1,-0.1]) == 4`;
  - `test_fall_start_monotone`: `fall_start([5,4,2,-0.1]) == 0`;
  - `test_false_needs_later_birth`: same agent and GT, born 3 s after → `false`; born 3 s before, or the same id → not false; born 6 s
    after → `kept_gt`;
  - `test_phantom_kind`: `gt == ""` → `phantom`;
  - `test_join_uses_stamp_ms`: the robot pose for a look comes from `stamp_ms`, even when `t_s` points elsewhere;
  - `test_removal_without_tape_rows`: a class removal of an id absent from the existence CSV gives `no_tape_rows = True`, NaN fall
    fields and no exception;
  - `test_dL_parts_sum`: over a fall, `fall_dL == fall_dL_predict + sum(dL_look)` to 1e-9.
- [ ] **Step 2: Run** `python3 -I -m unittest tools.existence.test_census -v` from the worktree root. Expected: fails (module missing).
- [ ] **Step 3: Implement** `census.py` to the interface above. Parse wall times as floats from the log prefix, ids as str. pandas `Int64`
  for `room_id`.
- [ ] **Step 4: Run the tests.** All pass.
- [ ] **Step 5: Smoke on tourEQ.** Run the Task 1 replay for EQ's 8 tapes into `/tmp/census/tourEQ/`, then the census. The
  `removals.csv` row count must equal the number of removal lines in EQ's logs. `toilet_14`'s 803.2 removal (wall
  1798068xxx) appears as `occupancy`, `false`, with its re-birth about 0.8 s later.
- [ ] **Step 6: Commit** `feat(tools): existence census — removals, falls, persistence (spec 2026-12-24 §4)`.

### Task 3: Run the census on the four tours and write the results note (controller)

**Files:**
- Create: `tools/existence/run_census.sh`. It replays every `tracker_*.bin` of the 4 tours in parallel (`xargs -P 16`) into
  `/tmp/census/<tour>/`, then runs the census per tour.
- Create: `docs/superpowers/results/2026-12-25-removal-census.md` (+ the four `summary.txt` and `removals.csv` copied alongside as
  `2026-12-25-removal-census-<tour>-*.{txt,csv}`)

- [ ] **Step 1: Fidelity.** Every tape prints `REPRODUCED`. Pooled over the tours, replayed occupancy removals match ≥ 95 % of the live
  `[existence] removing` lines (time ±0.2 s). If not, stop and report: the census would rest on a replay that does not reproduce.
- [ ] **Step 2: Run the census** on EN/EO/EP/EQ.
- [ ] **Step 3: Write the note.** Answer Q1–Q4 with the counts. State the branch the spec's §5 pre-decides:
  - (a): most false removals are on the occupancy path, carried by misses from one view cell, with the applied ρ well below the
    measured same-cell P(miss | miss);
  - (b): the class path dominates;
  - (c): neither.
  Disclose that Λ is not available for class removals. Disclose any check that looked at errors against the truth.
- [ ] **Step 4: Commit** the script, the note and the tables.
- [ ] **Step 5: Stop for the owner.** Report the branch. Branch (a) gets its own plan. (b) and (c) are owner decisions.
