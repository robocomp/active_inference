# Shape gate against the envelope — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The association gate's shape statistic scores a mask against the object's envelope (box ∪ back panel) instead of its parts, behind a tape-recorded switch, verified on unit fixtures and by an on/off replay of four tours.

**Architecture:** No change to `common/instance_tracker/shape_gate.h`. A new `envelope_parts` (the "box" branch of `beam_parts`) feeds `ShapeEnvelope::parts` when `CoreParams::shape_envelope_bbox` is on; box classes are therefore bit-identical, and only the "parts" classes (chair, table, toilet) change. The tracker replay gains a CLI override, so old tapes replay counterfactually.

**Tech Stack:** C++23, Eigen, CMake/ctest; Python 3 (pandas) for the A/B report.

**Spec:** `docs/superpowers/specs/2026-12-25-shape-statistic-envelope-design.md` (approved 12-25, amended 58f3b77b). Rules U1–U5 and R3–R7 are the spec's §6.

## Global Constraints

- Worktree `/home/pbustos/robocomp/components/active_inference.worktrees/view-information`, branch feat/view-information. Commit with a pathspec: `git commit … -- <paths>` (untracked files `git add`ed first). Messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Builds: check `pgrep -a cc1plus` first; `flock /tmp/cc_build.lock systemd-run --user --scope --quiet --collect -p MemoryHigh=40G -p MemoryMax=44G make -C <build> -j8 <targets>`. Never edit headers while a build runs. ctest as `/usr/bin/ctest -j16`.
- C++: `and`/`or`/`not`; no `runtime_checked_*`; no `Qt::DirectConnection`; parse numbers with `std::from_chars` only; write data files through `imbue(std::locale::classic())`; no `-march=native`, no `-DEIGEN_MAX_ALIGN_BYTES=0`.
- No new thresholds or constants: kRobustQ, var_edge (`rc::kZedYoloBoundaryStdM²`) and the joint gate stay as they are.
- Python runs as `python3 -I script args` (or `python3 -E -s -m tools.existence.<mod>` from the worktree root).
- Room ids and node ids are 17-digit int64: read them as str or Int64, never as float.
- The crossing tour runs under `/home/pbustos/robocomp/components/active_inference/room_concept/estimation_scripts/crossing/<tour>_p1/` are READ-ONLY.
- Known failing ctest entries before this plan (must stay the only ones): config_migration_test, class_mixup_armchair_known_failing, replay_test, motion_weight_spin_known_failing, motion_weight_rho0_known_failing, pmb_calibration_known_failure, instability_sigma_parked_known_failing.

## Review Focus

1. A hanging body (hood): the envelope's z band must be the span's hanging band [H − e, H], not [0, H]. Pinned by U4's hood case (Task 1).
2. A bed with a headboard panel taller than H: the panel must stay in the envelope, or headboard masks regress. Pinned by U4's bed case.
3. A table (solid = top only, legs are regions): the envelope must cover the legs' band down to the floor. Pinned by a table case in U5.
4. An old tape (no `shape_envelope_bbox` key) replays with the switch OFF and byte-identical outputs. Pinned in Task 2.
5. A birth that differs from the recording has no dump: it is gated on its centre and counted (`shape_centre_only`), not crashed on. Reported in Task 3.

---

### Task 1: The envelope geometry and `shape_envelope`'s switch (behaviour-neutral)

**Files:**
- Modify: `common/ai_belief/parts_geometry.h` (next to `beam_parts`, ~line 533)
- Modify: `countable_concept/src/countable_belief.h` (next to `solid_parts()`, ~line 1015) and `countable_concept/src/countable_belief.cpp` (next to `beam_parts`, ~line 1749)
- Modify: `countable_concept/src/countable_tracker_cycle.h:61-97` (`shape_envelope`, `track_view`)
- Modify callers: `countable_concept/src/countable_tracker_replay.h:484-487`, `countable_concept/src/specificworker_lifecycle.cpp:395`, `countable_concept/tests/instability_precision_test.cpp:138,233`
- Create: `countable_concept/tests/shape_envelope_test.cpp`, `countable_concept/tests/data/chair_example_1.csv` (copy of `/tmp/census/tourEQ/chair_example_1.csv`)
- Modify: `countable_concept/tests/CMakeLists.txt` (register `shape_envelope_test` like `parts_geometry_test`, lines 83-88, passing the manifest dir and the data dir)

**Interfaces:**
- Produces: `template <class Span> std::vector<rc::ai::beam::BeamPart> rc::ai::parts::envelope_parts(double cx, double cy, double H, double w, double h, double yaw, const Table& T, const Span& span)` — `envelope_beam_part(...)`, then `panel_beam_part(...)` when `T.has_panel()`.
- Produces: `std::vector<rc::ai::beam::BeamPart> CountableBelief::envelope_parts() const` (the state through the above, with `parts_table()` and `params_.span()`).
- Produces: `template <class Belief> rc::assoc::ShapeEnvelope shape_envelope(const Belief& b, const Eigen::Matrix2f& cov, bool envelope)` — parts from `envelope_parts()` when `envelope`, else `solid_parts()`; variances unchanged. No default argument.
- Produces: `template <class Inst> rc::TrackView track_view(std::uint64_t id, const Inst& inst, bool shape_envelope_bbox)`. No default argument.
- In this task every production caller passes `false` (Task 2 wires the switch).

- [ ] **Step 1: Write the failing tests** in `shape_envelope_test.cpp` (`main(argc, argv)`: argv[1] = manifest dir, argv[2] = data dir; build class beliefs the way `parts_geometry_test.cpp:86-170` does; parse the fixture with `std::from_chars`; call `std::setlocale(LC_ALL, "")` first):
  - `U2_parts_reject`: fixture's six `part` rows as `ShapeEnvelope::parts`, `var_side = 0.01182573f`, `var_top = 0.00402330f`, `var_bot = 0.0f`, var_edge = `rc::kZedYoloBoundaryStdM²`, world_fraction 1 ⇒ `|st.t − 174.87| < 0.5` and `st.t > rc::assoc::joint_gate(9.0, st.k)`.
  - `U2_envelope_accepts`: one part = the box spanning the six parts in their common yaw (local min/max of the corners; z 0 … max z_hi) ⇒ `st.t < joint_gate(9.0, st.k)` and `|st.t − 10.60| < 0.3`.
  - `U3_convention_yaw90`: chair belief, state (cx 1, cy 2, H 0.9, w 0.6, h 0.4, yaw π/2); `envelope_parts()[0]` ⇒ `c ≈ (1, 2, 0.45)`, `half ≈ (0.3, 0.2, 0.45)`; `rc::assoc::detail::outside` on the converted ShapePart: point (1.19, 2) ⇒ 0, point (1, 2.25) ⇒ 0, point (1.25, 2) ⇒ 0.05 ± 1e-4.
  - `U4_box_classes_identical`: for bed (with its back panel), nightstand, refrigerator, and hood (hanging), `shape_envelope(b, cov, true).parts == shape_envelope(b, cov, false).parts` field by field (exact float equality); the hood's single part has `z_lo == span.z0(H)` > 0.
  - `U5_parts_inside`: for chair, toilet and table beliefs at their class prior means, every `solid_parts()` box's corners lie inside `envelope_parts()[0]` within 1 mm. Print each class's largest overhang. A failure is REPORTED (spec §8: keep the state's box), not fixed by growing the box.
- [ ] **Step 2: Build and run; verify they fail** (`envelope_parts` undefined ⇒ compile error).
- [ ] **Step 3: Implement** `envelope_parts` (both), `shape_envelope(…, bool)`, `track_view(…, bool)`; update the callers listed above to pass `false` (instability_precision_test: keep its current behaviour, i.e. `false`).
- [ ] **Step 4: Run** `shape_envelope_test`, `instability_precision_test`, `parts_geometry_test`, `tracker_replay_test`, `existence_tape_test`. Expected: all PASS (U5 may print an overhang; see Step 1).
- [ ] **Step 5: Commit** (`feat(tracker): envelope_parts + shape_envelope switch (off everywhere; behaviour-neutral)`).

### Task 2: The tape-recorded switch, the agent default, the replay override

**Files:**
- Modify: `countable_concept/src/countable_tracker_core.h:57-62` (`CoreParams`: `bool shape_envelope_bbox = false;` after `shape_edge_var`, with a comment citing the spec)
- Modify: `countable_concept/src/countable_tracker_tape.h:182` (`v("shape_envelope_bbox", x.shape_envelope_bbox);` — absent ⇒ off)
- Modify: `countable_concept/src/specificworker_lifecycle.cpp:207-208` (`p.shape_envelope_bbox = true;` with the spec cite) and `:395` (`trk::track_view(id, inst, w.core_params_.shape_envelope_bbox)`)
- Modify: `countable_concept/src/countable_tracker_replay.h:484-487` (pass `p.shape_envelope_bbox` to both `track_view` and `shape_envelope`)
- Modify: `countable_concept/tools/replay/tracker_replay.cpp` (`--shape-envelope-bbox on|off`: overrides the tape's recorded value before the replay runs; print `shape_envelope_bbox: recorded <x>, replayed <y>` in the header)
- Modify: `countable_concept/tests/instability_precision_test.cpp` (cases (2) and (3) run with the switch on as well)
- Modify: the CoreParams round-trip assertions in `countable_concept/tests/tracker_replay_test.cpp` (where `shape_gate` is set, line 86)

**Interfaces:**
- Consumes: Task 1's `shape_envelope(b, cov, bool)`, `track_view(id, inst, bool)`.
- Produces: `CoreParams::shape_envelope_bbox` (bool, tape key `shape_envelope_bbox`); `tracker_replay --shape-envelope-bbox on|off`.

- [ ] **Step 1: Write the failing tests:**
  - tracker_replay_test: a ParamsEv with `shape_envelope_bbox = true` round-trips through the tape writer/reader; a tape params blob without the key reads back `false`.
  - instability_precision_test U1: `(2) tray` and `(3) floor-spanning mask` are NOT associated with `shape_envelope(…, true)` (print `envelope` next to the existing BASE/GF2 lines).
- [ ] **Step 2: Run; verify the round-trip test fails** (unknown field).
- [ ] **Step 3: Implement** the field, the tape key, the agent default, the replay pass-through and the CLI override.
- [ ] **Step 4: Run** the tests of Step 1, then the full suite `/usr/bin/ctest -j16` in `countable_concept/tests/build`. Expected: only the known failing entries fail. Build the agent binary (`countable_concept` build dir) with the capped `-j8` build.
- [ ] **Step 5: Off-switch identity on real tapes.** For the 8 tourEQ tapes (`…/crossing/tourEQ_p1/replay/*_concept/tracker_*.bin`), run the new `tracker_replay` with no override and with `--shape-envelope-bbox off`; with `--existence-csv`, `--dets-csv` and `--gate-csv`. Expected: the three CSVs are byte-identical to the census outputs in `/tmp/census/tourEQ/` (built at 7afa0eab), and each log still ends `AGREES`. The census CSVs were written by binaries from 5f664588 to 7afa0eab: if one differs, first replay it with a binary built at this task's BASE; only a difference against BASE counts against this task. Record the `cmp` results in the report.
- [ ] **Step 6: Commit** (`feat(tracker): shape_envelope_bbox switch — tape-recorded, on in the agent, replay override`).

### Task 3: The on/off replay on four tours (rules R3–R7)

**Files:**
- Create: `tools/existence/envelope_ab.py`, `tools/existence/test_envelope_ab.py` (unittest, synthetic CSVs)
- Create: `docs/superpowers/results/2026-12-26-shape-envelope-ab.md` (+ the script's verbatim output as `.txt`)

**Interfaces:**
- Consumes: `tracker_replay --shape-envelope-bbox on|off --dets-csv --gate-csv` (Task 2); the gate CSV header `stamp_ms,cycle,det,track_id,assigned_live,assigned_replay,z_rejected,has_cov,predicted,e_raw_m,e_pred_m,m2_centre,m2_centre_raw,shape_applied,shape_t,shape_k,gate,S_xx,S_yy,cost,ok,gate_mahalanobis,world_fraction,n_pts,t_self,t_out,t_top,t_bot,x_out,x_top,x_bot,v_out,v_top,v_bot`; the dets CSV header `stamp_ms,cycle,det,label,x,y,assigned_id,cand_id,nearest_id,nearest_m,n_nodes`; the replay log's `born id=` / `merge` lines and `shape_centre_only` count.
- Produces: `envelope_ab.py OFF_DIR ON_DIR --tours EN EO EP EQ --gt-run CROSSING_DIR --out OUT` writing one table per rule.

- [ ] **Step 1: Write the failing unittest** on two tiny synthetic OFF/ON directories: R3 median shape_t of has_cov pairs with e_raw_m ≤ 0.5; R4 assigned has_cov counts per class; R5 count of `assigned_replay = 1` pairs with e_raw_m > 0.5; R6 births per class from the logs; R7 phantoms (a birth farther than GT half-diagonal + 0.5 m from every GT object of its class — `tour_stability_score.py`'s convention, world frame via the room fit) and false merges (a merge whose two nodes map to different GT objects). All ids as `str`.
- [ ] **Step 2: Run it; verify it fails** (module missing).
- [ ] **Step 3: Implement** `envelope_ab.py`. GT and room fits: reuse the loaders `tour_stability_score.py` uses (`tools.bench.gt`, the room fit's `to_world`), passing paths as arguments. The room of a replay birth: the room id of the tracker CSV row at that cycle; if absent, the robot's room at that stamp from the run's track logs, as `tour_stability_score.py` does.
- [ ] **Step 4: Run the unittest; PASS.**
- [ ] **Step 5: Run the replays.** All tapes of EN/EO/EP/EQ, OFF and ON, in parallel (`xargs -P 16`, as `tools/existence/run_census.sh` does), into `/tmp/envelope_ab/{off,on}/<tour>/`. Then `envelope_ab.py`. One run, one scoring.
- [ ] **Step 6: Write the results note**: R3–R7 per class and tour, against the rules fixed in the spec §6; the hood reported (no change expected); `shape_centre_only` counts; the limits (existence not re-decided; the replay is centre-only). If R5 or R7 fails, state it as a regression: the B arm is NOT started; the note goes back to the owner.
- [ ] **Step 7: Commit** the script, its test, the note and its `.txt`.

### Task 4 (controller, not a subagent): LIKELIHOOD.md and the live tour

- [ ] **Step 1:** LIKELIHOOD.md §3.4 GAP 4 and §6 item 5: the envelope switch and the replay result, with the commit ids.
- [ ] **Step 2:** If R3–R7 pass: announce to the owner, then start the simulator and the fleet for one tour on the same route, with the class-rule fix (186d25c7) and this change (and, if approved and built by then, the focus selector's shadow log). Score with `tour_stability_score.py` and the census; report births per real object, false removals, phantoms, false merges and median node life against EO/EQ, by numeric id. Reported, not gated.
