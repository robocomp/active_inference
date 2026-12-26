# One Question for "Same Object" — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the duplicate-birth loop: an unassigned detection the merge model calls "the same object" goes to that node (A), and the node's predicted covariance is scaled by the Student-t posterior from the detection's surprise (B), ν learned per class.

**Architecture:** A is an optional hook in `InstanceTracker::update` (common, empty ⇒ bit for bit) that countable fills with `rc::one_or_two(node, seed(det), look \ det)`. B is a per-update `prior_scale` on the engine's predicted θ covariance (default 1 ⇒ bit for bit), computed by countable from the gate's joint statistic and a per-agent ν estimator. One switch, `Tracker.OneQuestion`, turns both on; on for bed, chair, hood, nightstand, refrigerator, table, toilet; off for sofa (owner 12-26, option 1, until retina top-3).

**Tech Stack:** C++23, Eigen, CMake/ctest; Python 3 (pandas) for the replay report.

**Spec:** `docs/superpowers/specs/2026-12-26-one-question-same-object-design.md` (approved 12-26; §5.0 go check f244db04).

**CLOSURE RULE (owner 12-26):** this plan is the whole line. After Task 6 (offline replay) and Task 7 (one live tour) the results are reported and the line is closed. No new variants, no extra pre-checks; leftovers go to existing items (sofa → retina top-3).

**LINE CLOSED 12-26: Task 7 done, see results/2026-12-26-one-question-live.md (A on in six agents, toilet and sofa off; B not built).**

**STATUS 12-26 (pre-flight): Tasks 1, 4, 5 (B) are ON HOLD, not built** — see results/2026-12-26-one-question-go-check.md, "B".
Tasks 2, 3, 6 (A) proceed. Task 7 waits for the owner. References to B in Tasks 3, 6, 7 do not apply while it is held.

## Global Constraints

- C++23; `and`/`or`/`not`; no `runtime_checked_*`; no `Qt::DirectConnection`; parse with `std::from_chars`; data files written through `imbue(std::locale::classic())`.
- Builds: check `pgrep -a cc1plus`; `flock /tmp/cc_build.lock systemd-run --user --scope --quiet --collect -p MemoryHigh=40G -p MemoryMax=44G make -j8 …`; ctest as `/usr/bin/ctest -j16`. No `-march=native`, no `-DEIGEN_MAX_ALIGN_BYTES=0`.
- Defaults reproduce today exactly: `one_object` empty, `prior_scale = 1`, `Tracker.OneQuestion = false` (absent in an old tape ⇒ false; absent `prior_scale` in an old dump ⇒ 1). Existing tests pass unchanged.
- No new thresholds. The only decision level is P(one) > ½ (MAP, spec §4.1). The ν search upper end is a numerical bound, flagged `⚑ numeric` in the code.
- Schemas append columns/fields; never reorder.
- Commits on feat/view-information with a pathspec; message ends `Co-Authored-By: Claude Code <noreply@anthropic.com>`.

## Review Focus

1. A track with `has_cov = false` (seed, not yet fitted) — A may still pick it (merge_track's seed branch); B must not scale (no T) and must not feed ν. Test in Task 2 and Task 5.
2. A detection the z-gate rejects for every track — A must skip those tracks (never assign across tiers). Test in Task 2.
3. Several detections assigned to one node in one cycle — one scale from ΣT/Σk on the first update only. Test in Task 5.
4. ν before any data, and data whose tail is Gaussian — `nu()` returns +∞ and `t_scale` returns exactly 1. Test in Task 1.
5. The `one_object` closure captures the cycle's hooks — it must be cleared after `update` so no stale reference survives the cycle. Test in Task 3.

---

### Task 1: ν estimator and the t scale (common/ai_belief/belief_tails.h)

**Files:**
- Create: `common/ai_belief/belief_tails.h`
- Test: `common/ai_belief/tests/belief_tails_test.cpp` (+ `add_executable`/`add_test` in `common/ai_belief/tests/CMakeLists.txt`, same pattern as `sensor_var_test`)

**Interfaces:**
- Produces (namespace `rc::ai::tails`):
  - `double t_scale(double nu, double T, double k)` → `(ν + T)/(ν + k)`; `nu == +∞` ⇒ exactly `1.0`; non-finite T or k ≤ 0 ⇒ `1.0`.
  - `class TailWeight { public: void observe(double T, double k); double nu() const; std::size_t n() const; };`

Model (spec §4.2): under the t belief, T/k ~ F(k, ν). `nu()` is the MAP of ν over (2, ∞] of Σᵢ log f_F(Tᵢ/kᵢ; kᵢ, ν) − log ν (log-uniform prior), using every observation so far (no window). Log F density: `lgamma((k+ν)/2) − lgamma(k/2) − lgamma(ν/2) + (k/2)·log(k/ν) + (k/2 − 1)·log x − ((k+ν)/2)·log1p(k·x/ν)`. Search: golden-section on log ν over (log 2, log 1e6] (`⚑ numeric` upper end); if the maximum sits at the upper end, `nu()` = +∞. No observations ⇒ +∞. Re-solve lazily on `nu()` after new observations, warm-started at the previous value.

- [ ] **Step 1: Write the failing tests** (`belief_tails_test.cpp`, plain asserts, prints PASS/FAIL like the sibling tests):
  - `empty`: `TailWeight w; assert(std::isinf(w.nu())); assert(t_scale(w.nu(), 50, 3) == 1.0);`
  - `formula`: `assert(std::abs(t_scale(4, 132, 4) - 17.0) < 1e-12);`
  - `gaussian_stream`: 4000 draws T = χ²₃ (k = 3), fixed seed ⇒ `w.nu() > 50` or `isinf(w.nu())`.
  - `recovers_nu`: 4000 draws of T = k·F(k, ν=5) for k = 3, fixed seed ⇒ `3.5 < w.nu() < 7.5`.
  - `mixed_k`: draws alternating k = 2 and k = 5.5 (non-integer), true ν = 8 ⇒ `5 < w.nu() < 13`.
- [ ] **Step 2: Run** `make -j8 belief_tails_test && ./belief_tails_test` in `common/ai_belief/tests/build` — expect compile FAIL (header missing).
- [ ] **Step 3: Implement** `belief_tails.h` per the model above (header-only, `<cmath>`, `<vector>`, `<limits>`).
- [ ] **Step 4: Run** the test — expect all PASS.
- [ ] **Step 5: Commit** `feat(ai_belief): belief_tails — Student-t prior scale and per-class ν MAP (spec one-question §4.2)`.

### Task 2: A in the tracker (common/instance_tracker/instance_tracker.h)

**Files:**
- Modify: `common/instance_tracker/instance_tracker.h` (`TrackerParams`, `TrackerResult`, `update` between step 2 and step 3)
- Test: `countable_concept/tests/one_question_tracker_test.cpp` (CMake entry like `phantom_association_test`, lines 895–902)

**Interfaces:**
- Produces:
  - `TrackerParams::one_object` : `std::function<double(int det, const TrackView&, std::span<const DetectionView> dets)>` — empty ⇒ the step does not run.
  - `TrackerResult` per-detection vectors (size = dets): `std::vector<char> explained` (1 when A assigned or marked it), `std::vector<float> p_one` (A's chosen track's P(one); NaN otherwise), `std::vector<float> assign_T`, `std::vector<float> assign_k` (for every ASSIGNED detection, gate or A: T = `m2_centre` + `shape_t` when `shape_applied`, else `m2_centre`; k = 2 + `shape_k` when applied, else 2; NaN when unassigned or `has_cov` false).

Step behaviour (spec §4.1): for each detection with `assignment == -1`, over tracks whose `pair_gate` is not `z_rejected`, take the max `one_object(d, track, dets)` (NaN ignored). If > 0.5: when the track is not used or `multi_det_per_track` ⇒ assign, set `det_used`/`trk_used` as step 2 does; else mark explained only. Explained detections are skipped by step 4 entirely (no candidate match, no new candidate, no streak).

- [ ] **Step 1: Write the failing tests:**
  - `empty_hook_bit_for_bit`: a 3-track/4-det scene run with and without the step compiled in → identical `assignment`, `births`, `deaths` (run twice: hook empty both times; compare with a stored expectation computed from the same scene with `one_object` default).
  - `explains_rejected`: one track at (0,0) cov 0.03² I, one det at (0.55,0) with `shape_gate` off and `gate_mahalanobis = 1` so the gate rejects; hook returns 0.9 ⇒ `assignment[0] == 0`, `explained[0] == 1`, `p_one[0] ≈ 0.9`, no candidate after `birth_frames` repeated cycles, `deaths` empty.
  - `below_half_births`: same, hook returns 0.4 ⇒ unassigned, born after `birth_frames` cycles.
  - `z_rejected_skipped`: `z_gate_m = 0.3`, det z differs by 1 m, hook returns 0.99 ⇒ not assigned.
  - `used_track_marks_only`: `multi_det_per_track = false`, track already gate-assigned to det 0, det 1 hook 0.9 ⇒ `assignment[1] == -1`, `explained[1] == 1`, never born.
  - `assign_T_k`: a gate-assigned pair with shape off ⇒ `assign_T == m2_centre`, `assign_k == 2`; a `has_cov = false` track ⇒ NaN.
- [ ] **Step 2: Run** — expect compile FAIL (fields missing).
- [ ] **Step 3: Implement** in `instance_tracker.h`.
- [ ] **Step 4: Run** the new test and `/usr/bin/ctest -j16` in `countable_concept/tests/build` — all PASS (existing tests unchanged).
- [ ] **Step 5: Commit** `feat(tracker): explain-before-birth hook (one_object) + per-detection T/k (spec one-question §4.1)`.

### Task 3: A wired in countable (switch, seed, hooks, replay, logs, configs)

**Files:**
- Modify: `countable_concept/src/countable_tracker_core.h` (`CoreParams::one_question`), `countable_tracker_tape.h` (param `v("one_question", …)`, out `v("explained", …)`), `countable_config.h/.cpp` (`tracker_one_question` from `getb("Tracker.OneQuestion", false, …)`), `specificworker_lifecycle.cpp` (`p.one_question = cfg_.tracker_one_question;` near line 245; live `Hooks::p_one`; EXPLAIN log line), `countable_tracker_cycle.h` (helpers + closure in `run_cycle`), `countable_tracker_replay.h` (replay `Hooks::p_one`; gate-CSV `p_one_seed` uses the new helper), `countable_concept/tests/tracker_replay` main (flag `--one-question on|off`, as `--shape-envelope-bbox`)
- Modify configs: `[Tracker] OneQuestion = true` in bed, chair, hood, nightstand, refrigerator, table, toilet `etc/config.toml`; `OneQuestion = false  # owner 12-26: off until retina top-3 (armchair arrives as "sofa"; f244db04)` in sofa
- Test: extend `one_question_tracker_test.cpp`; `config_load_test` reads the key

**Interfaces:**
- Consumes: Task 2's `one_object`, `explained`, `p_one`.
- Produces (namespace `rc::countable::trk`, `countable_tracker_cycle.h`):
  - `rc::MergeTrack seed_merge_track(const rc::DetectionView& d, const rc::MergeModel& mm, const CoreParams& p)` — μ = d.xy; P = (d.xy_var ≥ 0 ? d.xy_var : R²)·I; w,h = mm.width_m, mm.depth_m; w_var = prior_footprint_std²; h_var = depth_std()²; yaw_var = +∞ (exactly f244db04's inline seed).
  - `double p_one_seed(const rc::MergeTrack& node, const rc::DetectionView& d, std::span<const Eigen::Vector2f> look, const rc::MergeModel& mm, const CoreParams& p)` = `rc::one_or_two(node, seed_merge_track(d, mm, p), look, mm).p_one`.
  - Hook contract (both hooks): `double p_one(const rc::TrackView& t, const rc::DetectionView& d, std::span<const Eigen::Vector2f> look, const rc::MergeModel& mm)` — looks up the instance by `t.id`, returns `p_one_seed(merge_track(inst, p), …)`, NaN if not found.
  - In `run_cycle`: when `p.one_question` and the hook exists (`if constexpr (requires …)`), build `tp = tracker_params(p, &scene)`, set `tp.one_object` to a closure that builds `look` = all dets' xy except `d` and `mm = merge_model(p, merge_room_area(in))`, then `set_params(tp)`; after `update`, set params again without the closure.
  - Live log, one line per explained detection: `"{agent}: [tracker] EXPLAIN det={} id={} P(one)={:.2f} T={:.1f} k={:.1f}\n"`.

- [ ] **Step 1: Write the failing tests:**
  - `p_one_seed_matches_diag`: fridge-like node (μ (0,0), P 0.03² I, w 0.75, h 0.70, small variances), det at (0.25, 0.04), look empty, fridge class model ⇒ value equals the f244db04 inline computation in the same test (copy of its seed construction) to 1e-9, and > 0.5.
  - `chairs_apart`: two chairs' nodes 0.6 m apart, σ 3 cm, chair class model, det at the second chair's centre scored against the first ⇒ < 0.5.
  - `closure_cleared`: after one `run_cycle` with a fake Hooks that implements `p_one`, `tracker.params().one_object` is empty.
  - `config_load_test`: a config with `OneQuestion = true` loads `tracker_one_question == true`; absent ⇒ false.
- [ ] **Step 2: Run** — expect compile FAIL.
- [ ] **Step 3: Implement** the files above.
- [ ] **Step 4: Run** `/usr/bin/ctest -j16` in `countable_concept/tests/build` — all PASS; `tracker_replay` without `--one-question` on a tourET tape agrees with live as before (same agreement lines as f244db04's run).
- [ ] **Step 5: Commit** `feat(countable): Tracker.OneQuestion — explain before birth (A) via one_or_two seed; on for 7 agents, off for sofa`.

### Task 4: B in the engine (`prior_scale`)

**Files:**
- Modify: `common/ai_belief/persistent_engine.h` — `FrameLatents::prior_scale` next to `q_scale` (line ~105); scaling in the update after `MatJd P_bar = P_;` (line ~1172), before `m.set_covariance(...)` (line ~1183), only in the non-first-update branch.
- Test: `common/ai_belief/tests/engine_prior_scale_test.cpp` (uses `toy_model.h`)

**Interfaces:**
- Produces: `float FrameLatents::prior_scale = 1.0f; // B: Student-t posterior scale on P̄'s θ block; 1 ⇒ bit for bit`. Scaling: `P_bar.topRows<N>() *= s; P_bar.leftCols<N>() *= s;` would scale the θθ block twice — implement as θθ block × s and θ-latent cross blocks × s (rows and columns once each).

- [ ] **Step 1: Write the failing tests:**
  - `scale_one_bit_for_bit`: same toy stream with `prior_scale` unset vs set to 1.0f ⇒ identical state and covariance (exact `==`).
  - `far_fit_recovers`: toy belief at 0.55 m from truth, σ 3 cm; 3 updates of correct data; with `prior_scale = rc::ai::tails::t_scale(5, T, k)` from each update's centre statistic ⇒ final error < 0.10 m; with 1 ⇒ final error > 0.30 m.
  - `consistent_stream`: data drawn from the belief's own model, scale from `t_scale(5, T, 2)` ⇒ mean of log s over 500 updates within ±0.1 of 0.
- [ ] **Step 2: Run** — expect compile FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the new test and `/usr/bin/ctest -j16` in `common/ai_belief/tests/build` — all PASS (existing engine tests unchanged).
- [ ] **Step 5: Commit** `feat(engine): FrameLatents::prior_scale — Student-t prior scale on P̄ θ block (spec one-question §4.2)`.

### Task 5: B wired in countable (ν per agent, scale per cycle, logs)

**Files:**
- Modify: `countable_concept/src/countable_belief.h` (`CountableFrame::prior_scale = 1.0f`), `countable_belief.cpp` (to-latents: `fl.prior_scale = f.prior_scale;` next to line 1707), `countable_replay.h` (`v("prior_scale", x.prior_scale); // absent ⇒ 1`, next to line 236), `countable_instance.h` (`float pending_T = 0, pending_k = 0;`), `specificworker_lifecycle.cpp` ASSOCIATE loop (~line 450: when `one_question` and `assign_T[d]` finite, add to the instance's `pending_T/pending_k`), `countable_fitter.h/.cpp` (one `rc::ai::tails::TailWeight tails_` per fitter = per agent/class; on the instance's FIRST ai2 update of a cycle with `pending_k > 0`: `frame.prior_scale = t_scale(tails_.nu(), pending_T, pending_k)`, then `tails_.observe(pending_T, pending_k)`, then zero both; later updates in the cycle keep 1; record `inst.dbg_prior_scale`), `specificworker.cpp` track-log row (append `prior_scale`, `nu_hat` after `p_moved`)
- Test: extend `countable_concept/tests/one_question_tracker_test.cpp` or a new `one_question_b_test.cpp`

**Interfaces:**
- Consumes: Task 1 `t_scale`, `TailWeight`; Task 2 `assign_T`, `assign_k`; Task 4 `FrameLatents::prior_scale`.
- The scale uses ν from data BEFORE this cycle's observation (predictive), as above.

- [ ] **Step 1: Write the failing tests:**
  - `old_dump_scale_one`: a replay dump record without `prior_scale` reads back 1.0f.
  - `one_scale_per_cycle`: two detections on one instance in a cycle (T 40, k 3 and T 20, k 3), ν fixed at 5 by a test hook ⇒ first update's `prior_scale == t_scale(5, 60, 6)`, second update's `== 1`.
  - `no_cov_no_scale`: a detection with NaN `assign_T` ⇒ `prior_scale == 1`, `tails_.n()` unchanged.
  - `switch_off`: `one_question = false` ⇒ every `prior_scale == 1`, `tails_.n() == 0`.
- [ ] **Step 2: Run** — expect FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Build all eight agents (`-j8`, one at a time under the lock) and run `/usr/bin/ctest -j16` in `countable_concept/tests/build`** — all PASS, including `replay_test` and `tracker_replay_test` unchanged.
- [ ] **Step 5: Commit** `feat(countable): B — per-class ν, one Student-t scale per cycle from ΣT/Σk; track log prior_scale, nu_hat`.

### Task 6: Offline replay with A on (spec §5.1) — one run, one report

**Files:**
- Create: `tools/existence/diag/one_question_replay.py` (reads the replay `.out` files and the gate CSVs; GT as `one_question_go.py`)
- Create: `docs/superpowers/results/2026-12-26-one-question-replay.md`

- [ ] **Step 1:** Run `tracker_replay … --one-question on --gate-csv …` on all 24 tapes (tourET/ES/ER × 8 agents, 12 in parallel, as f244db04). The sofa tapes run with it on too, for the record only (sofa stays off live).
- [ ] **Step 2:** Report per tour × agent: live births, replay births, live births merged within 1 s (MERGE line ≤ 1 s after BIRTH in the live log) and how many of those the replay did not birth; EXPLAIN count; explained detections whose GT differs from the node's GT (AG1). Pass (spec §5.1): the born-and-merged bursts (tourET fridge, armchair; tourES chair, sofa) not birthed in replay; 0 cross-object explains outside the sofa agent. Limit stated in the report: the replay steps beliefs as recorded, so B and relocation are not tested here.
- [ ] **Step 3:** Commit the script and the report. Whatever the numbers, go to Task 7 only with the owner's OK; if they fail, report them and stop (closure rule).

### Task 7: One live tour (spec §5.3, owner OK required)

- [ ] **Step 1:** With the owner's OK, run one tour on the tourET route with the rebuilt fleet (sofa with `OneQuestion = false`), recorded as `tourEU_p1` in the usual crossing directory.
- [ ] **Step 2:** Score once with `tour_stability_score.py` (S) and the focus accuracy (A), side by side against tourET_p1; add births, born-and-merged count, EXPLAIN count, fridge e_xy at its closest view, chair mis-association, and the `prior_scale`/`nu_hat` ranges per agent.
- [ ] **Step 3:** Write `docs/superpowers/results/2026-12-26-one-question-live.md`, commit, report to the owner, and close the line. Open leftovers go to existing items only.
