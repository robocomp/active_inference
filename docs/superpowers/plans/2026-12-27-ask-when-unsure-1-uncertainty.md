# Ask When Unsure, Step 1: Uncertainty From History - Implementation Plan

> **For agentic workers:** use superpowers:executing-plans (small, one file at a time).

**Goal:** the sofa agent logs, for each object it holds, how unsure its history says it should be. No questions, no change to any belief.

**Architecture:** a pure header holds the per-object history; the tracker cycle feeds it; the track log writes it. The same header runs
offline on A1's recordings, which is the acceptance test.

**Spec:** docs/superpowers/specs/2026-12-27-ask-when-unsure-design.md, design 1 and test 1.

## Global Constraints

- The belief, births, merges and removals stay bit-for-bit as they are: the tracker replay of A1 must still say what it said before.
- No thresholds in the header. It reports quantities; ranking and asking belong to step 4.
- Independent evidence is counted once per STANDPOINT, never per frame. The engine's own viewpoint correlation (rho_cam) says how new a look is.
- No new graph attributes. No runtime_checked access. and/or/not, C++23.

## Review Focus

- Robot parked in front of an object for minutes: repeated births from one standpoint count once.
- The object really moved (`p_moved` high): wandering restarts, it is not instability.
- Two merges in a row (A into B, B into C): C inherits B's history.
- An object seen in one look only: reports "nothing known", not "stable".
- Yaw near +-pi: wrapped differences.

### Task 1: `common/ask/belief_history.h`

**Produces**, namespace `rc::ask`, `class BeliefHistory`: `look(novelty, Estimate)`, `merged_birth()`, `moved()`, `absorb(other)`,
`views()`, `unexplained()`, `unexplained_rate()`, `wander_sd()`. The engine has no discrete standpoints: a look carries
`novelty = 1 - rho_cam` from the instance's own view anchor, so a view counts by how new it is and a parked robot adds nothing.

- [ ] Test first (`countable_concept/tests/belief_history_test.cpp`), one check per Review Focus line, plus: 40 merged births from one standpoint
      give `unexplained() == 1`; widths 1.0 and 1.6 from two standpoints give `wander_sd()[0]` = 0.3 (population sd).
- [ ] Run it (fails), implement, run it (passes), commit.

### Task 2: feed and log it

**Modify:** `countable_instance.h` (one `rc::ask::BeliefHistory history;`), `specificworker_lifecycle.cpp` (merge retire: `keep.history.absorb(drop.history)`,
then `merged_birth`: whichever of the two is kept, one object had been seen as two), `specificworker.cpp` (the track-log row).
**Modify:** `common/track_log/track_log.h`: columns appended at the END: `n_views,n_unexplained,wander_w,wander_d,wander_h,wander_x,wander_y,wander_yaw`.

- [ ] Every reader of track_log.csv uses column names (check; fix any that count columns).
- [ ] The A1 sofa tracker tape replays with the same births, merges and removals as before the change.
- [ ] All countable tests pass; commit.

### Task 3: acceptance on A1

- [ ] `tools/ask/rank_history.py RUN_DIR`: runs on the replayed sofa, chair, table, toilet, bed, nightstand, refrigerator and hood tapes.
- [ ] Pass: by `unexplained_rate`, ARMCHAIR_0 and SOFA_0 rank above every object with one birth per room. By wandering relative to sigma,
      the wandering TABLE_ROUND node of room_1 ranks in the top three. Report all objects, including any that contradict this.

## Results (2026-12-27, A1's eight tracker tapes)

- Behaviour unchanged: with the new code every tape replays to the same beliefs and the same merges, byte for byte (the new columns aside).
- Unexplained births: only three nodes have any, `sofa_1` (ARMCHAIR_0, rate 0.40), `sofa_2` (SOFA_0, 0.25) and `sofa_43` (ARMCHAIR_0, 0.18).
  No other object of the run has one. **The criterion as written FAILS for SOFA_0**: nodes seen from a single view sit at 0.32-0.33, the
  prior's own mean, above it. A high mean rate therefore means either "it does not explain what I see" or "I have hardly looked". The
  second is answered by looking, not by asking. Step 4 must ask on the evidence (unexplained views), not on the mean rate.
- `sofa_44` (SOFA_0, held at the end) and `sofa_61` (ARMCHAIR_0) have no unexplained birth: this signal alone would not question them.
- Wandering / sigma: the room_1 TABLE_ROUND node is first (11.3). PASS. Next is `table_68` (9.9; no ground-truth object).
- Not fed yet: `BeliefHistory::moved()` has no caller; an object that is really moved will read as wandering until step 2 calls it.
