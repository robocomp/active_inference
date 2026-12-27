# Ask When Unsure, Step 1: Uncertainty From History - Implementation Plan

> **For agentic workers:** use superpowers:executing-plans (small, one file at a time).

**Goal:** the sofa agent logs, for each object it holds, how unsure its history says it should be. No questions, no change to any belief.

**Architecture:** a pure header holds the per-object history; the tracker cycle feeds it; the track log writes it. The same header runs
offline on A1's recordings, which is the acceptance test.

**Spec:** docs/superpowers/specs/2026-12-27-ask-when-unsure-design.md, design 1 and test 1.

## Global Constraints

- The belief, births, merges and removals stay bit-for-bit as they are: the tracker replay of A1 must still say what it said before.
- No thresholds in the header. It reports quantities; ranking and asking belong to step 4.
- Independent evidence is counted once per STANDPOINT, never per frame. Same definition of standpoint as the engine (countable_viewpoint.h).
- No new graph attributes. No runtime_checked access. and/or/not, C++23.

## Review Focus

- Robot parked in front of an object for minutes: repeated births from one standpoint count once.
- The object really moved (`p_moved` high): wandering restarts, it is not instability.
- Two merges in a row (A into B, B into C): C inherits B's history.
- An object seen in one look only: reports "nothing known", not "stable".
- Yaw near +-pi: wrapped differences.

### Task 1: `common/ask/belief_history.h`

**Produces**, namespace `rc::ask`:

    struct Sample { float w, d, h, x, y, yaw; float sd_w, sd_d, sd_h, sd_x, sd_y, sd_yaw; };
    class BeliefHistory {
      void look(int standpoint, const Sample&);     // one measured update
      void merged_birth(int standpoint);            // a newborn merged into this object
      void absorb(const BeliefHistory& dropped);    // the dropped object's history, at a merge
      void moved();                                 // restart the wandering terms; counts are kept
      int   standpoints() const;
      int   unexplained() const;                    // standpoints with at least one merged birth
      std::array<float, 6> wander_sd() const;       // sd over standpoints of the per-standpoint means; NaN below 2 standpoints
      float unexplained_rate() const;               // mean of Beta(1 + unexplained, 1 + standpoints - unexplained)
    };

- [ ] Test first (`countable_concept/tests/belief_history_test.cpp`), one check per Review Focus line, plus: 40 merged births from one standpoint
      give `unexplained() == 1`; widths 1.0 and 1.6 from two standpoints give `wander_sd()[0]` = 0.3 (population sd).
- [ ] Run it (fails), implement, run it (passes), commit.

### Task 2: feed and log it

**Modify:** `countable_instance.h` (one `rc::ask::BeliefHistory history;`), `specificworker_lifecycle.cpp` (merge retire: `keep.history.absorb(drop.history)`,
then `merged_birth` when the dropped object was born after the kept one), `specificworker.cpp` (the track-log row).
**Modify:** `common/track_log/track_log.h`: columns appended at the END: `n_standpoints,n_unexplained,wander_w,wander_d,wander_h,wander_x,wander_y,wander_yaw`.

- [ ] Every reader of track_log.csv uses column names (check; fix any that count columns).
- [ ] The A1 sofa tracker tape replays with the same births, merges and removals as before the change.
- [ ] All countable tests pass; commit.

### Task 3: acceptance on A1

- [ ] `tools/ask/rank_history.py RUN_DIR`: runs on the replayed sofa, chair, table, toilet, bed, nightstand, refrigerator and hood tapes.
- [ ] Pass: by `unexplained_rate`, ARMCHAIR_0 and SOFA_0 rank above every object with one birth per room. By wandering relative to sigma,
      the wandering TABLE_ROUND node of room_1 ranks in the top three. Report all objects, including any that contradict this.
