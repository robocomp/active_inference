# Ask When Unsure, Step 2: Answers Enter the Belief - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:executing-plans (recommended here) or superpowers:subagent-driven-development.
> Steps use checkbox (`- [ ]`) syntax.

**Goal:** a person's answer about one object (its class, existence, size or pose) enters the sofa agent's belief once, stays, and is
questioned again only when several views contradict it. Tested by replay with scripted answers; nothing is asked live.

**Architecture:** a pure header (`common/ask/answers.h`) holds an object's answers and the evidence against each. The belief gets one new
operation, "replace the marginal of one DOF", plus held DOFs through the engine's existing considered-DOF (Schmidt-Kalman) update. The class
factor and the existence step read the answer where there is one. The tracker replay takes a script of answers.

**Tech stack:** C++23, Eigen, the countable engine, the existing CTest suite, Python 3 for the score.

**Spec:** docs/superpowers/specs/2026-12-27-ask-when-unsure-design.md, design 4 and 5, test 2.

## Decisions this plan makes (the owner can veto each)

1. **What the answer meets: a mixture, not the belief's sigma.** The belief is often confident and wrong (armchair 1.90 m, sigma 0.065). A plain
   Gaussian product would leave part of that error in. The value held before the answer is right with probability `1 - u` and otherwise says
   nothing, leaving the class prior; `u` is the object's own unexplained rate from step 1. The stated value is weighed against both.
2. **The other DOFs follow.** Replacing the width's marginal keeps p(centre | width), so the side that was seen stays where it was seen.
3. **Class and existence restart from their prior.** L = prior log-odds +- the answer's nats. The frames counted before the answer are what the
   question doubted, so they are not added on top.
4. **Evidence against an answer, per view.** With `bf` = the view's Bayes factor "the value is not what is held" against "it is":

       delta = log( u + (1 - u) / bf )        so one misleading view costs at most -log(u) nats

   With 4.6 nats of trust: u = 0.40 (sofa_1) needs at least 6 fully contradicting views, u = 0.25 (sofa_2) at least 4. No constant is added.
   The answer is **contested** when its log-odds fall below 0. A contested answer is still held: contesting it means "ask again", never "undo".
5. **The same answer given twice** means those views were misleading: they are counted in `u`, so the next question comes later.
6. **A denied object leaves a denial at its place.** Otherwise "it is not a sofa" deletes the object and the next mask gives birth to it again.
7. **No new graph attributes and no cortex reinstall:** `report_predicate` and `report_target` are strings and carry the new claims.

## Global Constraints

- With no answers, every A1 tape replays byte for byte as it does now, and the published belief is unchanged.
- "A confirmed parameter does not decay and is not re-estimated frame by frame." "Masks do not move a confirmed value."
- Evidence is counted once per VIEW (novelty 1 - rho_cam), never per frame.
- Developer trust Beta(99, 1), its own family of reports; Beta(4, 1) of ordinary reports unchanged.
- No thresholds beyond the decision at probability 1/2. No fitted bounds. The masks' likelihood is not changed.
- C++23, and/or/not; `std::from_chars` to parse; files written in the classic locale; no runtime_checked access; ids are never floats.
- Box beliefs on the persistent path only. A cylinder or legacy belief refuses a size or pose answer, and says so in the log.
- Builds -j8 under the lock and the memory cap; no build while a live run is on.

## Review Focus

- The belief is re-seeded from its prior ("DEGENERATE joint P", 3 times on A1's sofa tape): the answers must survive.
- A quarter turn relabels w and d: a confirmed width must follow its side of the box.
- The confirmed object is the one DROPPED in a merge, and the survivor has not had its first update (which would overwrite it).
- The robot stands still for minutes in front of a contradiction: the evidence does not grow.
- The object is really moved after "the drawing is right": the pose is released, the size and class stay.

## Tasks

### Task 1: the claims

**Files:** modify `common/reported/reported.h`, `ltom_agent/src/human.cpp` (`family_reliability`), `ltom_agent/src/report_publisher.cpp`,
`language_agent/src/human_claim.h` (its switches). Tests: `ltom_agent/tests/test_human.cpp`, `ltom_agent/tests/test_report_publisher.cpp`.

**Produces**, in `rc::reported`:
- `Predicate` gains `is_a, is_not, exists, not_there, size, pose_ok, pose_off`; `Family` gains `confirmation`.
- `Reliability prior_reliability(Family)`: {99, 1} for `confirmation`, else {4, 1}. `reliability(outcomes, Family f = Family::object)`.
- `struct SizeClaim { std::string object; char dof; double value_m, rounding_m; }` (`dof` is w, d or h), with
  `std::string encode_size(const SizeClaim&)` and `std::optional<SizeClaim> decode_size(std::string_view target)`.
  On the wire: `size|sofa_1#w#0.9#0.05`. The class claims: `is_a|sofa_1#sofa`.

- [ ] Failing tests: each new predicate round-trips; `decode_size` refuses a missing field, an unknown dof, a non-positive or non-finite number
      and `0,9`, also under `setlocale(LC_ALL, "es_ES.UTF-8")`; an unscored confirmation is worth log(99) = 4.595 nats; a door report still
      log(4) = 1.386.
- [ ] Failing test: a confirmation is published by LTOM and is NOT scored by the "gone" / "moved" outcome code.
- [ ] Implement, run both agents' suites, commit.

### Task 2: `common/ask/answers.h`

**Produces**, in `rc::ask` (pure, header-only):

    enum class Asked { existence, cls, w, d, h, pose };
    struct Answer { bool yes = true; double value = 0, var = 0; double nats = 0;   // as given
                    double log_odds = 0; double misled = 0; };                     // now; contradicting views
    class Answers {
        void   give(Asked, Answer, const BeliefHistory&);
        void   look(Asked, double novelty, double log_bf_against);                 // the current view stays open, as in BeliefHistory
        bool   has(Asked) const;  const Answer* get(Asked) const;
        bool   contested(Asked) const;                                             // log_odds < 0
        void   release(Asked);  void relabel_quarter_turn();  void absorb(const Answers&);
    };
    struct Scalar { double mean, var; };
    Scalar answered_marginal(Scalar held, Scalar prior, double u, Scalar said);    // decision 1, moment-matched

- [ ] Failing test `countable_concept/tests/answers_test.cpp`:
  - `answered_marginal({1.90, 0.065^2}, {1.95, 0.35^2}, 0.4, {1.05, 0.05^2/12})` is within 0.005 m of 1.05; with `said` = 1.90 it stays there;
  - u = 0.4, nats 4.595, `log_bf_against` = 50 per new view: contested on view 6, not on view 5; with u = 0.25 on view 4, not on 3;
  - 1000 looks of novelty 0 count as one view;
  - the same answer given again raises the number of views needed; a different answer does not count the old views as misleading;
  - `relabel_quarter_turn()` swaps w and d; `absorb` keeps the newer answer of each kind.
- [ ] Implement, run, commit.

### Task 3: the belief holds an answered DOF

**Files:** modify `common/ai_belief/persistent_engine.h`, `countable_concept/src/countable_belief.{h,cpp}`.
Tests: `common/ai_belief/tests/engine_considered_dofs_test.cpp`, new `countable_concept/tests/answered_belief_test.cpp`.

**Consumes:** `answered_marginal`. **Produces:**
- Engine: `void set_marginal(M& m, int i, double mean, double var)`. With g = P.col(i) / P(i,i) on the joint x = (theta, b):
  `x += (mean - x_i) g`, `P += (var - P(i,i)) g g^T`. This is decision 2, and P stays PSD for any var > 0.
- Engine: a held DOF takes no process noise in `predict` (it does not decay), and `double last_against(int i) const`: the log Bayes factor
  that DOF i is not at its held value, `detail::jump_evidence` on the update's data factor with the class prior's variance on i alone.
- `CountableBelief`: `bool confirm(int dof, double mean, double var)`, `void release(int dof)`, `bool confirmed(int dof) const`.
  `considered_dofs()` includes them. The values are stored: re-applied after a re-seed and after a first update, and swapped (3 with 4) in
  `relabel_labels` and `apply_mode_rotation`.

- [ ] Failing tests: `set_marginal` gives exactly the asked mean and variance, leaves the conditional of the other DOFs unchanged (1e-9) and
      the smallest eigenvalue of P >= 0; a box seen on one side keeps that side within 1 mm when its width goes from 1.90 to 1.05.
- [ ] Failing tests: after `confirm(w)`, 500 updates and 500 predicts leave w and its variance unchanged while cx still updates; the same
      through a forced re-seed, a first update after the confirm, and a quarter turn (then it is d that is held).
- [ ] Failing test: with no confirmed DOF, 200 updates are bit-identical to the engine before the change (the existing golden tests).
- [ ] Implement, run both suites, commit.

### Task 4: class, existence, pose and place in the agent

**Files:** modify `countable_instance.h` (`rc::ask::Answers answers;`), `countable_class_evidence.h`, `countable_existence_step.h`,
`countable_existence.cpp`, `countable_tracker_cycle.h`, `specificworker_lifecycle.cpp`, `specificworker.cpp`.
Create: `countable_concept/src/countable_answers.h`. Tests: new `answers_wiring_test.cpp`, plus `class_factor_test.cpp`, `existence_model_test.cpp`.

**Produces**, in `rc::countable`:
- `template <class Inst> bool apply_answer(Inst&, const rc::reported::Report&, double nats, const ClassShapePrior&)`: the ONE place where a
  claim becomes a change of the belief. Agent and replay both call it. False = refused, with a log line.
- Class: with an answer, L_cls = logit(pi) +- nats and Lambda only feeds `answers.look`, as its change since the view began. The exclusion by
  siblings still applies. "is_not" gives 1.39 - 4.6 < 0, so the existing `class_keep` retires it.
- Existence: `NodeState` gains `const rc::ask::Answer* answer`; an answered node's occupancy is held and the look's log ratio feeds `look`.
- Pose: `pose_ok` confirms cx, cy, yaw. `pose_off` keeps the means and widens the three marginals to the birth prior. When
  `last_jump_p() > 1/2` the pose is released and `history.moved()` is called, which had no caller.
- `struct Denial { rc::MergeTrack where; }`, kept by the worker per room, and an optional hook `h.denied(det)` in `run_cycle`: a birth request
  that is more probably the denied object than another one (`p_one_seed > 1/2`) is not born. A denial ends when the room is left for good.
- Merge: the survivor absorbs the answers and has them applied, whichever of the two is kept.

- [ ] Failing tests, one per bullet, plus: a denied place gives no birth over 200 cycles of the same mask, while a second object 2 m away is
      born; an occupancy confirmed at 4.6 is still 4.6 after 50 misses from one view.
- [ ] Implement; run the full countable suite (the 5 recorded known failures and no others); build the agent, hood, cabinet; commit.

### Task 5: the replay takes a script

**Files:** modify `countable_replay.h` (`Stepper`: a mutable access to the belief between events), `countable_tracker_replay.h`,
`tools/replay/tracker_replay.cpp`; create `tools/ask/answers_score.py`. Test: `tracker_replay_test.cpp`.

**Produces:** `tracker_replay --answers FILE [--answers-csv OUT]`. One claim per line: `<node_id> <claim>`. The answer is given at the first
cycle where that node has one unexplained view, a rule fixed here so that no moment is picked by hand. The CSV has, per cycle and answered
object: held value, log-odds, contested, views, births decided within its footprint.

**Limits, to be stated with the results:** the instance list and the masks each object received are the tape's. An object the live run deleted
cannot be continued, and a birth that the answer prevents still appears in the list until the live run merged it. Births are therefore counted
as the REPLAY'S OWN decisions.

- [ ] Failing test: a scripted width on a synthetic tape is held to the end; an unknown node id is an error (exit 2), not silence.
- [ ] Implement. Without `--answers`, the 8 A1 tapes give the same CSVs, byte for byte, as da494423. Commit.

### Task 6: acceptance on A1's sofa tape

One run of each script, and all results reported. Sizes are the simulator's, given with a 5 cm rounding.

| Script | Object | Answers | Pass |
|---|---|---|---|
| R1 right | SOFA_0 (sofa_2) | is a sofa, 1.85 x 1.05 | 0 births on it afterwards; size held; class never below 1/2 |
| R2 right | ARMCHAIR_0 (sofa_1, sofa_43) | 1.05 x 1.00 | 0 births on it afterwards; size held |
| W wrong | SOFA_0 (sofa_2) | 1.00 wide | held, then contested after seeing it from several views, not from one |
| N no | ARMCHAIR_0 (sofa_1) | is not a sofa | removed; 0 births at that place afterwards |

Also reported, without a pass mark: how often R1 and R2, which are RIGHT, become contested (needless repeat questions), and the centre's
error before and after.

- [ ] Run the four, write the results here, commit. A failed row is reported as failed: no retuning on this tape.
- [ ] One line in LIKELIHOOD.md: what an answer changes, and that the likelihood itself does not.

### Results (2026-12-27, one run of each script, no retuning; births RECOUNTED after the final review)

Without answers the 8 A1 tapes replay byte for byte as at da494423. Each answer was given at the node's first unexplained view.

The first version of this section counted births inside the BELIEVED box, which misses those around a misplaced box, and compared them with the
live run. The review found it. Below, the same saved replays (nothing was run again) with births counted on the nearest REAL object, in the same
visit to the room, against the replay of the same tape without answers.

- **R1: meets its criteria but shows no gain.** sofa_2: 0 births afterwards, and also 0 without the answer. 1.85 x 1.05 held; never contested;
  centre error 0.13 -> 0.11 m. "Class never below 1/2" is true by construction: an answered class is held.
- **R2 FAIL (both objects).** sofa_1: 4 births afterwards against 38 without the answer, size held, centre error 0.38 -> 0.29 m.
  sofa_43: 12 against 15, size held, centre error 0.25 -> 0.31 m. The 12 are one burst, cycles 3499-3557, from ONE standpoint right after the
  answer: the size was confirmed, the wrong place was not. None in the 1660 cycles and about 6 views after it.
- **W FAIL.** sofa_2 "1.00 wide": held, never contested. That only 0.5 view follows the answer is NOT the main reason: the views that did follow
  did not argue against it more than against the right width (lowest log-odds 3.29 against 3.57 in R1; 9 and 8 rows of 373 below the start), while the
  tracker found 3 births on the sofa unexplained. On this tape the size evidence does not tell a wrong width from a right one.
- **N FAIL.** sofa_1 "not a sofa": removed at once; 5 births at the armchair afterwards against 38 without the answer. In the next visit to the
  room 17 against 17: a denial is keyed by the room's node, which is a new one at each entry.
- Needless repeat questions in R1 and R2: 0. Lowest log-odds of a right answer: 1.03 (sofa_43's width, after 6 views).

(A birth the replay decides does not enter the tape's instance list, so one unexplained mask can be counted several times.)

**Fixed after the review** (no effect on the four rows, whose scripts hold no pose or existence answer): a confirmed pose now has a ledger per
view like the sizes, and is given up when it is probably no longer true (before, the engine's one-frame-outlier explanation absorbed every
sign of a move); existence evidence counts one word per view cell, so swaying between two cells adds nothing.

**Open, for the design of step 4, before a person is connected:**
1. The evidence against a stated SIZE must tell wrong from right on real frames (compare the update's fit at the stated size with a fit where the size is free).
2. When the held size is judged wrong, the place that came from the same bad fit should lose its confidence too. This changes decision 2 (approved).
3. A denial needs evidence that can end it, a later "yes" must remove it, and it must be keyed by the remembered room, not by the node.

A limit found on the way: a WRONG width near what the belief already held is not argued against when the belief sits in a wrong local fit
(synthetic: 1.90 stated, masks of 1.05, log BF 0.0).

## Left for later steps

Step 3: the armchair agent. Step 4: reading `ltom_report_*` in the agent, scoring the confirmations, choosing the question, and the chat.
Step 5: keeping the answers and the denials across a restart.
