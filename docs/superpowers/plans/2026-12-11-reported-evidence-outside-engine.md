# Reported Evidence, outside the engine — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The person tells the robot about the world and it is used as evidence. Examples: "door_2 is shut", "the chair
I left in the kitchen is gone", "the bottle moved". Each report is weighed by how reliable this person has been.

**Architecture:** One new claim kind, `observes`, goes through the existing card and confirm path. LTOM is the one
record keeper and answers every claim:
- It keeps the report in the HumanBook.
- It holds the speaker's reliability per family (doors, objects).
- It publishes one `ltom_report_<stamp>` node per open report on the working graph, carrying the log-likelihood ratio
  the report is worth.

The owner of each belief folds that ratio in:
- door_concept, for a door;
- LTOM itself, for a remembered object that is not in view.

Later perception scores the report, and the score updates the reliability. Live objects in view go through the shared
engine, so this plan does not touch them.

**Tech Stack:** C++23, Qt6, cortex DSR (type-attributed), `ltom_agent/tests` (CMake), `door_concept/tests` (CMake),
`language_agent/tests/run_tests.sh`.

**Spec:** `docs/superpowers/specs/2026-12-08-reported-evidence-design.md` §1, §2, §4 and §5.
- §3, the engine side (gone/moved/colour/is_a on live instances), is out of scope and waits until after 12-21.
- §6, class corrections, is out of scope. The owner ruled it design only.

## Global Constraints

- A report is "an observation with a likelihood, folded into the belief by its owner like any other evidence, never an
  overwrite" (spec, Why).
- No thresholds:
  - the report's weight is its log-likelihood ratio;
  - its relevance over time comes from the belief's own permanence or volatility model, never a fixed decay;
  - its score is the soft perceptual probability, never a yes/no cut.
- The rates' prior is generic (12-03 ruling): "priors generic, not tuned on graded objects".
- Birth is tracker-only. A report never creates a node (CONCEPT_AGENT_LIFECYCLE.md).
- Type-attributed DSR only. The new attributes need a cortex reinstall by the **owner**. They can share one reinstall
  with the motion plan's Task 0.
- `ltom_report_*` goes into LTOM's `[Owns]` and its stale sweep. door_concept writes only its own door nodes.
- No DSR signals. Readers poll on the main thread.
- Parse numbers with `from_chars`, and write files through the classic locale. Builds at `-j8`.
- Work in the worktree `active_inference.worktrees/reported-evidence` on branch `feat/reported-evidence`, off main.
  Commit per task. No merge or push without the owner.

**Deviations from the spec, argued here:**
1. **Spec §2 asks for two rates per predicate: P(say | true) and P(say | false).** Reports only ever show the robot what
   was said, never what was left unsaid, so the two rates cannot be told apart from outcomes. What can be learned is the
   report's precision, ρ = P(true | said), as a Beta per family. The ratio is LLR = logit(ρ̄) − logit(π₀), where π₀ is
   the belief's own prior for that state. The prior is Beta(4, 1) (★model constant, generic: a statement is right about
   4 times in 5, worth 5 statements), so ρ̄ = 0.8 and LLR = 1.39 nats against an even prior.
2. **Spec §4 says the owner of the belief answers the claim.** Two writers of `human_claim_answer` on `human_1` would
   race. LTOM answers every claim, and the belief's owner reads LTOM's `ltom_report_*` node instead of the claim.

## Review Focus

1. **The same report is said twice ("door_2 is shut … I told you, it's shut").** It must count once per stamp, and a
   repeat is a new report only after a new confirm. Test `report_folded_once_per_stamp` (Task 3).
2. **A door was reported shut an hour ago and has been seen open since.** Perception must win. The report's weight
   fades by the door's permanence, and the fresh measurement scores the report as wrong. Test
   `fresh_measurement_outweighs_old_report` (Task 3).
3. **A report about an object the robot can see now.** The chat must refuse plainly (its own eyes decide; the engine
   path comes later), never store it silently. Test `observes_live_object_refused` (Task 4).
4. **LTOM restarts with an open report.** The report must still be open, and it is published again after restart. Test
   `open_report_survives_save_load` (Task 1).
5. **A person who is always right gets a rising LLR. One who is always wrong gets a falling one, which can turn
   negative:** a report then counts against itself, which is correct for a contrary speaker. Test
   `reliability_learns_both_ways` (Task 1).

---

### Task 0: Cortex attributes (owner reinstalls)

**Files:**
- Modify: `cortex/.../dsr_attr_name.h`, after the `pref_*` block, with a comment block in the same style. These attrs
  sit on `ltom_report_<stamp>` metaconcepts, written by ltom_agent only, and on door nodes, written by door_concept.

- [ ] **Step 1:** Add the following lines.
  - `REGISTER_TYPE(report_predicate, std::string, false)  // door_open | door_shut | gone | moved`
  - `REGISTER_TYPE(report_target, std::string, false)  // a door's name | mem:<memory uid>`
  - `REGISTER_TYPE(report_llr, float, false)  // nats the report is worth for its predicate`
  - `REGISTER_TYPE(report_words, std::string, false)`
  - `REGISTER_TYPE(report_said_ms, std::uint64_t, false)`
  - `REGISTER_TYPE(report_outcome, float, false)  // P(the report was right) from later perception; absent = not yet scored`
  - `REGISTER_TYPE(door_report_stamp, std::uint64_t, false)  // door node: the report this outcome scores`
  - `REGISTER_TYPE(door_report_outcome, float, false)  // door node: P(reported state | perception only)`
- [ ] **Step 2:** Commit it to cortex `development`. Ask the owner to reinstall before Task 2.

### Task 1: The report model and the speaker's reliability (pure, in LTOM)

**Files:**
- Create: `common/reported/reported.h`. It is pure and stdlib only, and is shared by LTOM, door_concept and the chat.
- Modify:
  - `ltom_agent/src/human.h/.cpp`: `ClaimKind::observes`, with its name in the parse and name functions.
  - Add `struct ReportRecord { Report report; Said said; std::optional<float> outcome; std::uint64_t stamp; }` and
    `std::vector<ReportRecord> reports` to `Human`.
  - The `apply` case `observes`: decode, refuse unknown predicates, store, answer "recorded".
- Modify: `ltom_agent/src/repertory_io.cpp`: save and load reports, through the classic locale.
- Test: `common/reported/tests/test_reported.cpp` with a `run_tests.sh`; `ltom_agent/tests/test_human.cpp` and
  `test_repertory_io.cpp`.

**Interfaces (produces):**
- `enum class Predicate { door_open, door_shut, gone, moved };`
- `enum class Family { door, object };`
- `Family family_of(Predicate)`
- `struct Report { Predicate predicate; std::string target; };`
- `std::string encode_claim(const Report&)`, giving `"door_shut|door_2"` or `"gone|mem:41"`.
- `std::optional<Report> decode_claim(std::string_view)`
- `struct Reliability { double a = 4, b = 1; double mean() const; void score(double outcome); }`
  - `score` adds `outcome` to `a` and `1 − outcome` to `b`: a soft count.
- `double report_llr(const Reliability&, double prior_p = 0.5)`, which is `logit(mean) − logit(prior_p)`.
- `Reliability reliability(std::span<const ReportRecord>, Family)`: prior plus the scored outcomes. It is recomputed
  from the records, never stored as a bare number, in line with the HumanBook rule.

- [ ] **Step 1: Write the failing tests.**
  - `generic_prior_llr`: `report_llr({}) ≈ 1.386` (1e-3).
  - `reliability_learns_both_ways`: ten outcomes of 1 make the LLR rise above 2.3. Ten outcomes of 0 make it fall
    below 0.
  - `claim_round_trip`
  - `unknown_predicate_rejected`: decoding `"colour|mem:3"` gives nullopt.
  - `observes_recorded` (LTOM)
  - `open_report_survives_save_load` (under `setlocale(LC_ALL, "")`)
  - `outcome_survives_save_load`
- [ ] **Step 2:** Run `bash common/reported/tests/run_tests.sh` and the LTOM tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS, with the existing LTOM tests unchanged.
- [ ] **Step 5:** Commit `feat(ltom): observes reports and the speaker's reliability`.

### Task 2: LTOM publishes open reports; it folds those about remembered objects

**Files:**
- Create: `ltom_agent/src/report_publisher.h/.cpp`, modelled on `pref_publisher`.
  - It uses `kReportSpec{.name_prefix = "ltom_report_"}`.
  - It writes one metaconcept per report that is open or scored within the session, with the `report_*` attrs.
  - `report_llr` is recomputed from the current reliability on every sync.
- Modify:
  - `ltom_agent/etc/config.toml` `[Owns]`: add `"ltom_report_*"`.
  - `ltom_agent/src/specificworker.cpp`: sync after the claim is applied. Add the sweep in `sweep_stale_recalls`. Read
    each door node's `door_report_stamp`/`door_report_outcome` and score the matching report once.
  - `ltom_agent/src/repertory.h`: `Entry` gains `double report_logit = 0`.
  - `ltom_agent/src/recall_publisher.cpp:95`: publish `obj_exist_prob = σ(logit(exist_prob) + report_logit)`.
- Test: `ltom_agent/tests/test_report_publisher.cpp` and `test_recall_publisher.cpp`.

**Decisions:**
- **`gone` and `moved` about a remembered object (`mem:<uid>`, not live)** both subtract the report's LLR from
  `report_logit`. In both cases the person says the object is not at its remembered place, and that is what a recall
  offer's `obj_exist_prob` means.
- **Scoring uses LTOM's own events, at the place each is already detected; do not add new detection.**
  - The object is re-identified live (continued): `gone` scores 0. `moved` scores 1 if it is seen at a different place
    from the remembered one, otherwise 0. LTOM already records moves, so use that record.
  - The robot's own look finds it absent (`Entry::gone` set by perception): both score 1.
  - After scoring, `report_logit` returns to 0, because the robot's own evidence has replaced it.

- [ ] **Step 1: Write the failing tests.**
  - `report_node_published_with_llr`: a fresh book gives `report_llr` 1.386.
  - `gone_lowers_recall_exist_prob`: exist 0.9 with one gone report gives σ(2.197 − 1.386) ≈ 0.692.
  - `door_outcome_scores_once`: the same door stamp read twice scores once.
  - `scored_report_releases_logit`
  - `stale_report_nodes_swept`
- [ ] **Step 2:** Run the LTOM tests. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(ltom): publish reports; fold them into remembered objects`.

### Task 3: door_concept folds door reports

**Files:**
- Create: `door_concept/src/door_report.h`, pure:
  - `double report_logit_term(double llr, bool says_open, double survival)`, which returns the log-odds shift of
    P(passable). The survival-weighted mixture is `logit(s·σ(l0 + ±llr) + (1 − s)·σ(l0)) − l0`; take `l0` as an argument
    if the exact form needs it.
  - `double survival(double dt_s, double change_rate_per_s)`, which is `exp(−rate·dt)`.
- Modify: `door_concept/src/specificworker.cpp:2535-2546`.
  - After `p_open_logit` is fused, poll the `ltom_report_*` nodes whose target is this door, keeping the latest per
    door.
  - Add `report_logit_term`. Survival comes from the door's permanence rate (`door_permanence.h`), so there is no new
    constant.
  - Keep `p_open_logit_perception` (the value before the report) beside it.
  - At the first fresh leaf measurement after the report's `said_ms` (`post.measured` on a new view), write
    `door_report_stamp` and `door_report_outcome = σ(±p_open_logit_perception)` once on the door node.
- Test: `door_concept/tests/test_door_report.cpp`, added to `tests/CMakeLists.txt`.

- [ ] **Step 1: Write the failing tests.**
  - `shut_report_lowers_open`: l0 = 0, llr 1.386, s = 1, says shut, gives P ≈ 0.2.
  - `report_fades_with_survival`: at s = 0 the term is 0.
  - `fresh_measurement_outweighs_old_report`: perception l0 = +4, an old shut report at s = 0.3, gives
    P(open) > 0.9 and an outcome for the shut report below 0.05.
  - `report_folded_once_per_stamp`: the same stamp polled twice gives one term, not two.
- [ ] **Step 2:** Run `cmake --build door_concept/tests/build -j8 && ctest`, or the test binary directly (system ctest
  is broken; run the binary). Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the new test and the door tests `test_door_open_leaf`, `test_door_epistemic_belief` and
  `test_door_volatility`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(door): fold the person's door reports by their reliability`.

### Task 4: The chat: `observes`, the card, saying it back

**Files:**
- Modify: `language_agent/src/chat_session.cpp`.
  - The tool enum gains `observes`, with a parameter `predicate` (door_open/door_shut/gone/moved). Add a description
    line: "what they tell you about the world: a door's state, an object gone or moved".
  - Add a `do_human_claim` branch:
    - doors resolve through `resolve_door_words`;
    - objects resolve through `claim_candidates`;
    - an object in `digest_.objects` (live, in view) is refused with "I can see it now; my own view decides";
    - an object with no memory uid is refused.
- Modify: `language_agent/src/human_claim.h`: read-back ("door_2 is shut — you are telling me?") and recorded words
  ("I noted that door_2 is shut; I will weigh it, and check when I pass").
- Modify: `language_agent/src/ltom_query_dsr.h`: `load_reports` reads `ltom_report_*` (predicate, target, words, date,
  outcome).
- Modify: `what_i_learned` lists the reports, in the spec §5 wording:
  - unscored: "you told me door_2 is shut (11 Dec); I have not looked yet";
  - scored: "… I looked: you were right" (outcome > ½) or "… it was open".
  - The wording is chosen at ½ by the speech, which is a phrasing choice, not inference.
- Test: `language_agent/tests/test_human_claim.cpp` and `check_llm_tools.py`.

- [ ] **Step 1: Write the failing tests.**
  - `readback_door_shut`
  - `recorded_words_observes`
  - `observes_live_object_refused`: unit-test the refusal function through the existing candidates helper.
  - `what_i_learned_report_unscored_and_scored`
- [ ] **Step 2:** Run `bash language_agent/tests/run_tests.sh`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS. Then add 3 LLM cases: "door_2 is shut", "the chair in the kitchen is gone", and
  "I shut door_2", which must not be `prefers`. Run them with ollama, then unload it.
- [ ] **Step 5:** Commit `feat(chat): report what you see — observes claims`.

### Task 5: Live check (Webots, owner present; CLAIM first)

- [ ] Shut door_2 in Webots while the robot is in another room. Say "door_2 is shut" and confirm. door_concept logs the
  report term, and `door_open_prob` drops before the robot sees the door. Route choice prefers the other door, through
  the existing p_open use.
- [ ] The robot passes door_2 and measures it. A `door_report_outcome` near 1 is logged. LTOM scores the report, and the
  LLR of the next report is larger.
- [ ] Repeat with a false report ("door_1 is shut" while it is open). The outcome is near 0 and the LLR falls.
- [ ] Remove a remembered chair in another room and say "the yellow chair in room_2 is gone". The recall offer's
  `obj_exist_prob` drops. On the visit, the robot's own look scores the report.
- [ ] Unload ollama and FREE Webots. Report the numbers. Do not merge.
