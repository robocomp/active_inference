# New concepts 2: engine v2.8, the armchair and the TV stand - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a concept can own masks whose label is not its class name: "tv stand" for `tv_stand`, and "sofa" at the one place where the developer said "it is an armchair".

**Architecture:** one function, run right after each new mask packet, renames to the class's own name the slices this agent may claim. Everything after it compares labels with the class name, as now, so the ~20 places that do so do not change. The person's answers about a class are read from the `ltom_report_*` nodes; the denials and the claimed places are DERIVED from the open reports at every poll, so a later "yes" undoes them, and re-entry and restart keep them.

**Tech Stack:** C++23, cortex DSR, Eigen; the countable test suite; Python for replay.

**Spec:** `docs/superpowers/specs/2026-12-27-new-concepts-design.md`; the hand-over is specified in `2026-12-27-ask-when-unsure-design.md` ("An armchair agent").
**Needs:** plan 1 merged up to its Task 7.

## Global Constraints

- All of plan 1's constraints, except that this plan may change the engine. It ends in one release, `engine-v2.8`.
- An agent with no `Label` and no report behaves as in v2.7, bit for bit: the 8 A1 tapes replay byte-identical (58,916 rows).
- "`is_a(armchair)` makes the armchair agent accept "sofa" masks AT THAT PLACE, and only there." "Unconfirmed, the armchair agent takes only masks labelled "armchair"."
- Only answers about the CLASS are read live. Size, pose and existence answers stay unread until step 4 of ask-when-unsure: their tests fail (R2, W).
- Graph reads on the main thread, polled at most once a second. No signal is connected.

## Review Focus

1. Two seats side by side, one of them answered: a "sofa" mask on the real sofa stays the sofa's. (Task 2)
2. The robot leaves the room and returns: the room's node is new, the answer must still hold. (Task 3)
3. The sofa's node is deleted before the armchair agent has polled the report: the place travels inside the report. (Tasks 1, 4)
4. "Yes, it is a sofa after all": the denial and the claimed place both end. (Task 3)
5. A `Label` equal to another agent's class name in the config: refused at start, with the reason. (Task 2)

## Files

- `common/reported/reported.h` - a class answer may carry its place.
- `countable_concept/src/label_claim.h` (new, pure) - which slices are mine.
- `countable_concept/src/class_reports.h` (new, pure) - open reports -> denials and claimed places.
- `countable_concept/src/countable_config.{h,cpp}`, `specificworker.cpp`, `specificworker_lifecycle.cpp`, `countable_tracker_cycle.h` - config key, wiring, `Denial` keyed by room name.
- `language_agent/src/chat_session.cpp`, `human_claim.h`, `concept_loop.h` - the developer names a held object.

---

### Task 1: A class answer that carries its place

**Interfaces:** Produces, in `rc::reported`:
```cpp
struct Place { std::string room; float x, y, yaw, w, d; };                      // physical room name; room frame, metres, radians
struct ClassClaim { std::string object, cls; std::optional<Place> place; };
std::string encode_class(const ClassClaim&);                                    // "sofa_1#armchair#room_1#-2.49#3.51#0.97#1.05#1"
std::optional<ClassClaim> decode_class(std::string_view target);                // two fields or eight; anything else: nullopt
```
- [ ] **Step 1: failing tests** in `common/reported/tests`: round trip with and without a place; `"sofa_1#sofa"` still decodes; three fields, an empty class, a comma decimal and a NaN are refused; `question_of` is `sofa_1#class` in both forms.
- [ ] **Step 2:** fail, implement (`std::from_chars` / `std::to_chars`), pass. `apply_answer` (`countable_answers.h`) reads the class through `decode_class`: extend `answers_wiring_test` with an answer that carries a place. Commit.

### Task 2: Which masks are mine

**Interfaces:** Produces:
```cpp
// label_claim.h
struct ClaimedPlace { std::string room; std::string label; rc::MergeTrack where; };   // label: what retina calls it there
struct LabelClaim { std::string own_class, own_label; std::vector<ClaimedPlace> places; };
int claim_labels(rc::MaskIngestor::MasksPacket&, const LabelClaim&, const std::string& room, const PlaceTest& same_object);   // slices renamed
```
`PlaceTest` is `trk::p_one_seed > 0.5`, the rule `is_denied` already uses: one object is more probable than two.

- [ ] **Step 1: failing tests** (`label_claim_test.cpp`): label "tv stand" -> renamed `tv_stand`; no `Label` and no place -> packet untouched; a "sofa" slice at the claimed place -> `armchair`; a "sofa" slice 2 m away -> untouched; the same coordinates in another room -> untouched; a slice without 3D points -> untouched by a place, renamed by a label.
- [ ] **Step 2:** fail, implement, pass.
- [ ] **Step 3:** `Concept.Label` in `countable_config` (default: `Class`). Refuse at start when `Label` differs from `Class` and names an existing manifest. Call `claim_labels` after both `refresh()` calls (`specificworker.cpp:222` and `:509`), only when a new frame arrived. This replaces f261220a, which changed each comparison.
- [ ] **Step 4:** the engine's suite: only the five known failures. The 8 A1 tapes: byte-identical. Commit.

### Task 3: Denials and places from the open reports

**Interfaces:** Produces `class_reports.h`:
```cpp
struct ClassReport { std::uint64_t stamp; rc::reported::ClassClaim claim; bool is; double nats; };
struct ClassView { std::vector<trk::Denial> denials; std::vector<ClaimedPlace> places; std::vector<ClassReport> about_mine; };
ClassView view_of(std::span<const ClassReport> open, const std::string& own_class);
```
Changes `trk::Denial` to `{ std::string room; rc::MergeTrack where; }`, the room being `rc::room::physical_room_name`.

- [ ] **Step 1: failing tests** (`class_reports_test.cpp`): `is_a sofa_1#armchair@place` gives the sofa agent one denial, and the armchair agent one place with label "sofa" (the class of the named object: its name without the number); `is_not` gives a denial and no place; a report withdrawn from the list gives neither; `is_a sofa_1#sofa` gives neither; without a place, no denial.
- [ ] **Step 2: a wiring test** on the tracker cycle: denial, room left, re-entered with a NEW node id and the same name: no birth there. It fails today (17 births against 17 on A1).
- [ ] **Step 3:** implement. `SpecificWorker::poll_class_reports()` as `door_concept`'s `poll_door_reports` does (`metaconcept` nodes, prefix `ltom_report_`, stamp from the name). A new report about an object I hold goes once to `fold_answer`. `denials_` is replaced by the view at every poll; `fold_answer` no longer appends to it.
- [ ] **Step 4:** `.answers` scripts in the replay gain the place. Replay N on A1's sofa tape and report births at the armchair, first visit and second, beside the 5 and 17 of v2.7. One scoring, no tuning.
- [ ] **Step 5:** suite and byte-identical replay again; commit.

### Task 4: The developer names a held object

The robot asking about a held object by itself is step 4 of ask-when-unsure. Here the developer starts it: "sofa_1 is an armchair", or "that is an armchair".

- [ ] **Step 1: failing tests.** `human_claim`: `observes` accepts the predicate `is_a` with the class; the read-back is `"sofa_1 is an armchair, not a sofa - you are telling me?"`; an unknown class that retina does not detect is refused with the reason. `ConceptLoop::on_named(object, label, place)`: no manifest for the label -> `"I have no concept for an armchair. Shall I create one?"`, then the normal create path; a manifest exists -> only the claim.
- [ ] **Step 2: implement.** The language agent writes the object's room, pose and size into the claim. **Order:** create, install, start the armchair agent, THEN send the claim, so the object is never without an agent that can hold it. In `trial`, `covers` is judged at the sofa's place, and `dissolved` counts as true (there was no residual).
- [ ] **Step 3:** a "no" at the second question also sends `is_a sofa_1#sofa`, which ends the denial and the claimed place, before the undo.
- [ ] **Step 4:** tests pass, build, commit.

### Task 5: Release v2.8

- [ ] **Step 1:** full suite; all countable agents, hood and cabinet build; 8 tapes byte-identical; class_gen passes the spaced label (`create_concept.py` no longer fails on `cls != label`, and `assemble_manifest` writes `Label`); `usable_labels` keeps such labels.
- [ ] **Step 2:** `LIKELIHOOD.md`: one line, the likelihood does not change; which masks reach it does.
- [ ] **Step 3:** independent review (opus), one fix pass with failing tests first.
- [ ] **Step 4:** ask the owner before merging, tagging `engine-v2.8` and pushing.

### Task 6: The armchair and the TV stand, live

One run each, as in plan 1 Task 7: true sizes read after the answer, one repeat only for a defect of the loop.

- [ ] **Armchair:** the developer says "that is an armchair". Check: the sofa's node goes, the armchair is born at the next sighting, the REAL sofa keeps its node, and after leaving and re-entering the room there is one armchair and no sofa there.
- [ ] **TV stand:** the ordinary loop, class `tv_stand`, label "tv stand". Retina published 292 such masks in askS2, so starvation is a possible honest result.
- [ ] **Desk**, if plan 1 found the table agent holding it: the same route as the armchair.
- [ ] Report, then the acceptance series of three tours against A1.
