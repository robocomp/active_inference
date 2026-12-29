# New concepts 1: the loop with two permissions - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** the robot names an unexplained object, asks to create its concept, learns it live on trial, and keeps it only if the developer validates it; proved on the bathtub, then run on the desk, closet and sink.

**Architecture:** the 12-19 loop (branch `feat/concept-loop`) is merged and changed. `ConceptLoop` (pure state machine, `language_agent/src/concept_loop.h`) gets the name before the question and a trial stage after the start. Python scripts in `tools/class_gen/` install, accept and undo; `trial.json` in the run folder is the record both sides read. The engine is not touched.

**Tech Stack:** C++23, Qt6, cortex DSR, OpenCV; Python 3 (pytest); Claude API through the existing clients.

**Spec:** `docs/superpowers/specs/2026-12-27-new-concepts-design.md` (it extends `2026-12-19-concept-creation-loop-design.md`).
**Next plan:** `2026-12-27-new-concepts-2-engine-v2.8.md` (armchair and TV stand).

## Global Constraints

- Work in the worktree `active_inference.worktrees/new-concepts`, branch `feat/new-concepts`. The main checkout holds other people's uncommitted work: never edit it.
- `engine-v2.7` is frozen: no change under `countable_concept/src`, `common/ai_belief`, `common/ask`, `common/track`.
- "A card that fails the synthetic-fit gate is not installed, and the developer cannot override it."
- "It never becomes permanent by default."
- Rejected files "are MOVED to the run folder, not deleted. Its id is retired, not reused".
- "The files are committed on a branch by the developer or at their request, never by the robot."
- Every number is sourced or flagged, never taken from the simulator. True sizes are read after the developer's answer.
- To the API go only: the label, the card, its sources, and the image crop when the backend is `anthropic`. Never the project, the owner or the graph.
- Agents stop with SIGTERM only. No `Qt::DirectConnection`, no `runtime_checked_*`. Numbers in files: `std::from_chars` to read, `std::locale::classic()` to write.
- C++23, `and`/`or`/`not`. No new thresholds: the constants below are reused or argued.
- Builds: `pgrep -a cc1plus` first; `flock /tmp/cc_build.lock systemd-run --user --scope --quiet --collect -p MemoryHigh=40G -p MemoryMax=44G make -C build -j8`. No build during a live run.
- Commits end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`. No push, no merge to main without the owner.

## Review Focus

1. The language agent restarts during a trial: it finds the trial and asks the second question again; it does not start a second loop. (Task 6)
2. The developer writes something unrelated while a question is open: at the first question it counts as "no" (as today); at the second it must NOT reject the concept. (Task 5)
3. The new agent dies during the trial, or is stopped by hand: "no" still undoes the files; "yes" is refused with the reason. (Tasks 3, 6)
4. The same label is offered again after a rejection, from another cluster of the same object: no question, unless the developer names it. (Tasks 5, 6)
5. Undoing when a file was edited or is already missing: the rest is still undone and the report says which. (Task 3)

## Files

- `language_agent/src/concept_loop.h` - stages, questions, answers (pure).
- `language_agent/src/concept_names.h` (new) - retina's votes on a cluster, the correction parser (pure).
- `language_agent/src/concept_trial.h` (new) - the trial record, what the trial has shown so far (pure).
- `language_agent/src/chat_session_concept.cpp`, `chat_session.h`, `specificworker.cpp` - wiring.
- `tools/class_gen/install_concept.py` - also writes `trial.json`. `tools/class_gen/conclude_concept.py` (new) - accept / reject.
- `tools/class_gen/class_knowledge.py`, `assemble_manifest.py`, `create_concept.py`, `review_card.py` - layer spread, box when the parts have no source.

---

### Task 1: Merge the loop

**Files:** Modify `countable_concept/tests/CMakeLists.txt` (the only conflict: two blocks appended at the same place).

- [ ] **Step 1:** `git merge --no-ff feat/concept-loop`. Resolve by keeping BOTH blocks, main's first.
- [ ] **Step 2:** `git diff main --stat -- countable_concept/src common/ai_belief common/ask common/track` prints nothing.
- [ ] **Step 3:** build `countable_concept/tests`; `/usr/bin/ctest -j16`. Expected: the same five known failures as `engine-v2.7` (class_mixup_armchair, motion_weight_spin, motion_weight_rho0, pmb_calibration, instability_sigma_parked) and no other.
- [ ] **Step 4:** `bash language_agent/tests/run_tests.sh` and `python3 -m pytest -q tools/class_gen/tests` pass (the live SearxNG test may skip). Build `language_agent`.
- [ ] **Step 5:** commit the merge.

### Task 2: A card without the test flags

**Files:** Modify `tools/class_gen/class_knowledge.py`, `assemble_manifest.py`, `create_concept.py`, `review_card.py`. Test: `test_assemble.py`, `test_create_concept.py`, new `test_class_knowledge.py`.

**Interfaces:**
- `class_knowledge.validate(reply)` also returns `out["layers"] = {"w": m, "d": m, "source": str}`: how much narrower and shallower, in metres, the object's innermost layer is than its box.
- `assemble_manifest.layer_spread(sk, nums, class_prior) -> tuple[list[float], str]`: six numbers `(cx, cy, H, w, h, yaw)` and their source.
- `create_concept.box_skeleton(sk)` replaces `box_only_skeleton`; `parts_sourced(sk, tsv) -> bool`.

- [ ] **Step 1: failing tests**
```python
def test_layers_from_knowledge():
    r = {**REPLY, "layers": {"width": 0.10, "depth": 0.12, "note": "rim against basin"}}
    assert ck.validate(r)["layers"]["w"] == 0.10
@pytest.mark.parametrize("w", [-0.1, 5.0])            # negative, or wider than the object itself
def test_layers_must_fit_in_the_object(w):
    with pytest.raises(ValueError): ck.validate({**REPLY, "layers": {"width": w, "depth": 0.1, "note": ""}})
def test_layer_spread_is_flagged():
    v, src = am.layer_spread(BOX_SK, NUMS, {"layers": {"w": 0.10, "d": 0.12, "source": "s"}})
    assert v == [0.06, 0.06, 0.0, 0.10, 0.12, 0.0] and src.startswith("FLAG: model knowledge")
def test_no_layers_no_block():                       # the installer then refuses the card, as today
    assert "layer_spread_m" not in am.build_manifest(BOX_SK, NUMS, FAMILY, None, None)[0]
def test_unsourced_parts_become_a_box(run):          # sources.tsv holds W, D, H rows only
    assert [p["name"] for p in run.skeleton["parts"]] == ["body"] and "one solid box" in run.review_md
def test_failed_fit_gate_blocks(run_failing_gate):
    assert run_failing_gate["status"] == "failed" and run_failing_gate["stage"] == "fit_gate"
```
- [ ] **Step 2:** run them; they fail.
- [ ] **Step 3: implement.** The prompt asks, by label only, for the difference between the outermost and the innermost layer a sensor may hit. `cx` and `cy` get half of the larger of the two differences (the convention of the toilet card: the room-frame shift of the outer layer's centre, on both axes because the yaw is not class knowledge); `H` and `yaw` get 0, as there. When a part quantity has no row in `sources.tsv`, the parts are replaced by the one box, `REVIEW.md` says so, and the reviewer's note says it is the rule, not a test.
- [ ] **Step 4:** delete `--accept-failed-fit` and `--box-only` from `create_concept.py`, and `AcceptFailedFit` / `BoxOnly` from `chat_session.h`, `chat_session_concept.cpp`, `specificworker.cpp` and `etc/config.toml`. `grep -rn "accept_failed_fit\|box_only" language_agent/src tools/class_gen --include=*.py --include=*.cpp --include=*.h` prints nothing.
- [ ] **Step 5:** all class_gen tests pass; commit.

### Task 3: Install on trial, accept, reject

**Files:** Modify `tools/class_gen/install_concept.py`; create `tools/class_gen/conclude_concept.py`. Test: `test_install_concept.py`, new `test_conclude_concept.py`.

**Interfaces:**
- `install_concept.py <staged> --run-dir R ...` writes `R/trial.json`: `{"state":"trial","class","label","agent","agent_id","files":[repo-relative paths],"created":"YYYY-MM-DD"}`.
- `conclude_concept.py accept|reject <run_dir> [--repo R]` prints one JSON line `{"status","state","reason","missing":[...]}`; exit 0 iff ok. States: `trial` -> `permanent` | `rejected`.

- [ ] **Step 1: failing tests** (on the `repo` fixture, with copies of `concept_agents.sh` and `ltom_agent/etc/config.toml`)
```python
def test_accept_joins_the_lists(repo, trial):
    assert cc.conclude("accept", trial, repo)["state"] == "permanent"
    assert "bathtub_concept" in default_agents(repo)             # the default word list of concept_agents.sh
    c = tomllib.loads((repo/"ltom_agent/etc/config.toml").read_text())["LTOM"]
    assert "bathtub" in c["classes"] and "bathtub" in c["recall_classes"]
def test_accept_twice_changes_nothing(repo, trial): ...          # second call: status failed, both files byte-identical
def test_reject_moves_everything(repo, trial):
    before = tree(repo) - INSTALLED
    assert cc.conclude("reject", trial, repo)["state"] == "rejected"
    assert tree(repo) == before and (trial/"rejected/bathtub_concept/etc/config.toml").is_file()
    assert "retired (bathtub, rejected" in recipe(repo) and next_free(repo) > AGENT_ID
def test_reject_refuses_a_live_agent(repo, trial, live): ...     # a process with the agent's 15-character name: status failed, nothing moved
def test_reject_with_a_file_missing(repo, trial): ...            # the rest is moved; "missing" names it
def test_reject_only_touches_its_own(repo, trial): ...           # a path outside <cls>_concept/ or the manifest in trial.json is refused
```
- [ ] **Step 2:** run; fail. **Step 3:** implement. Text edits keep every other byte of both files (comments included). The two list edits are written to temporary files and renamed, so a failure leaves neither half done.
- [ ] **Step 4:** pass; commit.

### Task 4: The bathtub card, without the robot

No new code. This is the cheap test of Tasks 2 and 3 before the chat is touched.

- [ ] **Step 1:** `python3 -E -s tools/class_gen/create_concept.py bathtub --run-dir /tmp/nc/bathtub --llm claude`.
- [ ] **Step 2:** write in the ledger: verified sources per dimension, the flagged numbers, review rounds, and both gates.
- [ ] **Step 3:** if the synthetic-fit gate fails, use superpowers:systematic-debugging on the gate's own output. One fix, in the generator. **If the cause is in the engine, stop and report to the owner.** The 12-20 sofa box failed this gate with 5 seeds of 20; it had no layer spread, which may or may not be why.
- [ ] **Step 4:** install into a throwaway clone of the branch, then `reject`: `git status` of the clone is clean except the registry row.

### Task 5: The state machine

**Files:** Modify `language_agent/src/concept_loop.h`; create `concept_names.h`, `concept_trial.h`. Test: `test_concept_loop.cpp`, new `test_concept_names.cpp`, `test_concept_trial.cpp`, both added to `tests/run_tests.sh`.

**Interfaces:**
```cpp
// concept_names.h
struct LabelledPoints { std::string label; float confidence; std::span<const Eigen::Vector3f> points; };   // one mask, room frame
class LabelVotes {                                       // per cluster, summed over the frames seen while it is a candidate
public:  void add(const ResidualObs& box, std::span<const LabelledPoints> masks);
         std::optional<std::string> best(const std::vector<std::string>& usable) const; };   // most points x confidence inside the box
std::optional<std::string> corrected_label(std::string_view text, const std::vector<std::string>& accepted);  // "no, it is an armchair"
// concept_trial.h
struct TrialRecord { std::string state, cls, label, agent, run_dir; };
struct TrialFacts { bool covers, dissolved, agent_alive; float views, w, d, h; rc::ask::Estimate wander; int names_seen; };
// concept_loop.h
enum class Stage { idle, looking, vlm, asked, creating, installing, starting, trial, validating, ask_stop, concluding, done, failed };
Action on_candidate(const ResidualObs&, std::int64_t now_ms, std::string_view where);      // -> look (no question yet)
Action on_names(const std::expected<VlmAnswer, std::string>&, const std::optional<std::string>& retina_label);   // -> say | none
Action on_trial(const TrialFacts&, std::int64_t now_ms);                                   // -> say the second question, once
Action resume_trial(const TrialRecord&);
// new Action kinds: stop_agent, run_accept, run_reject
```

- [ ] **Step 1: failing tests**
  - Question: retina and VLM agree on "bathtub", in front: `"There is something unexplained in front of me. I think it is a bathtub. Shall I create a concept for it?"` (with "an" before a vowel).
  - They disagree: `"... The detector calls it a bathtub, but to me it looks like a sink. Shall I create a concept for a bathtub?"` The label used is retina's, because the new agent lives on retina's masks.
  - No question, cluster parked: retina has no usable label there; or the VLM says `none`.
  - VLM error with a retina label: the question is asked with retina's name only.
  - `yes` -> `run_create`. `no` -> parked. `no, it is an armchair` -> `run_create` for armchair. `no, it is a piano` -> says retina does not detect it, parked. `corrected_label` takes the longest accepted label as whole words ("tv stand", not "tv").
  - Second question only when `covers and dissolved and views >= 2`: `"This is what I learned: a bathtub, 1.70 x 0.75 m and 0.58 m high. Is it right?"`. With a finite wander or `names_seen > 1`, before "Is it right?": `"Its size still changes by about 12 cm between views, and I have started it 3 times."` The numbers are always stated, never compared with a limit.
  - `validating`: `yes` -> `run_accept`; plain `no` -> `stop_agent`, then `run_reject`; anything else -> none, and the question stays open.
  - `yes` with `agent_alive == false` -> says the agent is not running, stays in `trial`.
  - Nothing to show after `ConfirmTimeoutS`: says once what is missing and asks "Shall I stop the trial?"; `yes` -> reject; anything else -> keeps waiting, not asked again.
  - `resume_trial` goes to `trial`; `on_candidate` is refused while a trial is open.
- [ ] **Step 2:** run; fail. **Step 3:** implement. `views >= 2` means one whole new viewpoint after the first, in the unit of `rc::ask::BeliefHistory` (a parked robot adds nothing). It is the design's "more than one standpoint", not a tuned number.
- [ ] **Step 4:** `run_tests.sh` passes; commit.

### Task 6: The wiring

**Files:** Modify `chat_session_concept.cpp`, `chat_session.h`, `concept_view.h` (prompt and `usable_labels`), `src/CMakeLists.txt` (add `common/mask_ingestor`). Test: `test_concept_view.cpp`, `test_concept_trial.cpp`.

- [ ] **Step 1: failing tests.** `vlm_prompt` offers `"none"` and says when to use it (no single object, or none of the list). `usable_labels(labels, existing, rejected)` drops rejected labels. `find_trial(runs_dir)` returns the record in state `trial`, the newest if several, none if the JSON is broken. `box_polygon(...)` projects the object's box, clipped at the camera's near plane.
- [ ] **Step 2: names.** A `rc::MaskIngestor` (target frame `"room"`), refreshed in `tick_concept` on the main thread; its slices feed `LabelVotes`. Only slices with room-frame points and `may_fit_geometry()` count.
- [ ] **Step 3: look.** Delete the turn: a candidate is always one `concept_pick_visible` saw. The VLM is asked once per cluster id. The overlay appears with the question, as today.
- [ ] **Step 4: trial facts, each tick.** From the graph: the object of the class covering the cluster, its size and pose, the names seen there. `views` and `wander` from a `BeliefHistory` the language agent keeps itself, novelty `1 - rho_camera(path since the last look)` (`common/ai_belief/viewpoint.h`), only while the object is in the ZED image. The engine's own history is in its CSV, and no agent reads another's files.
- [ ] **Step 5: second drawing.** With the second question, and again on each new frame until it is answered: the live ZED frame with the model's box, faces translucent, edges solid, title with label and size. Saved once as `validation.jpg`.
- [ ] **Step 6: conclude.** `stop_agent` goes through the fleet tools (SIGTERM). `run_reject` only starts after the fleet tool reports the stop. `run_accept` / `run_reject` run `conclude_concept.py` with the same `QProcess` driver.
- [ ] **Step 7: restart.** At start, `find_trial` -> `resume_trial`. If the trial's agent is not running it is started again, by the same rule as a new one.
- [ ] **Step 8:** build, all tests pass, commit.

### Task 7: The bathtub, live

- [ ] **Step 1:** check with the avatar session before using Webots and the GPU. Start Webots, bridge and `robot_concept` together, then the fleet from this worktree with `[ConceptLoop] Enabled = true` in an uncommitted config. No tour: the fleet tools refuse to start an agent while a tour holds its lock. The robot is driven to the bathroom from the chat or the joystick.
- [ ] **Step 2: run "no".** The developer answers yes, then no. Check: no process, no `bathtub*` or `aff_bathtub*` node, `git status` shows only the registry row, and every other agent kept its process id and heartbeat.
- [ ] **Step 3: run "yes".** The label is offered again because the developer names it. Yes, then yes. Check: the lists, `trial.json` = `permanent`, and that a fleet restart brings `bathtub_concept` up.
- [ ] **Step 4:** only now read the simulator's bathtub size; report the error in centre and size.
- [ ] **Step 5:** independent review of the branch (opus), one fix pass. Commit the new concept with the owner's yes.

If the loop has a defect: fix it with a test, repeat the run once. Then record learned or not learned.

### Task 8: Desk, closet, sink

One run each, same record as Task 7, in this order.

- [ ] **Desk:** add `"desk"` to `[Yolo].accepted_labels` in this worktree's `retina/etc/config.toml`; restart retina. First count for one minute, standing in view of the desk, which labels fall on it. The table agent may be holding it: then it is not unexplained, the robot does not ask, and that is recorded (it is the armchair's case, and goes to plan 2).
- [ ] **Closet:** stand in view of it and count the labels. If they are `wardrobe`, the class is `wardrobe`. If none is usable, add `"closet"` and count again. Otherwise: not learned.
- [ ] **Sink:** expected not to pass the draft, since the validator accepts only `floor_anchored`, `hangs` and `rests_on`. If the card is refused, record "not learned: no support model for an object set in furniture".
- [ ] Report to the owner, all objects, with reasons. `cabinet_concept` (existing) joins the fleet of the acceptance tours only; nothing is created.

## After both plans

The new acceptance series of three tours, with A1 as the "before" run.
