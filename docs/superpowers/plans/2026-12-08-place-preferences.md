# Place Preferences (step 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The person states where the robot should or should not go ("never go into the bathroom", "rather not use
door_2", "prefer room_1"), confirms it on a card, and every place the robot chooses (affordances, routes, mission plans)
pays its cost in nats.

**Architecture:** One pure header (`common/preferences/place_preferences.h`) defines the preference, its precision table,
its claim encoding and its cost. The chat posts a `prefers` claim (existing human_claim path); LTOM keeps it in the
HumanBook and publishes one `ltom_pref_<n>` metaconcept per active preference on the **working graph** (domain 0, where the
controller can read it). The affordance manager gets **named cost terms** (the hook the battery design reuses); the
controller registers the preference term. Route search and the planner's checker add the same cost.

**Tech Stack:** C++23, Qt6 Core, cortex DSR (type-attributed attributes only), existing test harnesses (plain asserts /
CHECK macros, `language_agent/tests/run_tests.sh`, `ltom_agent/tests`, `common/affordance_manager/tests`).

**Spec:** `docs/superpowers/specs/2026-12-08-person-preferences-design.md` (step 1 = place preferences; motion preferences
are NOT in this plan).

## Global Constraints

- No thresholds or rule-shaped filters: a preference is a cost in nats added to G, never `if (room == X) skip` (spec
  anti-goal; CLAUDE.md "no thresholds").
- The precision is shown on the read-back card before it is stored; the LLM never sets a number unseen (spec §2).
- A request that conflicts with a stored preference is asked, never silently obeyed or refused (spec §3).
- Type-attributed DSR attribute access only (`foo_att`), never `runtime_checked_*`; new attributes need a cortex
  `REGISTER_TYPE` line and the **owner reinstalls cortex** (never `sudo cp`).
- DSR signals: none connected; graph reads are polled on the main thread.
- Agents talk only through the graph; LTOM's nodes on the working graph are listed in `[Owns]` and swept on start
  (CLAUDE.md stale-sweep).
- Parse numbers with `std::from_chars`; write files through `imbue(std::locale::classic())` (CLAUDE.md locale rule).
- Builds at `-j8` (`-j4` if another `cc1plus` runs); work on branch `feat/place-preferences` in a worktree; commit per
  task; no merge or push without the owner.
- `common/affordance_manager` is shared with the objects session: **ask that session before Task 4** whether it is
  changing that file during its freeze; if it is, Task 4 waits or rebases after them.

## Review Focus

1. A preference names a room the live graph calls differently (live room node vs LTOM `room_<key>`): the cost must match
   by `room_id`, not by node name — Task 3 test `pref_matches_live_room_by_room_id`.
2. Two preferences on the same place ("rather not room_3", later "never room_3"): the later one replaces the earlier, never
   both summed — Task 2 test `later_preference_replaces_earlier`.
3. The chat exits with a "for now" preference active: it must disappear from the working graph, and never reach the file
   — Task 2 test `session_preference_not_saved`, Task 3 test `session_pref_removed_when_chat_gone`.
4. The only route to the requested room crosses an avoided door: the route is still returned (with its cost), never
   "unreachable" — Task 5 test `avoided_door_is_costly_not_closed`.
5. A mission the person explicitly asked for enters a "never" room: the chat asks, and a yes runs the mission unchanged —
   Task 7 test `conflict_asks_then_runs`.

---

### Task 0: Cortex attributes (owner reinstalls)

**Files:**
- Modify: `/home/pbustos/robocomp/components/cortex/core/include/dsr/core/types/type_checking/dsr_attr_name.h` (after
  `given_name`)

- [ ] **Step 1: Add, with a comment block in the style of `given_name` (writer: ltom_agent only; on `ltom_pref_<n>`
  metaconcepts of the working graph):**
  `REGISTER_TYPE(pref_kind, std::string, false)` (avoid_room | prefer_room | avoid_door),
  `REGISTER_TYPE(pref_target, std::string, false)` (room_<key> | door name),
  `REGISTER_TYPE(pref_precision, float, false)` (nats),
  `REGISTER_TYPE(pref_level, std::string, false)` (rather | dont | never),
  `REGISTER_TYPE(pref_scope, std::string, false)` (now | always),
  `REGISTER_TYPE(pref_words, std::string, false)`,
  `REGISTER_TYPE(pref_said_ms, std::uint64_t, false)`.
- [ ] **Step 2: Tell the owner; stop until they confirm the reinstall** (`grep -n pref_kind
  /usr/local/include/dsr/core/types/type_checking/dsr_attr_name.h` returns the line). Pure tasks 1 and 2 may proceed
  meanwhile.

### Task 1: The preference model (pure header)

**Files:**
- Create: `common/preferences/place_preferences.h`
- Test: `common/preferences/tests/test_place_preferences.cpp`, `common/preferences/tests/run_tests.sh`

**Interfaces:**
- Produces (namespace `rc::pref`):
  - `enum class Kind { avoid_room, prefer_room, avoid_door };` `enum class Level { rather, dont, never };`
    `enum class Scope { now, always };`
  - `struct PlacePreference { Kind kind; std::string target; Level level; Scope scope; std::string words; std::int64_t said_ms = 0; };`
  - `float precision_nats(Level)` — **rather = 1, dont = 5, never = 20** (model constants, flagged: argued in the header
    against live epistemic gains 0.1–5 nats: "rather" loses to a mid gain, "dont" to only the largest, "never" to none;
    e^-20 is the prior probability of finding itself there).
  - `std::string encode_claim(const PlacePreference&)` → `"avoid_room|room_3|never|always"`;
    `std::optional<PlacePreference> decode_claim(std::string_view)` (rejects unknown words).
  - `std::string pref_key(Kind, std::string_view target)` → `"pref:avoid_room:room_3"` (the forget key).
  - `struct Place { std::optional<std::uint64_t> room_key; std::vector<std::string> doors; };` — where an action ends
    (`room_key` = live room's `room_id`; `doors` = door names on its parent chain or the doors a route crosses).
  - `float place_cost_nats(std::span<const PlacePreference>, const Place&)` — sum over preferences: avoid_room adds its
    precision when `room_key` matches `room_<key>`; prefer_room adds it when `room_key` is known and differs; avoid_door
    adds it once per matching door. Unknown `room_key` ⇒ room terms add 0.
  - `std::string preferences_line(std::span<const PlacePreference>, const std::map<std::string,std::string>& room_names)`
    → `"preferences: never go into room_3 (\"bathroom\"); rather not use door_2"`; "" when empty.

- [ ] **Step 1: Write the failing tests** — `precision_table` (1, 5, 20); `claim_round_trip` (encode→decode identity for
  all three kinds, both scopes); `decode_rejects_unknown` (`"avoid_house|x|never|always"` → nullopt);
  `avoid_room_costs_only_there` (room 3 → 20, room 2 → 0, unknown → 0); `prefer_room_costs_elsewhere` (prefer room_1
  rather: room 2 → 1, room 1 → 0); `avoid_door_per_door` (doors {door_2, door_2} → 2× precision; {door_1} → 0);
  `costs_add` (avoid room_3 dont + avoid door_2 rather, place room 3 via door_2 → 6); `line_names_rooms` (contains
  `room_3 ("bathroom")`); `line_empty`.
- [ ] **Step 2: Run** `bash common/preferences/tests/run_tests.sh` — Expected: compile error (header missing).
- [ ] **Step 3: Implement the header** (header-only, stdlib only, `from_chars` for nothing — no numbers are parsed).
- [ ] **Step 4: Run** — Expected: `test_place_preferences: N checks passed`.
- [ ] **Step 5: Commit** `feat(preferences): place preference model, precision table, cost`.

### Task 2: LTOM keeps preferences

**Files:**
- Modify: `ltom_agent/src/human.h`, `ltom_agent/src/human.cpp`, `ltom_agent/src/repertory_io.cpp`
- Test: `ltom_agent/tests/test_human.cpp`, `ltom_agent/tests/test_repertory_io.cpp`

**Interfaces:**
- Consumes: `rc::pref::{PlacePreference, decode_claim, pref_key}` (Task 1).
- Produces: `ClaimKind::prefers` (claim value = `encode_claim(...)`); `Human::preferences`
  (`std::vector<PrefRecord>`, `struct PrefRecord { rc::pref::PlacePreference pref; Said said; std::optional<Said> retracted; }`);
  `std::vector<rc::pref::PlacePreference> HumanBook::active_preferences() const` (latest per (kind, target), not
  retracted); `void HumanBook::drop_session_preferences()`; `forget` with key `pref:<kind>:<target>` retracts it.

- [ ] **Step 1: Failing tests** in `test_human.cpp`: `prefers_recorded` (active has it, said words kept);
  `prefers_bad_value_rejected`; `later_preference_replaces_earlier` (rather then never on room_3 → one active, level
  never, history 2); `forget_retracts_preference` (forget `pref:avoid_room:room_3` → none active, record kept with
  `retracted`); `session_dropped` (`drop_session_preferences` removes scope now only); `parse_claim_kind("prefers")`.
  In `test_repertory_io.cpp`: `session_preference_not_saved` (save with one now + one always → load has only always);
  round trip of the always one (all fields).
- [ ] **Step 2: Run** `make -C ltom_agent/tests/build test_human test_repertory_io && …/test_human && …/test_repertory_io`
  — Expected: compile error / FAIL.
- [ ] **Step 3: Implement** (`human.cpp` apply case `prefers`; `forget` checks the `pref:` key before beliefs;
  `repertory_io.cpp` writes `"preferences"` with scope always only, reads it back; absent section = none).
- [ ] **Step 4: Run** — Expected: both pass; `test_human_graph` still passes.
- [ ] **Step 5: Commit** `feat(ltom): keep place preferences in the HumanBook`.

### Task 3: LTOM publishes preferences on the working graph; a shared reader

**Files:**
- Create: `common/preferences/preference_graph.h` (reader, DSR, header-only)
- Create: `ltom_agent/src/pref_publisher.h`, `ltom_agent/src/pref_publisher.cpp`
- Modify: `ltom_agent/src/specificworker.cpp` (construct, sync each cycle after the claim is applied, stale sweep in
  `initialize()` and first Operating as `sweep_stale_recalls` does), `ltom_agent/etc/config.toml` `[Owns]` (add
  `ltom_pref_*`), `ltom_agent/CMakeLists.txt` / `src/CMakeLists.txt` (new source)
- Test: `ltom_agent/tests/test_pref_publisher.cpp` (+ CMake entry like `test_human_graph`)

**Interfaces:**
- Consumes: `HumanBook::active_preferences()`, `drop_session_preferences()` (Task 2); Task 0 attributes.
- Produces:
  - `ltom::PrefPublisher(std::shared_ptr<DSR::DSRGraph> working)`; `void sync(const std::vector<rc::pref::PlacePreference>&)`
    — one `metaconcept` `ltom_pref_<n>` per active preference under `root` by a `has` edge (no RT), attributes
    `pref_*`; deletes nodes no longer active; writes only on change. `rc::owned::Spec kPrefSpec{.agent="ltom_agent",
    .name_prefix="ltom_pref_", .node_types={"metaconcept"}}`.
  - `std::vector<rc::pref::PlacePreference> rc::pref::load_place_preferences(DSR::DSRGraph&)` (reads every
    `ltom_pref_*` node; skips a node with an unknown kind).
  - In specificworker: when the working graph has no `chat_intention` node, call `book_.drop_session_preferences()`.

- [ ] **Step 1: Failing tests** (private DDS domain, `ltom_root.json`, as `test_human_graph`): `published_and_read`
  (two prefs → two nodes, reader returns both with all fields); `retracted_removed`; `repeatable_no_duplicates`;
  `session_pref_removed_when_chat_gone` (a now-pref, no `chat_intention` → after the drop + sync, no node);
  `pref_matches_live_room_by_room_id` (live `room` node named `room_A` with `room_id` 3 → `place_cost_nats` with
  `Place{.room_key=3}` from the read prefs = 20).
- [ ] **Step 2: Run** — Expected: compile error / FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the new test and every existing LTOM test — Expected: all pass. Build `ltom_agent` (`-j8`).
- [ ] **Step 5: Commit** `feat(ltom): publish place preferences on the working graph`.

### Task 4: Named cost terms in the affordance manager (ask the objects session first)

**Files:**
- Modify: `common/affordance_manager/affordance_manager.h` (Candidate, new API), `affordance_manager.cpp:948-971` (`neg_efe`)
- Test: `common/affordance_manager/tests/affordance_protocol_test.cpp`

**Interfaces:**
- Produces:
  - `using CostTerm = std::function<float(const DSR::DSRGraph&, const DSR::Node& affordance, const Target&)>;`
  - `void set_cost_term(std::string name, CostTerm f);` `void clear_cost_term(const std::string& name);` — each term
    returns nats (≥ 0), **subtracted** from the score (`score = gain − λ·dist − Σ terms + hysteresis`).
  - `Candidate::terms` — `std::vector<std::pair<std::string, float>>`, the value of each named term for that candidate
    (for the log, the EFE plot and explanations).
  - `std::optional<std::uint64_t> target_room_key(DSR::DSRGraph&, const DSR::Node& affordance)` and
    `std::vector<std::string> target_doors(DSR::DSRGraph&, const DSR::Node& affordance)` (door-type nodes on the parent
    chain), next to `target_room_name`, exported for term writers.

- [ ] **Step 0: Ask the objects session** (SendMessage) whether `common/affordance_manager` is being changed during its
  freeze. Record the answer in the ledger; if yes, wait or rebase after it.
- [ ] **Step 1: Failing tests:** `cost_term_lowers_score` (two offers, equal gain; a term costing 3 nats on one → the
  other is selected; `Candidate::terms` carries `{"pref", 3}`); `no_terms_unchanged` (scores equal to today's);
  `term_cleared` (after `clear_cost_term` the first wins again by tie-break); `room_key_of_target` (affordance under a
  table under `room` with `room_id` 3 → 3).
- [ ] **Step 2: Run** the affordance test build — Expected: FAIL.
- [ ] **Step 3: Implement** (terms evaluated once per node per call, beside `parsed_cache`).
- [ ] **Step 4: Run** — Expected: pass; controller and room_concept still build (`-j8`).
- [ ] **Step 5: Commit** `feat(affordance): named cost terms in the EFE score`.

### Task 5: The controller registers the preference term; routes pay it

**Files:**
- Modify: `controller/src/controller_world_model.cpp` (before `select_target`, `:302`), the controller's constructor
  where `affordance_manager_` is built
- Modify: `language_agent/src/topology.h` (`route_cost`, `route`, `legs_to`, `answer_route_to`, `ways_line`),
  `language_agent/src/imagine_succeed.h:169` (normal route)
- Test: `language_agent/tests/test_topology.cpp`, `controller/tests/` (a pure test of the term function if the
  controller has a harness for it; otherwise the term function lives in `place_preferences.h` and Task 1 covers it)

**Interfaces:**
- Consumes: `load_place_preferences` (Task 3), `set_cost_term`, `target_room_key`, `target_doors` (Task 4),
  `place_cost_nats` (Task 1).
- Produces: term name `"pref"`; `route_cost(const Topology&, from, to, std::span<const rc::pref::PlacePreference> prefs = {})`
  — each passage's edge cost adds `place_cost_nats(prefs, Place{.room_key = key of the room it enters, .doors = {the
  passage's live door name}})`. ★Units ruling (flag to the owner in the ledger): `passage_cost` is expected attempts
  (1/E[p]); the preference nats are added to it as they are. Same for the other callers, which pass the active prefs.

- [ ] **Step 1: Failing tests** in `test_topology.cpp`: `avoided_room_is_routed_around` (ring R1–R2–R3: avoid R2 never →
  R1→R3 goes direct even if the R2 way is cheaper otherwise); `avoided_door_is_costly_not_closed` (the only way crosses
  door_2, avoided never → route still returned, cost ≥ 20); `no_prefs_unchanged`.
- [ ] **Step 2: Run** `bash language_agent/tests/run_tests.sh` — Expected: FAIL on the new tests.
- [ ] **Step 3: Implement** topology changes; in the controller, read the prefs each select cycle and
  `set_cost_term("pref", …)` with `place_cost_nats(prefs, {target_room_key(...), target_doors(...)})`; log
  `[aff-select] pref <node> <nats>` when a term is non-zero (once per change).
- [ ] **Step 4: Run** the suites; build controller and language_agent (`-j8`) — Expected: pass.
- [ ] **Step 5: Commit** `feat(preferences): affordance and route costs`.

### Task 6: The chat: `prefers` claim, card, STATE line, what_i_learned

**Files:**
- Modify: `language_agent/src/chat_session.cpp` (tool def `human_claim`: kind `prefers`, args `object` = the room or door,
  `name` = unused, new `level` enum rather|dont|never, `scope` enum now|always, `pref` enum avoid_room|prefer_room|avoid_door;
  `do_human_claim`; `state_message` adds `preferences_line`; `answer_what_i_learned` lists preferences with date and
  words), `language_agent/src/human_claim.h` (readback, recorded words)
- Test: `language_agent/tests/test_human_claim.cpp`

**Interfaces:**
- Consumes: Task 1 (encode, line, precision), `load_place_preferences` (Task 3) on the chat's working graph `G_`.
- Produces: card text `"Never go into room_3 (\"bathroom\"), always? (cost 20 nats)"`; recorded words `"I will not go
  into room_3 unless you ask me to."` (rather: "I will avoid room_3 when I can."); forget key `pref:<kind>:<target>`.

- [ ] **Step 1: Failing tests:** readbacks for the three kinds × levels (exact strings above pattern, precision shown);
  recorded words; `room_target_resolves` ("bathroom" via given name, "this room", "room 3" → `room_3`);
  `door_target_must_exist`.
- [ ] **Step 2: Run** `run_tests.sh` — Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run; build language_agent** — Expected: pass.
- [ ] **Step 5: Commit** `feat(chat): state a place preference`.

### Task 7: The planner: preferences in its STATE, conflicts asked

**Files:**
- Modify: `language_agent/src/mission_plan.h` (`check_planned` gains `std::span<const rc::pref::PlacePreference>`),
  `language_agent/src/chat_session.cpp` (`run_planner` / `on_planned`: pass prefs; conflict → ASK card)
- Test: `language_agent/tests/test_mission_plan.cpp`

**Interfaces:**
- Consumes: Task 1, Task 3 reader.
- Produces: `std::optional<std::string> preference_conflict(const rc::mission::Mission&, prefs)` — the first step whose
  `cross` enters, `explore`/`go_to`/`approach` is in, an avoided room or crosses an avoided door, at level `never` or
  `dont`, as the sentence `"You asked me never to go into room_3 (\"bathroom\"). Go anyway?"`. Planner fix round: when
  the REQUEST does not name the place, the conflict is sent back as the fix error ("route around room_3: the person
  asked never to go there"); when the request names it, the chat shows the sentence as a yes/no card; yes → the mission
  card as today (preference untouched), no → nothing runs.

- [ ] **Step 1: Failing tests:** `conflict_detected_cross` / `_explore` / `_door`; `rather_is_no_conflict`;
  `conflict_asks_then_runs` (request names room_3 → ASK text; a yes → the unchanged mission is what is carded).
- [ ] **Step 2: Run** — Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run; build** — Expected: pass.
- [ ] **Step 5: Commit** `feat(planner): place preferences in plans`.

### Task 8: Live check (Webots, owner present) and the LLM eval

**Files:**
- Modify: `language_agent/tests/check_llm_tools.py` (cases: "never go into the bathroom" → human_claim prefers
  avoid_room never always; "rather not use door_2" → avoid_door rather; "go slower" → NOT a place preference)

- [ ] **Step 1:** CLAIM Webots with the room and objects sessions; warm start (`CONCEPT_WT` set to the worktree).
- [ ] **Step 2:** In the chat: "never go into the bathroom" → card → yes. Expected: `ltom_pref_*` node on the working
  graph; the controller log shows `pref` terms on bathroom offers; the robot explores the other rooms and does not enter
  it (watch 10 min).
- [ ] **Step 3:** "go to the bathroom" → the conflict card; yes → it goes. "forget that" → the node disappears.
- [ ] **Step 4:** Restart LTOM → the always preference is back; a "for now" one is gone after the chat restarts.
- [ ] **Step 5:** Run `check_llm_tools.py` on gemma4:26b; unload the model; FREE Webots. Record results in the ledger.
