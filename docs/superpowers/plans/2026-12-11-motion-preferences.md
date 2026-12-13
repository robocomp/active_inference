# Motion Preferences (step 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The person says how the robot should move: "go slower", "don't go faster than 0.3", "turn more gently", "keep
1 m away from the table", "when passing by that chair, slow down". They confirm it on a card. The controller then moves that way because breaking the preference
costs nats in its motion choice, not because of a hard cap.

**Architecture:** Step 1 (place preferences, main f13fb464) built the transport this plan reuses: the `prefers` claim,
LTOM's HumanBook, the `ltom_pref_<n>` nodes on the working graph, and `preference_graph.h`. This plan adds four kinds
(`max_speed`, `max_turn_rate`, `clearance`, `slow_near`), each with a numeric value (new attributes `pref_value` and,
for `slow_near`, `pref_radius`), and one pure
header, `common/preferences/motion_preferences.h`, that holds the cost form. The controller uses it in two places:
- **Local policy:** a per-candidate cost term.
- **Spline tracker:** the speed that minimises the same cost. The tracker has no candidate search, so its limit is the
  minimiser of that cost, not a separate cap.

`clearance` becomes a spatial cost density, read by both the policy's cost-to-go and the route optimiser. `slow_near` is
the speed cost weighted by a smooth proximity kernel around one object: the policy pays it per candidate at the
candidate's position, and the spline tracker's speed profile takes its minimiser along the route. It is attached to the
object (its memory uid), not to the spot, so it follows the chair if the chair is moved (owner, 12-11).

**Tech Stack:** C++23, Qt6 Core, cortex DSR (type-attributed attributes), standalone g++ controller tests (`CHECK`
macro), `common/preferences/tests/run_tests.sh`, `ltom_agent/tests` (CMake), `language_agent/tests/run_tests.sh`.

**Spec:** `docs/superpowers/specs/2026-12-08-person-preferences-design.md` (§1 "How it moves", §2, §4, §5, §6). Step 1's
plan, `docs/superpowers/plans/2026-12-08-place-preferences.md`, is the pattern this plan follows.

## Global Constraints

- A motion preference is a cost in nats inside the motion choice, never a cap. The spec says: "The controller reads the
  motion preferences into its motion cost (speed, clearance, turn rate as preferred values with precisions), not as caps".
- Two sources must never price the same thing (spec anti-goal). The machine limits (`MaxAdvSpeed`, `MaxRotSpeed`,
  `robot_max_rot_speed`) and the safety envelope stay as they are and are not preferences (spec non-goal).
- The person sees the number before it is stored, and the LLM never sets one unseen (spec §2). "Slower" with no number
  becomes a stated fraction of the reference speed, and that fraction is shown on the card.
- Type-attributed DSR access only. The new attribute `pref_value` needs a cortex `REGISTER_TYPE`, and the **owner
  reinstalls cortex** (never `sudo cp`). Plan B's Task 0 can be installed in the same reinstall.
- No DSR signals are connected. The controller polls `ltom_pref_*` where it already does (`update_pref_term`).
- Parse with `std::from_chars`, and write data files through `imbue(std::locale::classic())`.
- Builds at `-j8`. Work in the worktree `active_inference.worktrees/motion-prefs` on branch `feat/motion-preferences`,
  off main.
  - main has the owner's uncommitted `controller/src/controller_session.cpp`. The worktree does not carry it, so expect
    to rebase over it at merge.
- Commit per task. No merge or push without the owner.

## Review Focus

1. The person says "slower" twice. The second preference must replace the first (latest per (kind, target)), never
   compound to a quarter of the speed. Test `second_slower_replaces_first` (Task 2).
2. A clearance preference names a table that is not live now (another room, or not yet re-seen). It must cost nothing and
   must not crash, and it applies again when the table is live. Test `clearance_absent_object_costs_nothing` (Task 4).
3. The preferred speed is above the machine limit ("go at 2 m/s"). The robot keeps its machine limit, and the card says
   so. Test `preferred_speed_above_machine_limit` (Task 1) and the card text (Task 5).
4. "Keep away from the table" while the only way to the goal passes within the stated distance. The robot still gets
   there; the cost makes it slower or wider, never "unreachable". Test `clearance_never_blocks_the_only_passage`
   (Task 4).
5. "Forget that" restores the old speed on the next cycle, with no restart. Test `forget_restores_speed` (Task 3).
6. "Slow down by that chair": far from the chair the robot drives at its normal speed, with no step at any distance. Tests
   `slow_near_far_is_machine_speed` and `slow_near_is_smooth` (Task 1).

---

### Task 0: Cortex attribute (owner reinstalls)

**Files:**
- Modify: `/home/pbustos/robocomp/components/cortex/core/include/dsr/core/types/type_checking/dsr_attr_name.h`, after
  `pref_said_ms`.

- [ ] **Step 1:** Add `REGISTER_TYPE(pref_value, float, false)  // m/s (max_speed, slow_near), rad/s (max_turn_rate), m (clearance); absent for place kinds`
  and `REGISTER_TYPE(pref_radius, float, false)  // m: slow_near's proximity width; absent otherwise`, and extend the
  comment block above `pref_kind` with the four new kinds.
- [ ] **Step 2:** Commit it in cortex on `development` (the owner's branch rule: no side branches in cortex). Ask the
  owner to reinstall, and wait for that before building Task 3 or later.

### Task 1: The motion preference model (pure header)

**Files:**
- Modify: `common/preferences/place_preferences.h`
  - `Kind` gains `max_speed`, `max_turn_rate`, `clearance` and `slow_near`.
  - `PlacePreference` gains `float value = 0.f` and `float radius = 0.f`.
  - `encode_claim` writes a 5th field, the value, and for `slow_near` a 6th, the radius. `decode_claim` accepts 4 fields
    (place kinds, value 0), 5, or 6 (`slow_near` only).
  - `place_cost_nats` ignores motion kinds.
  - `preference_words` covers the new kinds.
- Create: `common/preferences/motion_preferences.h`
- Test: `common/preferences/tests/test_motion_preferences.cpp` (added to `run_tests.sh`)

**Interfaces:**
- Produces:
  - `constexpr float overshoot_tolerance(Level)`: rather 0.30, dont 0.10, never 0.02.
  - `struct MotionPrefs { std::optional<float> v_pref, w_pref; Level v_level, w_level; std::vector<Clearance> clear; std::vector<SlowNear> slow; }`,
    where `struct Clearance { std::string object; float d; Level level; }` and
    `struct SlowNear { std::string object; float v; float radius; Level level; }`.
  - `MotionPrefs motion_prefs(std::span<const PlacePreference>)`: takes the latest per (kind, target), as listed.
  - `float speed_cost_nats(float v, float v_pref, Level, float k_credit)`
  - `float preferred_speed(float v_pref, Level, float v_machine)`
  - `float turn_cost_nats(float w, float w_pref, Level, float k_credit, float body_radius_m)`
  - `float clearance_density_nats_per_m(float dist_to_object_m, const Clearance&)`
  - `float proximity_weight(float dist_m, float radius_m)`, which is `exp(−½·(dist/radius)²)`, `dist` measured to the
    object's footprint.
  - `float slow_near_cost_nats(float v, float dist_m, const SlowNear&, float k_credit)`, which is
    `proximity_weight · speed_cost_nats(v, s.v, s.level, k_credit)`.
  - `float slow_near_speed(float dist_m, const SlowNear&, float v_machine)`, its minimiser:
    `min(v_machine, s.v·(1 + tol/w))`, with `w → 0` giving `v_machine`.

**The cost form (decided here, spec "left to the builder").** The policy's score credits progress at
`k_credit = horizon_s / progress_scale_m` nats per (m/s). The preference is the one-sided Gaussian
`speed_cost = k_credit·(v − v_pref)₊² / (2·tol·v_pref)`, where `tol = overshoot_tolerance(level)`. Its minimum under the
progress credit is at exactly `v* = v_pref·(1 + tol)`, whatever `k_credit` is. So the card can say "about 0.33 m/s at
most" for "dont" at 0.3, and the tracker uses that same `v*` (`preferred_speed`), capped at `v_machine`.
- **Turn rate:** the same form, with the credit scaled by `body_radius_m`. That is the arc a point of the outline sweeps
  per radian, the progress turning buys. `w* = w_pref·(1 + tol)`.
- **Clearance:** a density `½·((d − dist)₊ / (tol·d))²` nats per metre travelled.
- **Slow near an object:** the speed cost times the proximity weight. The precision falls smoothly with distance, so the
  minimiser `v*(dist) = v·(1 + tol/w(dist))` is the stated speed beside the object and rises to the machine speed far
  from it. There is no zone edge. The radius ("about a metre") is shown on the card.

★Model constants, flagged: the three tolerances. They are argued as how much over the stated value the person tolerates
for a gain in progress. They are shown on the card.

- [ ] **Step 1: Write the failing tests.** Each test fails until the new code exists.
  ```cpp
  // speed_minimiser_is_v_pref_times_one_plus_tol: scan v in [0,1] step 1e-4 with cost = speed_cost_nats - k*v, k=15:
  //   argmin within 1e-3 of 0.3*1.10 for (0.3, dont); of 0.3*1.02 for never; of 0.3*1.30 for rather
  // speed_below_pref_costs_nothing: speed_cost_nats(0.2f, 0.3f, Level::dont, 15.f) == 0
  // preferred_speed_above_machine_limit: preferred_speed(2.0f, Level::dont, 0.6f) == 0.6f
  // clearance_density_zero_outside_d: clearance_density_nats_per_m(1.2f, {"table_3", 1.0f, Level::dont}) == 0
  // clearance_density_half_nat_at_tol: clearance_density_nats_per_m(0.9f, {"table_3", 1.0f, Level::dont}) ≈ 0.5 (1e-5)
  // claim_round_trip_with_value: decode_claim(encode_claim({max_speed,"self",dont,always,.value=0.3f})) has value 0.3
  // legacy_four_field_claim_decodes: decode_claim("avoid_room|room_3|never|always") has value 0
  // place_cost_ignores_motion_kinds: place_cost_nats({max_speed pref}, Place{.room_key=3}) == 0
  // motion_prefs_latest_wins: two max_speed prefs (0.4 then 0.2, later said_ms) -> v_pref == 0.2
  // slow_near_far_is_machine_speed: slow_near_speed(5.f, {"chair_3",0.3f,1.f,dont}, 0.6f) == 0.6f;
  //   slow_near_speed(0.f, same, 0.6f) ≈ 0.33 (1e-4)
  // slow_near_minimiser_at_one_radius: argmin over v of slow_near_cost_nats(v,1.f,s,15)-15v ≈ 0.3*(1+0.1/e^-0.5) = 0.3494 (1e-3)
  // slow_near_is_smooth: slow_near_speed over dist 0..5 m step 0.01: no consecutive step above 0.02 m/s
  // slow_near_claim_round_trip: decode_claim(encode_claim({slow_near,"mem:41",dont,always,.value=0.3f,.radius=1.f}))
  //   keeps value and radius
  ```
  The target of `max_speed` and `max_turn_rate` is the literal `"self"`. The targets of `clearance` and `slow_near` are the
  object's live node name (Task 3 explains how LTOM keeps it current).
- [ ] **Step 2:** Run `bash common/preferences/tests/run_tests.sh`. Expected: compile errors or FAIL for the new tests.
- [ ] **Step 3:** Implement. `decode_claim` must parse the value with `std::from_chars`.
- [ ] **Step 4:** Run the same script. Expected: all tests PASS, including the existing `test_place_preferences`.
- [ ] **Step 5:** Commit `feat(preferences): motion preference kinds, value and cost form`.

### Task 2: LTOM keeps motion preferences

**Files:**
- Modify:
  - `ltom_agent/src/human.cpp`: the `prefers` case takes the value. The key is `(kind, target)`, as now.
  - `ltom_agent/src/repertory_io.cpp`: save and load `value`, written through the classic locale. Older files load with
    value 0.
- Test: `ltom_agent/tests/test_human.cpp`, `test_repertory_io.cpp`

**Interfaces:**
- Consumes: Task 1 `encode_claim`/`decode_claim` with value.
- Produces: `HumanBook::active_preferences()` returns motion kinds with their value.

- [ ] **Step 1: Write the failing tests.**
  - `second_slower_replaces_first`: apply `prefers "max_speed|self|dont|always|0.3"`, then `…|0.15`. Then
    `active_preferences().size() == 1` and `value == 0.15f`.
  - `motion_pref_survives_save_load`: save and load, value 0.15 kept to 1e-6, under `std::setlocale(LC_ALL, "")`.
  - `session_motion_pref_not_saved`: scope `now` is not in the saved file.
- [ ] **Step 2:** Run `cmake --build ltom_agent/tests/build -j8 && ltom_agent/tests/run_pref_tests.sh`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5:** Commit `feat(ltom): keep motion preferences`.

### Task 3: LTOM publishes the value; clearance targets follow the live object

**Files:**
- Modify:
  - `ltom_agent/src/pref_publisher.cpp`: write `pref_value` for the motion kinds, and `pref_radius` for `slow_near`.
  - `common/preferences/preference_graph.h`: read `pref_value` and `pref_radius` when present.
  - `ltom_agent/src/specificworker.cpp`: before `sync`, rewrite each clearance and slow_near target from the memory uid to the live
    node that LTOM currently associates with it, or `""` when it is not live.
- Test: `ltom_agent/tests/test_pref_publisher.cpp`

**Decision:** the claim stores the object as `mem:<memory uid>`. That is the stable identity across restarts; node names
are not. LTOM already knows which live node continues a memory, through the same association that `ltom_recall_*` uses.
The published `pref_target` is that live node's name, so the controller never needs LTOM's ids.

- [ ] **Step 1: Write the failing tests.**
  - `publishes_pref_value`: a max_speed preference with 0.3 gives a node with `pref_value` 0.3.
  - `clearance_target_follows_live_node`: memory uid 7 maps to `table_3`, so the node's `pref_target` is `"table_3"`.
    With no mapping it is `""`.
  - `slow_near_follows_the_chair`: memory uid 41 maps to `chair_3`, then (after a restart) to `chair_9`. The target
    follows, and the value and radius are unchanged.
  - `forget_restores_speed`: forget `pref:max_speed:self`, and the node is gone after the next `sync`.
- [ ] **Step 2:** Run the Task 2 command. Expected: FAIL.
- [ ] **Step 3:** Implement `std::string live_name_for_memory(std::uint64_t mem_uid) const` on whatever already holds
  the live↔memory association in LTOM. Reuse it; do not build a second association.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit `feat(ltom): publish motion preferences on the working graph`.

### Task 4: The controller pays the motion cost

**Files:**
- Modify:
  - `controller/src/local_policy/local_policy.h`: `PolicyInput` gains `float v_pref = 0, w_pref = 0;` (0 = none), the
    levels, and `float body_radius_m`.
  - `controller/src/local_policy/local_policy.cpp`: add `speed_cost_nats + turn_cost_nats` to each candidate's score.
    Add `slow_near_cost_nats` too, at the candidate rollout's smallest distance to each slow_near footprint.
    `PolicyInput` carries the footprints as `std::vector<std::pair<SlowNear, Footprint>>`.
    This sits next to the `kReversePrice` deduction at `:368` and `:540`, in the same units.
  - `controller/src/controller_policy_drive.cpp:266-335`:
    - fill the new `PolicyInput` fields;
    - add `clearance_density_nats_per_m × progress_scale_m` (nats to metres-equivalent, the policy's own conversion)
      to the `extra_cost_m` density.
  - `controller/src/route_optimizer.h/.cpp`: config gains
    `std::function<float(const Eigen::Vector2f&)> extra_density;`. It is integrated along the route as a new
    `E_pref` term, with weight 1, in nats.
  - `controller/src/controller_world_model.cpp` `update_pref_term()`:
    - also build `MotionPrefs` (Task 1);
    - resolve each clearance object to a world-frame footprint: RT pose plus `obj_width_m`/`obj_depth_m`, through the
      main-thread inner-eigen instance, optional checked;
    - expose `const MotionPrefs& motion_prefs()` and a `distance_to(footprint, p)` helper.
  - `controller/src/controller_session.cpp`, where `set_speed_limit` is applied (`:6447`): the tracker limit becomes
    `min(clearance_speed_limit, preferred_speed(...))`.
    - Do the same for `max_rot`.
  - `controller/src/route_spline.cpp:557-570`, the along-curve speed profile: the limit at each sample becomes the
    minimum of the existing limit and `slow_near_speed(dist(sample))` over the slow_near footprints. The existing
    deceleration pass then starts the slowdown before the object.
    - Log `[motion-pref] v* … w* …` on change.
- Test: create `controller/tests/test_policy_speed_pref.cpp` (build line in its header, after `test_policy_reverse.cpp`)
  and `controller/tests/test_route_pref_density.cpp`.

**Interfaces:**
- Consumes: Task 1 functions, and Task 3's nodes through `load_place_preferences`.

- [ ] **Step 1: Write the failing tests**, using `test_policy_reverse.cpp`'s `Scene` and `limits()`.
  - `open_floor_speed_follows_preference`: straight goal 4 m ahead, `v_max` 0.6, v_pref 0.3, dont. The chosen `v` is in
    [0.30, 0.36]. With no preference it is > 0.5.
  - `never_is_tighter_than_rather`: chosen v(never) < chosen v(rather).
  - `clearance_never_blocks_the_only_passage`: in a 1.2 m corridor past a table footprint, with clearance 1.0 m never,
    the closed-loop `sim2d` run reaches the goal.
  - `clearance_absent_object_costs_nothing`: a clearance pref with target `""` gives `extra_density ≡ 0`.
  - `route_bends_away_from_preferred_object`: optimise a straight route passing 0.5 m from a footprint, with clearance
    1.0 m dont. The minimum distance rises by more than 0.1 m against the same route without the preference.
  - `slow_near_route_profile_dips_at_chair`: a straight route passing 0.3 m from a chair footprint, slow_near 0.3 m/s,
    radius 1 m, dont, `v_machine` 0.6. Profile speed at the closest point ≤ 0.36. At 4 m from the chair ≥ 0.55. At 0.5 m
    before the closest point < 0.5, so the slowdown starts before it.
  - `slow_near_policy_slows_beside_chair`: the policy's chosen `v` with the robot beside the chair is in [0.30, 0.36].
    At 4 m from it, > 0.5.
- [ ] **Step 2:** Build and run each with the g++ line in its header. Expected: FAIL. The fields do not exist yet.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the new tests, then the existing ones: `test_policy_reverse`, `test_local_policy`,
  `test_policy_scenarios`, `test_route_clearance_barrier`. Expected: all PASS, and the existing ones unchanged.
- [ ] **Step 5:** Build the controller with `cbuild -j8` in the worktree. Expected: it links.
- [ ] **Step 6:** Commit `feat(controller): motion preferences in the policy, tracker and route costs`.

### Task 5: The chat: card, words, STATE line

**Files:**
- Modify:
  - `language_agent/src/chat_session.cpp`, in the `human_claim` tool definition (`:733-772`) and in `do_human_claim`'s
    `prefers` branch (`:1972`):
    - `pref` enum gains `max_speed`, `max_turn_rate`, `clearance` and `slow_near`;
    - new number parameters `value` and `radius` (slow_near; default 1.0 m when the person gives none, shown on the card);
    - drop "NOT for how to move" from the description.
  - `language_agent/src/human_claim.h`: read-back and recorded words.
  - `language_agent/etc/config.toml`: `[Motion] reference_speed_mps = 0.6` and `reference_turn_rps = 1.0`. They mirror
    the controller's `MaxAdvSpeed`/`MaxRotSpeed`, with a comment that says so. `slower_fraction = 0.5`.
- Test: `language_agent/tests/test_human_claim.cpp`, and cases in `check_llm_tools.py`.

**Decisions:**
- With no `value`, max_speed is `slower_fraction × reference_speed_mps`; max_turn_rate is handled the same way.
- Clearance and slow_near resolve `object` through `claim_candidates`, exactly as `owns` does: an ambiguity returns ASK, and an object
  without a memory uid is refused. The stored target is `mem:<uid>`.
- A value above the reference is kept. The card then says "that is above what I can do (0.6 m/s); I will stay at 0.6".
- The card example (dont, 0.3): "you want me to move no faster than 0.30 m/s; when it saves time I may go up to
  0.33 (\"please don't\"). Keep it always?"

- [ ] **Step 1: Write the failing tests.**
  - `readback_max_speed_shows_number_and_tolerance`: the text has "0.30 m/s" and "0.33".
  - `readback_speed_above_reference_says_so`
  - `readback_clearance_names_object_and_distance`
  - `readback_slow_near`: "near chair_36 (the yellow one) move no faster than 0.30 m/s, within about 1.0 m" (with
    the tolerance clause as for max_speed).
  - `slower_without_number_is_half_reference`: value 0.30.
  - The STATE line for a max_speed preference: `"preferences: … no faster than 0.30 m/s"`.
- [ ] **Step 2:** Run `bash language_agent/tests/run_tests.sh`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS. Then add 5 cases to `check_llm_tools.py`: "go slower", "don't go faster than
  0.3", "keep a metre from the table", "when passing by that chair, slow down", and "go to the kitchen" (which must not call `prefers`). Run it with ollama, then
  unload ollama.
- [ ] **Step 5:** Commit `feat(chat): state a motion preference`.

### Task 6: Live check (Webots, owner present; CLAIM Webots first)

- [ ] Run a warm-start tour, leg 1, with no preference. Record `mean_speed_mps` from `mission_metrics.csv`.
- [ ] Say "go slower, please". Confirm. Next leg: `mean_speed_mps` falls and `[motion-pref] v*` is logged. Then say
  "forget that". The following leg returns to the baseline ±10 %.
- [ ] Say "keep a metre away from the table". Confirm. The route's minimum distance to the table rises (`min_clearance`
  per leg, together with the logged footprint distance).
- [ ] Say "when passing by that chair, slow down". Confirm. On the next pass the logged speed dips beside the chair and
  recovers after it. Restart LTOM and the controller, then drive past the chair again: the dip repeats with no new
  words. That is the "sticks" check.
- [ ] `what_i_learned` lists the preferences with their dates.
- [ ] Unload ollama and FREE Webots. Report the numbers to the owner. Do not merge.
