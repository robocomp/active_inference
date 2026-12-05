# Glimpse → Unexplained Thing → Go-Look Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

> **Status:** written 2026-11-22, NOT scheduled (owner: "we will not implement it now").

**Goal:** A new small agent, `unexplained_agent`, turns glimpses no live object explains into one shared "unexplained thing" node per place, offers a go-look affordance valued in nats, and lets the concept agents complete the birth through their unchanged strict path.

**Architecture:** A pure, DSR-free belief library (association, position, existence, class, gain, standpoint) carries all the inference and is unit-tested first. A thin agent (presence, media-plane mask input, graph read/write, `rc::ObjectAffordance`) wraps it. The controller only gains one contract case.

**Tech Stack:** C++23, Qt6, cortex DSR, Eigen, FastDDS media plane (`common/media_transport`, `common/mask_ingestor`), shared `common/` headers.

**Spec:** `docs/superpowers/specs/2026-11-22-glimpse-attention-design.md` (read its "Builder-check answers" section too).

## Global Constraints

- No thresholds or gates: explanation is the MAP of a posterior; removal is `common/existence_belief`'s own `RemovalPolicy` (CLAUDE.md).
- No glimpse may create an `object` node; the agent creates only `metaconcept` nodes named `unexplained_<n>`.
- No change to `InstanceTracker`, `birth_evidence.h`, the retina, or any concept agent's birth rule.
- Agent id **32**; `[Owns]` = `unexplained_agent 32, unexplained_*`; graceful cleanup + startup stale-sweep in `initialize()` AND first `on_operating_enter`.
- Type-attributed DSR attributes only; no `runtime_checked_*`; no `Qt::DirectConnection` (connect no signals: poll).
- Media subscribers via `rc::media::make_image_subscriber_from_graph`, created on the main thread after the graph is loaded.
- Presence protocol copied from bottle_concept, degraded debounce ~3000 ms.
- `std::from_chars` for parsing files; write files through `imbue(std::locale::classic())`; harnesses that parse agent data call `std::setlocale(LC_ALL, "")`.
- C++23 containers/algorithms; `and`/`or`/`not`. Builds `-j8` (or `-j4` if another `cc1plus` runs); no `-march=native`, no `-DEIGEN_MAX_ALIGN_BYTES=0`.
- Commit only when the owner asks; merging needs the owner's word.

## Review Focus

1. A glimpse of class A landing on a live object of class B (YOLO calls the table a chair): it must be explained by the table when position says so, raising nothing.
2. Bearing-only ricoh glimpses all from one robot position: the node's range variance must stay large (no collapse onto the nominal range).
3. The same thing seen by the ZED and the ricoh in one frame: one node, not two.
4. A glimpse through an open door (point outside the current room polygon): no node in this room.
5. The robot leaves the room while executing a go-look: the node and its affordance go with the room; the controller is left with no dangling claim.

---

## File Structure

```
unexplained_agent/
  CMakeLists.txt, etc/config.toml, src/CMakeLists.txt         (from the bottle_concept skeleton, stripped)
  src/main.cpp, src/specificworker.{h,cpp}                     presence, compute cycle, cleanup
  src/glimpse.h                                                Glimpse (a normalised detection) + from MaskSlice
  src/unexplained_belief.{h,cpp}                               Thing; associate; point/bearing/class/absence updates; merge
  src/go_look.{h,cpp}                                          expected_gain; best_standpoint
  src/graph_io.{h,cpp}                                         explainers from the graph; publish/remove nodes
  tests/CMakeLists.txt, tests/test_unexplained_belief.cpp, tests/test_go_look.cpp,
  tests/test_replay_perm2.cpp, tests/data/perm2_chair_dets.csv
common/affordance_protocol/affordance_protocol.h               + "unexplained" contract case
common/affordance_protocol/tests/…                             + its test
cortex core/include/dsr/core/types/type_checking/dsr_attr_name.h   + 3 REGISTER_TYPE lines (owner reinstalls)
room_concept/estimation_scripts/scripts/concept_agents.sh      + launch unexplained_agent with LTOM-style flag
CONCEPT_AGENT_LIFECYCLE.md                                     + conformance row
```

---

### Task 1: Cortex attributes (then STOP for the owner's reinstall)

**Files:** Modify: cortex `core/include/dsr/core/types/type_checking/dsr_attr_name.h` (in the cortex checkout, a branch; never `sudo cp`).

**Interfaces — Produces:**
- `unexplained_class_names_att` : `std::string` — comma-separated class names, in the manifest's order.
- `unexplained_class_probs_att` : `std::reference_wrapper<const std::vector<float>>` — aligned probabilities.
- `unexplained_settled_att` : `float` — 1 when a birth has explained the node or its existence has fallen; else 0.

- [ ] **Step 1:** Add the three `REGISTER_TYPE(…, false)` lines with a comment block naming `unexplained_agent` as writer and the controller's contract as the reader of `unexplained_settled`.
- [ ] **Step 2:** Commit on a cortex branch; tell the owner a reinstall is needed. Tasks 2–4 do not need it; Tasks 5–8 do.

### Task 2: The pure belief

**Files:** Create `unexplained_agent/src/glimpse.h`, `unexplained_agent/src/unexplained_belief.{h,cpp}`, `unexplained_agent/tests/CMakeLists.txt` (pattern: `ltom_agent/tests/CMakeLists.txt`), `unexplained_agent/tests/test_unexplained_belief.cpp`.

**Interfaces — Produces:**
```cpp
namespace ux {
enum class Source { zed, ricoh };
struct Glimpse { Source src; std::string label; float confidence; std::optional<Eigen::Vector2f> xy; Eigen::Matrix2f xy_cov;
                 float azimuth_room_rad; float range_m; Eigen::Vector2f robot_xy; std::int64_t frame_id; };
struct Explainer { std::uint64_t id; Eigen::Vector2f mu; Eigen::Matrix2f cov; std::string cls; };   // a live object or recall
struct Thing { std::uint32_t n; Eigen::Vector2f mu; Eigen::Matrix2f cov; rc::exist::ExistenceBelief exist;
               std::vector<float> class_p; };                                                       // class_p aligned with Params::classes
struct Params { std::vector<std::string> classes; float room_area_m2 = 20.f; float bearing_sigma_rad = 0.05f;
                float range_sigma_frac = 0.5f; rc::birth::Detectability detect; };
struct Assoc { enum Kind { explained, thing, fresh } kind; std::size_t index; };
Assoc associate(const Glimpse&, std::span<const Explainer>, std::span<const Thing>, const Params&);
float reliability(const Glimpse&, const Params&);            // rc::birth::observation_weight(confidence, range)
void  update_position(Thing&, const Glimpse&, const Params&); // point: Kalman; bearing: along-ray variance kept
void  update_class(Thing&, const Glimpse&, const Params&);    // likelihood conf on label, (1-conf)/(K-1) elsewhere
void  absence(Thing&, float p_detect, const Params&);        // ExistenceBelief::integrate(p_detect, negative ratio)
Thing fresh(std::uint32_t n, const Glimpse&, const Params&);
bool  same_place(const Thing&, const Thing&, const Params&);  // MAP of {same, two} under the location model
}
```
`associate` scores every explainer and thing with `rc::atlas::location_log_lik` (`common/view_atlas/view_atlas.h`, π_move = 0 for live objects) plus the class log-likelihood of the label under the candidate's class (explainer: one-hot; thing: `class_p`), against "fresh" at `log(1/room_area)` + the label's uniform class term; returns the MAP. A bearing-only glimpse scores by the angular likelihood `peripheral_channel.h` uses.

- [ ] **Step 1: Write the failing tests** (names and assertions):
  - `explained_by_live_object_of_other_class`: table explainer at (1,1); chair glimpse at (1.05,1), conf 0.4 → `kind == explained`.
  - `fresh_far_from_everything`: chair glimpse at (3,3), explainers at (1,1) → `kind == fresh`.
  - `repeated_glimpses_feed_one_thing`: five glimpses within 0.1 m → after `fresh` + 4 updates, one thing, `exist.p_exists()` strictly increasing.
  - `bearing_only_keeps_range_variance`: ten ricoh bearings to (3,0) all from robot (0,0) → largest eigenvalue of `cov` ≥ 0.25 m² (along the ray); bearings from (0,0) and (0,2) → both eigenvalues < 0.05 m².
  - `label_change_is_evidence`: 3 "chair" glimpses conf 0.5 then 6 "table" conf 0.5 → `class_p[table] > class_p[chair]`.
  - `absence_weighted_by_p_detect`: `absence(t, 0)` leaves `exist.logodds()` unchanged; `absence(t, 0.9)` lowers it.
  - `weak_glimpse_low_existence`: `fresh` from conf 0.1 at 6 m → `exist.p_exists() < fresh(conf 0.6 at 2 m).exist.p_exists()`.
  - `zed_and_ricoh_same_frame_one_thing` (Review Focus 3): ZED point (2,2) and ricoh bearing through (2,2) in one frame → second associates to the first's thing.
- [ ] **Step 2:** Run `cmake -S unexplained_agent/tests -B unexplained_agent/tests/build && make -C unexplained_agent/tests/build -j8 test_unexplained_belief && unexplained_agent/tests/build/test_unexplained_belief` → FAIL (undefined symbols / failing CHECKs).
- [ ] **Step 3:** Implement the interfaces above.
- [ ] **Step 4:** Rerun → `test_unexplained_belief: all passed`.
- [ ] **Step 5:** Commit `unexplained_agent: pure belief (association, position, existence, class)`.

### Task 3: Gain and standpoint

**Files:** Create `unexplained_agent/src/go_look.{h,cpp}`, `unexplained_agent/tests/test_go_look.cpp`.

**Interfaces — Consumes:** `ux::Thing`, `ux::Params` (Task 2); `rc::card::Card`, `rc::card::World`, `rc::card::evaluate` (`common/perception_card/evaluator.h`).
**Produces:**
```cpp
namespace ux {
float p_detect_mixture(const Thing&, std::span<const rc::card::Card> cards, const rc::card::World&, rc::card::Viewpoint, const Params&);
float expected_gain(const Thing&, float p_detect);   // nats: p_detect·[H_b(p_exists) + p_exists·H(class_p)]
struct Standpoint { float x, y, yaw, p_detect; };
std::optional<Standpoint> best_standpoint(const Thing&, std::span<const rc::card::Card>, const rc::card::World&,
                                          std::span<const Eigen::Vector2f> room_polygon, const Params&);
}
```
`best_standpoint` samples a ring of viewpoints around `mu` inside the polygon (facing `mu`), returns the max of `p_detect_mixture`; nullopt when the polygon has < 3 vertices.

- [ ] **Step 1: Failing tests:** `gain_zero_when_certain` (p_exists→1, class one-hot → gain < 1e-3); `gain_scales_with_p_detect` (gain(0.9) > gain(0.3) > gain(0) == 0); `gain_in_nats_range` (fresh thing from a conf-0.5 glimpse, p_detect 0.9 → 0.1 ≤ gain ≤ 5, the live affordance range); `standpoint_inside_room_and_facing` (square room, thing at centre → standpoint inside polygon, yaw within 0.05 rad of the bearing to `mu`); `no_polygon_no_standpoint`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → `test_go_look: all passed`.
- [ ] **Step 5:** Commit `unexplained_agent: go-look gain (nats) and standpoint`.

### Task 4: The "unexplained" contract

**Files:** Modify `common/affordance_protocol/affordance_protocol.h` (`default_contract_for`); test beside the existing affordance-protocol tests.

**Produces:** `default_contract_for("unexplained")` = `Contract::reach().until("unexplained_settled", GE, 0.5f).stable(1).timeout_s(15).on_fail(OnFail::Abandon)`.

- [ ] **Step 1: Failing test** `unexplained_contract_is_not_generic`: policy == Reach, one clause on `unexplained_settled` GE 0.5, timeout_ms == 15000, on_fail == Abandon.
- [ ] **Step 2:** Run → FAIL (falls through to generic reach, no clause). **Step 3:** Add the case with a comment naming the spec. **Step 4:** Run → PASS, plus the existing protocol tests.
- [ ] **Step 5:** Commit `affordance_protocol: unexplained go-look contract`.

### Task 5: Agent skeleton (needs Task 1's reinstall)

**Files:** Create `unexplained_agent/` from the bottle_concept skeleton with everything bottle-specific removed (belief, fitter, model, projection, scene graph); `etc/config.toml` with `[Agent] id = 32`, `name = "unexplained_agent"`, `[Owns] nodes = ["unexplained_agent 32", "unexplained_*"]`, `[Unexplained] classes = [chair, table, bottle, cabinet, refrigerator, hood, nightstand, bed, toilet]`.

- [ ] **Step 1:** Build with `cbuild` (`-j8`). Expected: links, no warnings from the new sources.
- [ ] **Step 2: Smoke test** (Webots claimed from the peers): start with the fleet; expect `[Presence] … Ready`, `[SM] -> Operating`; SIGTERM → `[Graph] node 'unexplained_agent 32' deleted`; graph has no `unexplained_*` left.
- [ ] **Step 3:** Commit `unexplained_agent: skeleton (presence, cleanup, stale-sweep)`.

### Task 6: Graph side and the compute cycle

**Files:** Create `unexplained_agent/src/graph_io.{h,cpp}`; modify `specificworker.cpp`.

**Interfaces — Consumes:** Tasks 1–4. **Produces:**
```cpp
namespace ux {
std::vector<Explainer> explainers(DSR::DSRGraph&, std::uint64_t room_id);   // live `object` nodes + `ltom_recall_*` under the room
void publish(DSR::DSRGraph&, std::uint64_t room_id, const Thing&, const Params&, std::uint64_t& node_id);  // metaconcept + RT + rt_covariance + obj_exist_prob + class names/probs + object_subtype "unexplained"
void remove(DSR::DSRGraph&, std::uint64_t node_id);
}
```
Cycle (500 ms): current room → explainers → glimpses from `MaskIngestor` slices of manifest classes (a point outside `rc::room::birth_verdict`'s polygon is dropped — Review Focus 4) → associate/update → absence for every thing with `p_detect_mixture` from the current ZED viewpoint → merge `same_place` pairs → `RemovalPolicy` verdict removes a thing (write `unexplained_settled = 1` first, one cycle) → an `explained` association by a NEW explainer settles and removes its thing → `rc::ObjectAffordance::update({standpoint, gain})` per thing (`hold_offered()` when no standpoint) → on room change, remove every thing and its affordance (Review Focus 5).

- [ ] **Step 1: Failing graph test** `test_graph_io` (pattern: `ltom_agent/tests/test_graph_sightings.cpp` with a local graph from a json): publish a thing → node `unexplained_1` of type `metaconcept` under the room with all attributes; a live `object` node near it → `explainers()` returns it; `remove()` leaves no node and no edge.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement `graph_io` and the cycle. **Step 4:** Run → PASS; rebuild the agent.
- [ ] **Step 5:** Commit `unexplained_agent: graph side and compute cycle`.

### Task 7: Replay of the chair_1 case

**Files:** Create `unexplained_agent/tests/test_replay_perm2.cpp`, `unexplained_agent/tests/data/perm2_chair_dets.csv` (copy of the `ltom_perm2` run's `chair_concept/etc/chair_dets_log.csv`: `cycle,n_chair_slices,slice_idx,npts,conf,cx,cy,range,trunc_frac,motion_var`, room-frame points).

- [ ] **Step 1: Failing test** `chair_1_spot_raises_one_thing`: feed every row with `npts > 0` as a ZED point glimpse (label "chair", cov from `range`), explainers = chair_3 (−1.77,−2.46) and chair_4 (−2.65,−3.21) with 0.09 m² cov → at the end, exactly one thing within 0.4 m of (2.84,−2.07) with `exist.p_exists() > 0.5` and `class_p[chair]` the largest; no thing within 0.4 m of chair_3 or chair_4. (Parse with `std::from_chars`; call `std::setlocale(LC_ALL, "")`.)
- [ ] **Step 2:** Run → FAIL. **Step 3:** Fix what the replay exposes in Task 2's code (not the test). **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit `unexplained_agent: replay test on ltom_perm2's chair_1 detections`.

### Task 8: Live acceptance, launcher, lifecycle row

**Files:** Modify `room_concept/estimation_scripts/scripts/concept_agents.sh` (launch `unexplained_agent` when `UNEXPLAINED=1`, like `LTOM=1`); `CONCEPT_AGENT_LIFECYCLE.md` (conformance row: CREATE N/A — creates no object; UPDATE/REMOVE via existence_belief; OWNERSHIP id 32).

- [ ] **Step 1:** Claim Webots from the peers. Run a seeded return tour from fixture `three_rooms_objects1` with `UNEXPLAINED=1` (scratchpad runner `ltom_seeded_run.sh`, or `LTOM_SEED` once it exists).
- [ ] **Step 2: Expected in the logs:** an `unexplained_*` node raised near any spot glimpsed but not born; its affordance offered with a gain in 0.1–5; the controller selects it when it outranks room exploration; after the look the chair agent logs `BIRTH`/`RESURRECT` there and the node is removed with `unexplained_settled = 1`. No `unexplained_*` left after SIGTERM. Controller rates nominal (house rule: rates before features).
- [ ] **Step 3:** FREE Webots. Commit `unexplained_agent: launcher flag and lifecycle audit row` (with the run name in the message).
