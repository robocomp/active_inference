# Track a Person Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** On request, the robot keeps facing a person by turning in place, until it is told to stop or the person is lost.

**Architecture:** `human_concept` keeps a predictive belief of where the person is and offers `aff_<person>_track`, a pragmatic Orient affordance with a new `lasting` flag. The affordance node stays constant while executed; the controller reads the moving goal from the person node every cycle. A mission operation `track` and a chat tool start it.

**Tech Stack:** C++23, Eigen, Qt6, cortex/DSR, the shared code in `common/`; Python 3.12 for the experiment.

**Spec:** `docs/superpowers/specs/2026-12-27-track-and-follow-person-design.md`. This plan covers its step 1 and step 2 (`track`). `follow` gets its own plan after the experiment.

## Global Constraints

- Work in a worktree on branch `feat/track-person` from `main`. Never edit the main checkout. Merge and push only with the owner's word. Never commit other people's pending changes.
- Track starts only from a mission or chat order given by a person. `aff_kind` is always set, `value` is always 0. No configuration key can put it into the open contest. It is never resumed after a restart.
- `follow` is not built here, and nothing here may move the robot's position: track commands turning only.
- The controller contains no code about people. It executes a contract and reads named attributes.
- The person's true pose from Webots never enters the graph or any agent.
- No new thresholds. The physical parameters below are named, in the config, each with its unit and reason.
- Read parameters with `rc::cfg::Reader` or the agent's `getf`; parse numbers from files with `std::from_chars`; use `and`, `or`, `not`.
- DSR: type-attributed access only. No `Qt::DirectConnection`. Always test the optional returned by a transform.
- New attributes are registered with `REGISTER_TYPE` in headers under `common/`, as `common/human_recognition.h` does. Cortex is not changed or reinstalled.
- Yaw: `epistemic_target_yaw_rad` and every goal here is the FORWARD heading. The body angle is `facing_yaw_to_theta(yaw)`.
- Build with `cbuild` or `make -j8`, one agent at a time. Stop agents with SIGTERM or SIGINT, never `kill -9`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Review Focus

1. The person walks past close to the robot, so that the bearing changes faster than the robot can turn: it turns the short way at its limit and catches up; it does not oscillate or go round the long way. (Task 4)
2. `human_concept` stops or crashes while the robot is tracking: its attributes freeze. The robot stops turning within 1 s and the order ends as lost, instead of turning to a dead belief. (Task 4)
3. The person is not in the graph, or two people are: the order is refused with the reason, or the robot asks which. (Tasks 5 and 6)
4. The person stands within 0.3 m of the camera, where the bearing is undefined or jumps: the robot holds its heading. (Task 4)
5. "Stop" arrives while the robot turns, or in the cycle the affordance ends as lost: the base stops, and no claim is left as executing. (Task 4)

## Differences from the spec

- Loss. The spec ends the affordance when looking at the predicted place is no better than looking anywhere else. This plan compares two hypotheses, "still to be found by looking" and "gone", and ends when "gone" is the more probable. It is also a comparison inside the model, and it needs no search over headings.
- `aff_lasting` and the track attributes are registered in `common/`, so cortex stays as it is.

## Files

- `common/affordance_protocol/affordance_goal_parse.h`, `affordance_protocol.h`: `lasting`, `Outcome::Lost`.
- `common/human_recognition.h`: the attributes of the person's track.
- `human_concept/src/person_track.{h,cpp}` (new): the belief of where the person is. Eigen only.
- `human_concept/src/`: `human_instance.h`, `human_config.{h,cpp}`, `human_scene_graph.cpp`, `specificworker.cpp`: feed it, publish it, offer the affordance.
- `controller/src/lasting_goal.h` (new): from feedback attributes to a heading, and whether to go on. Pure.
- `controller/src/controller_approach_order.h`: the order learns which kind of affordance it names.
- `controller/src/controller_session.cpp`, `controller_policy_drive.cpp`, `specificworker.cpp`, `specificworker_mission.cpp`: execution.
- `common/mission/mission_ir.h`: the operation `track`.
- `language_agent/src/command_gate.h`, `chat_session.cpp`, `etc/system_prompt.md`: asking for it and stopping it.
- `tools/avatar_memory/`: the experiment.

---

### Task 1: A contract that lasts

**Files:**
- Modify: `common/affordance_protocol/affordance_goal_parse.h`, `common/affordance_protocol/affordance_protocol.h`
- Test: `common/affordance_protocol/goal_parse_test.cpp`, `common/affordance_manager/tests/affordance_protocol_test.cpp`

**Interfaces:**
- Produces: `bool Contract::lasting = false`; `ContractBuilder& lasting()`, which also sets `timeout_ms = 0`; attribute `aff_lasting` (bool); `bool ContractShape::lasting = false`; `Outcome::Lost`, wire word `"lost"`.
- A lasting contract uses the existing `valid_attr` as the reason to go on: while that attribute of the feedback node is at least 0.5 the affordance goes on, below it ends as `Lost`. 0.5 is where the producer's two hypotheses, "still here" and "gone", are equally likely.

- [ ] **Step 1: Write the failing tests** in `goal_parse_test.cpp`

```cpp
check("outcome lost round-trips", outcome_from(to_string(Outcome::Lost)) == Outcome::Lost);
const ContractShape ok{.stable_n = 1, .timeout_ms = 0.f, .is_orient = true, .lasting = true, .has_valid = true};
check("lasting: no clause and no timeout is legal", validate_contract(ok, {}).empty());
check("lasting without a reason to go on is reported", validate_contract(
      {.stable_n = 1, .is_orient = true, .lasting = true, .has_valid = false}, {}).size() == 1);
check("lasting with a completion clause is reported", validate_contract(ok, {{"x", CompareOp::GE, 1.f}}).size() == 1);
check("not lasting: timeout 0 is still reported", validate_contract({.stable_n = 1, .is_orient = true}, {}).size() == 1);
```

In `affordance_protocol_test.cpp`: a node written with `Contract::orient().valid("human_here_p").lasting()` reads back with `lasting == true`, `timeout_ms == 0`, `valid_attr == "human_here_p"`; a node written without it reads back `lasting == false`. And the owner's rule: a graph where the only affordance on offer has `aff_kind = "track"`, `epistemic_gain = 5`, `epistemic_pending = true` gives `select_target(graph) == nullopt`; after `set_required_name("aff_person_0_track")` it is selected. Repeat with `aff_kind = "follow"`.

- [ ] **Step 2: Run them.** `g++ -std=c++23 -O1 goal_parse_test.cpp -o /tmp/gp && /tmp/gp`. Expected: does not compile, no member `lasting`.
- [ ] **Step 3: Implement.** `ContractShape` gains `lasting` and `has_valid`, both default false and last in the struct. `REGISTER_TYPE(aff_lasting, bool, false)` in `affordance_protocol.h`. `write_contract` always writes it, `read_contract` reads it and treats a missing one as false.
- [ ] **Step 4: Run both tests**, the second through `common/affordance_manager/tests/build`. Expected: all pass, including the ones that existed.
- [ ] **Step 5: Commit** `feat(affordance): a lasting contract, ended by release or by loss`

---

### Task 2: Where the person is, seen or not

**Files:**
- Create: `human_concept/src/person_track.h`, `human_concept/src/person_track.cpp`
- Modify: `human_concept/cpp/CMakeLists.txt` (test `person_track_checks`, like `recognition_checks`), `human_concept/src/CMakeLists.txt`
- Test: `human_concept/tests/person_track.cpp`

**Interfaces:**
- Produces, in namespace `rc::human`:

```cpp
struct TrackParams
{
    float speed_sigma    = 0.8f;   // m/s, walking speed of a person: stationary spread of the velocity
    float speed_memory_s = 1.5f;   // s, how long a walking velocity persists
    float leave_rate     = 0.05f;  // 1/s, chance per second that an unseen person went out of reach of the camera
    float dropout_s      = 2.0f;   // s, persistence of detector dropouts (1.9 s seen in avatar run-01, person in view)
    float p_detect       = 0.9f;   // detection of a person fully in view
};
struct View { Eigen::Vector2f camera; float heading; float half_fov; };   // room frame, forward heading, rad
class PersonTrack
{
public:
    explicit PersonTrack(TrackParams p = {});
    void observe(double t, const Eigen::Vector2f& xy, const Eigen::Matrix2f& R);
    void miss(double t, const View& view);          // a fresh camera frame without this person
    bool started() const;
    Eigen::Vector4f state(double t) const;          // x, y, vx, vy predicted to t
    Eigen::Matrix4f covariance(double t) const;
    float here() const;                             // P(the person can still be found by looking)
};
```

- [ ] **Step 1: Write the failing tests** (plain `assert`, as `recognition.cpp`). R is `0.12²·I`, frames at 20 Hz.

```cpp
// a walk at 0.8 m/s along x for 3 s with 0.05 m noise (fixed seed): |v - (0.8,0)| < 0.2 at the end
// a person standing still for 5 s: |v| < 0.1
// after the walk, state(t+1): x advances 0.4 to 0.8 m; state(t+20): less than 1.5 m in all (a velocity does not last)
// covariance(t+2) position variance > covariance(t) position variance, and symmetric positive definite
// here() == 1 after observe(); it stays >= 0.5 for 1.9 s of misses while facing the person
// it falls below 0.5 between 2 and 5 s of misses while facing the person
// misses with the person behind the camera: here() >= 0.5 at 5 s, and < 0.5 at 20 s
// one observe() after loss: here() == 1 and the position is the observed one within 0.15 m
// a repeated or earlier time does not change the state and gives no NaN
```

- [ ] **Step 2: Run.** `cmake -S cpp -B build/core-tests && cmake --build build/core-tests -j3 && /usr/bin/ctest --test-dir build/core-tests --output-on-failure`. Expected: `person_track.h` not found.
- [ ] **Step 3: Implement.** Kalman filter on (x, y, vx, vy). The velocity is an Ornstein–Uhlenbeck process: decay `exp(-dt/speed_memory_s)`, stationary standard deviation `speed_sigma`, exact discretisation of position and velocity noise. `miss` updates the two hypotheses only:

```
m     = probability that the predicted bearing lies inside view.half_fov (Gaussian; variance = position variance across the ray / range²)
h     = here · exp(-leave_rate · dt)
seen0 = (1 - p_detect · m) ^ (dt / dropout_s)            // misses are correlated: one independent look per dropout time
here  = h · seen0 / (h · seen0 + 1 - h)
```

With these values the person counts as lost after 2.7 s unseen in view, and after 13.9 s unseen behind the robot (computed).
- [ ] **Step 4: Run.** Expected: all core tests pass.
- [ ] **Step 5: Commit** `feat(human): a predictive track of where a person is`

---

### Task 3: The person offers to be tracked

**Files:**
- Modify: `common/human_recognition.h`, `human_concept/src/human_instance.h`, `human_config.{h,cpp}`, `human_scene_graph.cpp`, `specificworker.{h,cpp}`, `human_concept/etc/config.toml`, `human_concept/RECOGNITION.md`
- Test: `human_concept/tests/smoke_recognition.py`, `lthm_agent/tests/smoke_dsr.py`

**Interfaces:**
- Consumes: Tasks 1 and 2; `rc::pragmatic::PragmaticAffordance`.
- Produces on the person node: `human_track_state` (`vector<float>` of 7: x, y, vx, vy, cxx, cxy, cyy; metres, room frame, valid at the stamp), `human_track_stamp_ms` (`uint64`, epoch ms), `human_here_p` (`float`). Written on every compute cycle in which somebody executes the affordance, and otherwise when a new skeleton arrives.
- Produces the node `aff_<person>_track`: `aff_kind = "track"`, value 0, contract `Contract::orient().valid("human_here_p").lasting()`, target x, y and yaw all 0. The target is constant on purpose, so its epoch never grows; the goal is in the attributes above.

- [ ] **Step 1: Extend the smoke tests.** `smoke_recognition.py`: `person_*` gets the three attributes and `aff_person_*_track` appears with `aff_lasting` true and `epistemic_gain` 0. Then set the node to executing (`active = True`) and stop the synthetic skeleton: the person node is still there after 5 s; when `human_here_p < 0.5` and the claim is released (`active = False`), it is removed within 5 s. A person who is not tracked is still removed after `DeathFrames`. `smoke_dsr.py` (LTHM): with the person node present, `human_detection_alive` false and `human_track_state` moving, no new observation is stored.
- [ ] **Step 2: Run** `python3 tests/smoke_recognition.py`. Expected: fails, attribute missing. The LTHM one passes at once: it pins behaviour that already exists; say so in the commit.
- [ ] **Step 3: Implement.**
  - Feed `observe` with the fitted pelvis and the position covariance already computed in `write_rt_pose`, at `skeleton_timestamp_ms`. Feed `miss` once per new `skeleton_frame_id` that does not contain this person. The view comes from the room→`zed` transform and `rc::nbv::sensor_from_graph(...).hfov_rad`; without a transform the cycle gives no `miss`.
  - Offer with `known = started()`, `p = human_here_p`, policy `{.offer_prob = 0.6, .withdraw_prob = 0.35, .stable_cycles = 3}`.
  - `prune_absent_persons` skips a person whose track affordance is `claimed()` while `human_here_p >= 0.5`.
  - `on_node_deleted` and the teardown paths treat it like the existing `affordance`.
  - Parameters under `[HumanTrack]`: `SpeedSigma`, `SpeedMemoryS`, `LeaveRate`, `DropoutS`, `PDetect`.
- [ ] **Step 4: Run** both smoke tests and the core tests. Expected: pass.
- [ ] **Step 5: Commit** `feat(human): offer aff_<person>_track, and keep a tracked person through a short loss`

---

### Task 4: The controller keeps facing

**Files:**
- Create: `controller/src/lasting_goal.h`, `controller/tests/test_lasting_goal.cpp`
- Modify: `controller/src/controller_approach_order.h`, `controller/tests/test_approach_order.cpp`, `controller/src/controller_session.{h,cpp}`, `controller/src/controller_policy_drive.cpp`

**Interfaces:**
- Consumes: `Contract::lasting`, `Outcome::Lost`, the attributes of Task 3. The names of the state and stamp attributes travel in the contract: `err_vec_attr = "human_track_state"`, `scalar_attr = "human_track_stamp_ms"`. Add both to the producer's contract in this task, so that the controller has no name of its own.
- Produces:

```cpp
namespace rc
{
struct LastingInput { std::vector<float> state; std::uint64_t stamp_ms; float valid; };   // as read from the feedback node
struct LastingGoal  { enum class Verdict { Turn, Hold, Lost } verdict; float yaw = 0.f; };  // yaw: forward heading
/// `delay_s`: from the command to the motion. `min_range_m`: nearer than this the bearing says nothing, so Hold.
LastingGoal lasting_goal(const std::optional<LastingInput>& in, const Eigen::Vector2f& robot, float robot_yaw,
                         std::uint64_t now_ms, float delay_s, float min_range_m);
}
```

  `ApproachOrder::start(object, option, after, kind = "approach")`, `check(G, object, option, kind = "approach")`, `node_name(object, kind = "approach")`, and `View::kind`.

- [ ] **Step 1: Write the failing tests.** `test_lasting_goal.cpp`, pure:

```cpp
// person at (2,0), robot at origin: Turn, yaw 0. Person at (0,2): yaw pi/2 (forward heading, no quarter turn)
// person at (2,0) moving (0,1), stamp 200 ms old, delay 0.1 s: yaw == atan2(0.3, 2) within 1e-3
// person behind at bearing +179 deg then -179 deg: the turn asked, remainder(yaw - robot_yaw), stays the short way
// range 0.2 m with min_range 0.3: Hold.   valid 0.49: Lost.   valid 0.5: Turn
// stamp older than 1000 ms: Lost.   in == nullopt: Lost.   state of 6 numbers or with a NaN: Lost
```

  In `test_approach_order.cpp`: `start("person_0", "", After::Return, "track")` requires `aff_person_0_track`; an outcome `lost` on the node ends the order with `outcome == "lost"`; `stop()` while executing leaves `required == ""`. The existing cases stay unchanged.
- [ ] **Step 2: Run** with the command in each file's header. Expected: `lasting_goal.h` not found.
- [ ] **Step 3: Implement.**
  - `lasting_goal`: predict the position by `v · (now - stamp + delay_s)`, bearing with `atan2`. The 1000 ms limit is twenty missed cycles of the producer and concerns a dead process, not a person; comment it as such. `min_range_m` is the body's reach from the grid planner's footprint.
  - Session: right after the selected target is read, if its contract is lasting, replace `target.room_pos` with the robot's position and `target.yaw_rad` with the goal's yaw (`Hold`: the present heading). Everything after it, the sweep test included, then judges the real turn. A turn that does not fit holds the heading and keeps the claim; it does not end the affordance.
  - The turning limit is the smaller of the controller's own and the contract's `max_yaw_rate`, when that is set.
  - Policy drive, section 3: a lasting contract calls neither `step_entry_expired` nor `step_orient`. It goes straight to `heading_goal(...)`. `Lost`: `motion_commander.stop_robot()` and `finalize_reached(..., Outcome::Lost)`, with no dwell.
  - Preemption and release use the existing paths: an order that ends drops `required`, and the manager releases the claim.
- [ ] **Step 4: Run** the two tests and the controller's whole test set, several at once. Expected: pass. Then build the controller.
- [ ] **Step 5: Commit** `feat(controller): execute a lasting Orient, facing a goal that moves`

---

### Task 5: `track` in a mission

**Files:**
- Modify: `common/mission/mission_ir.h`, `controller/src/specificworker_mission.cpp`, `controller/src/specificworker.{h,cpp}`
- Test: `common/mission/mission_ir_test.cpp`, `mission_text_test.cpp`, `mission_interpreter_test.cpp`

**Interfaces:**
- Produces the operation `track`: `.claims = kBase`, not instant, no body, fields `person` (Ref, required, `kNode`, positional) and `budget_s` (Number, positive, optional). Text form: `track person_0 budget_s=60`.

- [ ] **Step 1: Write the failing tests.** JSON and text round-trip with and without `budget_s`; `track` without a person is `missing_field`; with a pose instead of a node it is `bad_value`. Interpreter: with `budget_s = 60` the step succeeds with reason `budget` at 60 s and the host gets `cancel`; without it, it is still running at 3600 s; host status `lost` fails the step with detail `lost`; the next step does not start after that failure unless the step says skip.
- [ ] **Step 2: Run** with the command in each file's header. Expected: `unsupported:track`.
- [ ] **Step 3: Implement.** One entry in `ops()`. The interpreter needs no change: at `budget_s` it already cancels the step and ends it as done. In `MissionHost`, `start`, `poll` and `cancel` treat `track` as `approach` with kind `"track"` and `After::Return`. `start_approach` gets the kind and refuses, with the reason, a person who offers no track.
- [ ] **Step 4: Run** the mission tests; build the controller and `language_agent`. Expected: pass.
- [ ] **Step 5: Commit** `feat(mission): track <person>, with an optional time`

---

### Task 6: Asking in the chat, and stopping

**Files:**
- Modify: `language_agent/src/command_gate.h`, `chat_session.cpp`, `mission_plan.h`, `etc/system_prompt.md`
- Test: `language_agent/tests/test_gate.cpp`, `test_mission_plan.cpp`, `tests/check_llm_missions.py`

**Interfaces:**
- Consumes: the operation `track`; the people in the STATE (`person_*`).
- Produces: tool `track_person(person?: string, seconds?: number)`; `std::expected<std::string, std::string> pick_person(const std::vector<std::string>& visible, const std::string& asked)` in `command_gate.h`.

- [ ] **Step 1: Write the failing tests.**

```cpp
// is_stop: "leave me alone", "stop following me", "stop looking at me", "deja de seguirme", "deja de mirarme", "déjame en paz"
// not is_stop: "leave the room", "deja la puerta abierta", "stop agent chair concept"
// pick_person({"person_0"}, "") == "person_0"      pick_person({}, "") -> error naming that nobody is seen
// pick_person({"person_0","person_1"}, "") -> error that asks which, naming both
// pick_person({"person_0","person_1"}, "person_1") == "person_1"      pick_person({"person_0"}, "person_7") -> error
```

  In `check_llm_missions.py`, five sentences: "keep looking at me", "watch her for a minute", "no me pierdas de vista", "go to the table and then watch the person" give a `track`; "follow me" gives no `track` and no movement, and the answer says that following is not available yet.
- [ ] **Step 2: Run** `tests/run_tests.sh`. Expected: fails in `test_gate`.
- [ ] **Step 3: Implement.** The tool sends the one-step mission `track <person> [budget_s=…]` and answers "I am keeping you in view. Say stop to end it." (Spanish: "Te sigo con la mirada. Di para y lo dejo."). The prompt says: use it only when the person's own words ask to be watched or kept in view, never on the model's initiative; following is not available. `plan_mission` lists `track` under the same condition.
- [ ] **Step 4: Run** `tests/run_tests.sh`, then `check_llm_missions.py` with the real model, once retina has its GPU memory or is stopped. Expected: offline all pass; no sentence that does not ask for it gives a `track`.
- [ ] **Step 5: Commit** `feat(chat): keep a person in view on request`

---

### Task 7: The experiment

**Files:**
- Create: `tools/avatar_memory/{record.py,run_trial.sh,score.py,first_run.toml}` in the worktree, from the uncommitted ones in the main checkout; `tools/avatar_memory/stand_still.toml`
- Modify: `docs/superpowers/plans/2026-12-27-avatar-human-memory-experiments.md` (results)

**Interfaces:**
- `run_trial.sh OUT_DIR BEHAVIOUR.toml [MISSION_TEXT]`: with a mission, writes it to the controller's `remote_cmd.txt` three seconds before the behaviour starts and `stop` after it ends.
- `score.py` adds: seconds out of view, number of encounters of the trial (from its database), error against the robot's turning speed, and the longest time the person was more than half the field of view away from the centre.

- [ ] **Step 1:** Add the controller to the running agents, with the worktree's binaries of the controller and `human_concept`. Do not start `ltsm_agent`. Check that with `aff_person_0_track` on offer and no order the robot does not move for 60 s.
- [ ] **Step 2:** `first_run.toml` with `track person_0`, three times, a new database each time. Expected: 0 s out of view after the first second, 1 encounter where the parked runs had a split at the exit from view, and median position error per phase no more than 0.05 m above the parked runs.
- [ ] **Step 3:** `stand_still.toml`: the person stands for 60 s in front of the robot and the robot turns ±30° by `move turn_deg=` orders. Expected: 95th percentile distance of the pelvis from its median below 0.10 m. A drift that goes with the turning speed is a finding: report it and do not tune it away.
- [ ] **Step 4:** While tracking: say "stop" in the chat, and separately stop `human_concept` with SIGTERM. Expected: the base stops within 1 s both times, and no affordance is left executing.
- [ ] **Step 5:** Write the results, with the failed runs, next to the baseline: out of view 4.6, 3.8 and 3.6 s; encounters split at that point in 3 of 3; walking error median 0.21 to 0.23 m. Commit `results(track): …`. Report to the owner; merging is their decision.
