# Code History: `language_agent/src/chat_session.cpp`

Historical comments removed from `language_agent/src/chat_session.cpp`, preserved verbatim under their enclosing function or member.

### `ChatSession::start`

```cpp
// ★ The tool answered "starting" before the outcome was known: the model hears how it ended (live 2026-10-24:
//   only the window heard "no executable", and the model told the person the agent was starting).
```

### `ChatSession::on_user_text`

```cpp
// A claim card (human_claim) lives for one message too, and binds ONLY a plain yes. With a mission card also
// waiting, the NEWER card takes the yes and the other is dropped: never both (spec 2026-11-11-human-model).
```

```cpp
// 1a. a plain yes to agent_control's question: carried out here, not by the model (which answered "yes" by saying
//     the agent was stopped without calling the tool, eval 2026-10-19).
```

```cpp
// 1e. "go to chair_34" for an object only the long-term memory has: the skill's recipe, built here and shown as a
//     card (remembered_goto.h). Left to the models it failed both ways live (2026-11-10).
```

### `ChatSession::tools_json`

```cpp
// HERE on purpose, measured with check_llm_tools (2026-12-28): the model is sensitive to where this tool stands. Among the
// movements it changed how `imagine` is filled; at the end "what do you see?" was answered without looking.
```

### `ChatSession::messages_for_request`

```cpp
// ★ THE STATE GOES LAST. ollama reuses the processed prompt up to the first token that differs from the previous
//   request. The STATE changes every turn, so inside the leading system message it forced the whole prompt —
//   description, rules, tools, history — to be processed again on every request: 1.8 s at 11k tokens on the RTX
//   5070 Ti, against 44 ms with the STATE as a trailing system message (measured 2026-10-17). The model reads a
//   trailing system message (qwen3-vl renderer; checked the same day: it answers from it, and invents without it).
```

### `ChatSession::ask_model`

```cpp
// ltom's human_1: the one person at the chat (spec 2026-11-11-human-model)
```

```cpp
// ★ A follow-up carries the SAME tools as the turn before it. ollama reuses the processed prompt only up to the first
//   token that differs, and the template writes the tools right after the system prompt: dropping them on the
//   follow-up and restoring them on the next message reprocessed the whole history twice per tool round (873 ms of
//   a 1086 ms cold prompt on the 5070 Ti, measured 2026-10-22; several seconds on a Jetson). With the tools on offer
//   the 8b still answered 35/35 follow-ups in words; a call it makes anyway is never run (on_done).
```

```cpp
// What the model says after a tool result is shown, not kept: the call and its result already hold what
// happened, and the 8b copies its own follow-ups ("I am approaching table_7 … I will stop in front of
// it") as the answer to the next request, with no call (live 2026-10-19: 0/5 calls replayed with
// them in the history, 5/5 without).
```

```cpp
// A claim no tool backs is kept as a plain note, never as the words (history_reply): kept, the
// words are what the model copies for its next claim (chat_e2e21).
```

```cpp
// Tokens came but neither words nor a call: ollama dropped a tool call it could not parse (a draw script
// with 'Today\'s' in it is not JSON, eval 2026-10-19). Ask once more; then say so instead of silence.
```

```cpp
// plan_mission only PROPOSES a card (the person still says yes): it runs, once per message (chat_e2e14:
// dropped here while the model said "It will start when you say yes" — no card existed).
```

```cpp
// EVERY call of the round refused: the person hears the refusal as it is. Left to the model's follow-up it was
// paraphrased into a false limitation (live 2026-11-02: "I do not have a way to imagine things"). A mixed round
// (a refusal beside a movement, a picture, a draw to repair) goes through the normal follow-up. The words are
// shown, not kept in history: the tool message already holds the refusal, and the model replays kept
// post-tool words as the answer to the next request (see above).
```

### `ChatSession::handle_claimed_mission`

```cpp
// Once: the model is told what is true and gets the tools back (chat_e2e13: "I have started the mission to cross
// door_24" with nothing sent; the person's "yes" then had no card to answer).
```

### `ChatSession::handle_tool_calls`

```cpp
// ★ A robot event's turn: nobody asked for an action, so none runs without the person's yes (final review C1).
//   The tool list already leaves them out; a call the model makes anyway is refused here, with what to do instead.
```

```cpp
// ★ Given names (2026-12-08): a name the person gave ("the reading chair", "kitchen") is the object or room it
//   names in every tool's reference arguments. human_claim resolves its own (its `name` is the new name).
```

### `ChatSession::answer_query`

```cpp
// An answer that carries remembered objects is said AS IT IS: its rooms, ages and "it may have moved" are the
// point, and the model's rewording lost them (live 2026-11-10). The tool sets the mark; nothing reads the text.
```

### `ChatSession::do_imagine`

```cpp
// gemma drops `distance` 3/3 (Orin eval 2026-11-01) although the person said it: tell the MODEL to retry
// with the person's own number; only if they gave none should it ask them.
```

```cpp
// The model sometimes names the destination `target` and puts the door in `from` (eval 2026-11-01, 3/3): a `from`
// that is a passage (or a door a passage carries) is the via, and `target` stands in for an empty `to`.
```

### `ChatSession::do_approach`

```cpp
// ★ THE OBJECT PROPOSES (owner rule 2026-12-08): the robot acts on an object only through the affordance its own agent
//   publishes. The chat resolves the person's words to one of the node's listed sides and CLAIMS it by command; it
//   never computes a standpoint. No node, or no side on it = the object offers no approach: the mission fails here.
```

### `ChatSession::front_half_fov_deg`

```cpp
// ── the human at the chat (spec 2026-11-11-human-model) ─────────────────────────────────────────────────────────
```

### `ChatSession::do_human_claim`

```cpp
// Only a live door node of the current room: the only doors door_concept folds and scores (I2, final review).
```

### `ChatSession::run_planner`

```cpp
// what the planner was told: a plan is judged against this, not a guess
// (live 2026-11-10 the log could not show whether it had the poses)
```

### `ChatSession::planner_state`

```cpp
// ★ The planner has no tools: the way to a remembered room is given to it, legs in order (topology.h ways_line), and
//   the STATE's "(call route_to …)" is dropped from its copy (planner_state_text, final review I6).
```

### `ChatSession::draw_now`

```cpp
// every model-written drawing that ran is kept (owner 12-19)
```

### `ChatSession::do_draw`

```cpp
// One sensor only when the PERSON named it: qwen3-vl passes 'helios' for "let me see the lidar points" 5/5,
// whatever the tool description says, and the person then sees half the robot's LiDAR without asking.
```

### `ChatSession::tick_status`

```cpp
// ★ Except a mission the controller REFUSED before its first step (final review I2): it has no progress lines
//   at all, so the line is shown and the model is woken to tell the person (it said nothing about it yet).
```

### `ChatSession::on_mission_progress`

```cpp
// A watch's firings (spec 2026-11-14): one report wake per new object, its report text naming that object.
```

### `ChatSession::physical_room`

```cpp
// ★ The SAME rule as the controller's `bind` (room_resolve.h physical_room, final review I1): the room whose robot
//   RT is still LIVE is where the pose is being published, i.e. where the robot is, even while ltsm's `current`
//   names the room it has just left. Otherwise the identity rule (= the digest's room).
```

### `ChatSession::do_agent_control`

```cpp
// ★ No OK for a launch that cannot happen (live 2026-10-24): checked before the person is asked to confirm a
//   restart, and before its SIGTERM.
```
