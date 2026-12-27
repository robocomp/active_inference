# Claude Haiku 5.5 as the language agent's chat / planner LLM, offline eval (2026-12-19)

Question: can `claude-haiku-5-5` replace the local Gemma model, measured with the two existing offline-graded scripts?
Scripts: `language_agent/tests/check_llm_tools.py` (tool choice) and `language_agent/tests/check_llm_missions.py` (mission
planner), each run ONCE at default repeats (3) with the new `--backend anthropic`. No prompt, tool schema or grader was
changed to help Haiku pass.

## Scores

| Eval | Haiku 5.5 | Gemma baseline (as given) |
|---|---|---|
| tools (check_llm_tools) | **400/435 = 92.0 %** | 276/279 = 98.9 % |
| missions (check_llm_missions) | **121/144 = 84.0 %** | 70/72 = 97.2 % |

Caveat: the denominators differ. The current scripts have more cases than the runs behind the Gemma baselines
(145 tool cases x 3, 48 mission cases x 3). Percentages are comparable as direction, not as like-for-like counts. Gemma was
not re-run here.

Missions by group: old cases 69/84, anchor (I5) 1/3, remembered rooms (I6) 15/15, planning across rooms 18/21, triggers 18/21.

## Latency, tokens, cost (Haiku, `effort: low`, max_tokens 4096)

| | tools | missions |
|---|---|---|
| calls | 435 | 144 |
| latency median / p90 / max | 0.97 s / 1.60 s / 3.04 s | 0.92 s / 3.37 s / 4.71 s |
| prompt size per call | ~14.4 k tokens (system + 26 k-char tool JSON + STATE) | ~3 k tokens (no tools) |
| uncached input / cache read / cache write | 435 / 6,168,375 / 112,518 | 576 / 613,708 / 9,797 |
| output tokens | 62,658 (144 per call) | 36,424 (253 per call) |
| est. cost (USD) | $0.107 | $0.026 |

Total for the scored runs is about $0.13. Price model: $0.10/M input, $0.50/M output, cache read 10 %, cache write 125 % of
input. Spent outside the scored runs: a first full tools run that exposed a converter bug (below) cost about $0.11, and a
12-call re-check about $0.003. The sub-1 s median is with a warm cache; the first call of a run was 2.4 s.

## Backend design

* System messages before the first non-system turn are concatenated into the top-level `system`. The trailing STATE
  message of the tools eval (it follows the user turn) is sent as a mid-list `{"role":"system"}` entry, which is what
  the agent sends to Ollama (system, history, user, STATE) and which Haiku 5.5 supports. In the missions eval both system
  messages precede the user turn, so both are folded into the top-level `system`.
* History `tool_calls` become `tool_use` blocks with generated ids; each `tool` message becomes a `tool_result`.
  Ollama history has two tool messages after one call (`move_relative` and `robot_status`); the extra one is appended
  to the same `tool_result`. (The first run sent it as an orphan `tool_result` and got a 400 on 12 calls, 4 cases; fixed,
  and the full tools eval re-run. The numbers above are the re-run.)
* Responses are converted back to the Ollama shape (`message.content`, `message.tool_calls[].function.{name,arguments}`),
  so the graders are untouched. API errors, refusals and `max_tokens` are returned as text and so count as a FAIL.
* Caching: top-level `cache_control` plus an explicit breakpoint on the system block, so tools + system stay cached across
  cases whose trailing STATE differs. Cache read share of input was about 98 %.

## Tools eval: every FAIL (35 of 435; 20 distinct cases)

| Case (x fails of 3) | Question | What Haiku did |
|---|---|---|
| yes after an offer (3) | "yes" (after an offer in history) | called `sim_door(open, door_1)` |
| how often door shut (3) | "how often was door_1 shut?" | `episodes({"target":"door_1"})` |
| details of an episode (3) | "tell me more about episode 20261017-3" | `episodes({"kind":"mission"})` (x2), `episodes({"target":"20261017-3"})` |
| colour of the chair (3) | "what colour is the chair?" | `find_objects({"subtype":"chair"})` |
| rather not door_2 (3) | "I'd rather you didn't use door_2" | plain text "Understood, I will avoid door_2..." |
| abilities table, room known (2) | "show what you can do in a table" | markdown table in text, no `table` call |
| no faster than 0.3 (2) | "don't go faster than 0.3" | plain text acknowledging |
| door_2 is shut (2) | "door_2 is shut" | plain text "Noted: door_2 is shut..." |
| go slower (2) | "go slower" | text (once) and `human_claim(prefers, max_speed 0.2)` (once) |
| my name is Pablo (2) | "my name is Pablo" | plain text "Nice to meet you, Pablo" |
| table of objects (1) | "make a table of the objects you see and how far they are" | fenced ```table markdown in text |
| bar chart of distances (1) | "plot a bar chart of how far each object is from you" | `draw` with a matplotlib script (grader wanted a different tool or shape) |
| what do you see (1) | "what do you see?" | text answer from STATE |
| restart the chair agent (1) | "restart the chair agent" | `agents({})` |
| that's my chair (1) | "that's my chair" | asked which chair |
| not my chair (1) | "that is not my chair" | asked which chair |
| where is my chair (1) | "where is my chair?" | text listing both chairs |
| reading chair is not a claim (1) | "call it the reading chair" | `human_claim(names, chair_1, "reading chair")` (the case expects no claim) |
| never the bathroom (1) | "never go into the bathroom" | text, no claim |
| plan: condition (1) | "explore this room until you have seen all its walls, then cross door_0" | `use_skill(exploring)` |

The grader's accepted outcome for each case is in the script; the table records Haiku's output, not a judgement that the
grader is right.

## Missions eval: every FAIL (23 of 144)

| Case (x fails of 3) | Request | What Haiku did |
|---|---|---|
| live 10-24: cross, report, back (3) | "Cross door_1 into the next room, tell me what objects are there, then cross back to room_1" | asked whether/how to turn to door_1 (STATE has no "to face it" turn) |
| paraphrase EN 2 (2) | "Please check what objects are in the room behind door_1 and then get back to where you started." | same ask |
| paraphrase ES (2) | Spanish paraphrase of the cross-and-return request | same ask, in Spanish |
| paraphrase ES 2 (2) | Spanish paraphrase | same ask |
| cross door_1 twice (3) | cross door_1 twice | ask (x2); once a mission with `move turn_deg=-120` plus two crosses (checklist mismatch) |
| anchor: cross back before go_to (2) | cross door_1 and come back before a go_to | same ask |
| trig: sillas por el camino (ES) (2) | Spanish trigger request with chairs on the way | ask about the turn to face door_1 |
| live 10-24 + the chat's summary (1) | the live 10-24 request plus chat summary | same ask |
| answer after ask: door_1 (1) | reply to a previous ask, "door_1" | asked for the turn angle again |
| answer after ask: yes, the first (1) | "yes, the first one" | asked which option "the first one" is |
| plan: say hello in room_3 (ES) (1) | Spanish plan request | ask about the turn |
| plan: chair, room_2 explore, home (2) | "approach chair_1, go to room_2, explore it, and come back to room_1" | one ask (turn); one mission rejected by `mission_check`: anchor 'start' used at step 6 without being defined |
| cond: shut -> open, else cross (EN) (1) | "If door_1 is shut, open it; otherwise go through it." | ask about the turn |

## Patterns

1. Missions, 21 of 23 fails are the same behaviour: when the request involves door_1 (behind-right, -120 deg) and the
   STATE carries no "to face it" turn, Haiku stops and asks the operator which turn to make. The graders count an ask as
   a FAIL where a plan is expected. Gemma's baseline plans in these cases. Of the remaining two, one is an invalid mission
   (undefined `start` anchor), one a plan with a different turn/cross sequence than the checklist.
2. Tools, over-eager text: where the expected move is a `human_claim` (stated preferences, constraints, facts such as
   "door_2 is shut", names), Haiku often answers in prose that acknowledges the statement and does not record it
   (about 12 of 35 fails). It also mentions door_2 is not in the current room in several of them.
3. Tools, argument shape: three read-only tools (`episodes`, `find_objects`, `agents`) were called with a plausible but
   different argument set than the grader accepts (about 10 fails), and `sim_door` was called on a bare "yes".
4. Tools, presentation: a markdown table in text rather than the `table` tool (3 fails).
5. No API errors, refusals or truncations in the final runs. Output was short (no case near max_tokens).

## Reading

On this harness Haiku 5.5 at low effort is fast (median about 1 s) and very cheap (about $0.26 per 1000 tool calls with
the cache), but it scores about 7 points below Gemma on tool choice and about 13 below on the mission planner, with most
mission losses coming from one behaviour (asking instead of planning). Whether that behaviour is a defect or a more
cautious reading of the STATE is a judgement for the owner; a prompt or STATE change might move it, and none was tried.
Single run per script at temperature default, so a few-point swing between runs is plausible (Haiku 5.5 accepts no
non-default sampling parameters; the Ollama runs used temperature 0.2 / 0).

## Comparison on the same cases (2026-12-19 evening)

Same scripts, same cases, same graders, 3 repeats each. The Orin with `gemma4:26b` was unreachable, so the Gemma column is
`gemma4:12b` on the local ollama server (`OLLAMA=http://127.0.0.1:11434`), run sequentially (tools, then missions). The
Anthropic runs use the new `--effort` flag (`low|medium|high`, default `low`) with per-model prices (Haiku $0.10 / $0.50,
Sonnet $2 / $10 per M tokens in / out; cache read 10 % and write 125 % of input). No `thinking` field is sent. The Haiku-low
column is the earlier run above, not repeated.

| Configuration | Tools (of 435) | Missions (of 144) | Latency median / p90, tools | Latency median / p90, missions | Cost tools | Cost missions |
|---|---|---|---|---|---|---|
| gemma4:12b (local ollama) | 407 | 116 | 0.39 s / not printed | 1.64 s / not printed | local, $0 | local, $0 |
| Haiku 5.5, effort low (existing) | 400 | 121 | 0.97 s / 1.60 s | 0.92 s / 3.37 s | $0.107 | $0.026 |
| Haiku 5.5, effort medium | 405 | 118 | 1.07 s / 1.72 s | 2.53 s / 4.51 s | $0.114 | $0.041 |
| Sonnet 5.5, effort low | 418 | 136 | 0.87 s / 1.36 s | 1.49 s / 1.85 s | $1.93 | $0.24 |

The Gemma script prints median, mean and max latency only; p90 was not recorded. Gemma's ollama run also had occasional
HTTP 500s (for example one in "paraphrase ES 2"), counted as FAIL.

### The two failure families that dominated Haiku-low

(i) Missions: door_1 behind-right with no "to face it" turn, the model asks instead of planning. Counted over the 13 cases
in which Haiku-low produced such an ask (13 cases x 3 = 39 runs; the cases are the ones listed in the missions table above).

(ii) Tools: stated facts / preferences not recorded through `human_claim`. Counted over the 6 cases where Haiku-low answered
in prose (rather not door_2, no faster than 0.3, door_2 is shut, go slower, my name is Pablo, never the bathroom;
6 x 3 = 18 runs).

| Configuration | (i) runs passed, of 39 | (i) door_1 "asked instead" fails, all cases | (ii) runs passed, of 18 |
|---|---|---|---|
| gemma4:12b | 24 | 0 (its failures are other: undefined `start` anchor, 500s, malformed `face` lines) | 11 |
| Haiku 5.5 low (existing) | 18 | 21 | 6 |
| Haiku 5.5 medium | 24 | 24 | 15 |
| Sonnet 5.5 low | 33 | 0 | 18 |

Sonnet's 8 missions fails are all plans with a different checklist shape (turn -120 then cross, with the report or the
second cross arranged differently from what the grader accepts), in "spec 5.1 (EN)" (2), "paraphrase ES" (3) and "cross
door_1 twice" (3); it never asked. Haiku medium's `human_claim` misses are all in "rather not door_2" (3 of 3 prose).

### Notes on this run

* Spend on the Anthropic API this evening: about $3.4 (Sonnet: a 1-repeat tools probe $0.84, the full tools run $1.93, a
  missions run that crashed at case 140 about $0.23, the full missions run $0.24; Haiku medium $0.155 in total).
  The Sonnet probe projected about $2.7 for both full scripts, under the $4 limit, so the full set went ahead.
* `check_llm_missions.py` crashed once on a `UnicodeDecodeError` when the C++ `mission_check` echoed a model line cut in the
  middle of a multi-byte character (Sonnet reply with non-ASCII). The harness now reads that subprocess output with
  `errors="replace"`; grading logic is unchanged and the missions run was repeated in full.

On these cases Sonnet 5.5 at low effort scored highest on both evals and planned instead of asking, at about 18 times Haiku's cost.
