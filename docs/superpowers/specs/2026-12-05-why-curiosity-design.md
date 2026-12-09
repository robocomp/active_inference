# "Why" curiosity: an inner voice that seeks explanations for surprises (design)

Status: design, 2026-12-05. Written by the chat session from the owner's question and a Fable design review (read-only,
code claims cited by Fable). **Not started; waits with the CPU and battery designs for the shared-engine work.**

## Why

Owner: "introduce a kind of intrinsic 'why' curiosity in the robot using the existing language agent, so whenever a high
surprise is detected, as in a mission not completed, an inner voice asks himself to search for an explanation."

Today a failed mission wakes the language agent to **repair** it (a new plan with `Mission::fixes`), never to ask **why** it
failed. The robot therefore repeats the same surprise, and cannot tell the person what went wrong beyond the failure word.

## What already exists (Fable, verified in code)

- **Failures wake the LLM:** `WakeQueue` (`language_agent/src/mission_plan.h`) delivers robot events; a failed mission's
  note carries its key for `Mission::fixes` (`common/mission/mission_ir.h`).
- **Typed failure words:** `mission_interpreter.h` writes `failed|<step>|<outcome>`; `imagine_succeed.h` names
  `door_wont_open`, `cross_unreachable`, `approach_unreachable`, `unreachable`.
- **Expectations:** `imagine_succeed.h::route_odds` builds a Beta per door from episodic crossing steps, with LTSM's Beta as
  prior; `em_schema.h::Stats` keeps all-time outcome counts per (level, kind, identity); claims record promised vs delivered
  gain in nats (`em_schema.h::Record`, `em_consolidate.h`).
- **Per-object surprise signals:** concept agents write `free_energy` (no reader yet); `passage_llr` (nats) is harvested by
  `ltsm_agent/src/passage_harvest.cpp`; existence log-odds in `common/existence_belief`.
- **A question-node pattern:** LTOM's `ltom_question_<stamp>` metaconcept (`ltom_agent/src/human_graph.h`); the
  owner-asks protocol agreed 11-21 for the VLM second opinion; the glimpse spec's `unexplained_*` node.
  `language_agent/src/question_policy.h` decides ask-vs-report by expected cost over a Beta, no threshold.
- **Selection in nats:** `affordance_manager.h`, G = λ·dist − `epistemic_gain` + hysteresis; live gains ≈ 0.1–5 nats.
- **LLM tools** (`chat_session.cpp`): `episode`, `last_episode`, `outcome_stats`, `can_see`, `imagine`, `look`,
  `where_was`, `what_i_learned`, `plan_mission`, `use_skill`. Model `gemma4:26b` via ollama; GPU shared with retina.

## The design

**1. Surprise on one scale, no gate.** The surprise of an outcome is its surprisal under the robot's own prediction,
`S = −ln p(outcome | model)` in nats, computed where the prediction already lives:
- mission or step failure: `−ln(1 − p)` with p from `route_odds` / episodic `Stats`;
- a claim: promised − delivered information;
- an object gone: the absence evidence weighted by P(detect), from the existence belief;
- a door: `passage_llr`; a fit: the change in free energy.

There is no "high surprise" threshold. S bounds how much an explanation can be worth: a failure at a door that succeeded 19
times in 20 gives ≈ 3 nats; at a 50/50 door ≈ 0.7 nats, which rarely wins against anything else.

**2. The question is a graph node.** A `why_<stamp>` metaconcept, modelled on `ltom_question_*` and `unexplained_*`, holding:
the surprising episodic record id, S, and a categorical posterior over hypotheses that **always includes a residual "none
of these"** class. Owner of the node: the episodic-memory agent (owner, 12-05), which sees every record close; not the language agent,
which answers questions but owns only `chat_intention`.

**3. The inner voice proposes; the robot's models decide.**
- The node's appearance reaches the language agent through the existing wake path. A new tool `propose_explanations`
  returns 2–4 hypotheses written in a **fixed predicate vocabulary over graph entities** (reusing `mission_ir.h` `Pred`):
  door_2 shut, chair_3 moved, path blocked at X, I am mislocalised. The LLM reads the why node, the mission's episode, and
  the relevant beliefs.
- **The LLM never writes a probability.** Each predicate maps to a belief a concept agent already owns (door_concept's open
  probability, LTOM's position and moved belief, room_concept's localisation). The why owner sets the prior from episodic,
  LTSM and LTOM statistics and reads the posterior from those agents' nodes.
- A hypothesis with no observable is dropped.

**4. The robot acts to tell the hypotheses apart.** One go-look affordance per question, through `rc::ObjectAffordance`. Its
gain is the expected entropy reduction over the hypothesis posterior from the best standpoint (the perception-card
evaluator `can_see` uses), capped by S. The controller ranks it like any other affordance: it loses to an active mission
step and wins when the robot is idle.

**5. Closing.** The question closes with its most probable hypothesis once its look stops beating the other offers (a
ranking, not an entropy cutoff), or as "unexplained" when its gain has decayed. Only if "none of these" stays probable does
`question_policy.h` decide whether to ask the person.

**6. What is kept.**
- The closed question becomes an episodic record linked to the failed one: cause, nats resolved, how it was verified.
- The learning is the count update the confirmed predicate already implies: the door's passage Beta in LTSM, LTOM's moved
  belief, P(detect) on a perception card. Next time `imagine succeed` and route choice change, without a new rule engine,
  and the same failure is less surprising, which is how curiosity quiets itself.
- A recurring (cause, context) pair across episodes becomes a candidate procedure (procedural-memory plan), owner-reviewed.
- The LLM's sentence is narration only, never evidence. When the robot explains itself, an unverified cause is said as
  unverified.

## Anti-goals

- A surprise threshold that triggers the question.
- An explanation accepted on the LLM's word, or an LLM-written probability.
- Self-questioning loops: **one question per episodic record**, and a failed why-look is an ordinary claim whose shortfall
  never opens a question of its own (depth 1, a structural rule).
- Taking the GPU from retina at the wrong time: one LLM call per question, queued through `WakeQueue` when the model is idle.

## First experiment (Webots, three rooms)

1. Warm start with several successful room_1 → room_2 crossings, so that door's Beta is confident.
2. Close the door with `sim_door`, out of the robot's view, and command "go to room_2".
3. Expected: `door_wont_open` or `cross_unreachable`; S ≈ 2–3 nats; a `why_*` node; hypotheses {door shut, doorway blocked,
   mislocalised}; the go-look wins after the failure; door_concept's open probability collapses; the question closes on
   "door shut"; the door's Beta updates; `imagine succeed` now prefers the other route.
4. Controls: the same failure at a door with a poor record (no look should win); hypotheses from a fixed list without the
   LLM (what the LLM adds); a moved-chair variant on the `three_rooms_objects1` fixture.

Pass criteria are written before the run (no fitted bounds).

## Left to the builder

- The exact predicate vocabulary and its mapping to owning beliefs.
- How the hypothesis posterior is updated from the owners' nodes.
- Where S is computed for each signal (in the why owner, or published by each producer).

## Owner decisions (12-05)

1. **The episodic-memory agent owns the why node** for now (it sees every mission record close). A separate `why_agent`
   only if that turns out to overload it.
2. **v1 starts with missions only:** mission and step failures, with S from `route_odds` / episodic `Stats`. Object
   disappearance, claims, `passage_llr` and free-energy changes come later, on the same scale.
