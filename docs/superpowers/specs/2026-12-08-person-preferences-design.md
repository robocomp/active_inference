# Person preferences: what the person asks for becomes a prior preference over outcomes (design)

Status: design, 2026-12-08. Written by the chat session from the owner's question ("what is your proposal to include
preferences?"). **Not started.** Same queue as the CPU, battery, why-curiosity, plan-with-affordances and reported-evidence
designs.

## Why

The person cannot tell the robot how to behave: "don't go into the bathroom", "go slower", "keep away from the table",
"rather use door_1". In active inference this is exactly a **prior preference over outcomes** p(o): the robot expects
not to find itself in the bathroom, and the cost of an outcome is its surprise −log p(o), in nats. It enters the expected
free energy of every action that would produce that outcome, as the energy price does in the battery design. No rules.

## What exists (verified 12-08)

- **The confirm path** (language_agent `human_claim`): read-back card, post after the yes, owner answers. Kinds: name,
  owns, disowns, moved, forget, names, names_room (main dfe656f8).
- **The person's record** (LTOM HumanBook): dated facts with the person's words; `ltom_belief_*` nodes on the memory graph;
  `what_i_learned` lists them; `forget` drops them.
- **Selection** (`common/affordance_manager/affordance_manager.h`): G = λ_cost·dist − epistemic_gain in nats; the battery
  design adds energy and stranding terms here, read from the graph.
- **Route choice** (`imagine`, LTSM passage Betas) and the **planner** (STATE + checker, `mission_ir.h`).
- **Motion** (controller): its local policy and spline tracker have speed and clearance parameters.

## The design

**1. Two kinds of preference, one form.** A preference is a predicate over something the robot observes about itself, with
a precision.
- **Where the robot is** (pragmatic outcomes of actions): `avoid_room(room)`, `prefer_room(room)`, `avoid_door(door)`.
  Consumers: the affordance manager, route choice, the planner's checker.
- **How it moves** (outcomes of motion): `max_speed(v)`, `clearance(object, d)`, `max_turn_rate(w)`. Consumer: the
  controller's motion cost.

**2. Strength is precision.** The cost of violating a preference is its precision times the predicted violation, in
nats: for a place, the probability that the action takes the robot there; for motion, the expected excess over the
preferred value.
- "Rather not" = low precision: avoided unless the action is worth more (a large epistemic gain, the only way through).
- "Never" = high precision: in practice it never wins, but there is no wall in code.
- The precision levels for the words ("rather", "please don't", "never") are a small fixed table, shown on the read-back
  card, so the person sees and confirms what the robot understood. The LLM never chooses a number unseen.

**3. Conflicts with an explicit request.** A request the person makes now that a stored preference forbids ("go to the
bathroom" after "never go into the bathroom") makes the chat ask: "You asked me not to go into the bathroom. Go anyway?"
A yes executes the request (the preference is suspended for that mission, not deleted); a no drops it. The robot never
silently disobeys either.

**4. Scope.**
- **For now** ("go slower for now"): held by the chat for the session, published on its own node, gone at exit.
- **Always**: kept by LTOM in the HumanBook (dated words, history, survives restarts), listed by `what_i_learned`, removed
  by "forget that" (existing `forget` kind).
- **Conditional** ("while I am cooking"): not in v1; it needs a condition the robot observes.

**5. Transport.**
- New `human_claim` kind `prefers`: value = the predicate in a fixed vocabulary, its parameter and precision level; for
  motion, the chat turns words into numbers ("slower" = a stated fraction of the current speed) and reads them back.
- LTOM publishes one `preference_<key>` metaconcept per active preference on the memory graph (predicate, parameter,
  precision, words, date), next to the belief nodes. The chat's session preferences go on a node the chat owns.
- The affordance manager reads them and adds, per candidate, the expected preference cost of where it would take the
  robot (the same hook as the battery design's energy term). Route choice adds it per passage and room. The planner's
  STATE gets a "preferences" line, and its checker reports a step that violates a high-precision preference so the fix
  round can route around it.
- The controller reads the motion preferences into its motion cost (speed, clearance, turn rate as preferred values with
  precisions), not as caps.

**6. Explanations.** Every G term is named, so the language agent can say why: "I did not check the bathroom: you asked
me not to go in there (8 December)."

## Goals

- A stated preference changes behaviour through EFE, everywhere the robot chooses (affordances, routes, plans, motion).
- The person sees what was understood (predicate, scope, strength) before it is stored.
- Preferences are explainable and forgettable.

## Non-goals

- Conditional preferences; several people with conflicting preferences.
- Safety limits: the controller's own safety envelope stays as it is and is not a preference.

## Anti-goals

- `if (room == bathroom) skip` or any rule-shaped filter.
- A preference that silently overrides an explicit request, or a request that silently overrides a preference.
- The LLM picking the precision without showing it.
- Two sources of the same cost (a preference and a hand-set config weight for the same thing).

## Left to the builder

- The precision table for the words, with a written argument for its scale against typical epistemic gains (0.1–5 nats).
- How "the probability that an action takes the robot into a room" is computed (the affordance's goal pose and path over
  the room/door graph).
- The controller's motion-cost form for speed and clearance preferences.

## Success (Webots)

- "Never go into the bathroom": with the bathroom's look offers on, the robot explores the other rooms and never enters
  it; "go to the bathroom" then asks, and after a yes it goes.
- "Rather not use door_2": routes prefer door_1 unless door_1 is shut.
- "Go slower": the measured speed drops to the stated value on the next leg; "forget that" restores it.
- `what_i_learned` and "why didn't you go there?" name the preference and its date.

## Order

The chat, LTOM and planner parts can start after the warm start; the affordance-manager and controller parts touch shared
code and share the battery design's energy-price hook (whichever is built first provides it).
