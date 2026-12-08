# Planning with affordances: the language agent plans over what the concepts can offer (design, rev 2)

Status: design rev 2, 2026-12-08. Written by the chat session from the owner's questions. **Not started.**

Rev 2 (owner, 12-08): "a planner cannot rely on the currently existing affordances in the WM, since it needs a much wider
look ahead. It should have to use affordances of objects not in the current room, for instance." Rev 1's stage 1 (plan
within the affordance nodes offered now) is dropped as a planning basis. **The planner plans over kinds of affordance,
declared by the concepts, applied to objects it knows of anywhere: in view, remembered in another room, or not yet seen.**
The live affordance nodes matter only when a step runs.

## Why

Today the planner writes missions in a fixed vocabulary compiled into `common/mission/mission_ir.h` (`cross`, `open`,
`close`, `go_to`, `approach`, `explore`, `wait`, `say`, `report`, plus `seq`/`repeat`/`times`/`until`). Each verb is
executed by hand-written controller code that finds its affordance by a naming convention
(`controller/src/specificworker_mission.cpp`, e.g. `"aff_" + door + "_approach"`). A new concept that offers a new kind of
action (a cabinet or fridge open, a why-look, go-charge) cannot be used in a plan until someone adds a verb to the IR, the
checker, the controller and the planner's skill notes.

The owner's direction: concepts bring their affordances **inline**, with **declarative information about their intended
use**, and the planner uses them **with a wide look-ahead**: "go to the kitchen and open the fridge" must plan the fridge's
open before the robot has left the bedroom, and the fridge's affordance node does not exist yet.

## What exists (verified in code, 12-08)

- **The planner's input** (`language_agent/src/chat_session.cpp`, `run_planner`): skills `missions.md`, `doors.md`,
  `exploring.md`; the STATE (`planner_state()`), with the ways to remembered rooms (`topology.h ways_line`, from LTSM) and
  remembered places appended; the request. No history, no tools. `tests/check_llm_missions.py` measures exactly this.
- **Remembered objects** (`object_facts.h RememberedObject`, from LTOM): name, subtype, room, pose in that room's frame,
  last seen, existence probability, and `uid` (`object_uid`, stable across starts). `remembered_goto_card` already turns a
  remembered object in another room into legs (LTSM route) + a `go_to` pose + look steps.
- **The IR is a table.** Each op has a name, typed fields (`FieldType`: Number, Integer, String, Ref, Pred), claimed
  resources, instant or not. Unknown op, ref kind or predicate rejects the whole mission (§7.1). Ref kinds: Node, Passage
  (resolved on arrival), Anchor, Pose, Var (bound by an earlier `cross … bind=`).
- **Affordance nodes carry a generic contract** (cortex `dsr_attr_name.h`): `aff_kind` (a label, "never a dispatch key"),
  `aff_policy`, `aff_goal_*`, `aff_timeout_ms`, `aff_on_fail`, options (`aff_option_names` + poses: "a consumer may only
  choose a name the producer listed"), and the terminal `aff_outcome` (`satisfied` / `timeout` / `refused` / `abandoned`).
- **Selection** (`common/affordance_manager/affordance_manager.h`): G in nats, one claim per consumer (INV-6).

## The design

### 1. Cards: each concept declares the kinds of affordance it can offer

Each concept agent publishes, at start, one **card** per kind of affordance it can offer, on a schema metaconcept node it
owns (no RT edge). A card describes a kind, not an instance; it exists whether or not any object of the class is in view.
- **kind** (the `aff_kind`) and the **object class** it applies to (or none: go-charge);
- **description** of its intended use, written for a planner and a person ("open a fridge door");
- **typed parameters**, with the IR's `FieldType`s (e.g. `side: String`, with the option names the producer serves);
- **preconditions and effects** as predicates in the IR's `Pred` vocabulary over beliefs concept agents own (`open`
  requires `near(object)`, yields `door_open(object) ≥ p`);
- **outcome words** beyond the four generic ones, so failures stay typed (for `Mission::fixes` and the why-curiosity
  design);
- **expected cost and gain**, or how they are computed, so the planner can prefer the cheaper step without inventing
  numbers.

A kind whose agent is not running has no card: nobody could execute it, so the planner cannot plan it. This is honest, not
a gap.

### 2. Objects the planner can name, at three horizons

A step's object reference can be:
- **live**: a node in the graph now (the current room);
- **remembered**: an LTOM entry, by name, with its `uid`, room and pose (another room, or this room but out of view);
- **by class**: "a fridge", "any cabinet", possibly qualified by room ("the fridge in the kitchen"), for objects not seen
  yet or when the person does not care which. Bound at run time, like `cross … bind=`.

The planner's STATE lists, per horizon, the objects with their class, and the cards that apply to each class, so the
planner sees "fridge_1 (remembered, kitchen, last seen 2 h ago, P(exists) 0.9): open, approach(front|left)". Filtered to
the classes and rooms the request names, plus the current room; the remembered-ways line (LTSM) stays as it is, so the
planner can reach any remembered room.

### 3. One generic step: `use`

`use kind=<card> object=<ref> [option=<name>] …` (claims the base).
- **Checker:** the card exists; the reference's class matches the card's class; the option is one the card lists; for a
  remembered or by-class object in another room, a way there is known (LTSM) or the plan's earlier steps lead there.
- **Getting there is part of the step's precondition, not hidden in it.** The planner writes the legs (cross, go_to) as
  today, or a remembered object's `go_to` is expanded the way `remembered_goto_card` does. The checker's precondition
  chain (below) flags a `use` the robot cannot be near when it runs.

### 4. Binding when the step runs

The controller resolves the reference to a live affordance node of that kind:
- **live:** its affordance of that kind;
- **remembered:** the live object LTOM has recalled as that `uid` (the recall link), then its affordance of that kind;
- **by class:** a live object of that class in the current room; if several, the one with the lowest G; bound once, kept
  for the rest of the mission.

Then it claims the affordance through the same executing-edge protocol the selector uses (`executing_option` for an
option) and waits for `aff_outcome`: `satisfied` → the step succeeds; `timeout`, `refused`, `abandoned` →
`failed|<step>|<outcome>`. If no matching affordance is offered within the step's budget (the object is still being
perceived, or is not where it was remembered), `failed|<step>|not_offered` (or `not_found` for a remembered object that
LTOM did not recall in that room). An offer withdrawn during the step: `failed|<step>|withdrawn`. The mission's own
`on_fail` decides what follows.

### 5. The checker chains preconditions

A step whose card requires `near(object)` or `in(room)` must have an earlier step whose effect gives it, or the fix round
is told which precondition is missing. Built-in verbs get effects too (`cross` yields `in(room)`, `go_to` and `approach`
yield `near`). A check over the plan, not a symbolic planner: the LLM still writes the plan.

### 6. The IR table becomes extensible from the graph

The checker loads the published cards as extra ops next to the compiled ones. A name collision (with a built-in or between
concepts) is rejected at publication and logged. §7.1 unchanged: anything unknown rejects the whole mission.

## Stages

**Stage 1: cards, the three horizons, `use`, binding.** Sections 1–4 and 6. The first cards: object approach and one new
kind that has no verb today (a cabinet or fridge open, or an epistemic look), so the stage is proven on something the
fixed vocabulary cannot do. The built-in verbs keep working unchanged.

**Stage 2: preconditions and migration.** Section 5, and the built-in verbs move to cards one at a time (door approach,
open, cross first), each A/B on `check_llm_missions.py`: same requests, no accuracy drop, before the verb leaves the
compiled table. Go-charge (battery design) and the why-look (why-curiosity design) are born as cards.

## Goals

- A new concept's affordance is usable in a plan, on objects in other rooms and on objects not yet seen, with no edit to
  language_agent, `mission_ir.h`'s code or the controller.
- Plan steps go through the same claim protocol as the selector: no second execution path.
- Every failure of a `use` step is typed, including "not where I remembered it".

## Non-goals

- A symbolic planner (PDDL, search).
- Changing how the selector ranks affordances when no mission runs.
- The LLM writing probabilities, costs or gains: those come from the producers and the memories.

## Anti-goals

- Planning only over the affordance nodes that exist now (rev 1's stage 1, dropped by the owner).
- Dispatching on a node name or on `aff_kind` in the controller: the generic executor runs the contract.
- A plan step that bypasses the affordance manager's claim (INV-6).
- Listing every object and every card in the prompt, unfiltered.
- A card and a hand-written skill note describing the same action: once a verb has a card, its note is generated from the
  card or removed.

## Left to the builder

- The schema node's name and the card serialisation on the graph ("publish small, at low rate").
- The STATE filter's exact rule, checked on `check_llm_missions.py`.
- How a `use` claim takes precedence over the selector while the mission holds the base (reuse the built-in verbs' path).
- The new Ref kinds (remembered by uid, by class with optional room) in `mission_ir.h`.

## Success

- **Stage 1**, on the eval plus new requests: "go to the kitchen and open the fridge" from the bedroom is planned before
  the fridge is in view, runs live, binds to the recalled fridge, ends `satisfied`; "open a cabinet in room_2" binds by
  class; a remembered object that was moved ends `not_found`, typed. No drop on the existing eval requests.
- **Stage 2**: the checker rejects a plan with an unmet precondition and the fix round repairs it; the door verbs are
  migrated to cards with no accuracy drop; go-charge is planned and executed with no change in language_agent or
  controller.

## Order

Not scheduled. Same queue as the CPU, battery and why-curiosity designs, after the shared-engine work, unless the owner
decides otherwise.
