# A typed grammar for relations between objects (design note, 2026-12-27)

Status: design only. Nothing is built. It came out of the concept creation demonstration
(`docs/superpowers/specs/2026-12-19-concept-creation-loop-design.md`, branch `feat/concept-loop`), which creates
new *object* concepts from unexplained matter. This note covers the next step, new *relations* between objects,
created from unexplained coincidences.

## 1. The loop it serves

1. **Trigger.** Objects meet an unexplained coincidence. They are arranged more regularly than chance, given
   what each object's own concept already predicts.
2. **Proposal.** The VLM proposes roles and a relation. It writes a term in the grammar below, never numbers or
   code.
3. **Test.** The relation must predict objects in other rooms better than the objects' own priors do, by more
   than its description costs. The scene that prompted it can neither fit nor confirm it.
4. **Shadow, then live.** In shadow the relation predicts and logs, but sends nothing. Once live it sends each
   member a prior that leaves out that member's own evidence.

The grammar is what makes step 2 open-ended and steps 3 and 4 possible. A relation the robot can test must be a
predictive density over where the members are. Free text cannot be scored, and free code cannot have its
complexity counted or its constants kept out of the prompting scene. A typed term can do both.

## 2. Where this sits in Active Inference

A coincidence is not ordinary prediction error. Each chair is well explained by the chair concept. What is
improbable is the joint configuration under the current model's implicit assumption that objects are placed
independently, each from its own class prior.

In free-energy terms the independent model is accurate but expensive. It spends separate parameters on every
member. A relational model reaches the same accuracy with a few shared parameters, so it has lower complexity and
higher evidence. Creating a relation is therefore *structure learning*, the Bayesian model expansion and
reduction of Friston and Penny (2011) and Smith et al. (2020). In cognitive science it is Barlow's "suspicious
coincidence" and Griffiths and Tenenbaum, "From mere coincidences to meaningful discoveries" (Cognition, 2007).

This splits the decision in two, which matters for the MURMUR argument.

- **Detecting** a coincidence needs no alternative model in hand. The scene is compared with scenes resampled
  from the current independent model (section 6).
- **Weighing** a relation's gain against its complexity is possible only once a proposal exists (section 7).

Once a relation exists, it also carries epistemic value. Looking into another room where its roles occur reduces
uncertainty about it, so an Active Inference agent has a reason to go and look. That is curiosity in the full
sense. The owner decided (2026-12-27) that it goes through epistemic affordances (section 8).

## 3. Types

| Type | Meaning | Examples |
|---|---|---|
| `Object` | a tracked object node with a class and a pose (x, y, yaw) | `chair_3` |
| `Role` | a typed variable bound to one or more classes, with a multiplicity | `seat: {chair, armchair}*`, `hub: {table}` |
| `Surface` | a wall, the floor or a top surface of an object | `wall`, `top(table)` |
| `Axis` | a direction derived from a role or surface | `long_axis(hub)`, `normal(wall)` |
| `Region` | an area derived from a role or the room | `footprint(hub)`, `room` |
| `Arrangement` | a set of placed roles together with the relation that holds among them | the dining set |

`Arrangement` is the type that lets a relation take relations as arguments (section 5.3).

Every term is type-checked before it is scored. An ill-typed term is returned to the VLM once with the parse
error. A second failure ends the attempt and is logged.

## 4. Primitives

Each primitive is a log-density factor over the poses of its arguments, with at most two free parameters. The
VLM never sets these parameters. They are fitted in the held-out rooms (section 7).

| Primitive | Factor | Free parameters |
|---|---|---|
| `near(a, b)` | distance a–b, log-normal | μ, σ |
| `facing(a, b)` | a's yaw points at b, von Mises | κ |
| `bearing(a, b, ref)` | b's direction in ref's frame, von Mises | μ, κ |
| `parallel(u, v)` / `perpendicular(u, v)` | angle between two axes, von Mises | κ |
| `aligned(S, axis)` | offsets of a set across an axis, normal | σ |
| `spaced(S, axis)` | equal gaps between consecutive members along an axis | σ |
| `mirror(a, b, axis)` | b is the reflection of a, residual normal | σ |
| `on(a, surface)` | a rests on a surface (height) | σ |
| `against(a, surface)` | a's back is flush with a surface | σ |
| `inside(a, region)` | a lies in a region, soft boundary | σ |
| `count(role)` | number of members bound to a role, Poisson | λ |

Adding a primitive is an engineering change by the owner, not something the VLM can do. The primitives should
stay few and geometric. Each must have a density, and each must be one that people would recognise.

## 5. Combinators

### 5.1 Composition

| Combinator | Meaning |
|---|---|
| `and(f, g)` | product of factors |
| `forall(x in R, f)` | one factor applied to every member of role R, with one *shared* parameter set |
| `pairwise(R, f)` | factor over consecutive or all pairs in R, shared parameters |
| `in_frame(ref, f)` | f expressed in ref's frame, so the relation moves with ref |

`forall` and `pairwise` are where the compression comes from. Six chairs around a table cost one `near` and one
`facing`, not six of each.

### 5.2 Naming

`define name(roles) := term` adds a named relation to the library. Today's five relations become library
entries rather than a fixed menu.

```
define around(seat*, hub)  := forall(s in seat, and(near(s, hub), facing(s, hub)))
define beside(a, b)        := and(near(a, b), parallel(axis(a), axis(b)))
define facing_pair(a, b)   := and(facing(a, b), facing(b, a))
define in_a_row(S*, axis)  := and(aligned(S, axis), spaced(S, axis))
define on_top(a, b)        := on(a, top(b))
```

The VLM can propose a new definition. This is how the robot gains relations it did not have: a new name for a new
composition, which then costs one symbol wherever it is reused. Some examples a VLM would plausibly propose:

```
define symmetric_about(S*, hub) := pairwise(S, mirror(_, _, long_axis(hub)))
define along_wall(S*, w)        := and(in_a_row(S, axis(w)), forall(s in S, against(s, w)))
define conversation(S*)         := and(pairwise(S, near(_, _)), forall(s in S, facing(s, centroid(S))))
```

None of these is in the current set of five, and each is testable at once.

### 5.3 Relations over relations

`same_as(A: Arrangement, B: Arrangement)` predicts B's configuration from A's, up to a rigid transform, with one
residual σ. Example:

```
same_as(around(seat*, dining_table), around(seat*, coffee_table))
```

This reads as "the sitting area repeats the dining arrangement around a different centre". It is the first case
that is a genuine relation between relations rather than a richer first-order relation. It is the case that
matters for MURMUR's higher-order claim (H1) and for the typed grammar and metaconcept in Listing 1 of the
proposal. It should be the stretch goal of any demonstration, not its first step.

## 6. Trigger: detecting a coincidence

The trigger must not depend on the relations the robot already has, or it could never notice one it lacks.

1. **Null scenes.** Resample each object's pose from its own concept's placement prior, which is already
   available (furniture is born on a wall and aligned with the room axis, priors held by each concept). Keep the
   room, the classes and the counts. This keeps everything the robot already explains and removes only the
   coupling between objects.
2. **Statistic.** Enumerate small terms automatically (depth at most 2, roles bound to classes present in the
   room) and record the best log-likelihood ratio of any term against the independent model, after fitting its
   parameters *in this scene*. This fit is used only to detect, never to accept.
3. **Coincidence.** Compare the real scene's statistic with its distribution over null scenes, as a permutation
   p-value or, better, as the evidence that the scene is not a null draw. The scene is flagged when it is
   improbable under the nulls.

Every real room is somewhat regular, so something must decide *when a coincidence is worth a question to the
VLM*. A fixed cutoff on the evidence would be a threshold under the CLAUDE.md modelling rule. The proposed
alternative needs no cutoff: the relation agent keeps a queue of flagged coincidences ranked by their evidence and
asks about the strongest one whenever the VLM is free. Weak coincidences are never refused. They simply wait
behind stronger ones, and their evidence can grow as more of the room is seen. (Owner, 2026-12-27.)

The enumeration also tells the VLM *which objects* look coupled, which is its main input.

## 7. Proposal and test

**What the VLM receives.** A rendered top view of the room with object outlines, each object's class, and which
objects the enumeration found coupled. No numeric poses are needed.

**What it returns.** Role bindings and one term, optionally with one new `define`. In JSON, a term is a tree of
grammar symbols with no numeric fields. The parser rejects numbers.

**What the VLM adds beyond enumeration.** The enumeration finds shallow structure in one scene. The VLM
contributes role choices across classes (`seat: {chair, armchair}`), deeper terms that enumeration would not
reach, names, and relations between arrangements. Its common sense decides what to try, and the test decides what
is kept.

**The test.**
- **Data.** Rooms other than the prompting one in which the term's roles can bind. The prompting scene is
  excluded from fitting and from scoring.
- **Score.** Leave-one-room-out predictive log-likelihood of the members' poses under the term, with its
  parameters fitted on the other held-out rooms. The baseline is the same objects under their own class priors.
  "No relation" with uniform placement is not a fair baseline.
- **Complexity.** Subtract the term's description length: its symbols under a prior over terms in which library
  names cost one symbol, plus the usual (1/2) log N per fitted parameter.
- **Acceptance.** Accept when the penalised gain is positive. Zero is the natural point of a log Bayes factor,
  not a tuned value.
- **Coverage.** Report in how many rooms the roles bound. A term that binds in only one held-out room has almost
  no evidence, and the score shows that without a separate rule.

**Multiple comparisons.** The VLM makes one proposal per trigger, so the test is not a search over the grammar.
If it is allowed to retry, the number of attempts is logged and charged against the prior over terms.

## 8. Shadow and live

**Representation.** A relation is a node of its own, like the LTSM abstract passage node: a `metaconcept` with
no RT edge, edges to the member object nodes, and its own parameter posterior.

**One agent for all relations (owner, 2026-12-27).** Relations are expected to outnumber objects, so one agent per
relation would scale badly. A single `relation_concept` agent owns every relation node. It runs the trigger, the
VLM proposal, the test, shadow and live, and probation. It also publishes the epistemic affordances below. Object
concept agents stay unchanged apart from reading the prior a relation sends them.

**Epistemic affordances (owner, 2026-12-27).** A relation in shadow or on probation publishes an epistemic
affordance towards places where its roles may bind but have not been observed, such as another room or an unseen
side of the current one. Its value is the expected information gain about the relation, so an uncertain relation
draws the robot and a settled one stops drawing it. The robot's existing action selection weighs it against
everything else, as for the other epistemic affordances.

**Shadow.** For each member the relation computes a predictive density from the other members, integrating over
its parameter posterior. It logs the log-predictive gain over the member's class prior on every new observation.
It sends nothing.

**Live.** Each member receives the *cavity* prediction, computed from the other members and the relation
parameters with that member's own contribution removed. This is the expectation-propagation construction and
prevents a member from confirming itself. Two rules keep it sound beyond one hop:

- the relation's parameters are updated only from observations, never from the priors it has sent;
- the prior's weakness comes from the parameter uncertainty in the predictive, not from an extra tempering
  constant.

**Probation and retirement.** The relation keeps a running log Bayes factor against the class-prior baseline,
discounted over time so that old evidence fades. When it turns negative, the relation returns to shadow and then
is withdrawn. This is the inverse of the trigger and the same rule as *probation* in the MURMUR proposal.

## 9. Relation to MURMUR

- **Answer condition.** "Predict objects in other rooms better than the objects' own priors, net of complexity"
  is fixed before the proposal arrives and does not change with it. This is H2 at small scale.
- **No self-confirmation.** The rule that the prompting scene cannot confirm the card blocks the drift H2 is
  about.
- **Two stages of the trigger.** Section 6 is the concrete answer to the external reviewer's point (2026-12-20,
  21:50) that the robot cannot weigh evidence for a model it does not yet have.
- **Higher order.** `same_as` gives a relation over relations. A demonstration that reaches it supports H1's
  higher-order claim directly.
- **Feasibility example.** Once it runs on Webots rooms, the loop is a candidate feasibility example for stage 2.

## 10. Decisions and open questions

Owner answers of 2026-12-27:

1. **Owner of relation nodes.** One agent, `relation_concept`, for all higher-order relations (section 8).
2. **Rooms.** Three rooms for now, easily extended. With three rooms, leaving out the prompting room leaves two,
   so each held-out score is fitted on one room and tested on the other. The evidence will be thin at first,
   and the test reports it as such. More rooms are the first thing to add.
3. **Primitive set.** Section 4 accepted.
4. **Epistemic action.** Yes, through epistemic affordances (section 8).
5. **Time.** Yes, relations over time are wanted. They come after the first version (section 11) with a
   temporal primitive (for example, a relation that holds during or after meals).

6. **When to ask the VLM.** A ranked queue, not a cutoff (section 6).

## 11. Non-goals for a first version

- VLM-written code or numbers, under any circumstances.
- New primitives proposed by the VLM.
- Relations over time (wanted, planned for the second version).
- `same_as` before at least one first-order relation has passed shadow and gone live.

## 12. Procedures: higher-order affordances

The same loop can learn new procedures. Relations explain where objects are. Procedures explain how actions turn
out, and a higher-order procedure takes another procedure as its argument (the metaskill of Listing 1 in the
MURMUR proposal). This section builds on two earlier designs: the procedural-memory plan of 2026-10-23
(distilling successful missions into procedures with typed slots and a confidence) and
`docs/superpowers/specs/2026-12-08-plan-with-affordances-design.md` (concept agents publish one affordance card
per kind, with typed parameters, preconditions, effects and cost, and the planner binds them at run time).

### 12.1 Where procedures live

Affordances hang from objects, and a plan is a sequence of affordances provided by objects. A procedure spans
several objects, and a metaskill takes a procedure as argument, so neither has an owner object. Procedures refer
to *kinds* of affordance through typed slots, bound to objects only when the procedure runs.

- **Objects** keep providing primitive affordance cards, as now.
- **The procedural agent** keeps every procedure in its own store (owner, 2026-12-27). Procedures are not graph
  nodes. The agent publishes a card for each procedure that is live.

Two kinds of entry:

| Kind | What it is | Example |
|---|---|---|
| Macro | a fixed composition of affordance steps with typed slots | `check_lights($ROOM)` from the 2026-10-23 plan |
| Metaskill | a term that takes a procedure as an argument | `recheck_after(interruption, P)`: after the interruption, confirm again each remaining precondition of P that it may have invalidated |

The procedural agent is a sibling of `relation_concept`. The two share the grammar machinery: the type checker,
the ranked trigger queue, the held-out test and probation. One agent owns all relations and one owns all
procedures, for the same scaling reason (section 8).

### 12.2 Types and primitives

| Type | Meaning |
|---|---|
| `AffordanceKind` | a kind of affordance as declared on a card (`open`, `cross`, `approach`, `sit`) |
| `Condition` | a predicate the graph can check (a person present, a door open) |
| `Effect` | a condition an affordance makes true or false |
| `Event` | something that happens during execution (an interruption, a person leaving, a timeout) |
| `Procedure` | a composition of affordance steps, a macro or a metaskill |

| Primitive | Meaning |
|---|---|
| `use(kind, slot)` | execute a primitive affordance of a kind on the object bound to a slot |
| `pre(p)` / `effect(p)` | the preconditions or effects of a procedure, computed, never written |
| `enables(a, b)` | an effect of a satisfies a precondition of b |
| `invalidates(event, c)` | an event can make a condition false |
| `holds(c)` | check a condition now |

Conditions must be observable in the graph. Where an affordance card does not yet declare its preconditions and
effects, adding them comes first.

### 12.3 What the planner sees

The procedural agent publishes each live procedure as a card in the same format as an object's affordance card:
description, typed parameters, preconditions and effects, cost and confidence. The planner (the VLM) then plans
with two kinds of step:

- `use kind= object=` for primitive affordances (2026-12-08 design);
- `call procedure= args=` for anything in the procedural store.

A macro's preconditions and effects are computed by chaining its steps, as for a classical macro-operator. It
requires what its steps require and no earlier step provides, and it achieves what its steps achieve and no later
step undoes. A metaskill's card is computed from the card of the procedure it receives. The VLM never writes a
precondition, an effect or a number. Planning becomes more efficient because the planner searches over fewer,
larger steps that carry their own confidence.

### 12.4 How the controller executes them

The controller learns nothing new. The mission executor expands every procedure into steps it already runs.

- A **macro** expands into its sequence of primitive `use` steps, with slots bound at run time.
- A **metaskill** expands into a control structure around its argument procedure. `recheck_after(E, P)`, for
  example, becomes: run P, watch for E, and when E occurs, check `holds(c)` for each remaining precondition c of
  P with `invalidates(E, c)`, and re-achieve any that fails before continuing.

**Design rule.** The combinators of the procedural grammar are exactly the control constructs of the mission
executor, the interpreter in `common/mission/mission_interpreter.h`, which the controller runs in its control
loop. It owns the control flow (`seq`, `repeat`, `on_fail`, `until`, budgets, anchors, `expect`) and nothing about
how a leaf moves the robot. Add the merged mission triggers (`watch`, `if`, `seen`) and the planned `for_each`,
`exists` and three-valued negation (step 3b of the 2026-10-23 plan). The VLM can combine these in new ways, and that is how new procedures arise. Every
procedure the grammar can express is executable without changing the controller, and its card can be computed.
The controller still executes only primitive affordances, which keeps the safety argument simple. Compiling a
well-confirmed procedure into a faster habit is left for later.

**Reviewed extension of the grammar (owner, 2026-12-27).** The set of constructs is closed at run time and open
over time. Two kinds of learning are kept apart:

- **Learning within the language.** New procedures, composed from existing constructs, learned online through
  the loop of 12.5 and usable as soon as they pass it.
- **Extending the language.** New control constructs, added rarely and only after review.

An extension follows the pattern of the concept creation loop that creates a new agent:

1. **Trigger.** The robot repeatedly fails to express something it needs. Proposals that fail to type-check for
   want of a construct, or recurring EM failures that no term in the grammar fits, accumulate as evidence and
   enter the ranked queue like any other candidate. A recurring need to do two things at once is an example. The interpreter already names `parallel` as the
place where resource claims would be checked, so it is a natural first extension.
2. **Proposal.** The VLM describes the construct in words: what it does, its arguments and how it ends or
   fails. It writes no code.
3. **Draft and semantics.** Code for the executor is drafted together with the construct's semantics, the rule
   that computes its contribution to a card's preconditions, effects and cost. A construct without computable
   semantics is refused, so cards stay computed and never written.
4. **Review.** The draft is reviewed remotely, as a new concept card is reviewed before it is accepted, and the
   owner approves the installation.
5. **Test.** The construct is exercised in simulation on the cases that prompted it and on others, with the
   executor's existing test suite.
6. **Install.** The executor gains the construct as a deliberate versioned release. From then on the VLM can
   combine it like any other construct, and procedures that use it go through 12.5 as usual.

**What is ruled out.** The VLM never writes code that executes directly (as Voyager does in Minecraft), and no
generated code runs in the controller without review. Arbitrary code could bypass the affordance refusal
protocol, would carry the crash hazards of a real-time agent on the shared graph, cannot have its preconditions
and effects derived, and can hard-code constants from the scene that prompted it. A construct reaches the
controller only as reviewed, tested interpreter code in a versioned release. The interpreter stays pure (no graph,
no Qt) and acts on the world only through the leaves the controller implements.

### 12.5 The learning loop for procedures

- **Data.** The episodic-memory (EM) archive. EM stays a recorder. Counting patterns and building procedures
  belongs to the procedural agent (2026-10-23 decision).
- **Trigger.** Recurring patterns in EM that the affordances' own cards do not explain. The `fixes` provenance
  (main `e75786c5`) records which mission fixed which failure, so the same kind of fix recurring after the same
  kind of event is the unexplained coincidence for actions and prompts a metaskill. A sequence of steps repeated
  more often than chance prompts a macro. Candidates enter the same ranked queue as relations (section 6).
- **Proposal.** The VLM writes one term in the procedural grammar, with no numbers and no code.
- **Test.** Replayed EM episodes from missions *other* than those that prompted the proposal. The procedure must
  predict outcomes better than the affordance cards alone, or reach the same outcomes in fewer steps or with fewer
  failures, by more than its description costs. Transfer to a procedure other than the prompting one is the
  decisive case.
- **Shadow.** The procedure predicts what would have happened if it had been used, on each new mission, and logs
  it. It is not offered to the planner. The simulator, with interruptions injected on purpose, and the
  language agent's subjunctive "imagine" path can supply cases faster than real missions.
- **Live.** The card is published and the planner may call the procedure. The person confirms each use, as for
  every mission today, until confidence is high. Confidence follows the WAF rule already chosen for procedures
  (Πm += uη on a confirmation, Πm *= γ on a surprise, c = Πm / (Πm + Πs)), kept per procedure, per step and per
  binding. That rule is the probation of section 8 for procedures.
- **Epistemic affordance.** A procedure in shadow or on probation can publish an epistemic affordance to *try*
  it in a safe setting, which gives cleaner evidence than waiting, because the robot can intervene. Trials are
  limited to procedures whose steps are all permitted actions.

### 12.6 First case

`recheck_after(interruption, P)` in simulation, with interruptions injected into the walking and door-crossing
missions, accepted only on transfer to a mission other than the one that prompted it. It is the MURMUR proposal's
own example (a carer who ended a shift during an interruption), it only adds checks so it is safe, and it
exercises every step of the loop.

### 12.7 Open

- Which affordance cards already declare preconditions and effects, and which need them before 12.2 applies.
- The speaker model: who said what, and how much weight an instruction carries (12.8).
- The social types of 12.8 and the test for norms, before any convention is learned.

### 12.8 Instructions as proposals

Once the natural-language channel is in place through the language agent, instructions are likely to become one
of the main ways the robot learns (owner, 2026-12-27). They fit the loop with little change, because an
instruction is another source for the *proposal* step, with a stronger trigger.

**The loop with an instruction.**

- **Trigger.** A person's instruction replaces the coincidence. It does not wait in the ranked queue, since the
  person asked. Example: "If you are interrupted on a walk, check that the carer is still available."
- **Proposal.** The VLM translates the instruction into a term in the grammar instead of inventing one:
  `recheck_after(interruption, walk)` with the condition `carer_available`. If the words cannot be translated,
  the robot asks the person to rephrase or show it. It does not guess.
- **Test.** An instruction can be wrong, too narrow or misheard, so it still goes through shadow and probation.
  The person's word sets a high starting confidence. How high may depend on who gave it, which needs the speaker
  model already noted as missing for naming objects. Confirmation of each use by the person, the existing rule
  for missions, applies to instructed procedures as well.
- **Scope.** The person said "on a walk". Whether the procedure also holds for the library trip is exactly what
  the transfer test measures. Where the evidence cannot decide, the robot asks, an epistemic action directed at
  the person.
- **Extension.** An instruction the grammar cannot express ("do both at once") becomes a trigger for the reviewed
  extension of 12.4, with the person's words as the construct's description.
- **Relations too.** "The chairs always go around the table" becomes a relation term (section 5) that enters
  shadow directly.

**Social relations, conventions and culture.** The same channel opens the way to learning what no amount of
watching objects reveals: who is who to whom, what a household does and when, and what is expected of the robot.
Examples: "the chair at the head of the table is the grandfather's", "we don't phone my mother after nine",
"knock before entering a bedroom". This needs three additions to the grammar.

1. **Social types.** `Person`, `SocialRole` (resident, relative, carer, visitor), `Practice` (a meal, a visit, a
   walk) and `Time`. Relations between people and between people and practices then use the same combinators.
   The relation over time of section 10 becomes essential here, because most conventions are tied to times and
   occasions.
2. **Norms are not regularities.** A relation predicts what is. A convention prescribes what should be done, and
   a single violation does not refute it. The test for a norm is therefore what it predicts about people's
   *reactions*: corrections, complaints and approvals recorded in EM, and requests that would otherwise have to
   be repeated. A norm that never changes how people respond has no evidence for it.
3. **Authority.** Who may set a convention, and whose instruction wins when two people disagree, are questions
   for the household and the governance work, not for the learner. Instructions carry their speaker. Conflicts
   are put back to the people concerned and are never resolved silently. A convention about a person is personal
   data, and keeping or sharing it follows the consent rules of the governance design.

**Culture.** A household's conventions are its local culture. Conventions that recur across households, under
their consent, are candidates for transfer, with the held-out test of section 7 applied across households instead
of rooms. A convention that only one household holds stays in that household.

**Relation to MURMUR.** This is H1 in the robot. A public code lets a person hand over a procedure over procedures,
or a norm, that the robot could not easily construct alone. The robot still recognises and tests it itself, which
is the premise that a learner can recognise a useful answer before it can construct one.
