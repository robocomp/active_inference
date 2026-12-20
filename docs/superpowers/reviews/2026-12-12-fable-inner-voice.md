# Inner voice: surprise at many levels, self-generated missions, structural outputs (review and co-design)

Reviewer: Fable, 2026-12-12. Read-only on code; nothing was built or run. Answering the owner's idea of 12-12, which
widens `docs/superpowers/specs/2026-12-05-why-curiosity-design.md` (called "12-05" below).

Marks: **V** = read in the code or spec today; **I** = inferred, not traced. Literature references are from memory and
must be checked before they go into a paper.

Read for this note: CLAUDE.md, the 12-05 spec, the CPU and battery homeostasis specs, the class-card-generation,
reported-evidence, glimpse and structure-from-evidence specs (heads only), the 12-10 engine review (first sections),
`language_agent/src/chat_session.cpp` (prompt assembly, by grep), `mission_plan.h` (`WakeQueue`, `planner_request`),
`imagine_succeed.h::route_odds`, `common/mission/mission_ir.h`, `common/episodic/em_schema.h`, `em_builder.h`,
`language_agent/etc/skills/missions.md`, `vygotskian_machine/LANGUAGE_OVER_BELIEF_HIERARCHY.md` (sections 0 and 1).
Not read: the body of the episodic agent, `em_consolidate.h`, LTSM/LTOM store code, the controller's mission intake,
the Vygotskian paper sections.

## 0. Position in one page

The idea is sound and it is the natural next step of 12-05, but three things in it need to be said plainly first.

1. **The surprise the agents publish today is not a usable currency.** The concept agents' `free_energy` is a mean
   per-point fit energy with no prior term that swings with the viewpoint (CPU spec rev 2, V). The 12-10 review found
   the engine's posteriors overconfident in several places (double-counted priors, constant detection rates). If the
   inner voice listens to concept-level surprise now, most of what it hears is our own modelling faults, and the robot
   would drive around investigating bugs. That is useful as a diagnostic for us and wrong as a driver of behaviour.
   Mission and claim outcomes are in better shape (Beta odds from `route_odds`, promised vs delivered nats on claims).
   So the order of levels in 12-05 (missions first) stays, for a stronger reason than convenience.
2. **In a fixed predicate vocabulary the VLM adds little to hypothesis generation.** With about ten predicates and the
   entities near the failure, a deterministic enumerator produces the same list. What only the VLM can add is (a) a
   cause read from the image that no agent models ("a box in the doorway"), (b) the choice of which entities are
   relevant when there are many, (c) the narration. Case (a) falls outside the vocabulary and 12-05 drops it. I argue
   below that it should be counted instead of dropped, because it is the only honest input to structure learning.
   Expect the fixed-list control to tie with the VLM in the first experiment, and say so before running it.
3. **"Create or modify an agent" is three different things** with very different risk: a count in a memory, a new
   conditioning variable in an existing belief, and a new process in the fleet. Only the first two can be accepted by
   the model alone. The third has a workable route today only for one family (a new countable class through the
   class-card pipeline) and needs the owner in the loop.

The unifying frame I propose: an explanation can live at one of three levels, **state** (the door is shut now),
**parameter** (this door is shut one time in five), **structure** (there is a kind of thing or a dependency the model
does not have). They map one to one onto the owner's three outputs (memories, modified agents, new agents). The inner
voice tries them in that order because each is a more expensive model, and it moves up only when the cheaper level
leaves surprise unexplained over repeated encounters. This bounds the "depth" at three by construction, and it is the
ordinary Bayesian Occam argument, not a rule.

This is also the **focused** mode of the Vygotskian machine note ("something diverged: diagnose and replan", V), with
the same contract: the VLM proposes, the models dispose. The inner voice should be written as that mode's
implementation, not as a parallel design.

## 1. From one surprise source to many

### 1.1 The currency: excess surprise, valued by its future

Raw surprisal `S = −ln p(o)` is not comparable across levels: a Bernoulli outcome gives 0–5 nats, a density over
hundreds of LiDAR points gives numbers that depend on the point count and the units. Two corrections make one scale.

- **Excess over the expected.** Each producer reports `S − E[S]`, the surprisal minus the entropy of its own
  prediction. For a Beta-Bernoulli outcome this is closed form. For a Gaussian innovation it is half of (NIS − its
  dimension). A calibrated model has excess with mean zero; a single positive value is noise, a run of them is evidence.
- **Accumulated as a model comparison, not as a sum against a cutoff.** Per subject (a door, an object, a route, a
  class) the producer keeps the log evidence ratio between "my model as stated" and a generic broader alternative
  ("something here changed or is not modelled"), with a hazard prior for change. This is Bayesian online change
  detection (Adams and MacKay 2007) and it yields a probability that the model is wrong here, with no threshold. It is
  the same shape as the "existence by log Bayes factor against an explicit null" that the metaconcept chassis already uses.

And one change to 12-05: there the gain of an explanation is capped by S, the past surprise. What an explanation is
worth is the **future** free energy it removes: (excess nats per encounter) × (expected encounters over the horizon),
where the encounter rate comes from the episodic `Stats` for that (kind, identity) (`n`, `first_t0`, `last_t0`, V).
A failure at a door the robot crosses ten times a day is worth explaining; the same surprise at a door crossed once is
not. This also removes the "dark room" ambiguity: the drive is expected information about causes weighted by future
use, never surprise itself, so the robot neither seeks surprising places nor avoids them.

### 1.2 Who publishes

The producer of the prediction, because only it holds the predictive distribution. Staged by how trustworthy the
number is today:

- **Level A, missions and steps:** the episodic agent, from `Stats` and the `route_odds` Beta. Nothing new upstream.
- **Level B, claims:** promised minus delivered information, already stored on every claim record (`Record::promised`,
  `delivered`, V). The episodic agent again.
- **Level C, memory contradictions:** LTOM (a remembered object absent where P(detect) says it should be seen), LTSM
  (`passage_llr`, room recognition mismatch). Each owner writes the excess on its own node.
- **Level D, concept fit:** only after the engine review's calibration items are closed and the CPU spec's
  information-in-nats signal exists (ET1). Until then it stays a developer plot, not an input.

Publishing costs one or two attributes per subject node (excess nats, encounter rate). New attributes mean
`REGISTER_TYPE` lines and a cortex reinstall by the owner; for levels A and B none are needed because the episodic
agent computes from records it already has.

### 1.3 Who owns the question, and where the VLM call lives

12-05 gave the `why_*` node to the episodic agent "unless that overloads it". With levels C and D the owner of the
question must read several agents' surprise and keep hypothesis posteriors, priors and habituation counts. That is a
different job from recording episodes. My recommendation:

- A small C++ agent, **`inner_voice`** (own unique id), with no LLM in it. It owns the `why_*` nodes, the ledger, the
  hypothesis posterior, the test offer and the closing. For the first experiment this code can sit in the episodic
  agent as a header-only module, so the 12-05 ruling holds until the split is justified by evidence.
- The **VLM call stays in `language_agent`**, as a third request type next to the chat turn and `plan_mission`'s
  planner request: its own short system text, no chat history, no tools. One ollama client, one GPU queue, and the
  existing rule that a held message from the person is served before any robot event (`next_idle_turn`, V) already
  gives the person priority. The answer goes back as a claim on `chat_intention` (the only node language_agent owns),
  read by the why owner, the same route as `human_claim`.

### 1.4 Which surprise to explain

Two decisions, both rankings in nats, neither a threshold.

- **Whether to ask the VLM.** Asking is an action with a cost: GPU seconds at the energy price, plus re-processing of
  the chat prompt afterwards (see 2.3). Its value is the expected information about the cause, which is at most the
  entropy of the current cause posterior, times the future weight of 1.1. Before the battery spec lands there is no
  energy price; until then asking is limited structurally (one open question, model idle), not by a tuned number.
- **Which test to run.** Each open question offers one test. Its expected free energy is the mutual information
  between hypotheses and the predicted observation, times the future weight, minus route cost. The controller already
  ranks offers as `G = λ·dist − epistemic_gain` with hysteresis (`affordance_manager.h`, V), so the questions compete
  with each other and with everything else with no new selector.

### 1.5 Why the loop ends

Structural rules first, because they do not depend on any number being right:

- Depth 1 on world state: a test's own failure never opens a question (12-05, keep).
- One question per subject at a time; a new surprise on the same subject adds evidence to the open question.
- A person's mission pre-empts a self mission at once, and the self mission is not resumed, only re-offered.

Then three model terms that make curiosity quiet itself without a counter:

- **Learning.** A confirmed cause updates the belief that produced the prediction, so the same event carries less
  excess next time (12-05).
- **Habituation to the unexplainable.** Per context the why owner keeps a Beta over "a question here was resolved".
  The expected gain of asking is multiplied by its mean. A surprise that inquiry never resolves (a flaky controller
  stall, sensor noise) starves itself. The same Beta per predicate kind records how often the VLM's proposals are
  confirmed, which is the measurement of what the VLM is worth.
- **Homeostatic prices.** With the battery spec, every self mission pays joules at the price of energy and carries the
  stranding risk; on a low battery only cheap, nearby questions survive. With the CPU spec, the VLM call pays its
  core- and GPU-seconds. The inner voice should not be switched on for unattended running before at least the battery
  price exists: without it `λ_cost = 0.2` nats/m is the only brake and it is a hand constant.

## 2. The VLM: what it is trusted for

### 2.1 The split

Trusted for: proposing candidate causes, choosing the relevant entities, writing a multi-step test when a route is
needed, and telling the story to the person. Not trusted for: any probability, any acceptance, any number.

- **Priors** of the hypotheses come from the owners' beliefs (door open probability, LTOM's moved belief, room
  localisation covariance).
- **The likelihood of the surprising outcome under each hypothesis**, `p(failure | cause)`, comes from episodic counts:
  every record stores `pre` facts (V), so "crossings that failed given the door was believed shut" is a count, with a
  generic Beta prior when there are few.
- The posterior over causes is prior × likelihood, with a residual "none of these" whose likelihood is the broad
  alternative of 1.1.

A simplification worth taking: **the inner voice is a speaker**. The 12-08 reported-evidence design already defines a
fixed predicate vocabulary (`gone`, `there`, `moved`, `is_a`, `is_not`, `door_open`, `door_shut`), a claim kind, and a
speaker whose two rates are learned from later confirmation. A VLM hypothesis is the same object with the speaker set
to "self". The likelihood ratio of this speaker starts at exactly 1, so a proposal moves no belief; it only names which
belief is worth testing. The rates are logged from the first day. Whether they may ever depart from 1 is an owner
decision (section 5). This gives one vocabulary, one validator and one read-back format for what the person says and
what the inner voice says, and it makes "that is an armchair, not a bed" available to the inner voice for free.

### 2.2 A hypothesis as a mission with a predicted observation

A hypothesis is admitted only if it compiles to four things:

1. a predicate over a named graph entity, whose belief has an owner;
2. a standpoint from which the owner's sensor model gives a usable P(detect), from the perception-card evaluator
   behind `can_see`;
3. the predicted observation under each competing hypothesis, computed by the owner's model at that standpoint;
4. a mission that reaches the standpoint.

Then the test is a proper comparison: the expected gain is the mutual information between cause and observation, known
before going, and the result is a likelihood ratio the owners compute from what the sensors return.

Today's mission language can already carry step 4 with no change to the IR: the `ways from here` legs, a `go_to
pose:ROOM(x, y)`, a `wait`, a `report` (V, `missions.md`). The predicted observation is not in the mission; it is on
the why node. I would not let the VLM write the test mission in v1. For a single predicate the mission is a template
(legs, standpoint, wait) that a function fills in. VLM-written tests are a second arm of the experiment, to measure
whether they add anything.

Hypotheses are not exclusive (the door can be shut and the robot mislocalised). A categorical posterior with a
residual is an approximation that is acceptable for v1 and should be named as one.

**Out-of-vocabulary proposals are counted, not dropped.** When the VLM, looking at the failure image, names a cause
with no predicate or no owner, the why owner stores it on the question as `unmodelled(label, place)`. It is never
acted on and never evidence. Its recurrence together with residual mass is the trigger for the structure level (3.4).

One hazard to design against: **selection bias**. The robot looks at a door mostly after failing at it, so it sees it
shut more often than the base rate. A post-failure look must update the state belief (the door now, with its
volatility), and must enter the long-run rate only as an observation conditioned on "looked after a failure". Folding
it into the unconditional Beta teaches the robot that doors are usually shut.

### 2.3 Prompt constraints

Measured or read today: the chat request is system prompt (about 6 k chars) + tools (about 25 k chars, your figure) +
history + trailing STATE, in 16 384 tokens on the desktop with `gemma4:12b`; the Orin runs `gemma4:26b` at 262 144 (V,
`config.toml`). The planner request is separate, temperature 0, no tools (V).

- The explainer request must be of the planner kind: no tools, no history. Budget: a skill file `explanations.md` of at
  most about 5 k chars (vocabulary, three worked examples), a focused STATE of at most about 3 k chars (the failed
  record's story, its `pre`/`post` facts, the entity names valid here, the owners' current beliefs as words), at most
  one image. Roughly 3 k tokens in, under 200 out.
- Output as text lines, one predicate per line, fenced blocks stripped: the mission eval found the text form at least
  as good as JSON and the models fence their output (V, `missions.md` front matter).
- Every name is validated against the STATE and every predicate against the spec table, as `mission_ir.h` does for
  missions; a line that fails is discarded and counted.
- Same `num_ctx` as the chat, or ollama reloads the model (V, config comment).
- Each explainer call breaks ollama's prompt-prefix reuse for the next chat turn (the STATE-last comment in
  `chat_session.cpp` measured the difference, V). The planner already pays this. It means an explainer call just
  before the person speaks costs them seconds; calls should go out when the chat has been idle, which the wake path
  already ensures.
- The mission eval numbers are for `gemma4:26b` on the Orin. I found no eval of `gemma4:12b` on explanations or on
  missions. A `tests/check_llm_explanations.py` in the style of `check_llm_missions.py` must exist and pass before any
  live run, on both models.

## 3. The three outputs, by feasibility

### 3.1 Memories and parameters: now

Counts and beliefs that exist: the door's passage Beta in LTSM, LTOM's moved and permanence beliefs, P(detect) on a
perception card, the speaker rates, and an episodic record linking the question to its cause and the nats resolved.

- Gate: none beyond the model, since the update is the count the observation implies.
- Requirements: provenance on every such update (`common/graph_provenance` exists), and the selection-bias rule of 2.2.
- Risk: low. The failure mode is a biased count, which is visible in the episodic record and reversible.

### 3.2 A new conditioning variable in an existing belief: now, small

This is the realistic meaning of "modification of an existing agent" and of "new predicate". Example: door_1's
crossing success depends on the time of day, or on whether a person is in the room.

- The VLM proposes the covariate from a **fixed list of covariates the records already carry** (time bin, room,
  preceding step kind, person present, direction of crossing).
- Acceptance is the marginal-likelihood ratio between the pooled Beta and the split Beta, in closed form (a ratio of
  Beta functions), computed on episodic counts. This is Bayesian model comparison between nested models, the discrete
  case of Bayesian model reduction (Friston and Penny 2011; Friston, Parr and Zeidman 2018), and the same
  "one comparison in nats" that the structure-from-evidence spec uses for rooms and doors.
- Gate: the comparison itself, plus a rule that the split is stored in memory as a dated, removable entry, so the
  reverse comparison can merge it back when the evidence fades.
- Risk: low to medium. Multiple comparisons: with many covariates tried, some split wins by chance. The prior over
  models must pay for the number of candidates tried (a count the why owner has).

### 3.3 A procedure or a line in a skill: soon, gated

A (cause, repair) pair that recurs across episodes becomes a candidate procedure (procedural-memory plan), or a line
in a skill note ("door_1 is often shut in the evening: test it before planning through it").

- It changes what the VLM reads when it plans for the person, so it can degrade person missions.
- Gate: the mission eval suite must not regress with the candidate in the prompt, then owner review. It should live in
  a memory and reach the model through the STATE, not by editing a file under `etc/skills` (agents talk only through
  memories).
- Risk: medium.

### 3.4 A new agent: one route is real, the rest is research

**The real route** is a new countable class. The class-card pipeline (12-08, V) already makes a class from a manifest,
two configs, an id and a link to the `countable_concept` binary, with the VLM choosing structure and a script
computing numbers from cited sources. The inner voice supplies what that pipeline lacks, the reason to run it:

- Trigger: residual mass that persists at the structure level, with a recurring `unmodelled` label at places where the
  residual field or the glimpse mechanism also reports something unexplained. No single signal starts it.
- Acceptance is model expansion followed by reduction. The new agent runs **on probation**: it reads, fits and
  publishes, and the controller and LTOM do not consume its nodes. It is kept only if, over a period fixed in advance,
  it lowers the fleet's unexplained surprise by more nats than its complexity and its CPU share cost (the CPU spec
  measured 0.1–0.2 cores per concept agent, V). Otherwise it is retired through the normal graceful stop.
- Gate: the pipeline's own checks (schema parse, synthetic fit with truth away from the prior mean, NEES), owner
  approval of the files, the id registry (an id collision is a SIGSEGV), `[Owns]` matching the id, a lifecycle
  conformance row. Launching a process is a fleet action and should stay a person's yes for now.
- Hard dependency: the detector's vocabulary. A class retina cannot label has no masks, and a YOLOE re-export is a
  separate task (class-card spec, V). Without it the new agent is born blind.

**Research, not engineering:** a new *kind* of concept (a latent state inside door_concept such as "locked", a person
blocking a passage, a relation between objects). These need code. Here the inner voice can produce one thing only: a
written diagnosis for the developers, with the episodes and the nats. That is consistent with the owner's stated
position in the structure-from-evidence spec: concepts are predefined templates, and the work studies how they are
instantiated, not where they come from. The inner voice instantiates class definitions inside a template family; it
does not invent templates. I would keep that sentence in any paper. Related literature to check: Smith, Schwartenbeck,
Parr and Friston 2020 (structure learning as concept learning in active inference), Friston et al. 2024 (supervised
structure learning).

**Modifying an agent's code or config constants:** never applied by the robot. A change request record for the owner,
nothing more. Note that the most frequent true cause of surprise in this codebase today is of this kind (12-10
review), which is why the report is worth having even though it is the least autonomous output.

Ranking by what to build: 3.1, then 3.2, then 3.3, then the countable-class route of 3.4 after the class-card pilot
has passed by hand.

## 4. A minimal first experiment

### 4.0 Step zero, offline, no robot code

Replay the stored episodic records of the existing tours through the ledger of 1.1 and report, per level A and B: how
many records carry positive accumulated evidence of misfit, on which subjects, how many per robot-hour, and what the
true cause was where the run notes give it. Then run the explainer prompt on those same records with both models.
This costs a script and a skill file. It answers the question that decides everything else: is there enough real,
explainable surprise in a normal run to feed a second level of dynamics, or is it nearly all software faults? If the
answer is the second, the first product is the developer report, not self-generated missions.

### 4.1 Live, Webots three rooms (ring R1–R2–R3)

Extends the 12-05 experiment so that the second-level loop is visible end to end and its termination is measured.

1. Warm start with enough R1→R2 crossings that door_1's Beta is confident. Battery simulation on.
2. Out of the robot's view, shut door_1 with `sim_door`. The person commands "go to room_2". The mission fails.
3. Expected chain: excess surprise on door_1 → a `why_*` node → explainer call → hypotheses → the test offer wins once
   the robot is idle → a mission with `author = Self` (the schema and `open_self` exist, V) → door_concept's open
   probability moves → the question closes on "door shut" → the state belief and the conditioned count update.
4. The person repeats the command with the door still shut. Expected: `imagine succeed` now prefers the route through
   room_3, and the excess surprise of this second encounter is lower.
5. **Null arm:** a failure with no cause the vocabulary can express (a crossing aborted by an injected stall).
   Expected: the question closes as unexplained, and on the second and third injected failure the expected gain of
   asking has fallen through the habituation Beta, so fewer tests are run.
6. **Pre-emption arm:** the person gives a mission while the self mission is running.
7. **Controls:** inner voice off; hypotheses from the deterministic enumerator without the VLM; VLM-written test
   mission against the template.

Measures, with pass bounds written before the run and not set from the first result:

- excess surprise of the second encounter against the first, with and without the inner voice;
- fraction of questions closed on the true cause (truth from the simulator), per arm;
- self missions per surprise, share of robot time and of battery spent on them, and their decline in the null arm;
- delay from the person's command to the robot acting on it in the pre-emption arm;
- calibration of the cause posterior over repeated trials with the cause drawn at random among shut door, blocked
  doorway and a displaced start pose.

Per the group's own rule, a fix found on this scenario is accepted on a model argument and a synthetic test, and the
go decision waits for a world that was not used to build it.

### 4.2 Smallest set of changes

- `common/surprise/` (new, header-only, with a test): excess surprise, the accumulated comparison, the future weight,
  the cause posterior with residual, the habituation Beta.
- `episodic_agent`: call the ledger when a mission or claim record settles; create, update and delete the `why_*`
  metaconcept node (in `em_graph.cpp`); keep it in the owned-nodes sweep; offer the test.
- `language_agent/src/mission_plan.h` and `chat_session.cpp`: an `explainer_request` beside `planner_request`, woken by
  the why node through `WakeQueue`; the validator; the answer posted as a claim on `chat_intention`.
- `language_agent/etc/skills/explanations.md` and `tests/check_llm_explanations.py`.
- Controller: accept a self-authored mission started from a selected offer, and drop it when a person's mission
  arrives. I did not read the controller's mission intake; this item needs sizing by whoever owns it.
- door_concept: nothing if its epistemic look already answers the predicate; otherwise the small `door_open` /
  `door_shut` handler the reported-evidence spec already plans.
- No mission-language change, no new ollama client. Possibly a few `REGISTER_TYPE` attributes for the why node unless
  it reuses the ones `ltom_question_*` carries (owner reinstalls cortex).

## 5. Questions only the owner can decide

1. **Tests as missions or as offers.** 12-05 made the test one go-look offer that the controller ranks. The new idea
   says missions. My reading: a same-room test is an offer; a test that needs a crossing is a self mission started
   from an offer, so it is still ranked in nats. Is that acceptable, or should self missions be first-class and
   scheduled?
2. **How far the robot may go on its own.** May a self mission leave the room, cross doors, run with nobody present,
   run at night? Before the battery price exists, or only after?
3. **May the inner speaker's rates ever depart from 1**, so that a proposal by itself shifts a belief a little once
   its record is good? Or is the VLM attention-only for ever?
4. **Who owns the questions:** the episodic agent as ruled on 12-05, or a new `inner_voice` agent now that surprise
   comes from several owners.
5. **Is the inner voice heard?** Shown in the chat window as it happens, only on request, or logged only. And the
   related one: asking the person is often the cheapest test; how often may the robot ask before it becomes a nuisance
   (`question_policy.h` has the cost form, the costs are yours).
6. **Should it diagnose itself?** Surprise caused by our software (stalls, mislocalisation, overconfident fits) is
   the commonest kind. A developer-facing report from the same ledger is cheap and useful; is it in scope, and is it
   kept apart from the robot's behaviour?
7. **The gate for structure.** Is owner approval always required to launch a new class agent, and for how long is the
   probation? Who pays for the detector re-export?
8. **Depth.** Chains of why about the world (why was the door shut) stay forbidden in my proposal; depth comes only
   from the state → parameter → structure escalation. Agree?
9. **Sequencing and venue.** This sits behind the shared-engine stop date (12-21) and the CPU and battery designs, and
   the ECMR paper is due 02-26. Is the inner voice the experimental part of the Vygotskian machine paper, future work
   in the ECMR paper, or its own paper? Step zero (4.0) can run now without touching any of the queued work.
10. **Model on the desktop.** All explanation work would be developed on `gemma4:12b` in 16 k and judged on the Orin's
    `26b`. Is a result on the 12b acceptable evidence, or does the experiment wait for the Orin?
