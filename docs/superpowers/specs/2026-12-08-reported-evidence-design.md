# Reported evidence: what the person says about the world is an observation (design)

Status: design, 2026-12-08. Written by the chat session from the owner's question ("could that agent accepting evidence go
in the common new engine?"). **Not started.** It lives mostly in the shared object engine (feat/shared-engine, owned by
the objects session) and is handed over **after** that work lands (stop date 2026-12-21), in the same queue as the CPU,
battery, why-curiosity and plan-with-affordances designs.

## Why

What the person says in the chat teaches the robot only facts about the person (name, ownership, given names, whether
they move things). It cannot be used as evidence about the world:
- "The door is shut": door_concept's open probability comes only from perception; the words have nowhere to go.
- "That chair moved", "the bottle is gone", "there is a chair behind the sofa": LTOM takes the person's word on a move
  only as the answer to its own question (`ltom_question_*`), after the robot has seen the old place empty. The person
  cannot volunteer it.

The goal: the person's statement is **an observation with a likelihood**, folded into the belief by its owner like any
other evidence, never an overwrite.

## What exists (verified 12-08)

- **The confirm path** (language_agent `human_claim`): the chat shows a read-back card, posts a claim on `chat_intention`
  only after the person's yes, and the owner answers. Used now for name, owns, disowns, moved (answers), forget, names,
  names_room.
- **The speaker's record** (LTOM HumanBook): dated beliefs from the person's answers, e.g. `moves_things`; the start of a
  reliability model for what this person says.
- **Existence evidence in the engine** (`common/existence_belief/existence_belief.h`): one log-odds per instance, updated
  by the log-likelihood ratio of each modality's evidence (LiDAR carve, mask occupancy, RGB/depth contour), with physical
  detection and clutter rates, no miss-counters.
- **Appearance** (`common/appearance_belief`: colour name, colour terms): the colour belief an object carries.
- **Pose** (`common/ai_belief/persistent_engine.h`): the per-instance posterior with its covariance.

## The design

**1. A new claim kind: `observes`.** The chat resolves what the person refers to (same resolution as owns / names: live,
remembered, given name, "that"), shows a read-back card ("chair_34, the magenta one ahead, has moved?"), and posts after
the yes. The claim carries the instance (uid, or the door), the predicate in a fixed vocabulary, and the person's words.
- **Predicates, v1:** `gone(object)`, `there(class, place)`, `moved(object)`, `colour(object, name)`, `is_a(object, class)`,
  `door_open(door)`, `door_shut(door)`. No free-text facts.

**2. The speaker as a sensor.** A report counts by the likelihood of the person saying it when it is true vs when it is
false. Those two rates are a belief about this person, per predicate, learned from the outcomes: when the robot later sees
for itself, the report is scored (confirmed or not) and the rates update. They start from a generic prior (12-03 ruling:
priors generic, not tuned on graded objects). LTOM's HumanBook holds this record; the owner of each belief reads the
rates with the claim.

**3. In the shared engine: a fourth existence modality, plus pose and appearance.**
- `gone` / `there`: a reported-evidence ΔL on the instance's existence log-odds (`existence_belief.h`), from the speaker's
  two rates, alongside the carve, mask and contour channels. A report never removes an object by itself unless the
  rates say it is that informative; usually it tips a doubtful belief, and the robot's own look settles it.
- `moved`: not a new position. It raises the instance's pose uncertainty (the hypothesis "it moved" given weight by the
  report), so the agent's epistemic look offer gains value and the robot goes to check. The words make the robot look;
  the camera decides.
- `colour`, `is_a`: evidence on the appearance and class beliefs, by the same rates.
- One entry point in the engine (e.g. `apply_reported(instance, predicate, rates)`), so every concept agent on the engine
  gets it without per-agent code.

**4. Outside the engine.**
- **Remembered objects not in view** (another room): LTOM owns them, so `gone` / `moved` about them update LTOM's
  remembered existence and its permanence, and may raise a go-look.
- **Doors:** door_concept is not on the shared engine; it gets a small handler that folds `door_open` / `door_shut` into its
  open probability by the same rule.
- **Who reads the claim:** the owner of the belief (the concept agent for a live instance, LTOM for a remembered one,
  door_concept for a door) reads the claim from `chat_intention` and answers, the way LTOM does now. One reader per claim,
  decided by what the claim refers to.

**5. Saying it back.** When the robot explains a belief, a reported part is said as reported ("you told me it moved; I
have not looked yet"), the same rule as the why-curiosity design: words are evidence of a kind, never ground truth.

**6. Class corrections: "that is an armchair, not a bed" (added 2026-12-10, owner's question).** Today the only thing
that sticks is a given name (`names`): the robot then calls `bed_N` "the armchair", but it is still a bed node, owned by
bed_concept, with the bed's size prior. A correction is two predicates, `is_not(object, class)` and
`is_a(object, class)`, and two effects:
- **Now.** `is_not` is reported evidence against the instance's existence *as that class*: bed_concept folds it into
  `bed_N`'s existence log-odds by the speaker's rates (§2, §3), so the bed fades and is retired by the normal path.
  `is_a` never creates an armchair node (birth is tracker-only, CONCEPT_AGENT_LIFECYCLE.md); it raises the class prior at
  that place, so the right agent's tracker births it at its first sighting instead of after several.
- **Later, for this object.** LTOM keeps the correction keyed by place (room + pose) and appearance (the thumbnail), and
  replays it as a class prior on the next visit through the recall path chairs already use: a low prior for the bed agent
  there, a high one for the armchair's.
- **Later, for the detector's habit.** Each correction updates a confusion belief p(true class | detector label,
  context: room, size), so retina's "bed" on an armchair-sized object in a living room is doubted even where nobody
  corrected it. Best with retina's top-3 class scores on the mask (parked: retina-top3-class-scores) so the correction
  re-ranks the runner-up instead of guessing from the argmax alone.
- **First step, buildable before the engine:** an `is_not` claim through the existing confirm path, stored by LTOM
  (HumanBook, `ltom_repertory.json`), plus one rule in the countable engine's birth/keep path: no `bed` is born or kept
  where the person said there is none, weighted by the speaker's rate, not a veto. The confusion belief and the
  engine-wide `is_a` prior wait for the engine (after 12-21). **Not built; owner, 2026-12-10: design only.**
- **Prerequisite, done 2026-12-10:** the detector must be able to say the right name. retina's YOLOE vocabulary already
  had armchair, sofa, wardrobe, towel, bathtub, sink and faucet; v5 (`yoloe-26x-seg-household-v5.onnx`) adds the rest of
  threerooms-piso-living.wbt (tv stand, mirror, bathroom vanity, towel bar, toilet paper holder, painting, blackboard,
  charging station, computer mouse), and accepted_labels now passes wardrobe, towel, poster, picture frame and those through. Still open:
  no concept agent owns armchair, sofa or wardrobe, so a corrected armchair has no agent to be born in (chair_concept has
  the wrong size prior). Decide: a clone per class (the bed/nightstand pattern) or class-conditioned priors in one agent.

## Goals

- A statement about the world changes the relevant belief by a likelihood, with no overwrite and no threshold.
- One engine entry point serves every concept agent on the engine.
- The person's reliability is learned from outcomes, not assumed.

## Non-goals

- Free-form facts outside the predicate vocabulary.
- Several speakers (one human for now, as in the human model).
- Rewriting door_concept onto the shared engine.

## Anti-goals

- A reported fact written straight into a belief (an overwrite).
- A fixed trust constant per person.
- The LLM deciding what is true: it only picks the predicate and the referent; the owner's model weighs it.
- A report that moves an object's pose to where the person says, without the robot seeing it.

## Left to the builder

- The exact form of the reported ΔL and of the pose-uncertainty increase for `moved`, with a written model argument.
- The speaker-rate model (per predicate, per class or shared) and its generic prior.
- The read-back wording and the claim encoding on `chat_intention` (existing human_claim_* attributes may suffice).

## Success (Webots)

- "That chair moved" (moved with `webots_object.py` out of view): the chair's look offer wins, the robot looks, the
  belief corrects; a false report decays after the look and lowers the person's rate for `moved`.
- "The door is shut" before the robot sees it: route choice changes (`imagine`), and the next sighting confirms or
  corrects it.
- "That is an armchair, not a bed" on a misdetected `bed_N`: the bed is retired, the armchair is born at its next
  sighting, and after a restart the same spot starts with the armchair prior and no bed is born there.
- "chair_34 is gone" when it is there: the existence belief dips, the robot's carve and mask evidence restores it, and the
  report is scored as wrong.

## Order

After the shared-engine work lands (stop date 2026-12-21), handed to the objects session for the engine part; the chat and
LTOM parts can follow the naming work (feat/given-names) at any time.
