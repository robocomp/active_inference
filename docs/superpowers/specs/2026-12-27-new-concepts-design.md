# New concepts with the developer's permission (A)

Date: 2026-12-27. Status: APPROVED by the owner 2026-12-27, with yes to the three questions at the end. Engine: `engine-v2.7`, frozen.
Extends `2026-12-19-concept-creation-loop-design.md` (branch `feat/concept-loop`), which stays valid except where this page says otherwise.

## Intent

The robot meets an object it has no concept for, asks the developer whether to create one, learns it while the fleet keeps running, and
keeps it only if the developer says the result is right. Owner, 2026-12-27: "The robot will ask the developer for permission to create and
validate a new concept."

Success: for each object on the list, either a concept the developer has validated, or a clean "I could not learn this one" with the reason.

## What exists

The 12-19 loop runs end to end: unexplained cluster, question, look, name, card, review, install, live start, check in the graph. Its last run
(2026-12-20, sofa) installed an agent, but only with two test flags: the card was a plain box, and its synthetic-fit gate had failed. It has no
second question and no way to undo an install. The branch merges into main with one conflict, `countable_concept/tests/CMakeLists.txt`, and
changes only tests inside the engine.

## Approaches

- **1. Extend the 12-19 loop (proposed).** Add the trial state, the second question and the undo. Smallest change, already run live.
- **2. Write the cards by hand, ask only for validation.** Faster for six objects, but the robot would not be creating its concepts.
- **3. A separate agent for concept creation.** Cleaner in the end, but a new agent with its own presence protocol. Rejected on 12-19 too.

## The two permissions

### 1. Create

The robot finds the name BEFORE it asks, so the developer knows what is being approved:

> There is something unexplained in front of me. I think it is a bathtub. Shall I create a concept for it?

The canvas shows the camera image with the unexplained part marked, as today.

- The name comes from two sources: the label retina gives the masks on that cluster, and the VLM looking at the crop. If they disagree the
  question says both. If retina puts no mask with a usable label there, the robot does not ask: a new agent would receive nothing.
- The VLM may answer "none of these". That cluster is parked without a question. This also stops the questions about specks and bars.
- "Yes" starts the work. "No" parks the cluster. "No, it is a X" replaces the name, if retina has that label.
- Only a cluster already in the camera's view is considered. The robot does not move to ask.

### 2. Validate

The new agent starts **on trial**. When it holds an object over the original cluster, the cluster has dissolved, and it has seen the object from
more than one standpoint, the robot asks:

> This is what I learned: a bathtub, 1.70 x 0.75 m and 0.58 m high. Is it right?

(The numbers are an example.) The canvas shows the model drawn over the live camera image. The question also says if the estimate still wanders
or if births keep appearing on it (the step 1 signals), so the developer is not shown a good moment of a bad model.

- **Yes:** the concept becomes permanent (below).
- **No:** the trial ends and is undone.
- **No answer:** it stays on trial. It never becomes permanent by default.

The two-standpoint rule is not a tuned number: from one standpoint the drawing can fit the image while the depth and the far side are wrong.
The robot does not drive by itself to get the second view; the tour or the developer moves it.

## On trial, permanent, rejected

- **On trial.** Files as the installer writes them today, plus a record in the run folder listing every file created and the registry row. The
  agent is not in the fleet's start list. Nothing is committed.
- **Permanent.** Added to the fleet's start list and to the long-term memory's class list (`ltom_agent`, read at its next start). The files are
  committed on a branch by the developer or at their request, never by the robot.
- **Rejected.** The agent is stopped with SIGTERM, so it removes its own nodes. The files it created are MOVED to the run folder, not deleted.
  Its id is retired, not reused, because a late node of the old agent could still be in the shared graph. The label is not proposed again until
  the developer asks for it.

If the robot restarts during a trial, the record says so and the robot asks the second question again when it next sees the object.

## Quality of the card

- The two test flags are not used. A card that fails the synthetic-fit gate is not installed, and the developer cannot override it.
  **Amended by the owner 12-28:** the gate blocks only on what the card controls: one birth, a converged fit, and every size closer to the truth
  than the card's prior was. The engine's calibration no longer blocks; the second question states it. Reason: the frozen engine's own hand-made
  classes fail the calibration test, so it graded the engine and not the card.
- **Amended by the owner 12-28 (review):** Claude's review blocks on wrong structure, on broken or missing sources and on wrong numbers other than
  the typical size. A doubt about the typical size does not block: it is kept (`review_note.json`, `trial.json: size_note`) and the robot says it
  when it asks for validation. Reason: the review approved 0.56 m twice and then refused 0.55 m and 0.47 m for the same class.
- **Owner size 12-28:** the bathtub's height prior is 0.55 m, sd 0.10 m (`owner_priors/bathtub.toml`), from an external source given by the owner.
- When the sizes of the parts have no source, the card is one solid box, stated as such in the second question.
- The installer requires `[shape].layer_spread_m`, how far the real object departs from its box. The 12-20 card had none. The generator must
  fill it from sourced part sizes, else from model knowledge of the class, flagged in the card. The second is a NEW use of the 12-19 ruling on
  class sizes, and needs the owner's yes.
- Every number stays sourced or flagged, and is never taken from the simulator.
- With the Claude backend, the image crop goes to the API with the naming question, as it does today. The project, the owner and the graph never do.

## The objects

Masks that retina published in the last live tour (askS2, both cameras, 137,610 rows):

    bathtub 2817    sink 1453    wardrobe 591    tv stand 292    armchair 105 (sofa: 7572)    desk 0    closet 0

The approved order put the armchair first. The counts argue for the **bathtub first**:

1. **Bathtub.** Its label arrives, nothing else claims it, it stands on the floor. It tests the loop and only the loop.
2. **Armchair.** The loop alone cannot learn it, for two reasons. It is not unexplained, because the sofa agent explains it. And retina calls it
   "sofa": in tour A1 all 389 detections held there were labelled so, so the new agent would receive almost nothing. It needs the hand-over
   already approved in the ask-when-unsure design: "no, it is an armchair" lets the armchair agent take "sofa" masks at that place only. That
   needs the part of ask-when-unsure step 4 that reads an answer in the running agent, which is an engine change.
3. **Desk.** Not in retina's accepted list, though its model knows the word. One config line and a retina restart.
4. **TV stand.** Its label has a space, and the engine assumes label = class name. The change exists (f261220a) and was never merged: an engine
   change, small, and with no effect on the agents that do not set it.
5. **Cabinets.** No new concept: `cabinet_concept` already exists. It is added to the tour fleet and checked there, outside the loop.
6. **Closet.** Not in the accepted list; "wardrobe" is, and may be this object. Checked first. If so, the class is `wardrobe`.
7. **Sink.** It is set in a piece of furniture, not on the floor. If the engine cannot hold it that way, the loop says so and stops.

The two engine changes (items 2 and 4) go together into one release, `engine-v2.8`, with the countable test suite and the byte-identical replay of
the A1 tapes for agents that do not use them. Items 1 and 3 need no engine change.

## Acceptance and fixed end

- **The loop**, on the bathtub: one run answered "yes", and one answered "no" at the second question. After the "no": no process, no node, no
  file outside the run folder, and the other agents never stopped.
- **Each object:** one run. If the loop itself has a defect, it is fixed and the run repeated once. After that the object is recorded as learned or
  not learned, with the reason, and the work moves on. No tuning of a card to its object.
- **The simulator's true sizes** are compared after the developer's answer, for the report, never before.
- **At the end:** the new acceptance series of three tours, with A1 as the "before" run.

## Not in this work

- Approaching or using the new objects beyond the generic approach and the look (owner, 12-08).
- The surprise trigger of the 12-19 draft; the largest visible cluster is still taken first.
- Learning a word retina's model does not have.
- The developer's "yes" as evidence inside the belief: that is ask-when-unsure step 4.
- Higher-order relations and `semantic_agent`: that is B.
- The bathtub tap (owner, 12-28): its position changes from tub to tub, so it is not a part of the
  bathtub card. B holds it as a relation: "a tap belongs to a bathtub or a sink".

## Decided by the owner (yes to all three, 2026-12-27)

1. Bathtub first and armchair second, instead of armchair first?
2. The two engine changes as one `engine-v2.8`?
3. `layer_spread_m` from model knowledge, flagged, when no source gives it?

## Amendment 2026-12-28: objects that hang on a wall (mirror)

The owner asked for the mirror. The engine can hold a hanging object already (the hood): its body spans from its top H down by a fixed vertical size
e, then a constant of its class. The generator could not write such a card and the fit gate refused it. What changes:

- **Structure.** New family `wall_mounted`, tied to support `hangs`: neither is accepted without the other, and the back must be flush with a wall. In
  the skeleton "height" is still the object's own size from its lowest to its highest point.
- **Numbers.** The size question asks one thing more for these classes: the height of the object's top above the floor. That is the card's
  `[prior.height]`; the object's own height becomes `[model.geometry].extent_m`. No catalogue gives the mounting height, so without the class
  knowledge the card fails and says so. The spread of the own height is written as `extent_std_m`.
- **Fit gate.** The birth band is the body's, [H - e, H], and the test object hangs. It is wrong in every size by the same number of standard
  deviations as before, its own height included, so the gate tests an object that is taller than the class constant.
- **Own height, learned per object** (owner's yes, 2026-12-28: "yes, make the engine learn each hanging object's own height"). A class that states
  `extent_std_m` gives each object a Gaussian belief on e beside the six numbers, staged before each update as a resting body's base is
  (`countable_own_height.h`). It starts at the class's typical height and spread; a look not cut by the image border measures the span between the two
  edges, with the detector's edge error shared by looks from the same place. A class that states no spread (the hood) keeps its constant.
  Why it was needed: with a constant, a mirror 22 cm taller than typical had 23 of its 1,440 looks used and its top 12.5 cm wrong. Learned: 1,312 used,
  top 2.0 cm, own height 1.2 cm, and its stated uncertainty is right (mean squared error over variance 0.87).
  Approximations: the face is evenly covered by points; a partly hidden object is read as shorter; the edge error is not shared with the engine's own
  camera bias; the developer's answers cannot yet set this height.
- **Fit gate, looks.** A hanging object is met at eye height, so its faces give points as large as they look, not evenly. The test in the suite also
  requires that most looks are used: the first version of this card passed on 23.
- **Found, not fixed.** An object SMALLER than typical keeps the typical width: a mirror 0.5 m wide in a class of 0.7 m ends at 0.7 m, with or without
  the learned height, and the toilet hardly shrinks either. The gate tries the larger side only.
- **Risks to watch live.** A mirror is about 3 cm deep, less than the slack (5 cm) with which the engine lets the wall explain a point. In Webots the
  mirror is a flat surface to the depth camera; a real camera sees the reflected room behind it.
- `rests_on` (monitor, cup, vase) and objects hanging from the ceiling are still refused.
