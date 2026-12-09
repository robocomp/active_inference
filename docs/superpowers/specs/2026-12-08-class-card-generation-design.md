# Generating a new object class: pilot design (2026-12-08)

## Intent

The new apartment (`threerooms-piso-living.wbt`) has object kinds the robot has no agent for. A new countable class
needs no new code, only a definition:
- `common/concept_manifest/<cls>.concept.toml`, about 150–250 lines: shape, support, attachment, parts, and cited priors;
- `<cls>_concept/etc/{config.toml,countable.toml}`;
- a unique agent id;
- a link to the `countable_concept` binary.

Today a person writes these by hand. The owner wants the local Gemma to draft them, and eventually to do so online, in
the same session the robot meets an unknown object.

The pilot tests the method on two classes before anything runs unattended.

## Goals, non-goals, anti-goals

- **Goal.** A generated class whose priors are as defensible as the hand-made PR1c ones (toilet, chair): every
  number is cited, and its spread is the honest predictive for a new instance given the number of sources.
- **Goal.** The language model does no arithmetic and writes no number. It chooses the structure; a script computes the numbers.
- **Non-goal (pilot).** Unattended generation on the robot. Retina vocabulary changes (sofa, armchair need a YOLOE
  re-export, a separate task).
- **Anti-goal.** Priors that match the simulator's objects. Webots models are often copied from real products, so a
  search can land on the exact Webots item and make the grading meaningless (feedback: priors generic, never measured on graded objects).

## Approach (owner 12-08: option 4 for the pilot, then Brave)

Three stages, each checkable on its own:

1. **Structure: Gemma (gemma4:26b, local).**
   - Input:
     - the class name;
     - the existing manifests as examples (toilet, chair, bed, nightstand, refrigerator, hood, table, bottle);
     - the schema the manifest reader accepts (`manifest_toml.h`).
   - Output: a manifest SKELETON with every numeric field set to a named placeholder. It covers:
     - shape: `solid_box` or `hollow_plate`;
     - support: `floor_anchored`, `leg_supported`, `hangs`, `counter_top` or `resolved`;
     - attachment: wall_flush or none, and which face;
     - opens/clearance face, the alignment fold, and the `[[shape.part]]` list with its part names;
     - the list of measurements needed to fill it, e.g. "overall width", "overall height", "depth", "seat height / height".
   - Run between live runs (GPU order: retina first, so a run in progress leaves Gemma partly on the CPU).
2. **Measurements: a web search.**
   - **Pilot:** Claude Code's web search, from this session. For each measurement in the stage-1 list, gather
     manufacturer spec sheets or catalogue pages from distinct makers. Write them in the PR1c table format
     (`docs/superpowers/results/2026-12-05-manufacturer-sizes.md`): one row per product, value + URL.
   - **After the pilot:** the same step, run by the generator itself through the Brave Search API (owner choice).
     It needs an API key from the owner. Only generic queries go out ("2-seat sofa dimensions"), never project or robot data.
   - **Refused sources:** any Webots / Cyberbotics page; any product whose dimensions equal a Webots proto's within
     1 mm (checked by script against the PROTO files in the Webots install, NOT against the world files; reading the
     held-out world is forbidden).
3. **Numbers: the PR1c script.** `tools/pr1c_predictive_spreads.py`, generalised to read the stage-2 table:
   - the mean;
   - the Student-t predictive sd s·√(1+1/n)·√(ν/(ν−2)), with ν = n−1;
   - band tops where the manifest uses them.

   It fills the placeholders and writes the citation into each `why`/`source` field. With fewer than 4 sources for a
   field, it uses a wide family-level hyperprior instead (e.g. "floor furniture, width 0.3–2.5 m"), flagged in the file.

## Checks before a class is used

1. **Schema:** the manifest parses with the agent's own reader (a small ctest runs `manifest_toml.h` on it).
2. **Synthetic fit:** the countable engine fits a synthetic instance whose true size is NOT the prior mean, e.g. the
   mean + 1.5 sd. NEES is reported and the instance must not be reborn. This reuses the TB1 / K2c test harness.
3. **Owner approval** of the generated files: a diff plus the source table.
4. Only then is the config created (a unique agent id from the id registry) and the link made.

## Pilot classes

Two classes the detector already reports and the new world contains, with different supports:
- **potted plant**: floor-standing, no wall, irregular. Tests the hyperprior fallback and the layer spread.
- **monitor / tv** (retina normalises tv→monitor): stands ON furniture (desk, TV stand). Tests `counter_top`/`resolved`
  support and a thin box.

Pass:
- both checks above pass;
- every number is cited or flagged;
- the owner accepts the structure without rewriting it.

Count how many fields Gemma got wrong, and which.

## Left to the builder

- The exact prompt and few-shot set for Gemma.
- The search queries.
- How the generalised PR1c script reads its table.
- Where the generated files land before approval: a staging folder, not `common/concept_manifest/`.

## Costs / risks

- Gemma's structural choice (support, parts) is where errors are likely; the owner review is the gate.
- CPU: every new class agent costs ~11 % of a core. Small tabletop items (cups, plates, cutlery) should be ONE
  "tabletop items" agent, not one per class, which is a separate design.
