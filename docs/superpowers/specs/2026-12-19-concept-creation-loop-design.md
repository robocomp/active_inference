# Concept creation loop: prototype design (2026-12-19)

## Intent

The robot meets an object it has no concept for. Today that object ends up as an unexplained residual cluster
(`residual_concept`, an `obstacle` node `residual_N`), and it stays one for ever. This prototype closes the loop
inside one live session:

1. residual_concept publishes an unexplained cluster;
2. the language agent (LA) notices it and asks the owner in chat whether to find out what it is;
3. on yes, the LA looks at it and asks the VLM (Gemma) "what is that?"; the VLM returns a description and a label;
4. the label is already in retina's vocabulary and `accepted_labels` (no retina restart in the prototype);
5. the LA has a new concept card drafted for the label (structure, sourced sizes, computed priors, checks);
6. the card is reviewed remotely by Claude before it is accepted;
7. the new concept agent is created on the common engine (`countable_concept`) and started LIVE, while the rest
   of the fleet keeps running.

Success, as the owner will see it: sofa masks that today reach no agent start feeding a new `sofa_concept`, a
sofa `object` node appears in the graph, and residual_concept dissolves the cluster that was there
(`[dissolve] ... a specialist claimed its interior`), all without stopping the fleet.

This is the structural half of concept creation: the robot extends its own set of concepts on the shared engine,
from a question it asks. It continues the class-card generation pilot
(`2026-12-08-class-card-generation-design.md`, branch `feat/class-gen`), which built the card generator offline.

## Goals, non-goals, anti-goals

- **Goal.** One end-to-end live run on one object (the sofa, SOFA_0, room_1), from residual cluster to tracked
  object, with the owner's yes as the only human step.
- **Goal.** Every number in the card is cited (or flagged as a family hyperprior), computed by script, never written
  by a language model. Every step leaves a log a person can audit afterwards.
- **Non-goal.** Retina vocabulary changes or restarts. The prototype uses a label retina already accepts
  (`sofa`; `armchair` is the obvious second). A label outside the vocabulary ends the loop with a clear message.
- **Non-goal (owner 12-19: track only).** Approaching the new object and remembering it across sessions. Class
  names are hard-coded in the controller's lock-on contracts (`common/affordance_protocol/affordance_protocol.h`),
  in LTOM's config and in parts of the LA; making those data-driven (a class table read from config) is a separate
  engine change with its own release. The prototype's new agent only has to TRACK the object.
- **Non-goal.** Grading the new agent on the bench (needs the bench's stage 2, mask-level recording of every label).
- **Non-goal.** Unattended operation. The owner is at the chat.
- **Anti-goal.** Priors that match the simulator's own object: the refusal check against the Webots PROTO
  dimensions (`proto_dims.py`) stays on, and the held-out world is never read.
- **Anti-goal.** Stopping or destabilising the running fleet to add the agent.

## Constraints

- **Frozen engine.** The engine is frozen at `engine-v2.6.1`. `feat/class-gen` carries one engine change
  (f261220a: `[Concept] Label` = the retina mask label, default `Class`), needed so the agent's class name and
  retina's label can differ. It is merged as a deliberate **engine-v2.6.2**, with the countable test suite, before
  the loop is built on it. Nothing else in the engine changes.
- **Agent ids.** A collision is a CRDT actor clash (SIGSEGV). The new agent's id is the next unused one in the
  registry in `CONCEPT_AGENT_RECIPE.md` (§ Agent-ID registry), checked against every `[Agent] id` in the tree AND
  every agent node live in the graph; `[Owns]` must match. The registry table is updated by the loop.
- **Live start.** Through the LA's existing fleet tools (`language_agent/src/fleet_control.h`): `setsid` detached
  start, SIGTERM stop, never SIGKILL, refused while a tour holds `ai_fleet_tour.lock`. The new agent follows the
  presence protocol of the other countable agents (debounced Degraded). It must not require any agent that is not
  already running.
- **GPU order.** Retina loads first, Gemma after (owner rule). The loop only runs once the fleet is up.
- **Locale.** Any number parsed from a file or page uses `std::from_chars` (C++) or Python's float on a
  point-decimal string; never a locale-dependent parser (CLAUDE.md).
- **Privacy.** Only generic queries go to the web or to Claude ("3-seat sofa overall dimensions", the card and
  its source table). No project, robot, owner or graph data leaves the machine.
- **No thresholds** beyond the ones listed below, each justified (CLAUDE.md modelling rule).

## Approaches considered

- **A. The LA runs the loop and calls the existing class-gen scripts (CHOSEN, owner 12-19).** The LA does the
  conversational parts (noticing, asking, looking, the VLM question, the search tool, the Claude review, the
  launch); the card is built by the tested Python pipeline on `feat/class-gen`, called as a subprocess. Reuses 29
  commits of generator and keeps the LA as the single voice the owner talks to.
- **B. A separate "concept factory" agent** driven by a request node in the graph. Matches "agents talk only
  through the graph" but is a whole new agent with its own presence protocol, and the LA loses direct control of
  the Claude conversation. Rejected for the prototype.
- **C. Everything inside the LA in C++.** Rewrites a tested generator for no gain. Rejected.

## Decisions taken with the owner

1. The trigger is a residual cluster; the LA asks the owner before starting ("there is something unexplained in
   room_1, about 2.0 × 0.9 m; shall I find out what it is?"). The owner's yes, given in a NEW message, is the
   only gate (same confirmation mechanism as `fleet_control.h`'s `Policy::confirm`).
2. The VLM answers "what is that?" with a description and a label. The label must be one retina already accepts.
3. Retina is not restarted.
4. Measurements: **Gemma searches**, through a search tool the LA gives her, backed by a self-hosted **SearxNG**
   container (no key). Gemma returns, per source, the URL and a VERBATIM quote; a script fetches the page, checks
   the quote is in it, and parses the numbers and units from the quote itself. A quote that is not on the page
   drops the source. **If that does not yield enough verified sources, Gemma asks Claude to search instead**
   (Claude API with its web search tool), and Claude's sources go through the same quote check.
5. **Claude reviews the card before it is accepted** (API call). Claude sees the card and its source table only.
   It answers approve, or a list of objections; the LA has the card revised and resubmits.
6. The new agent is **started live**; the fleet does not stop.

## The loop, step by step

### 1. Notice

The LA's world digest already counts residual obstacles per room but never lists them. Add a query that lists them
(id, room, box size, position in the room frame, age). The LA raises a candidate when a residual node has existed
long enough to be stable; the stability rule is left to the builder, but it must come from the node's own
history (e.g. its age and how much its box has changed), not from a fixed size cutoff. One loop at a time: while a
loop runs, no new candidate is raised.

### 2. Ask

The LA writes the question in chat and waits for a yes in a new message. No yes → the candidate is parked and not
raised again for that node.

### 3. Look and ask the VLM

The LA turns the robot (or chooses the camera, ZED or the ricoh panorama, whichever already has the node in view)
so the residual box is in frame, projects the box into the image to get a crop, and sends the crop (plus the full
frame for context) to Gemma with the question "what is that?". Gemma's reply is structured: a one-paragraph
description and a label. The label is normalised the way retina normalises its own (`tv` → `monitor`), then
checked against retina's `accepted_labels`. Not accepted → the loop stops and says so in chat.

Look-through-the-door cases, occlusion and robot motion are out of scope: if the box is not visible from where the
robot can turn in place, the loop says so and stops.

### 4. Card

Run the `feat/class-gen` pipeline, in order:

- `draft_structure.py` (Gemma skeleton, no numbers; existing validator and repair loop). The Claude structure
  fallback that already exists (`--claude-fallback`) is used if Gemma's draft does not validate.
- **Sources (new):** the Gemma + SearxNG search tool, with the quote check, writing the sources TSV in the
  existing format (`tools/class_gen/sources/*.tsv`). Claude search fallback when the verified sources for a
  measurement are fewer than the predictive script needs for a sourced prior (below that it falls back to the
  family hyperprior, as the pipeline already does). Refusal check (`proto_dims.py`) on every source.
- `assemble_manifest.py` (numbers from `predictive.py`, manifest + agent config staged in `staging/<cls>/`).
- The schema check (C++ reader loads it) and the synthetic-fit gate (the 20-seed ANEES test on
  `feat/class-gen`). Either failing stops the loop with the reason.

### 5. Claude review

One API call with the staged manifest, the sources TSV and the generator's numbers. Claude returns approve or
objections. On objections, the LA reruns the step the objection points at (structure, sources or numbers) and
resubmits. At most a small fixed number of rounds (the builder picks it; it is a budget, not a model term), then
the loop stops and shows the owner the last objections.

### 6. Install and start

- Next free agent id (registry + tree + live graph), written into `[Agent] id` and `[Owns]`.
- Create `<cls>_concept/` the way the existing countable agents are laid out (`etc/config.toml`,
  `etc/countable.toml`, link to the `countable_concept` binary; manifest into `common/concept_manifest/`).
- Add the agent to the LA's list of agents it may start, and start it through the fleet tools.
- Wait for its heartbeat (fleet tool's start timeout), then report in chat.

### 7. Confirm

After the look in step 3 the robot stays turned toward the cluster and does not drive (no navigation in the
prototype), so the new agent can birth from its first sightings. The loop ends when the new agent has published an `object` node of the new class whose footprint covers the
original residual cluster's centre, and residual_concept has dissolved that cluster. The LA reports both, or
reports which of the two did not happen within a time budget.

## Audit trail

Each run writes one folder (e.g. `language_agent/etc/concept_runs/<timestamp>_<cls>/`): the residual node as
first seen, the image crop and VLM reply, every search query, page URL, quote and verdict, the staged card, every
Claude request and reply, the id chosen, the agent's start log, and the final verdict. Generated files are NOT
committed by the loop; the owner decides afterwards.

## Facts checked for the builder (2026-12-19)

- Masks reach a countable agent by label: each agent selects its own masks from retina's output, so a new agent
  needs nothing from retina. The manifest (`common/concept_manifest/<cls>.concept.toml`) is read at agent start,
  not compiled in, so a live install works.
- residual_concept dissolves a cluster whose centre falls inside ANY `object` node (`dissolve_explained_instances`,
  `build_specialist_sdfs` reads `get_nodes_by_type("object")`): no change to residual_concept is needed.
- The LA already sends camera frames to Gemma (`camera_grabber.h`, image jobs in `chat_session.cpp`).
- Claude credentials exist on the dev machine (`ant auth login`, `~/.config/anthropic`); the class-gen Claude
  client (`tools/class_gen/claude_fallback.py`) already uses them.
- The sofa uses the generator's `floor_furniture` family (solid box with parts); the bed (2 m) already shows the
  engine holds an object of that size. If the synthetic-fit gate fails, the loop stops and says why.

## Designer's calls (owner may overrule)

- **Agent id:** one above the highest id found in the registry table, in every `[Agent] id` in the tree, and among
  the agent nodes live in the graph; then recorded in the registry table.
- **Robot pose:** turn in place to look, then hold that heading until the confirmation succeeds or times out.
- **v2.6.2:** the merge of f261220a is done and tested (countable ctest) as its own step before any loop code.

## Left to the builder

- The stability rule for raising a candidate (from the node's history, not a size cutoff).
- How the camera is aimed and the crop computed.
- The exact prompts (VLM question, search tool, Claude review) and the Claude model id.
- SearxNG configuration and how the LA reaches it (container, port, which engines).
- The review-round budget and the confirmation time budget.
- The Python/C++ split inside the LA for steps 3–6 (subprocess calls are expected for step 4).

## Risks

- **Gemma's structure.** In the pilot Gemma made 7–8 structural errors on the potted plant. The existing
  validator, the Claude structure fallback and Claude's review are the guards; the run log records how many fields
  Gemma got wrong.
- **Search quality.** Furniture listing pages are noisy; the quote check stops invented numbers but not a
  well-quoted wrong product. Claude's review and the proto refusal check are the guards.
- **Live start.** Starting a new DSR agent into a running graph is routine for the fleet tools, but a new class
  agent has never been started mid-session. The first run should be watched.
- **CPU.** Each countable agent costs about 11 % of a core.
