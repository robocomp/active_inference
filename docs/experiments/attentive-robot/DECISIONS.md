# Initial decisions

- Keep the stationary experiment independent of navigation and identity. Direct a neutral question to the only verified recipient. Do not promote experimental recognition or memory.
- Use three views of twelve conditions. Report small counts and failures. Repeated poses do not establish population reliability.
- Score the first delivered question, timing, recipient and disposition deterministically. Keep script knowledge and placement outside the acting agent. A hidden simulator label would make the experiment circular.
- Use English and Spanish scripted controls. Evaluate generative dialogue as a separate perturbation so a model change cannot alter the baseline.
- Treat the timing thresholds as provisional until the pilot. Any protocol change after freezing requires a separate complete run. Preserve failed attempts.
- Keep costly orchestration explicit. No automated billing, polling agents, recursive delegation or cloud fallback. Local model output needs review.

## CORTEX responsibilities agreed on 2026-12-28

Stage 1 reuses existing CORTEX agents. Keep the experimental observer and dialogue adapters outside production code. Do not introduce a new agent for this stage.

- Retina supplies detections and skeletons. The intended production owner of human perceptual surprise is human_concept. The Stage 1 observer tests the trigger independently.
- Room and object concepts provide spatial context. LTHM supplies encounter history when available. Neither a persistent identity nor a name is required for a check-in.
- The intended production owner of conversation is language_agent. The Stage 1 private dialogue adapter tests the exchange without access to robot commands.
- The existing mission architecture owns attention and action selection. Shadow remains stationary in Stage 1.

At the Stage 1 review, examine cases where the same posture called for different responses because of furniture, prior interactions or other people. Consider a social_concept metaconcept only if those cases demonstrate a distinct need for contextual inference across agents. Record the evidence before assigning it production responsibilities.

## Depth tap and private graph

The Stage 1 depth tap may join only a disposable, isolated DSR graph with dedicated media domains and experiment-owned peers after operator handoff. Verify ownership and isolation before connecting. Refusing domains 0 and 7 alone cannot establish isolation. The tap issues no explicit graph writes, but DSR discovery may synchronize graphs and remove a departing peer's agent node. Do not attach this tap to the operator's graph.

Require direct depth observations of clear floor in this trial. Expire each region 5000 ms after its source capture. An occluded patch can become unknown during the dwell. Retain those misses in the results.
