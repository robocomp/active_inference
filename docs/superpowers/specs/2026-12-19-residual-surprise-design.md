# "What is that?" from surprise, not from a size rule — design (short)

Date: 2026-12-19 · Branch: feat/concept-loop · Status: DRAFT for owner approval

## Intent

The concept loop asks the owner "there is something unexplained in front of me, shall I find out what it is?".
Today the trigger is a rule in the language agent (ResidualWatch): the biggest residual component that has lasted two
grid stamps. It knows nothing about how surprising that component is, so it has asked about 0.1 m specks.
Owner (12-19): the question should come from a high level of surprise in the graph.

## The model

residual_concept's occupancy grid already holds the quantity we need. For each cell it keeps a log-odds `lo`
accumulated from an inverse sensor model: `+l_hit ≈ log(pd/pc)` per hit and `−l_miss` per see-through. Each term is
weighted by range precision `1/(1+(r/r0)²)`, and an occluded beam gives no evidence. A cell is published as residual
when it is occupied and no concept explains it (`residual_mask(explained)`).

So `lo` is the log Bayes factor of the cell's data for "occupied" against "free". An unexplained cell is one the
scene model (room + concepts) predicts **free**. The surprise of a component under the scene model is therefore

    S(c) = Σ_{cells i in c} max(lo_i, 0)      [nats]

This is the evidence the current graph fails to predict.

- **A flickering two-cell speck** has small `lo` on few cells, so S is small. No size cutoff is needed.
- **A sofa** has many cells with saturated `lo`, so S is large.
- **A distant or poorly seen object** has its evidence down-weighted by range precision and P(detect), as the
  lifecycle contract requires.

## When to ask (a decision, not a threshold)

High S is necessary, not sufficient. Asking costs the owner's attention, plus the VLM, card and API cost. It pays back
by removing the component's surprise once the class has an agent. In the same form as the existing question policy
(`question_policy.h`, Beta over past outcomes):

    ask  iff  p_resolve · S(c)  >  cost_ask
    p_resolve = mean of Beta(1 + loops that installed an agent, 1 + loops that failed or were declined)

`cost_ask` is a preference in nats: the one config constant, the same kind as `question_cost_wrong`. Candidates are
ranked by `p_resolve · S`, and the largest is the one asked.

## Approaches

- **A (recommended): residual_concept publishes S per component.** It owns `lo` and the explained mask. The language
  agent ranks by S and applies the rule above. Changes: one new registered attribute (cortex reinstall by the owner)
  and a small change in residual_concept. residual_concept is not part of the frozen countable engine.
- **B: publish per-cell `lo` and let the language agent sum it.** No clustering change in residual_concept, but a
  per-cell blob doubles the grid traffic, and the agent would reimplement evidence it does not own.
- **C: a graph-level surprise node** (the 12-12 inner-voice / why-node design) that every agent writes to. Other
  sources are a retina label no concept owns, a glimpse with no object, and a door acting against its model. This is
  the right end state. A's attribute should be shaped so C can absorb it: `{source, region, S_nats, stamp}`.

## Open points (builder or owner)

1. **Clamp.** `lo` is clamped at ±`l_clamp` (5), so S cannot grow with persistence past saturation. Is persistence
   needed beyond that? The candidate fix is the Beta concentration (capped κ=40), or an integral of S over time in
   the agent. My call: start with the clamped S and check on the replay tapes whether specks and furniture separate.
2. **cost_ask value.** Set it from the replay tapes: the S of the specks that were asked about against the sofa's.
   It is set ONCE as a preference, not fitted to pass a case.
3. **p_resolve storage.** Store it as facts in the language agent's memory, the same way the question policy keeps
   its counts.

## Non-goals

- No change to the frozen countable engine.
- No new size or persistence gates.
