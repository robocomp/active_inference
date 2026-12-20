# MURMUR | Demanding Pathfinder Open Stage 1 review

20 December 2026 · [Reviewed Part B](part-b-stage1.pdf) · 10 pages, 68 references · PDF SHA-256 begins 838201a6c936. This review concerns the lifelong-learning version, including the smaller example on page 4. It assesses the text available to an evaluator. Proposed changes below receive no credit in the scores.

## Independent assessment

**Excellence 4.0/5. Impact 4.5/5. Weighted score 4.2/5.** Both clear the individual thresholds in this assessment. Excellence has no margin. The invitation cut depends on demand. These are one reader’s estimates. Only the two criterion scores count officially. The five aspect ratings below diagnose the weaknesses.

The [evaluation form, pp. 2 and 4–5](ef_he-eic-pathfinder-open-short_en.pdf) allows a 5 when any shortcomings are minor. The [2027 Work Programme, pp. 26–28 and Table 2a, p. 32](EIC-2027-Work-Programme.pdf) welcomes ambitious, uncertain science and expects a credible route to experimental proof. I assign no penalty for lacking a finished robot, proven workforce savings or a commercial deployment plan. The decisive weakness is that several positive results could leave the central scientific claim unresolved.

| Aspect | /5 | Evaluator judgement |
|---|---:|---|
| 1.1 Vision | 4.5 | Distinctive ambition and a memorable opening. The example establishes an exception. Readers have to infer how the second discovery depends on the first. |
| 1.2 Breakthrough | 4.0 | High originality in the combination and a promising causal test. The rival explanations for success remain too strong, especially ordinary program reuse and language-assisted search. |
| 1.3 Objectives | 3.5 | Timed and specific. The comparative outcome, minimum meaningful advantage and attainability of the most demanding studies need clarification. |
| 2.1 Global problem | 5.0 | Strong evidence of unmet need, urgency and consequences for people receiving care. The proportion addressable by this technology remains uncertain, a minor limitation for this prompt. |
| 2.2 Contribution | 4.0 | The technology has a plausible route to useful assistance. The proposed care comparison cannot isolate the contribution of cumulative discovery to that benefit. |

### Excellence

The proposal asks an unusually good question. Can a machine acquire a concept that changes what it is able to learn next? The research risk is genuine. A growing repertoire could make search harder, and the proposed paired-memory experiment could reveal when that happens. Physical grounding of BUMP is a relevant precursor. The separation of a new category from a new representational type preserves the scale of the ambition.

**The clearest weakness is the definition of winning.** O2 requires a previously absent schema and a paired advantage over a configurable exception handler or learner (g). The text does not specify which outcome is compared. If it is schema acquisition, a system that solves all 16 cases using existing representations could receive zero. If it is task success, the acceptable advantage and treatment of unsuccessful attempts remain unclear. The first reading would favour the proposed architecture by construction. The second leaves scope to interpret weak results too generously.

**The second discovery is still underspecified.** The page 4 example predicts when a routine fails and offers a substitute. Its effect concerns verified delivery. It records neither unfinished work nor the conditions for resuming it. The reader then encounters suspension, resumption and ordering on pages 1, 4 and 9. A programme that predicts a missed meal and one that manages interrupted activities have different information needs. A generic procedure taking any affordance also cannot assume that every successful action delivers a meal.

**There are two scientific claims.** O2 can show that access to a learned representation speeds later discovery. H1 claims a socially acquired compositional code is necessary. A language model beating enumeration could reflect its prior knowledge. A useful robot could emerge even if H1 fails. The draft already recognises this asymmetry on page 3. Yet R1 on page 6 predicts that blind enumeration would match the language model. A private code could support highly selective search. A comparison with (g) is more informative. The inner-voice comparison also needs a stated consequence if direct checking performs equally well.

**The hardware evidence is credible in scope but weakly documented.** Reference 9 identifies the [INSIGHT grant and its aims](https://robolab.unex.es/proyectos/insight/). The avoidance result is the UEx team's preliminary observation. The reference does not independently establish trial outcomes. The [CORTEX paper](https://arxiv.org/abs/2612.17694) provides a separate architectural foundation. A short statement of what was automatic and how transfer was observed would help more than additional institutional context.

**Attainability remains uncertain.** O3 proposes a within-subject comparison. Group averages for search and transfer could still be driven by different individuals. O4 needs two waves in a specialised age range, including 40 children with late access to sign. O5 combines a selective effect, its interaction with difficulty and an equivalence claim. The text defers precision estimates to pilots. It gives little basis for judging whether these particular contrasts can be resolved. O4 reports at month 42, after O2 at month 36 and O6 at month 40. Its influence on robot design needs a credible decision point.

### Impact

The care problem is convincing. Page 8 establishes an existing shortfall in support, links it to people living at home and documents the burden of poorly contextualised alerts. The case does not depend on assuming that population ageing creates a market for robots. The account of individual authority makes the stakes tangible.

**The contribution still has a missing link.** A resident who wants to walk to lunch and have dinner brought to their room can be supported by a scoped preference. A robot that asks about scope could outperform a schedule without ever inventing a rule. The current O7 comparison would then demonstrate better interaction, while the reason to fund the proposed scientific breakthrough would remain open. The strongest idea in 2.2 is the predicted change in supervision cost as new routines accumulate. It deserves a direct connection to the paired-memory comparison in O2.

## Revision priorities for the authors

### 1. Make one example carry the whole proposal

Use a chain with two separately observable discoveries. Here is a candidate for the authors to adapt, with independent authors still keeping the actual test families hidden.

| Step | Evidence | What the robot must acquire or demonstrate |
|---|---|---|
| A. Interruption | Sometimes a resident returns to an activity after a visit. Sometimes they cancel it. | Represent a suspended routine with its remaining steps and the resident's permission to resume. Test on a new routine. |
| B. Coordination | A second interruption occurs before the first activity resumes. An aid needed for the walk is still being prepared. | Discover a procedure over pending routines that checks prerequisites and offers a permissible order. Test a changed dependency where simply reversing the interruption order fails. |
| C. Withdrawal | The resident cancels the walk. | Remove that dependent proposal, retain unrelated activities and avoid treating silence as permission. |

Show which fields and operators exist initially, which A adds and which B uses. If B can be solved equally well by a generic scheduler, report that outcome. That is a meaningful scientific risk. Keep the example's effect generic, such as verifying the selected skill's declared outcome. State the meal-specific outcome only in the meal instance.

### 2. Separate behavioural success from the mechanism in O2

Suggested compact wording for consideration

> We score every learner on correct predictions or completed actions in unseen cases under equal time, observation and interaction budgets. A correct solution counts whatever its internal representation. Separately, we audit which new schemas MURMUR acquired. To test cumulative discovery we give two copies of the learner the same history and executable skills. Only one can directly reuse the earlier schema in new programs. Both can reconstruct an equivalent solution from the original primitives. We compare the gain in success on related pairs with that on unrelated pairs and retest earlier skills.

Define a failed search at the budget limit. Explain how many of the 16 targets are independent second discoveries and what happens if the first discovery fails. Report end-to-end success over all assigned pairs alongside the conditional effect when A succeeds. Distinguish repeating seeds from obtaining independent task families. Justify the smallest advantage worth claiming against pilot variation or the budget needed for one further successful task.

### 3. Bring the same comparison into the care test

Keep the editable schedule for practical value. In a subset of matched O7 scenarios, compare the full robot with the O2 copy that retains earlier skills and can ask the same questions but cannot directly reuse the earlier schema in new programs. Give both the same information, permissions and opportunities to ask. Identify assessors independently of scenario authors where practical.

The key quantity is extra staff minutes per new routine. Compare how it changes over successive related activities in both conditions. Require coverage to hold, report missed urgent opportunities with their denominator, and count resident prompts and violated preferences. If both robot conditions outperform the schedule equally, the interface has value and the cumulative mechanism remains unproven in care. If only the full robot improves on later tasks while quality holds, the proposed contribution is much stronger.

### 4. Make the biological studies change a decision

| Objective | One change that buys credibility |
|---|---|
| O1 | State the exposure and teaching budget for the 150 words, including the starting model's performance. |
| O3 | Estimate the joint search and transfer pattern within individuals. State the trial count and training history that make the interpretation defensible. |
| O4 | Give a realistic recruitment and retention basis. Specify an earlier decision from wave one or limit the month 42 result to a later test. Explain why the proposed equivalence margin is scientifically small enough. |
| O5 | Define the single manipulation-by-structure contrast against matched nonverbal load, and what an effect confined to task difficulty would mean. |
| O6 | Define the comparison with audit alone and how blind scoring handles a correct explanation followed by a failed reversal. |

Move the two-copy experiment from page 7 to immediately after the example on page 4. Shorten P3–P6, the glossary and the rival list to make space. Figure 1 labels reflection as high risk and high gain, while the opening and objectives put cumulative discovery first. Make that dependency visible in the figure. The smaller labels are already difficult to read at page size.

**Priority decision.** If the team has room for only one change, carry one paired test of cumulative learning through O2 and O7. It would connect the most original scientific claim to the most persuasive societal benefit. More market statistics or promises of near-term deployment would do little for this score.
