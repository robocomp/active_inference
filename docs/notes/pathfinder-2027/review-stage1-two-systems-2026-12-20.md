# MURMUR | Independent Stage 1 review of the two-system proposal

20 December 2026 · [Part B](part-b-stage1.pdf), 10 pages, 68 references · PDF SHA-256 begins 25c20e22b14b. Reviewed as submitted. Recommendations below receive no credit in the assessment.

## Verdict

**Excellence 4.0/5. Impact 4.5/5. Weighted score 4.2/5.** Both meet the individual thresholds in this assessment. Excellence is exactly at threshold. The invitation cut depends on demand. These are one demanding reader's estimates, outside the official evaluation process.

I applied the [Stage 1 evaluation form, pp. 2 and 4–5](ef_he-eic-pathfinder-open-short_en.pdf) and the [2027 Work Programme, pp. 26–28 and Table 2a, p. 32](EIC-2027-Work-Programme.pdf). Only Excellence (60%) and Impact (40%) receive formal scores. A 5 allows minor shortcomings. I welcome the uncertainty over whether the science will work. My deductions concern what could be concluded if the experiments succeed. The assessment covers Part B, without a separate eligibility or full bibliography audit.

| Diagnostic aspect | /5 | Finding |
|---|---:|---|
| 1.1 Vision | 5 | The ability to ask before one can express the answer is a clear organising idea. A fixed proposer and a changing controller make the ambition concrete. |
| 1.2 Breakthrough | 4 | The interface is plausible and testable. The switch experiment can succeed even when a simpler interface explains the result. The biological task admits a simpler search strategy. |
| 1.3 Objectives | 4 | O2 now separates behaviour and new types. Its primary decision rule and the basis for resolving the proposed contrasts remain underdeveloped. |
| 2.1 Global problem | 5 | The care gap is significant, current and well evidenced. The text identifies a specific recurring burden and avoids assigning the entire shortage to it. |
| 2.2 Technological contribution | 4.5 | Credible building blocks, a human benefit and a plausible route through existing technology. The difference between supplying context and authorising action is still too easy to lose in evaluation. |

## Evaluator comments

### Excellence

The proposal now has one central claim across pages 1–8. The separation of the biological hypothesis H1 from the technological hypothesis H2 is a substantial improvement. H1 can fail while the interface remains useful. The figure, the intervention on the proposer and the decision to score correct behaviour independently of the internal registry make the proof of concept much easier to understand. The strongest scientific risk is whether a limited controller can direct a productive search for a type it cannot yet express.

**The intervention on page 6 establishes dependence on proposal generation. The distinctive contribution of the interface needs its own success condition.** Consider a robot that sends a task failure to a model, stores the returned program after direct testing and runs it later. It could lose acquisition selectively when disconnected, retain execution and recover on reconnection. MURMUR already proposes direct calls, altered questions and direct checking. O2 requires beating direct calls, but does not establish whether the difference came from more relevant evidence, a better prompt, the question's answer condition or re-entry. No single result yet ties the claimed advantage to the use of the original question to select and judge a test.

**The strongest novelty challenge comes from an adjacent method.** [ExoPredicator](https://arxiv.org/abs/2509.26255) combines language-model proposals with Bayesian learning of symbolic representations and causal processes for planning. The [authors' account](https://www.basis.ai/blog/exopredicator/) describes online model revision after plan failures. This materially overlaps with MURMUR's failure-to-proposal-to-model sequence. That paper alone does not establish equivalence to MURMUR. It makes the prelinguistic specification of what would count as an answer, the constrained choice of evidence and the ability to add verified higher-order procedures especially important. A matched comparison would do more work than a longer literature list.

**The shared task on page 5 may reward attention to change.** A learner could inspect the altered pair because that is where the event occurred. Alternating the window side and matching novelty help, but following a change need not involve identifying the kind of information missing. The proposed counterevidence to H1 is also asymmetric. Successful higher-order transfer without relevant symbolic training would be informative. Failure in a difficult task is compatible with several explanations. The wording on page 5 appropriately recognises that limitation.

**The type audit has an unresolved boundary.** Page 3 declares Routine, Condition and Affordance as argument types. Page 2 defines newness through relations or procedures taken as arguments. A routine identifier paired with a condition could also be stored in an ordinary exception table. The rescheduled Tuesday separates competing explanations for the absence. It cannot settle which representation the robot needed. State what the initial controller can express, which new operation became executable, and what held-out use demonstrates that distinction. Preserve credit for a baseline that solves the task more simply.

**Attainability is plausible but unevenly supported.** O2's 16 targets cover multiple contrasts, two categories, decoys and a secondary reuse study. The number of independent rule families and the distribution of targets across switch conditions are unclear. A positive paired advantage could be a single extra case. O3 and O4 rely on access to particular populations and repeated observations. O4's 40 late-signing participants and retention through wave two merit a short feasibility basis. O5's acquisition-versus-execution comparison is well aligned with H2. Reference 1 identifies the [INSIGHT project](https://robolab.unex.es/proyectos/insight/). The BUMP observation remains a team-reported precursor. The absence of a full demonstration of the proposed breakthrough is appropriate at this stage.

### Impact

Section 2.1 earns full marks. It moves convincingly from current unmet need to the burden of keeping assistance responsive to individual lives. Further market figures are unlikely to improve the score.

Section 2.2 is much stronger than the previous version. It includes a comparison against disconnected proposal generation, addresses effort displaced onto residents and locates the technology within existing home support. A remaining concern is that a robot can appear autonomous if its confirmation question contains several alternatives and the resident effectively solves the problem. O7 records confirmation and supplied answers separately, which is valuable. It does not specify how a mixed interaction will be classified. It also makes the schedule the explicit service success comparator and leaves the connected versus disconnected contrast interpretive. The care benefit could therefore pass O7 even if continued access to the proposer makes no difference. That would justify the practical interface while leaving the added value of self-directed learning open.

## Four revisions with the greatest scoring value

### 1. Make the question do measurable work on pages 3, 6 and 8

Use the existing comparison budget to answer three distinct questions. Keep the observations, goals, model, tools, evidence limits and evaluation cases matched. Preserve the current three-branch switch.

| Comparison | Evidence it supplies | Interpretation if the simpler system matches |
|---|---|---|
| Connected, disconnected and reconnected | Whether the proposer selectively enables acquisition while execution survives | Little evidence of selective dependence under these conditions |
| Full system versus a direct proposer with the same observations and goals, plus an altered answer condition | Whether the predeclared answer condition helps select decisive tests and reach a correct answer | The proposer may supply the gain without the proposed question mechanism |
| Re-entry versus direct checking of identical candidates | Whether the inner voice reduces tests or semantic mistakes at comparable success | The direct checker is sufficient for the tested tasks |

For the second comparison, hold candidate explanations fixed in a subset of trials and vary only whether test selection can use the original answer condition. Count decisive first tests, incorrect acceptances and total tests to a verified solution. Treat a null effect of re-entry separately from failure of the question mechanism. This preserves the proposal's own distinction on page 7.

### 2. Make the biological prediction discriminating

Show the same two changes in both trials. One window reveals pairing information and the other reveals whether a latch engaged. Establish both expectations separately. In one trial the learner has already seen that the latch engaged. In the other it has already seen that the pairing is valid. When the box stays shut, the diagnostic first inspection should reverse despite identical movement, locations and rewards. Counterbalance which observation was given, test transfer to new displays and include an uncertainty-based learner. This weakens a simple salience account. Report the result as evidence of selective information seeking, with the stronger interpretation dependent on the rival predictions.

### 3. Give O2 a decision rule and a denominator

A concise possible insertion follows.

> Our primary outcome is correct performance on unseen problems within budget. We compare the loss caused by disconnection on higher-order versus combined tasks against the continuously connected branch. On reconnection we test recovery against the branch that remains disconnected. We require preserved search and execution of acquired skills within prespecified margins. We separately test the contribution of the original answer condition against a matched direct proposer. A switch effect alone supports dependence on proposal generation.

Much of this is already present. Replace overlapping sentences with the explicit contrasts. Spend the space saved on the number of independent families per contrast, how they rotate across phases and a justified minimum advantage. Use partner or pilot evidence for the numbers. Keep eight acquisitions, including three procedures, as the engineering target. A study with inconclusive precision cannot distinguish two mechanisms.

### 4. Connect O7 to what the resident actually contributes

Log the candidate and proposed scope before the resident responds. A yes or no can authorise or reject it. A response that supplies the missing condition is assisted learning. If permission is needed before collecting evidence, request it first. Never delay consultation to preserve the experiment. Report the full cost of both kinds of interaction. Compare the connected and disconnected conditions on matched novel routines, with the same ability to request help. Keep appropriate escalation and refusals as successful service responses while scoring autonomous discovery separately.

## Editorial priority

Preserve the opening, Figure 1, the separation of H1 and H2, and Section 2.1. Use the existing space on pages 4–6 to replace some literature enumeration with the matched comparison and two-window test. Use page 8 for the independent counts and page 9 for the rule distinguishing permission from instruction. A finished prototype, more sectors and projected workforce savings are unnecessary for this Stage 1 argument.
