# MURMUR | Pathfinder Open 2027 stage 1 review

20 December 2026 · Independent reading of the current [ten-page PDF](part-b-stage1.pdf) and [source](part-b-src.md). The [evaluation form](ef_he-eic-pathfinder-open-short_en.pdf), pp. 2 and 4–5, sets the scoring rules. The [application form](af_he-eic-pathfinder-open-short_en.pdf) sets the prompts and submission conditions. This review covers Part B. I have not seen a completed Part A, commitment letters or the partners’ underlying data.

## Panel judgement

**Excellence 3.5/5 · Impact 3.5/5 · Weighted 3.5/5.** I would put both below the 4/5 threshold on the submitted text. Excellence carries 60% and Impact 40%. A further overall cut depends on demand. A 5 allows only minor shortcomings. The following ratings diagnose the five prompts. The panel gives two scores.

| Aspect | /5 | What keeps it below excellent |
|---|---:|---|
| 1.1 Vision | 4.5 | The long-term capability is memorable. The opening examples also admit ordinary personalisation. |
| 1.2 Breakthrough | 3.5 | The proposal has a distinctive mechanism. Its hardest inference and advantage over close alternatives remain unproven even at the level of experimental design. |
| 1.3 Objectives | 3.5 | Stronger than a list of deliverables, with dates, controls and thresholds. Several success rules still permit the wrong conclusion. |
| 2.1 Global problem | 4.5 | Compelling scale and urgency. The evidence narrows from care worldwide to the specific burden of changing routines too abruptly. |
| 2.2 Contribution | 3.0 | Credible components and users. No defensible estimate of the work they could relieve, and the trial could reward missed needs. |

**The decisive question for the panel** is whether the same robot could deliver the same care benefit with a configurable exception rule. Give that alternative every reasonable advantage. If MURMUR wins on unseen structures and reduces work at equivalent service quality, the two halves of the proposal reinforce each other. If it only wins on the number of registered types, a panel can admire the science and still doubt the technology.

## 1.1 Make the first page demonstrate the difference

Keep the lunchtime story, the four links and the ability to keep working with the engine off. Move the distinction between the fixed program language and the extensible running model onto page one. The designers supply the means of constructing rules, the pretrained model may know about exceptions, and the robot must discover which rule is warranted here. “Nobody programmed” currently slides between these three claims. Ownership, preferences and a single schedule change are weak tests.

Suggested opening, subject to adopting the experiment below

> A care robot learns that lunch moves to a resident’s room on physiotherapy days. A calendar can do that too. Our test comes when a different routine breaks. Can the robot recognise which earlier explanation applies, seek evidence that would rule it out, and reuse the verified procedure with the language model switched off? MURMUR tests whether a robot can discover and install such reusable rules in its working model while residents retain control over what it learns.

Follow immediately with a second, **different** rule family withheld from design. A universal exception handler could still pass that opening example. Keep the ten-year horizon as a conditional ambition tied to the residence trial and supervision burden.

## 1.2 Make the breakthrough falsifiable

### Address the closest published work first

The state of the art appears on page 7, after readers have already encountered categorical claims. Move a compact comparison before H1. Three relevant points from a targeted literature check follow.

- [HUME](https://arxiv.org/abs/2607.06501) generates hypotheses over states and transitions and plans actions that jointly verify hypotheses and achieve goals. Describing it as adding facts understates the overlap. Identify exactly what persists and runs independently after verification in each system.
- [ReSYNC](https://arxiv.org/abs/2606.18328) discovers relational predicates from failure and recovery. Failure-triggered abstraction alone cannot carry the novelty claim. Compare transfer of procedures that take other procedures as arguments.
- [SkillWrapper](https://yzylmc.github.io/skill-wrapper/) actively explores skills, invents predicates and builds operators. Compare what triggers exploration, what can change in the running model and what causes a learned rule to be withdrawn.

These are reasons to test distinctions. Verify each claimed absence against the full method. Drop “no robot does today”. The strongest claim is that detecting a gap, generating a higher-order rule, actively trying to disprove it and retaining it under probation together enable useful transfer within a fixed interaction budget.

### Show one trial that could defeat MURMUR

1. **Freeze the starting model.** Publish the initial registry, grammar, available sensors, prompts and existing skills. Have independent authors hold out entire rule families and misleading cases. A different resident with the same rule tests reuse. A withheld rule family tests discovery.
2. **Make the gap observable.** The current “why” question specifies a variable that restores prediction. How does the robot decide that retraining an existing variable is insufficient? Give an operational trigger calibrated on ordinary drift, sensor faults and failed actions. Measure unnecessary extensions and missed gaps. If the answer schema is supplied in the question, the experiment has given away part of the solution.
3. **Force a choice between explanations.** Suppose physiotherapy and Tuesdays coincide. A rescheduled visit and a Tuesday without a visit separate the hypotheses. Describe which observation the robot seeks, when it asks permission and when it abstains. Do not treat a better prediction alone as proof of causation.
4. **Protect genuinely new answers.** The current re-entry filter can discard precisely what the old model finds improbable. Explain how a candidate runs provisionally, how it predicts observable evidence under competing explanations and what is committed only after testing. Test whether sentence round-tripping changes meaning. Compare direct program checking with the same proposals and evidence.
5. **Test transfer and withdrawal.** Demonstrate execution with the engine disconnected on an unseen routine, then withdraw consent or reverse the regularity. Verify that dependent procedures stop too. In the example on p. 5, declining the offer currently triggers the normal service even though the routine is in doubt. Add an explicit preference check or deferral and verify the outcome before recording “served”.

**Highest-value preliminary evidence.** Run this miniature experiment in simulation before submission if possible. Report actual independent cases, proposals, physical or simulated tests, elapsed time, rejected false rules and engine-off transfers for the full loop and the strongest simple alternative. The navigation and mission-generation numbers on p. 7 establish component readiness. They leave the inference above untouched. If no pilot is available, make this the month 9 decision point and label all targets as prospective. Count human-supplied rules separately.

### Separate the scientific claims

H1 joins three different questions. Can a learner seek the right evidence before it has words? Does socially acquired language facilitate higher-order transfer? Does a language model outperform another search prior under resource limits? A positive answer to the third cannot establish necessity in the second.

- **P1** needs an observable choice. Offer equally salient, equally accessible information sources, only one diagnostic for the particular gap. Switch which source is diagnostic across matched trials. Score the first choice and stopping after informative versus irrelevant evidence. An uncertainty-driven learner can also direct search. Include trials where its prediction diverges from typed search, or concede that R3 is unresolved.
- **P2** needs the combined level. A gap between perceivable and higher-order tasks alone is consistent with increasing difficulty. Calibrate baseline success, delay, perceptual variability and memory demand. Use novel transfer items that defeat memorisation. Give one matched example and one common scoring rule across populations.
- **Interpretation** should be asymmetric. Successful transfer by apes without relevant training challenges necessity. Failure in a small cohort has several explanations. Late language access is observational. Suppression interferes with rehearsal and cannot establish the complete absence of inner speech. State which results weaken H1 and which remain ambiguous.
- **Design consequences** should go through robot comparisons. An ape result can motivate a nonlinguistic prior. Select it if it meets robot performance and cost criteria. Make O4 capable of changing the design in time. Its month 42 result arrives after O2 and O6. Specify an earlier wave or restrict its role to the final validation. Preserve an explicit case where H1 fails and technological progress survives.

## 1.3 Repair the seven success rules

| Objective | Recommended revision |
|---|---|
| O1 | Define exposure and human teaching budgets for the four weeks. Separate recognising a familiar label from grounding an action. Show the gain over the starting vision-language model on unseen situations. |
| O2 | Keep 8/16 including at least three procedures as an absolute target if justified. Replace “none” acquired by (g) with a prespecified paired advantage over the strongest competitor. A rival learning one easy item should not invalidate a substantial win. Use multiple seeds and report uncertainty across rule families. Specify decoy counts. Give equal maximum test budgets in (a) and measure actual tests to success, including failures at the cap. |
| O3 | Specify both conditions of the dissociation and power for their joint success. Include combined versus higher-order transfer. Confirm sites, prior training, analysable subjects and attainable trial counts. A large-effect calculation for one contrast cannot establish the whole pattern. |
| O4 | Test whether language predicts higher-order transfer more strongly than combined transfer, accounting for starting performance, age, nonverbal skill and exposure history. Use the two waves to assess change. Confirm access to the late-signing subgroup and allow for attrition. Explain why a difference approaching 0.6 SD would still count as equivalent. |
| O5 | Define one planned contrast comparing the selective cost of suppression with that of matched nonverbal load. State how difficulty enters, check load matching and power that contrast. Treat aphasia and electromyography as secondary. Remove the fallback that appears to change the analysis after results are seen. |
| O6 | Define whether the same users must explain and correct the error, how responses are scored blind and what improvement over audit-only counts. Make rejection of prohibited actions a condition of technological success. State the number and diversity of independent challenges and how rollback is checked. |
| O7 | Resolve “one primary criterion” versus “co-primary”. Freeze an independently authored event set with known opportunities, negative cases and reversals. Specify whether the five additions must arise autonomously. Schedule sufficient repeat observations for probation. Pair identical scenarios across systems and predefine the minimum service benefit. |

The targets need a short rationale from pilot data, partner experience or a meaningful user requirement. Distinguish an informative negative result from an underpowered or failed experiment. A study succeeds scientifically when it can discriminate specified alternatives with useful precision. Merely running the protocol is too weak.

## 2.1 Establish the size of the addressable problem

Keep one global demographic figure, one workforce projection and the share receiving care at home. The [IFR executive summary](https://ifr.org/img/worldrobotics/Executive_Summary_WR_2025_Service_Robots.pdf) reports about 20.1 million consumer units and 536 home-care sales registered by IFR. Attribute the figures to IFR’s reporting base. The contrast illustrates a market gap but cannot identify its cause. Cost, manipulation limits and workflow integration could dominate.

Replace the unresolved staff-hours figure with a short, sourced observation from the care partner. Count changes to routine, repeat checks, unnecessary contacts and time spent resolving each, per resident-week. Give the setting, period, denominator and variation. Separate necessary human contact from avoidable coordination. Residence data can support the first use case. Explain what must be remeasured in private homes. If data are unavailable, narrow the claim and identify the measurement as a project deliverable.

## 2.2 Make O7 answer the impact question

**A robot that issues one correct alert and misses nine warranted alerts scores 100% on the present measure.** This is the most consequential flaw in Impact. Blinding improves judgement but cannot reveal events judges never see.

Use a complete event log adjudicated independently of the outputs. Compare the full loop with (g) for the scientific claim and a staff-configured schedule with editable exceptions for practical value. Include a persistent language-model alternative if claiming lower inference cost. Give each system equivalent information and record all help.

| Measure | Decision it supports |
|---|---|
| Warranted events detected / all warranted events, with urgent misses separate | Whether useful coverage is preserved |
| Unwarranted interruptions per resident-week and proportion of issued alerts warranted | Whether nuisance actually falls |
| Staff minutes per resident-week for setup, changes, confirmations, review, corrections and missed-event recovery | Whether adaptation saves more work than it creates |
| Resident questions, refusals respected, prohibited actions and successful withdrawals | Whether burden is shifted to residents or control is lost |

**Proposed decision rule.** Count O7 as a service benefit only if coverage is maintained within a margin agreed with care staff, unnecessary contacts fall and net staff time improves by a prespecified meaningful amount. Keep safety violations as a separate failure condition. Set the numbers with staff before preregistration. Estimate uncertainty by scenario or resident, accounting for repeated observations. Report setup separately and state the time horizon over which it is spread. A laboratory result supports a subsequent residence trial. Workforce savings remain a longer-term hypothesis.

Retain B1–B5 but connect each to a measured outcome. Fewer calls alone do not establish that the model fits on board or that data stay local. Give the actual compute and data path. Shorten the regulatory paragraph and avoid promising market access or a conformity outcome. Confirm the assessment body and rights to release the governance layer, or describe those as proposed collaborations. Present Transition as a possible next funding route.

## Revision order within ten pages

1. **First secure the evidence that prose cannot supply.** Confirm cohort access, platform time, care observations, governance ownership and partner commitments. Run the miniature discovery test. These determine what the team can credibly promise.
2. **Rewrite pages 1–5 around one running example.** Reclaim space by merging the opening and summary box, reducing the historical discussion, and shortening the figure caption. Spend it on the closest competing systems and the discriminating trial.
3. **Compress pages 5–8.** Replace repeated population narratives and R1–R7 with a small matrix of test, rival prediction and robot decision. Preserve P1/P2 and the direct re-entry comparison. Move exploratory predictions into a single sentence. Use the space for meaningful success rules and feasibility.
4. **Protect the impact section.** Cut the clinical spillover paragraph first. Use the space for partner evidence and the O7 comparison. Retain the existing technologies and the residence-to-home path, which answer the template directly.
5. **Submission check.** The PDF is already ten pages including references. Resolve visible CHECK, NOTE, TODO and [x] markers and the hidden estimates in the source. Verify the cited preprint version, bibliography, figures and regulatory wording. Follow the template’s AI-use transparency guidance, including this review where applicable. Obtain the required letter on official letterhead from every intended consortium organisation and upload the concatenated annex. Missing required letters make the proposal ineligible. Rebuild and inspect the complete PDF after editing.

**Final panel test.** Can a reader describe one result that would defeat the novelty claim, one that would defeat H1, and one that would defeat the care claim? If each has a different observable answer, the proposal will be much easier to defend at 5/5.
