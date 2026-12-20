# MURMUR Part B stage 1: review of the H2 version (2026-12-20, builds of 19:26:40 and 19:29:04)

Reviewed as an EIC evaluator would, against the template `af_he-eic-pathfinder-open-short_en.pdf` (V5.1) and the evaluation form (V1.0, 16.11.2026). No proposal file was edited.

**Which build.** The PDF was rebuilt while I was reading. Sections 1 to 5 were written against the build stamped 19:26:40 (md5 `b952213e…`, 10 pages), which already contains the preregistered criteria for O3 to O5, the statement headings and the back-reference on page 3. The build of 19:29:04 differs from it by two sentences only (page 4 and page 9), which section 6 judges. The page slack figures below are updated for that last build. I caught one intermediate build at 11 pages, so check the page count after every rebuild.

**What I could not check.** References dated after mid-2026 ([1], [2], [4], [26], [27], and the 2025/2026 OECD, EC and WHO figures) are outside what I can verify from memory, and I did not query outside services. Section 4 lists the ones that carry weight.

## 1. Scores

**Excellence 4.5 (range 4.0 to 4.5).**

- *Vision, convincing and well-defined.* Strong. The opening question, the lunch example and the ambition sentence give a vision that a non-specialist can restate. The step from "a principle" to "two robots develop differently" is argued and bounded. Near 5.
- *Breakthrough, novel, ambitious, feasible.* H2 is a real hypothesis with a stated way to fail, which is rare at stage 1. The state of the art is current and the comparison robot is given the capabilities of the nearest competitors. Feasibility is explained as the guide asks (typed missions exist, month 9 calibration check, assisted fall-back). Three things hold it at 4 to 4.5. The two-copy comparison does not say exactly what the reconstructing copy loses (W1). No control separates storing the question from forming it before the candidates appear (W2). The text does not say how H2 differs from the ordinary practice of fixing a target before model search (W6).
- *Objectives, specific, attainable, relevant.* O2, O6 and O7 are specific and carry pass and fail conditions. O3 to O5 now have criteria, and they are specific. Their wording ("must") makes attainment depend on nature agreeing with H1, two of the equivalence margins are fixed from the study's own data, and the O5 control condition is stated in a way that is likely to fail for a reason unrelated to H1 (W3). O2 contains one criterion that contradicts the proposal's own test 3 (W4). Seven objectives, four populations and two robot platforms in 48 months is where an evaluator will hesitate on "attainable" (W7).

A lenient evaluator gives 4.5. A demanding one who lands on W1 and W3 gives 4.0, which is exactly the threshold. With W1 to W4 fixed the range becomes 4.5 to 5.

**Impact 4.5 (range 4.0 to 4.5).**

- *Global problem, significant, pressing, critical.* Well evidenced with dated figures and a clear statement of who carries the work. The opening question ties the problem to autonomy and to the families, which is the right frame. 4.5 to 5.
- *Potential to provide building blocks.* The walking example separates what the robot can establish from what the resident must authorise, and that is the building block. Existing technologies are named. The section is unusually testable (three versions, staff minutes per resident-week, the condition under which the saving is credited to H2). Held below 5 because the chain from H2 to less care work is long and rests on one laboratory apartment, because Fundesalud appears nowhere in the Impact text, and because about a third of 2.2 describes test design that the form does not score under Impact.

**Weighted 4.5** (0.6 × 4.5 + 0.4 × 4.5), with a floor of 4.0 on both criteria.

## 2. Template bullets

| Template bullet | Answered? | Note |
|---|---|---|
| 1.1 Present your vision of a future or emerging technology | Yes | Opening question, ambition paragraph, boxed loop. |
| 1.1 Importance of the technology. List potential solutions | Yes, list is short | Care and industrial inspection. Two solutions is thin for "list" but each is concrete. |
| 1.2 Describe the breakthrough in concrete terms and explain why it is feasible | Yes | "The breakthrough we seek", the worked example, "A feasible starting point". The feasibility paragraph is on page 6, five pages after the claim. |
| 1.2 State of the art and how the project goes beyond it | Yes | Two paragraphs on page 4. The "goes beyond" sentence is the last one and is phrased as a question (see W6). |
| 1.2 Argument about the extent to which the work is ambitious | Partly | "Our ambition is…" on page 1 states the ambition. "Why this is difficult" argues it. Nothing in 1.2 itself does. Acceptable. |
| 1.2 Ground-breaking R&I, novel concepts and approaches | Yes | Answer condition, drift, the three interventions. |
| 1.2 Contribution of the breakthrough to the envisioned technology | Partly | Implied by "What development must change" and by the second-surprise paragraph. No sentence says it in the template's terms. |
| 1.3 Objectives, specific and attainable | Yes for specific, partly for attainable | See W3, W4, W7. |
| 1.3 Relevance for a proof of concept or validation in the lab | Partly | The preamble gives TRL 2 to 3. It does not say which objective is the proof of concept or how O1 and O3 to O5 serve it (W8). |
| 2.1 The global problem, why significant, pressing, critical | Yes | |
| 2.2 How the technology could provide the building blocks | Yes | |
| 2.2 Existing technologies that together could provide the solution | Yes | "From the laboratory to European care services", first sentence. |

## 3. Weaknesses an evaluator would write down, ranked

**Page budget, measured.** Each section starts on a forced page break, so slack is per page. Measured from the text positions in the PDF (about ±1 line): page 1 has about 6 free lines, page 2 about 8, page 3 about 3, page 4 about 5, page 5 about 6, **page 6 about 1, page 7 none**, page 8 about 7, page 9 about 4. Additions on pages 1, 2, 4, 5, 8 and 9 need no cut. Only pages 6 and 7 are binding, and I name cuts for those.

### W1. The two-copy comparison does not say what the reconstructing copy loses (page 6, item 1)

"The other can reconstruct it from the same history and goals after we remove explicit copies from prompts and logs." Page 3 says the investigation records "the failed prediction, the form of the question and what would count as an answer". If the failed-prediction record stays, a sceptic says reconstruction is trivial and H2 predicts a null. If it is removed, the copies no longer share "the same history" and the comparison is unfair. Either reading costs points, and the sentence allows both. It also does not say whether the copy rebuilds the question before or after it sees the candidates, which is the whole of H2.

Replace that sentence with:

> One copy retains the condition. The other keeps the full history, including the record of the failed prediction, and loses only the stored statement of what an answer must predict. It rebuilds that statement after seeing the candidates.

The owner must confirm this is the intended design. Cost about half a line on page 6. Cut "Shadow could test these candidates against a recorded episode." from "A feasible starting point" (the same fact is on page 1).

### W2. No control separates storing the question from forming it first (page 6, item 2)

If drift comes from seeing the candidate, a copy that reconstructs the question blind to the candidates should match the retaining copy. Then the principle is "form the test before you see the proposal" and storage is an implementation detail. That would still support H2 as worded ("formed before composition"), and it is the first control a methodologist will ask for. Add at the end of item 2:

> A third copy rebuilds the question before it sees any candidate, which separates the effect of storing the question from the effect of forming it first.

Cost about 1.5 lines on page 6. Cut "A growing repertoire could even slow the next search by multiplying the combinations to consider." (1.3 lines) and "MURMUR must also decide what evidence to collect next." (half a line, the next sentence carries the point).

Also on the design: page 4 varies the candidate with the failure held fixed. Page 3 already describes the other half (same candidate, different failure, where the visit log becomes decisive). Say that both are run. On page 4 (free space) replace "We vary the candidate across pairs of trials with the same failure, giving both copies within a pair identical candidates." with "We vary the candidate across trials with the same failure and the failure across trials with the same candidate, giving both copies identical material." No extra line.

### W3. O3 to O5 criteria are specific, and three details make them hard to defend as attainable (page 7)

The new criteria answer the open item. Three problems remain.

(a) *"Must" ties attainment to the result.* O4 says typed search "must be equivalent" and language "must predict". O5 says interference "must reduce". Page 4 correctly says that apes transferring would weaken H1, so the studies are tests. As written an evaluator can read O4 and O5 as failed if H1 is wrong, and an objective whose attainment depends on the hypothesis being true is not attainable in the form's sense. The sentence that fixed this in the 12-19 build is gone. It also makes MPI and UGA read as serving the robot's hypothesis, against the owner's rule that each study answers its own field's question. Restore one sentence in the preamble and change "must" to a prediction:

> Each study is attained when its preregistered test is run on the planned sample, whatever the result.

O4: "…language history. H1 predicts two results. Typed search is equivalent across groups within a preregistered margin, and command of the measured language structures predicts gains in higher-order transfer more strongly than gains in combined transfer, after controlling for age, vocabulary and non-verbal ability."

(b) *Margins fixed from the study's own data.* "A margin fixed from the first wave" (O4) and "fixed from the pilot" (O3, O5). A margin taken from first-wave data and then applied to data that include the first wave is not preregistered. A statistician on the panel will write this down. Use "a margin preregistered before the first wave" in O4 and "a margin preregistered after the pilot" in O3 and O5. In O3, with about 15 animals, an equivalence test will rarely conclude. Say what happens then: "If neither a difference nor equivalence is established we report the result as undecided." This replaces "We report training history and usable trials", which page 5 already states.

(c) *The O5 control is likely to fail for the wrong reason.* "A non-verbal load matched for difficulty stays within an equivalence margin" requires the control load to have no effect. A load matched for difficulty has a cost by definition, and dual-task costs on rule learning are routine. H1 needs only that verbal interference costs more than the matched load on higher-order acquisition. Proposed O5:

> With approximately 120 adults the preregistered test is an interaction. H1 predicts that verbal interference reduces higher-order learning more than a non-verbal load of matched difficulty does, that the difference is smaller for combined rules, and that it is larger while people acquire a rule than when they use one. The aphasia study is exploratory.

Same length. State whether the design is within participants, since a three-way interaction between groups at n = 120 would be underpowered.

Net cost on page 7: about 1.5 lines for the preamble sentence and the O3 clause. Cuts on page 7: merge "This criterion does not depend on H2. A robot that reconstructs its questions perfectly could meet it, which would support autonomous development while challenging H2." into "A robot that reconstructs its questions perfectly could also meet this criterion, so it does not depend on H2." (saves about 0.7 line), and shorten "Replication would extend the claim beyond the first implementation, so we report the two results separately." to "We report the two results separately." (saves about 0.8 line).

### W4. O2 demands that the robot "reject every planted false rule", against the proposal's own test 3 and page 3

Test 3 on page 6 treats false acceptance as a rate traded against true acceptance. Page 3 says a rule is adopted "provisionally" and withdrawn later. A criterion of zero false acceptances across 16 families contradicts both, and one provisional acceptance fails the objective. Zero tolerance is right for prohibited procedures only. Replace:

> …and the robot must reject every planted false rule and prohibited procedure.

with

> …and the robot must execute no prohibited procedure and keep no planted false rule beyond probation.

No change in length. "Probation" then needs its definition, which is currently missing (section 4).

### W5. The fixed grammar and the "parameter type" sentence undercut the claim of new operations (pages 2 and 6)

Page 1 says the robot must "invent a way to express" a missing distinction. Page 2 says the grammar is fixed, and the listing on page 3 shows `metaconcept`, `metaskill`, `Routine` and `Affordance` already in it. An evaluator asks what is new if the designers supplied the higher-order forms. Then page 2 calls an operation over routines "a deeper problem", and page 6 says a metaskill "adds a parameter type rather than a new mechanism". The two statements pull against each other, and the second one reads as conceding that the breakthrough is incremental.

On page 2 (free space), after "What can change is the set of operations the belief system has tested and made its own.", add:

> The grammar fixes how programs are written, as a programming language does. It does not contain the relations and procedures the robot comes to hold.

On page 6 replace "so a metaskill adds a parameter type rather than a new mechanism" with:

> so running a metaskill needs one new parameter type. Whether the robot can acquire one unaided is the question O2 tests.

Cost half a line on page 6. Cut "We simulate actions with the robot's body model before hardware tests." from "Human authority throughout", or shorten "whether it comes from the robot, a person or written instructions" to "whatever its source".

### W6. H2 is not yet distinguished from fixing the target before model search (page 4)

A machine-learning evaluator will say that any learner keeps its loss function, that a held-out test is the standard guard against a persuasive wrong model, and that language models are known to verify their own outputs poorly. On that reading H2 is likely true and unsurprising for the first implementation. The proposal's answer exists but is implicit: the robot writes the target itself from a failed expectation, while running, before it can express the answer, and the accepted answer writes the next target. The closing sentence of the state of the art is a question and should be a statement. On page 4 (free space) replace "MURMUR asks whether a robot can judge such an expansion by a standard it set before it could express the solution, then use what it learns to initiate the next investigation." with:

> In these methods a designer fixes the objective against which a new predicate or program is scored. In MURMUR the robot writes that objective itself from a failed expectation, before it can express the solution, and each accepted answer supplies the next one. No existing system tests whether the objective survives the proposal.

Check the last sentence against HUME [26] and ExoPredicator [29] before using it. About 1.5 extra lines.

### W7. "Attainable" against seven objectives, four populations and two platforms

Nothing says why this fits in 48 months. Great apes are not housed at St Andrews, and an evaluator who knows this will ask where the 15 animals are. Forty children aged three to seven with late access to sign is a hard cohort in Western Europe. On page 5 (free space), one clause per study, only where true: "at [site], where the group already tests" for UStA, and "recruited through [network]" for MPI. In 1.3 the sentence proposed in W3(a) covers the rest.

### W8. O1 has no stated relation to the breakthrough

O1 (150 grounded words by month 18) is the only objective that involves neither the answer condition nor a second discovery, and "ground" is not defined before page 6. It reads as carried over from an earlier version. One clause in O1, replacing "We measure how much teaching this takes," with "These words give the belief system the terms in which it states answer conditions. We measure the teaching this takes," if that is its role. Half a line on page 7, paid by cutting "for objects, places, roles and actions". O1 also has no criterion for the comparison with the initial vision-language model.

### W9. The H2 test has a target and no decision rule (page 7, "Testing the mechanism")

"Our target is ten additional successes per hundred" gives no base rate, no number of cases and no statement of what counts as support. With 16 families weighted equally the effective sample is 16 pairs. Replace "Our target is ten additional successes per hundred assigned cases for the copy that retains the answer condition." with "We plan the number of cases so that a gain of ten successes per hundred for the retaining copy can be told from zero." Same length.

### W10. The robot's "interrupt proposals" result is true by construction

The starting repertoire is defined as "everything it can learn unaided" and the 16 families are built to lie outside it. Disconnecting composition must therefore stop acquisition. Presented as a prediction on page 6 and in Figure 1, it invites the remark that the robot result for H1 is circular. Call it what it is. On page 6 replace "If composition is needed to construct new answers, disconnecting it should impair fresh learning while leaving evidence seeking and earlier skills intact." with "Disconnecting composition serves as a check on the design. Fresh learning should stop while evidence seeking and earlier skills remain." Slightly shorter. The informative robot result for H1 is the learner without language at UHH, and the text could say so in "How the hypotheses could come apart" on page 4.

### W11. Impact: Fundesalud is absent from the text, and the section spends its space on test design

"Care professionals devise unfamiliar routines" on page 9 should read "Care professionals at Fundesalud, the public health foundation of Extremadura, devise…" (check the description). Page 9 has free lines. The partner's role is otherwise visible only in the heading of O7.

## 4. Inconsistencies, unsupported claims, terminology, formatting

**Internal inconsistencies**

1. O2 "reject every planted false rule" against test 3 and "adopts provisionally" (W4).
2. "A deeper problem" (page 2) against "a parameter type rather than a new mechanism" (page 6) (W5).
3. "Invent a way to express it" (page 1) against the fixed grammar that already contains the higher-order forms (W5).
4. Figure 1 says "Withhold the condition". The text never withholds it. The comparison copy "can reconstruct it". Change the label to "Remove the stored condition".
5. "Starting repertoire, which includes everything it can learn unaided" (page 2) against "we catalogue the initial operations and the arguments they accept" (page 6). A closure under learning cannot be catalogued as a list. Say "the initial operations and what the belief system's own learning can add to them".
6. Both copies retain "user purpose, goals, progress estimates" (page 6). None of the three is part of the system described on pages 2 and 3. They come from the PILLAR comparison on page 4 and read as unexplained here.
7. O7 as written has one comparison (the schedule). Page 9 has three versions. Consistent on close reading, since page 9 says practical value is claimed on the schedule comparison only, but O7 should say "three versions" in a word.
8. The success definition in "Testing the mechanism" includes "choose a diagnostic inspection", which is also the mechanism H2 proposes. Report the end-to-end rate without that component as well, so the primary outcome does not contain its own explanation.

**Claims to verify against the cited source**

- [2] "This diagnosis triggered the creation of a new detector." The passive hides who created it. If a person wrote the detector, say so. An evaluator who opens [2] at p. 47 and finds a hand-written detector will discount the whole paragraph.
- [4] carries two feasibility claims (typed missions under a grammar, overconfident object agents). Confirm the arXiv number resolves and that both statements are in that text.
- [59] The 30.8 to 38.1 million projection is the figure I know from the 2021 Long-Term Care Report. Confirm the 2026 document repeats it.
- [61], [62] "Five per hundred" and "13 %, 61 %" should be checked against the 2025 edition. The 2023 edition gave slightly different values.
- [51] Waldron and Ashby used a numerical Stroop concurrent task to separate rule-based from information-integration category learning. It supports "a concurrent load impairs explicit rule learning", and does not compare verbal with non-verbal load. [52] carries that comparison alone.
- [54] Grandchamp et al. is a model of inner speech in healthy adults. It defines the construct and says nothing about aphasia. The sentence reads as if it did. Move the citation to follow "inner speech" only, which it does, and consider adding an aphasia source or dropping "in aphasia".
- [49] Gentner 2016 is about relational language. It sits after "vocabulary" in a list of covariates. Move it to the page 4 sentence on language connecting knowledge across domains.
- [7, 38] for "the more variable source is less informative about the failure". Both support the distinction between novelty and information gain in general terms only.
- [25] has no journal or year.
- [26], [27] are dated after my knowledge ends. Confirm titles and numbers.
- [43] and [42] are used correctly. [41] is used correctly (Penn et al. argue against a language-only account).

**Terms used before or without definition**

- "Belief system" and "compositional system" appear in the page 1 box. The first is described there, the second only on page 2.
- "Probation" (page 6, O2, proposed W4 wording) is never defined. Page 3 has the content ("adopts provisionally and withdraws…"). Add "a period we call probation" there. Page 3 has room.
- "Compile" in Figure 1, step 4, is never used in the text.
- "Inner voice" appears in Figure 1 on page 2 and is explained on page 5.
- "Grounding" and "ground" (page 6, O1) are undefined.
- "Typed" (programs, grammar, missions) is used from Figure 1 onward without a gloss. "Typed search" on page 5 is a different sense of the same word. A reader may link them wrongly. Consider "directed search" for the behavioural pattern.
- "TIAGo" (O6) and "Fundesalud" (O7) appear only in objective headings. "A second platform" in O1 is presumably TIAGo.
- "Hidden cases", "assigned cases", "genuine gaps", "unnecessary investigations" are used as measures without saying who labels them. One phrase ("as labelled in advance by the family's authors") would cover all four.

**Formatting**

- Body text, the code listing and the table all measure 11 pt in the reference font (Nimbus Roman, listing in Nimbus Mono at 11 pt). The earlier listing risk is closed.
- Margins measure 17 mm left and right, about 15.3 mm at the top of page 1 and 16 mm elsewhere. Page numbers sit about 5 mm from the bottom edge, which the guide allows for footers.
- Figure 1 text is about 10 pt, and three labels ("original answer condition", "revised model", "fixed grammar") are about 8.7 pt. The guide exempts figures if legible, and they are. The figure holds roughly 90 words of prose, so a strict reader could count it as text below the minimum. Low risk. Setting the standalone class to 11 pt removes it.
- The references run on as one paragraph, which is legible and within the rules.
- The page count is exposed to small edits on pages 6 and 7. I saw an 11-page build during this review.

## 5. Is H2 non-trivial, and are the baselines strong enough?

**It is more than caching, and the proposal says why.** The caching reading predicts identical decisions once the reconstructing copy is given its time back. H2 predicts something further and directional: when reconstruction errs, it errs toward what the candidate can most easily confirm. The design isolates this in three ways. Verification time is equalised after reconstruction. Drift is read before either copy acts. The candidate is varied with the failure held fixed, so one can ask whether the first inspection follows the candidate or the failure. Control cases where checking a premise is decisive stop a blanket "never check premises" policy from scoring well. The proposal also states the outcome that would reduce H2 to caching and says O2 survives it. This is a sound falsifiable design.

**Four things keep it from being airtight.**

1. What the reconstructing copy loses is ambiguous (W1). This is the largest risk, because one reading makes H2 trivially false and the other makes the baseline unfair.
2. There is no candidate-blind reconstruction (W2). Without it a positive result cannot say whether storage or order matters.
3. The effect size depends on how well the reconstructing copy is built, and the consortium builds both. A reviewer will suspect a weak comparison copy. State who tunes it. The cleanest answer is that the team outside UEx (UHH, or the independent researchers who design the families) tunes the reconstructing copy on separate families until it no longer improves, before the test families are opened. One sentence on page 6, if the owner can find the line.
4. For a language-model proposer the result is partly expected, since self-verification by such models is known to be weak (W6). The replication with the learner that ranks programs without language is therefore the result that carries the general claim. The proposal treats it as an extension ("Testing generality"). It should be presented as the second half of the test of H2, at no cost in length.

**Baselines.** The set is good for stage 1: the reconstructing copy with identical state, the robot that calls the same model directly under equal permissions and budgets, the proposer without language, the disconnect and reconnect manipulation, and the editable schedule for O7. Giving the comparison robot goal memory, outcome checking and informative action selection, with the PILLAR line and goal-oriented experimental design cited, protects against the charge of a weak comparison. Two baselines are missing. One is the candidate-blind copy of W2. The other is a plain model-selection scorer that ranks candidates by predictive accuracy on the originally failed variable over the recorded history, with no inspection choice. If that scorer matches the retaining copy, the contribution of H2 lies in choosing evidence and not in judging it, which is what test 3 is trying to separate. It can be named inside test 3 in a clause.

## 6. The two sentences added at 19:29

**Page 4, "H1 and H2 are two sides of one question…".** It closes most of the "two projects" risk, and it has three flaws.

- What the sentence unifies is H1 with the *premise* of H2 (a learner can recognise a useful answer before it can construct one). H2 itself says more, namely that keeping the question fixed beats rebuilding it. "Two sides of one question" therefore overstates, and a careful reader will notice that the shared question is P1 and not H2.
- "Only in the robot can construction be switched off while recognition is kept" sits one page before the adult study, whose verbal interference is an attempt to do the same thing in people. The true contrast is that the robot allows it completely and reversibly.
- The paragraph is headed "How the hypotheses could come apart" and now opens by saying they are one.

Proposed replacement for the two new sentences, same length:

> H1 and H2 rest on one premise, that a learner can recognise a useful answer before it can construct one. The same task tests that premise in apes, children, adults and the robot. In the robot alone we can remove construction completely and restore it, with recognition left in place.

And retitle the paragraph "How the hypotheses are linked and how they could come apart", or simply "One premise, two hypotheses".

What stays open after this sentence is the practical question an evaluator asks of any mixed consortium: what does the robot work lose if the three studies are removed? The answer is already on page 5 (the children's cues for when to ask, and the closing sentence on when to call composition), and O2 is deliberately independent of O3 to O5. That is enough for stage 1. I would not add more.

**Page 9, "Care is the first proving ground, but the technology is general…".** It broadens 2.2 enough. The template asks for one global problem and the form scores the building block's potential for *that* problem, so the gain is modest and a longer list would dilute the care argument. Two remarks. "Warehouses, farms or factories" is asserted with nothing behind it, while the inspection example that follows is concrete, so the general sentence should lead into the example and stay short. "Proving ground" is a metaphor label and "but the technology is general" is close to the aphorism style the owner avoids. Proposed, slightly shorter:

> The technology is not specific to care. A robot that works for years in a warehouse, on a farm or in a factory will meet distinctions its designers did not foresee, and it would need the same separation between what it can establish and what a person must authorise. Industrial inspection gives an example.

followed by "When replacing a fixture…". This also removes the repeated "the same distinction" sentence and saves about one line on page 9.

Neither sentence changes the scores. The page 4 sentence removes one remark an evaluator would otherwise write under Excellence.

## 7. Summary

- Excellence 4.5 (4.0 to 4.5). Impact 4.5 (4.0 to 4.5). Weighted 4.5.
- All template bullets are answered. Three are partial: the ambition argument inside 1.2, the contribution of the breakthrough to the technology, and the relevance of each objective to the proof of concept.
- The O3 to O5 criteria are now specific. They need "H1 predicts" in place of "must", margins preregistered before the data they are applied to, and a corrected control in O5.
- Top five: W1 (what the reconstructing copy loses), W2 (candidate-blind control), W3 (O3 to O5 wording and the O5 control), W4 (O2 zero false rules against test 3), W5 (fixed grammar and the "parameter type" sentence).
- Pages 1, 2, 4, 5, 8 and 9 have six to eight free lines each. Only pages 6 and 7 need a cut for every addition.
