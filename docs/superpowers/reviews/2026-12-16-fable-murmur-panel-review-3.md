# MURMUR Part B stage 1: third panel review against the official form (2026-12-16, 11:16 build)

Read for this review: `part-b-src.md` and the rendered `part-b-stage1.pdf` (11:16 build, 10 pages, page 10 full to the last line), `figure1.tex` and the figure as printed on page 2, `build.py`, the evaluation form and the template, my second panel review and the path-to-5 report of 12-14, and the external evaluation `MURMUR_Pathfinder_Evaluation.md`. This review reports what is new or still open.

One thing to know first. While counting lines I ran `build.py` once by mistake at 11:19. The source was untouched, the regenerated `part-b-stage1.md` and `part-b-stage1.pdf` have the same byte sizes as before and the PDF still has 10 pages, so the content is the 11:16 build with a new timestamp. No other file was edited. Only this file was written.

Checked today by tool: the page count, the fonts (all Type 1, no Type 3), the font sizes by word height, the printed markers, the phrase counts, the semicolons, the character lengths of every cut and insertion proposed in section 4, and the power of the stated tests by normal approximation. Everything said about the content of cited papers, about source figures, about what Fundesalud is and runs, about El Cuartillo, and about where the stage-1 cut falls is from memory and unverified.

## 1. Scores

The form asks for one score for Excellence and one for Impact. The aspect readings below say how each aspect pulls its criterion.

The PDF prints 19 editorial markers (17 in the body, 2 in the references), the same number as on 12-14. It also prints four letter placeholders, [k], [n], [t] and [x], and one bracketed pair of alternatives, "[stayed unexplained / became unnamed clusters without affordances]". Three of the letters and the alternative sit in the one sentence that is offered as evidence that the loop runs.

### Excellence: 4 as written (range 3.5 to 4.5), 4.5 as filled (range 4 to 5)

**Vision.** 4.5 to 5 as written and as filled. Strengths an evaluator would write: the vision is concrete and well defined, the three things a care robot cannot learn today are understood by a non-specialist, the brief box now opens with what the robots do and maps each claim to objectives, the solutions have a horizon in years, and the limits on change are part of the vision. Shortcomings: the first example is set in a residence (resident, corridor, physiotherapist) while the solutions and Section 2.1 speak of private homes, and the text never says how the two relate. The brief box states the hypothesis as a fact ("Questions are formed without words"). Both are minor. This aspect no longer holds the criterion down.

**Science-towards-technology breakthrough.** 4 as written, 4.5 as filled, 5 only with a result on a cause new in kind. Strengths: the novelty claim is now one sentence with four parts that a reader can check against each cited system. The limit is stated as true by construction and the risk as a question of search. Seven rivals each have the study that separates them. Feasibility now separates what exists, what is under development and what is new, and names the main technical uncertainty. The difference between a well-formed program and a meaningful type is stated with a criterion. Shortcomings an evaluator would write: "The evidence offered for the loop consists of placeholders, and by the proposal's own statement it concerns new kinds in an existing schema and not the step beyond the closure on which the breakthrough rests." "All measurements are from simulation." "The plan covers four populations, three robots, an ethics layer and a validation with care staff, and the recruitment of the rarest cohort is not located." "No technical fall-back is given if candidates new in kind cannot be found in the time available." The first is the sentence that separates 4.5 from 5 and no edit removes it. The last is new and text removes it (change B below).

**Objectives.** 4 to 4.5 as written, 4.5 to 5 as filled and agreed. Strengths: every objective has a partner, a month, one primary criterion and a number. The scientific objectives are attained when the preregistered test is run. O2 has a denominator, an independent baseline and a bound on false acceptance. O6 has a sample and a comparison. The weeks of O1, O2 and O7 now fit inside each other. Shortcomings: O7 does not say who lives in the apartment for 12 weeks, where its causes new in kind come from, which robot is used, or what the session at El Cuartillo is. O7 names two different baselines. The equivalence bound of O5 cannot be met with the stated sample. O2 does not include the transfer test that 1.2 now makes the definition of a meaningful type. These are specific and fixable in text (change A).

### Impact: 4 as written (range 3.5 to 4.5), 4.5 as filled (range 4.5 to 5)

**Long-term global problem.** 4.5 to 5 as written and as filled. Strengths: the problem is now global in its first sentence, the sentence on what happens when care is missing answers "critical", the 20 million against 536 contrast and the two regulations answer "pressing". Shortcomings: two markers are printed, and the 80 % share is, as I recall it, a World Health Organization figure for people aged 60 and over, attached here to people aged 65 and over and to the United Nations source (unverified).

**Potential to provide building blocks.** 4 as written, 4.5 to 5 as filled. Strengths: the causal chain from new notions to carers' time is stated, the effect is a co-primary criterion judged by care staff, first users in public and private care are named with a platform supplier, B4 no longer claims compliance, and the section says what the project does not solve. Shortcomings an evaluator would write: "The share of care time addressed is a placeholder." "The assessment body is not named and the written opinion is not an objective." "The problem is located in private homes while the named users and the validation site are institutions." "The claim that the layer runs on three robots is not supported by the plan." The third and fourth are new and text removes them (change C).

### Overall

As written: Excellence 4, Impact 4, weighted 4.0. It passes both thresholds on my reading. The risk of a 3.5 has moved from Impact to Excellence, because the placeholder sentence in Feasibility is now the most visible unfinished item in the document. It does not pass the stage-1 cut, which I still place near 4.5 (unverified, from the form's rule of two and a half times the budget).

As filled, with the partners confirmed: Excellence 4.5, Impact 4.5 to 5, weighted 4.5 to 4.7. This is at the cut or slightly above it, with better odds than on 12-14, because three of the five aspects can now be read as a 5. With a result on one cause new in kind and a care partner inside the consortium, Excellence 4.5 to 5 and Impact 5.

## 2. Status of earlier findings, one line each

### Second panel review (12-14)

- "New in kind" with two meanings: partly. The box defines it, but "Its limit" still lists attribute types and states defined by negation or goal as outside the closure, while the box says "here a relation between relations".
- Baseline (g) in O7: resolved in the primary criterion, reopened by "with and without the engine" in the co-primary.
- Engine computer and model sizes: partly. One model size remains (26 billion). Where the 276 of 279 and the 0.9 s were measured is still asserted as "on the robot's separate computer" and is unverified. The owner set the larger-model question aside.
- "On the robot or on a device in the home": resolved.
- Active Inference used before it is explained: open, minor.
- "Affordances" never glossed: open.
- Names for the mechanism: partly. "Connection" 9 times, "loop" 6, "interface" once (B2).
- "Core" in several senses: open, 10 occurrences.
- "Two kinds of mind" and "Four kinds of mind" beside a box that defines "kind": open.
- "(e) Reflection, for P5." with no design: open.
- Auditory verbal hallucinations clause: open, flagged for the third time.
- B5 "the falling cost of each": resolved.
- Unused references in `build.py`: open, not printed.
- Markers in references 10 and on Thompson's pages: open, printed.
- "Called only where the belief system cannot explain or plan": partly, three occurrences.
- "Without the engine" and variants: open (section 3.4).
- The four links stated five times: open. Brief box, thesis, figure caption, step list, Feasibility.
- "Designers" and variants: open, seven.
- Weeks of O1, O2 and O7: resolved.
- Strokes times 30 % from an ischaemic-only source: open (unverified).
- "Expands with difficulty" resting on Grandchamp: open, for UGA.
- Semicolons in the risk list and in O1 and O2: open. None joins two full sentences.
- Box and "new in kind" (3.1): resolved, with three leftovers listed in 3.2 below.
- Font size of the boxes (3.2): resolved, both boxes measure 11 pt. The listing is still smaller and the figure labels are about 5 to 6.5 pt at printed size.
- TRL wording (3.3): resolved, with a new doubt from El Cuartillo.
- O2 denominator and false acceptance, O1 test of "grounded", O3 conjunction, O4 control and late-access number, O5 within-participant, O6 sample and comparison: resolved.
- "Which no rival makes", "a position close to R1": resolved.
- "Shown on two different robots": worse. Now "runs on three different robots".
- "Measures the effect directly" of a secondary: resolved, it is co-primary.
- Figure label "low risk, shown in part": open until the what-question numbers exist.
- Doctoral networks: partly. Shorter, marker still printed, and now a non sequitur.
- Worked example read as a combined cause (3.7): resolved by the transfer sentence.
- Relational matching in untrained animals (3.8): resolved.
- Change A (objectives as tests): resolved. Change B (markers, names, box size): partly. Change C (defence of "new in kind"): resolved.

### Path-to-5 report (12-14)

- V1 horizon, V2 privacy bullet, aphasia bullet: resolved.
- Loop result on a planted cause new in kind: open. The what-question sentence is a lesser result and is itself unmeasured.
- One real-robot fact: open, printed marker.
- Grounding count to anchor O1: open. The what-question numbers would serve.
- Cohorts located, one clause per study: open.
- Preprint cited for the feasibility numbers: open, two printed markers.
- Sentence on ambition and on the link to the vision (B2): open. The word "ambition" does not occur in the text, and the template asks for the argument.
- General-purpose code and the Stretch clauses: resolved, cut.
- OB1 to OB6 (attainability, months, O6, aphasia criterion, O7 baseline, bounds as numbers): resolved, with the O5 bound a new problem.
- P1 global, P2 year, P3 critical: resolved. P4 a recent source beside Phillips 1993: partly, de Graaf 2017.
- I1 organisations: partly. Users and supplier named, none confirmed, assessment body unnamed, care-time figure a placeholder.
- I2 second robot: worse, as above.
- I3 a number for B2: open, and the replay it would have come from is gone from the text.

### External evaluation (3.5 and 3.5 as written)

- Priority 1, evidence that a type absent from the architecture is acquired: open.
- Priority 2, four-part novelty: resolved.
- Priority 3, exists, under development, new, main uncertainty: resolved, with one contradiction (3.1 below).
- Priority 4, causal chain and committed provider: chain resolved, commitment partly.
- Priority 5, markers: open, 19 printed plus the letter placeholders.
- Syntax against meaning: resolved in 1.2, not carried into O2.
- Regulatory wording: resolved.
- Agriculture dilutes: resolved.
- Breadth of the programme against 48 months: open.
- Deliverability of the proof of concept if the technical bet fails: open, and addressed by change B.

On the external scores. I read the document half a point to a point higher on both criteria, mainly because the objectives and the positioning were rewritten after that evaluation. Its central judgement stands: the step beyond the closure is not shown.

## 3. New problems introduced by the recent edits

### 3.1 Feasibility gives the same thing three statuses, and "the four links already close" contradicts the definition of the fourth link

Feasibility says "gap questions and concept cards are under development". Typed self-coding says "CORTEX already creates kinds in this way from vision-language proposals". Feasibility then says "The four links already close for what-questions". A reader meets under development, already, and already closed, for one mechanism within two pages.

The thesis and the brief box define the fourth link as compiling "into the parallel system as new types". The what-question result writes back a kind, and the paragraph says so two lines later ("These kinds are new content in an existing schema"). So by the proposal's own terms the fourth link has not closed. The sentence also lists no test by acting, which is the third link. An expert will quote the two sentences side by side. The claim that survives is smaller and still useful: the loop runs end to end for what-questions, where what is written back is a kind.

The sentence prints both alternatives of an unmeasured contrast in one bracket. As submitted this reads as a result the authors have not yet decided.

### 3.2 Terms

The worked example still says "The gap has focus *lunch routine of resident 3*, kind *why*", after step 1 and the figure were changed to "form".

The brief box's point order is "the robot, great apes, children and adults". Everywhere else the order is apes, children, adults, robot.

The labels Scientific and Empirical overlap. The Empirical point is the test of the Scientific one, and both list O3 to O5.

"Grammar of change" (B4, twice) and "physical AI" (B4, once) are new terms used nowhere else. B3 says the same thing as "fixes the form of every change in advance".

"On both robots" in comparison (g) was written when there were two robots. There are now three.

"*Outcomes.* Each is a finding about great apes." The pronoun has no noun to point at. "Each outcome is a finding about great apes" costs one word.

"Partners, risks and contribution." The partner list and the contribution are gone, and the paragraph now holds only risks under a heading that promises three things.

The competing-hypotheses list opens with "Each rival predicts a different pattern", and R4 and R5 state no pattern, only their control.

### 3.3 Coherence between the problem, the users and the validation

Section 2.1 places the need in "millions of private homes, each different from the next", and the horizon sentence says "homes served by a care provider". The named first users are an agency for health-care research and a cluster of private providers, the staff judges come from care facilities, and the closing session is in a residence with 320 places. The vision's own example is a residence. Nothing connects the two settings. One sentence does it, and it turns the mismatch into a route: a residence has many residents with different routines under one roof and staff present to confirm what the robot learns.

"In the facilities of Fundesalud" and "Fundesalud care staff". As I recall, Fundesalud is the regional government's foundation for health research and training and does not itself run care facilities or employ care staff. Those belong to the regional health and dependency services, and El Cuartillo to the latter (all from memory, unverified). If so, a Spanish evaluator will see two factual slips in the sentences that carry the Impact case. Wording that is true in either case: "care staff of the public residences Fundesalud works with".

Fundesalud is called "a partner" in 2.2 and is named as responsible in O7, while the source header lists it as "to be confirmed".

The fact that both care organisations have been partners of UEx in earlier European projects was reported as applied. It is only in the header comment, which is not printed. It is the cheapest credibility in the section and it is missing from the page.

### 3.4 Repetition

"New in kind" now occurs 21 times, against 16 on 12-14. Most are needed. The phrase and its negation appear three times in the last four lines of Feasibility.

The brief box says "use them without language" in its first sentence and "run without the language model" in its third. Across the text the idea that compiled notions run without the engine occurs about 19 times in five wordings (without the engine 5, without language 5, engine calls 4, switched off 3, without the code 1, without the language model 1).

"An apartment the robot was not designed for" occurs in O7, in 2.2 and, as "instrumented apartment", in the last paragraph, and "laboratory apartment" in 1.1 and 1.3.

"In the time a robot has" occurs twice within ten lines of each other in "Its limit" and Feasibility.

### 3.5 Numbers

O5. I suggested the bound d = 0.2 on 12-14 without checking it, and it does not hold. A within-participant equivalence test at 80 % power with 120 adults can exclude only effects larger than about d = 0.27. A bound of 0.2 needs about 215 participants, and with 120 its power is about 0.4. Write d = 0.3, or raise the sample. The primary test (d = 0.4 within participants, 120 adults) has power above 0.95, so the sample is driven by the equivalence test and the text should say so.

O3. The criterion is a conjunction of two tests and the stated power is for one. Minor, for UStA.

O6. Forty users against a comparison condition is 20 per condition if the design is between users. Eighty per cent of 20 has an interval of about plus or minus 18 points. Say whether each user sees both conditions.

O6 and O2 in time. O6 asks users at month 40 what the robot learned, on ULE's robot. The first additions new in kind are due at month 36 on UEx's robot. The port to a second platform has four months and no objective.

O7 at month 48 ends with the project and leaves no margin.

2.1. The 80 % share as noted in section 1. "320 places" carries a printed marker.

2.2 "Beyond care". The farm-labour figure is followed by a sentence on two doctoral networks, one of them on human-robot interaction, which does not follow from it.

### 3.6 Overclaims an expert would attack

"It runs on three different robots, those of UEx and UHH and a commercial PAL TIAGo at ULE." By 1.2 and 1.3 the full loop runs on UEx's robot, UHH's table-top robot does the what-question stage and baseline (g), and ULE's robot hosts governed growth. "Runs on three" is not what the plan delivers.

"The four links already close for what-questions" (3.1).

Brief box: "*Scientific.* Questions are formed without words, and a public code is needed only for answers that need a relation between relations." This is H1 written as a finding under the words "What is new". "We test whether" removes it.

"Nor has such a system been tested against apes, children and adults on one task." The sentence before says no such system exists, so this one adds nothing and leaves one word alone on a line.

B4 says the project "obtains a written opinion" from an assessment body that is not named, and the last paragraph lists the opinion among the results. No objective in 1.3 owns it. A result that depends on an unnamed third party and has no objective will be read as a wish.

The closing session at El Cuartillo. If it is a presentation to staff, it measures nothing and should be called that. If the robot operates in a residence with 320 residents, it is a relevant environment, above the readiness level 1.3 claims, with residents who cannot all consent. The text must say which.

### 3.7 O7 is underspecified where it carries the Impact case

O7 runs for 12 weeks in an instrumented apartment. It does not say who lives there. An alert is warranted or not about a person with a routine, an addition about a person must be confirmed by that person, and a cause new in kind needs a household in which routines have exceptions. With an empty apartment none of the three criteria can be scored. With planted causes, the team that built the robot plants what the robot must find. The design that answers both is routines written by care staff and unknown to the team, followed by volunteers. That is a proposal for the owner and Fundesalud to agree, and I have used it in the wording of change A.

The co-primary criterion compares "with and without the engine" and the primary and secondary compare against baseline (g). Baseline (g) is the same software with a structure learner, so these are two baselines.

"Staff hours of setup, against baseline (g)" is not defined. Baseline (g) is not set up by hand either. The comparison that supports "it removes the configuration of each robot by hand" (B1) is the hours staff need to configure the baseline to the same behaviour.

The staff who judge the alerts should not know which robot produced them. The text does not say so.

### 3.8 The new definition of a meaningful type is not in O2

1.2 now says "A new type counts as meaningful when it improves prediction on held-out episodes and transfers to an instance it was not built from". O2 counts a cause as acquired when it survives four weeks of probation and runs without engine calls. Transfer is not in the criterion. Four words repair it (change A).

The same sentence in 1.2 ends "checked first by simulated play-outs in belief space and in a simulation of the robot's body and the known geometry". The simulation of the body checks motion programs for safety, and here it is attached to the test of meaning. Two sentences would keep them apart.

### 3.9 No technical risk has a fall-back

The risk list has five items, four on the studies of living minds and one on grounding. Feasibility names the main technical uncertainty, that candidates new in kind may not be found and tested in the time a robot has, and the list gives it no fall-back. The fall-back exists in the design and is strong: H1 itself says answers can come from other people, so a person's answer enters the same loop as a candidate, and testing, compiling and probation are still shown. The limit of search is then the measured result of comparisons (b) and (g). The external evaluator asked for exactly this.

### 3.10 House style

"Honest" and "arms" do not occur. No dash is used as punctuation.

Semicolons in the printed body: one in the brief box, "(H1; O3 to O5)", new, four in the risk list, one each in the secondary lines of O1 and O2, and one inside a printed marker. None joins two full sentences. The brief-box one can be "(H1, tested in O3 to O5)".

Aphoristic sentences still present: "The robot invents a skill in words and perfects it without them." "MURMUR supplies that block." "The connection is built and can be taken apart." "What is new is a division of labour. Asking needs no words, but answering with a relation over relations needs the code." "Why- and how-questions then build relations and procedures, without end." "a serial machine on a parallel substrate". None is new. The brief box's "Robots today either keep the model they were given or let a language model reason for them" is balanced but carries content, and I would keep it.

Colons of the aphoristic type still present: "closed under its own types: whatever it learns", "It also learns without language: skills become faster", "not the objects used: a relation between relations", "measures the effect directly: in an apartment", "or reflective: a mature engine", "counterparts in UGA's model of inner speech: its tag". None is new. The colon in "does all four of the following:" introduces a list and is fine.

## 4. The three most valuable remaining changes, each with its cut

Lengths are character counts from the source at about 110 characters to a printed line. The build decides.

### A. Make O7 scorable and carry the transfer test into O2 (Objectives to 4.5 or 5, and the Impact measure made credible)

Replace the text of O7 after its heading (565 characters) with:

> For 12 weeks, in an instrumented apartment the robot was not designed for, volunteers follow routines written by care staff of El Cuartillo, a public residence with 320 places in Cáceres, with exceptions the team does not know. Primary criterion: at least 5 additions new in kind accepted in the first 8 weeks and completing probation, each explained on request, where the same robot running baseline (g) acquires fewer. Co-primary: the share of the robot's alerts and reminders that care staff judge warranted, without knowing which robot produced them, against baseline (g). Secondary: the hours staff need to configure baseline (g) by hand to the same behaviour. The results are presented to the staff of El Cuartillo.

(About 715 characters, 1.4 lines longer.) The volunteers and the routines written by staff are my proposal and need the agreement of the owner and of Fundesalud.

In O2 replace "each surviving 4 weeks of probation and running without engine calls" with "each surviving 4 weeks of probation, recognised on a second instance and running without engine calls". (About 0.3 lines.)

In O5 replace "within an equivalence bound of d = 0.2" with "within an equivalence bound of d = 0.3". (No cost.)

Cuts that pay, about 1.9 lines: delete "Nor has such a system been tested against apes, children and adults on one task." at the end of the state of the art (80 characters, and it frees the line that holds the single word "task."). Delete "Exploratory: people who report little inner speech {nedergaard2024}." in the adults' study (68 characters, and reference 39 leaves the list). Replace "(e) Reflection, for P5." with nothing and add to (d) ", and, for P5, the share posed without a surprise", renumbering (f) and (g) or leaving the letters as they are.

### B. One status for the what-question loop, and a technical fall-back (Breakthrough: removes two sentences an evaluator would write)

In Feasibility replace "The belief system, concept agents, memories and language agent exist, and gap questions and concept cards are under development." with:

> The belief system, concept agents, memories and language agent exist. Concept cards written from vision-language proposals already create kinds, and typed gap questions are under development.

Replace "The four links already close for what-questions." with:

> For what-questions the loop already runs from gap to compiled kind.

Replace "a concept card was written and a new concept agent ran it, and the residual was explained in a median of [t] minutes" with "a concept card was written, a new concept agent tested it by acting, and the residual was explained in a median of [t] minutes". Print one of the two alternatives in the bracket, or neither, never both.

Replace the heading and opening "**Partners, risks and contribution.** Risks and fall-backs: grounding slower than planned" with:

> **Risks and fall-backs.** Candidates new in kind not found in the time the robot has (a person's answer enters the same loop as a candidate, so testing, compiling and probation are still shown, and comparisons (b) and (g) report the limit of search as a result); grounding slower than planned

(Net about 2.2 lines longer with the Feasibility edits.)

Cut that pays, 2.3 lines: delete in "What the robot experiments give the science" the sentence "Two parts of the robot have counterparts in UGA's model of inner speech: its tag for self-produced sentences corresponds to the attribution of agency, which in UGA's account fails in auditory verbal hallucinations, and re-entry to dialogality." (243 characters.) It has been proposed as a cut in each of the last two reviews, it needs UGA's approval, and it carries one of the remaining aphoristic colons.

### C. Join homes and residences, print the track record, and state what each robot does (Building blocks: removes three attackable sentences)

Replace the last sentence of 2.2 (211 characters) with:

> The route to private homes passes through residences, where many residents with different routines share one robot and staff are present to confirm what it learns. The next step is an EIC Transition project, led by UEx, with Fundesalud and the Cluster Sanitario de Extremadura, partners of UEx in earlier European projects, as first users in public and private residences, and PAL Robotics as platform supplier.

(About 410 characters, 1.8 lines longer. The marker goes when each has agreed.)

In "What the technology changes" replace "In the facilities of Fundesalud, the regional agency for health-care research and a partner, [x] % of care staff hours go to" with "In the public residences Fundesalud works with, [x] % of care staff hours go to". (Saves about 0.2 lines. Verify what Fundesalud is and runs before printing either wording.)

In "Existing technologies" replace "and it runs on three different robots, those of UEx and UHH and a commercial PAL TIAGo at ULE." with:

> The full loop runs on UEx's robot, grounding with a learned core on UHH's, and governed growth on a commercial PAL TIAGo at ULE.

(About 0.3 lines longer.) In comparison (g) replace "on both robots" with "on the robots of UEx and UHH".

In the brief box replace "*Scientific* (H1; O3 to O5). Questions are formed without words, and a public code is needed" with "*Scientific* (H1, tested in O3 to O5). We test whether questions are formed without words and a public code is needed", and reorder the last point to "great apes, children, adults and the robot". (About 0.2 lines.)

Cuts that pay, about 2.4 lines: delete in "Beyond care" the sentence "UEx, with UHH, is in the doctoral networks GreenBots, on agricultural robotics, and SWEET, on human-robot interaction [CHECK]." (126 characters and one marker). Replace in "What the studies give outside the robot" the sentence "The great majority of deaf children are born to hearing parents {mitchell2004}, and when such a child gets a language is decided by families and health services." with "When a deaf child of hearing parents gets a language is decided by families and health services." (about 65 characters, and reference 75 leaves the list, about 60 more). Delete "MURMUR supplies that block." (27 characters).

### Smaller repairs at no cost

"kind *why*" to "form *why*" in the worked example. "Each outcome is a finding about great apes." One clause in O6 saying whether each user sees both conditions. The template's argument for ambition is still absent. If one line can be found, append to the four-part sentence: "The ambition is that a robot's repertoire of types stops being fixed at design time."

## 5. What only evidence or partners can fix, in order of value

1. One cause new in kind acquired in simulation: pointed at, filled, tested by acting, compiled as a metaconcept, recognised on a second instance with no engine call, and not acquired by the same software without the engine in the same time. This is the only item that can move Excellence from 4.5 to 5, and the external evaluation and both of my earlier reports name it first.
2. The what-question numbers [k], [n], [t] and the no-engine contrast, measured. Until then the sentence costs more than it gives, and as printed it is the most likely source of a 3.5 on Excellence. If it cannot be measured before submission, cut the sentence.
3. Fundesalud confirmed as a partner, with a letter, its figure [x] for care time, its agreement to the design of O7, and a correct description of what it is and which staff judge.
4. MPI, UHH and ULE confirmed, each with its paragraph approved and its cohort or platform located. The 40 children with late access to a sign language need a named source of recruitment. Each confirmation removes a printed marker at no cost in space.
5. One measured fact from the real robot and the preprint citation for the feasibility numbers. Two markers and one note go.
6. The assessment body named, with what it has agreed, and the written opinion owned by an objective (a secondary of O6 would do). Otherwise soften "obtains a written opinion" to "seeks".
7. PAL Robotics and the Cluster Sanitario de Extremadura confirmed in writing for the Transition sentence.
8. Where the 276 of 279 and the 0.9 s were measured. If it was not the robot's own engine computer, the sentence must name the hardware used.
9. Source checks: the 80 % share and its age band, the 69 % at home, the 536 care robots, the farm-labour fifth, the stroke and aphasia figures, the 320 places, references 10 and Thompson's pages.
10. UStA on the effect size d = 0.8 with 15 apes and on sites, and UGA on the O5 bound and on "expands with difficulty".

## Not verified

Where the stage-1 cut falls. What Fundesalud is, whether it runs facilities or employs care staff, and what El Cuartillo is and who runs it. The age band and source of the 80 % share. The content of every cited paper and every source figure. Where the language-agent measurements were made. Whether any partner has moved since 12-14. The power figures are my normal-approximation calculations and not a run of a power program. The line counts are character counts and not a build. The design I wrote into O7 (volunteers, routines written by staff, judges who do not know the robot) is a proposal and has been agreed by no one.
