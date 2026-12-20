# MURMUR Part B stage 1: what a 5 needs, aspect by aspect (2026-12-14, 20:32 build)

Read for this report: `part-b-src.md` and `part-b-stage1.pdf` (20:32 build, 10 pages, 17 printed markers in the body and 3 in the references), the evaluation form `ef_he-eic-pathfinder-open-short_en.pdf`, the template `af_he-eic-pathfinder-open-short_en.pdf`, and my second panel review. Only this file was written.

Checked by tool today: the form's scoring text, the template's guidance for each section, the annex rule on letters, the page and marker counts. Everything about the content of cited papers, source figures, organisations suggested by name, typical scoring behaviour of panels and where the cut falls is from memory and is marked unverified where it appears.

## 0. What the form says about a 5, and two consequences

The form gives no description of a 5 per aspect. It gives one scale for each criterion:

> "4 — Very Good. The proposal addresses the criterion very well, but a small number of shortcomings are present."
> "5 — Excellent. The proposal successfully addresses all relevant aspects of the criterion. Any shortcomings are minor."

and one instruction that governs everything below:

> "Applications must be evaluated as they were submitted, NOT on their potential if certain changes were made. ... Shortcomings should be reflected in lower score."

First consequence. The form asks for one score for Excellence and one for Impact, not five. The aspects are "taken into account". A 5 on Excellence therefore needs all three aspects to be free of any shortcoming an evaluator would call more than minor. One aspect at 4.5 with a named, non-minor shortcoming holds the criterion at 4.5. The aspect scores below are my reading of how each aspect would pull the criterion.

Second consequence. The difference between 4.5 and 5 is whether the evaluator, writing the comment box, finds a shortcoming that needs a full sentence. Text can remove shortcomings of definition, consistency and coverage. Text cannot remove "feasibility is supported only by simulation" or "the user is not identified". Those need evidence or organisations.

The template adds what each section must contain. I quote it under each aspect, because "all relevant aspects" will be read against these lines.

## 1. Excellence, aspect 1: vision

### 1.1 What the form demands

Form: "How convincing and well-defined are the vision of radically new technology and the potential solutions it would enable in the long term?"
Template: "Present your vision of a future or emerging technology. Describe the importance of this technology. List any potential solutions you envision this technology to enable in a long run."

Three things are scored: the vision is well defined, it is convincing, and the long-term solutions are listed and believable.

### 1.2 Current score

4.5 with placeholders filled. This is the strongest aspect of Excellence.

### 1.3 Gaps to 5, in order of effect

1. **No horizon.** "In the long term" is in the heading of the form, and the text never says when or in what order the solutions arrive. This is the one remaining shortcoming an evaluator can state in a sentence. Text fixes it.
2. **A contradiction a careful reader finds.** The privacy bullet says the models run "on the robot or on a device in the home". Section 1.2 and Section 2.2 say the engine has its own computer on the robot. Text fixes it.
3. **One solution with weak support.** The last bullet (models and measures of inner speech for aphasia) is a scientific by-product, not a solution the technology enables. Its content is already in 2.2, "What the studies give outside the robot". Text fixes it, and the cut pays for gap 1.
4. **"Convincing" leans on 1.2.** A vision of robots that add notions to their own model is convincing only as far as the reader believes the loop has run once. This is the feasibility gap of aspect 2 seen from here. Evidence fixes it, see 2.3.

### 1.4 Text fixes with wording and cuts

**V1. Horizon.** Insert as the first line under "Potential solutions in the long term.", before the bullets:

> The project shows the technology in a laboratory apartment. We expect it in homes served by a care provider within about ten years of the project's end, and later in any machine that works in a place its designers never saw.

(About 2 lines. The "ten years" is an estimate for the owner to set.)

Cut that pays: delete the fifth bullet, "*Models and measures of inner speech and questioning* that can inform the study of conditions in which they are lost or disordered, such as aphasia." (About 1.5 lines plus the list spacing.)

**V2. Contradiction.** Replace in the fourth bullet

> The language and vision-language models run on the robot or on a device in the home, and are called only when the robot cannot explain or plan on its own, so what the robot learns about a person never has to leave the home.

with

> The language and vision-language models run on the robot, and only when it cannot explain or plan on its own, so what it learns about a person never has to leave the home.

(Saves about a third of a line, which with the cut above covers V1.)

### 1.5 Can it reach 5?

Yes. With V1 and V2 this aspect has no shortcoming I can name beyond its dependence on 1.2. Of the three Excellence aspects it is the one most likely to be read as a 5 by every evaluator.

## 2. Excellence, aspect 2: science-towards-technology breakthrough

### 2.1 What the form demands

Form: "How novel and ambitious is the proposed science-towards-technology breakthrough with respect to the state-of-the-art and how feasible is it?"
Template: "Briefly describe in concrete terms the science-towards-technology breakthrough of the project and explain why it is feasible. Describe the state-of-the-art and how your project goes beyond it. Provide an argument about the extent to which the proposed work is ambitious. ... Describe the contribution of the science-towards-technology breakthrough to the realization of the envisioned technology."

Four things are scored: novelty against the state of the art, ambition (with an argument), feasibility (with an explanation), and the link from the breakthrough to the envisioned technology.

### 2.2 Current score

4.5 with placeholders filled, range 4 to 4.5. Novelty and positioning are at the level of a 5 now. Feasibility is what holds it.

### 2.3 Gaps to 5, in order of effect

1. **The loop has never closed on a cause outside the closure (evidence).** The Feasibility paragraph says so itself: "this shows that the pipeline runs, not yet that the engine is needed". No candidate has been tested by acting, compiled, kept on probation and then used without the engine. An evaluator will write "feasibility of the central step is not yet demonstrated", and that sentence is the difference between 4.5 and 5 for the whole Excellence criterion. The result that removes it is small and is in simulation: plant a few causes new in kind in the simulated apartment (the lunch exception is one), run pointing, filling, re-entry, test by acting and compiling, then show a second instance recognised from one failure with zero engine calls, and the same software without the engine failing in the same time. Three planted causes would be enough to write a sentence. One would already change the paragraph. This is the single most valuable thing that can be produced before February, for every aspect of Excellence at once.
2. **Simulation only (evidence).** One fact from the real robot is still a printed marker. Any measured fact from the same software on the real robot serves (a tour through a door, a room estimated, an object recalled after restart). It need not concern the loop.
3. **No grounding result (evidence).** O1 promises 80 % of 150 words in 4 weeks and the only anchor is a printed TODO. A count from the simulated apartment (words named by the vision-language model, tested, and passing the 9 of 10 criterion in a stated number of days) anchors O1 and the figure's label "shown in part".
4. **The cohorts are not located (partners).** The breadth of the plan (15 apes, 150 children of whom 40 with late access to a sign language, 120 adults, 20 people with aphasia, two robots, an ethics layer, an apartment) is the second feasibility doubt. The text cannot argue it away. What answers it is one clause per study saying where the participants are and that the partner has tested such a group there before. The hardest is the late-access group: deaf children aged three to seven with late access to a sign language are rare in countries with newborn screening, and the partner's published work on late exposure was, as I recall, with Turkish Sign Language (unverified). The text must say where the 40 come from. Until MPI, UHH and ULE move from "to approach" and "to be confirmed" to confirmed, the four study paragraphs cannot lose their markers, and with markers printed this aspect is a 4.
5. **No citable source for the feasibility numbers (evidence).** "[CHECK: cite preprint v2]" and "[NOTE: cite preprint v2 for the language agent]" are printed. A posted preprint with the tours, the recall and the language-agent results turns five sentences of assertion into cited results. A short second preprint or technical report on the loop result of gap 1 would do the same for the central step. Evaluators do follow a link when the claim is the feasibility of the core.
6. **The shared task has never been run by anyone (evidence, optional).** The simulation of the task with three rival learners is planned for month 9. A minimal version before submission (three toy learners, one plot of where their predictions differ) would show the task separates H1 from R1 and R6. A pilot with apes or children before February is not realistic and I would not try. A small adult pilot of the task under articulatory suppression is possible only if UGA already has the protocol and ethics approval for such a design, which is for UGA to say. It would help, and it is not necessary for a 5 if gap 1 is closed.
7. **No explicit argument for ambition, and the link to the vision is implicit (text).** The template asks for both in so many words. One sentence each.
8. **A contested hypothesis.** H1 takes a side in a live debate, and an evaluator from comparative cognition or psycholinguistics may hold the other side. The text handles this well (seven rivals, each with the study that separates it). No fix exists beyond what is there, and it is a reason this aspect may stay at 4.5 with one evaluator whatever is done.

### 2.4 Text fixes with wording and cuts

**B1. The feasibility sentences, once the results exist.** Replace

> and a smaller, 12-billion-parameter model given the robot's predicates included the known cause in 4 of 7 cases, as did a hand-written rule table. The causes lay inside the closure, so this shows that the pipeline runs, not yet that the engine is needed, which is what comparisons (b) and (g) decide. [TODO: one measured grounding result]

with (numbers to be measured)

> and the surprise detector ran end to end. In the simulated apartment the full loop then acquired [k] of [n] planted causes new in kind. Each was tested by acting, compiled as a metaconcept and recognised on a second instance without a call to the engine, and the same software without the engine acquired none in the same time. In [d] days the robot grounded [m] of [M] words by the criterion of O1. On the real robot, [one measured fact] {cortex2026}.

The replaced text is about 3 lines and the new text about 4. The 4 of 7 result concerned causes inside the closure, where a rule table is expected to do as well, so the new result supersedes it. If the owner prefers to keep it, it costs one more line.

Cut that pays the extra line: in "What the robot experiments give the science", delete

> Two parts of the robot have counterparts in UGA's model of inner speech: its tag for self-produced sentences corresponds to the attribution of agency, which in UGA's account fails in auditory verbal hallucinations, and re-entry corresponds to dialogality.

(About 2.3 lines. It also removes a colon of the aphoristic type and a claim that needs UGA's approval.)

**B2. Ambition and contribution to the vision.** Append to the last sentence of "State of the art", after "... and tests it in apes, children and adults.":

> The ambition is that the robot's repertoire of types stops being fixed at design time, which no deployed robot architecture allows, and this is the step the vision of Section 1.1 depends on.

(About 1.6 lines, paid by the remainder of the B1 cut.)

**B3. Cohorts located.** Each replaces a printed marker, so the net cost is under a line each. Wording to be supplied by the partner, in this form:

> Apes: "The study runs at [site or sites], with about [N] chimpanzees, bonobos and orangutans that already work with touch screens."
> Children: "The late-access group is recruited through [schools or services, country], where MPI has tested such children before {ref}."
> Adults: "People with aphasia are recruited through [clinic], with which UGA already works."

Cut that pays (about 3 lines in all): in the adults' study delete "Exploratory: people who report little inner speech {nedergaard2024}, and the sources of self-questions in daily life." In the robot study delete "(e) Reflection, for P5." and renumber, adding to (d) "and, for P5, the share of questions posed without a surprise". The reference to Nedergaard 2024 then leaves the list, which returns a third of a line.

**B4. Less breadth.** In "Typed self-coding" delete

> Code in a general-purpose language is the frontier the project explores, in simulation and in the laboratory only, and it is not part of what a deployed robot may change.

together with "Stretch: code in a general-purpose language, in simulation." in O2. The sentence opens a second research line that no objective needs, and a safety-minded evaluator reads it as a risk. This returns about 2 lines, which pay for the objectives fixes in 3.4.

### 2.5 Can it reach 5?

Only with the loop result of gap 1, the real-robot fact, and all partners confirmed with their cohorts located. With those three, a 5 is a fair reading and I would expect it from some evaluators and 4.5 from others. Without the loop result this aspect stays at 4.5 whatever the text says, because the proposal itself states that the need for the engine has not been shown. This is the aspect most likely to hold Excellence at 4.5.

## 3. Excellence, aspect 3: objectives

### 3.1 What the form demands

Form: "To what extent are the proposed objectives specific and attainable? How relevant are they for achieving an experimental proof of concept or the validation in the lab of the technology to be developed?"
Template: "Describe the objectives of your proposed work. Are they specific and attainable? Explain the relevance of the objectives for achieving an experimental proof of concept or the validation in the lab of the technology to be developed."

Three words are scored: specific, attainable, relevant.

### 3.2 Current score

4.5 with the estimates agreed by the partners. The rewrite as powered tests did what change A of the last review aimed at. Relevance is now well covered by the opening paragraph of 1.3.

### 3.3 Gaps to 5, in order of effect

1. **Attainability is implied and not said (text).** The opening says a null result is also a finding. It does not say the plain thing an evaluator needs for "attainable": that each scientific objective is attained when the preregistered test is run, whatever it finds.
2. **No dates (text).** Specific objectives have a month. Only "by month 9" appears. A month in each parenthesis costs a few characters.
3. **O6 has no sample and no comparison (text, with ULE).** "At least 80 % of non-expert users" of an unstated number, against nothing.
4. **O1 has no anchor (evidence).** Same grounding result as 2.3 gap 3.
5. **The numbers of O3, O4 and O5 are estimates the partners have not agreed (partners).** d = 0.8 in 15 apes is a large effect and needs one clause of justification from UStA, or more trials per ape. The 40 children with late access need a source of recruitment (2.3 gap 4). The equivalence bounds are named and not given as numbers. The aphasia group has a size and no criterion.
6. **O7's comparison is ambiguous (text).** "The same robot without the engine" does not say whether baseline (g) is in it.
7. **Stretch clauses (text).** They add promises without adding to specificity. Cutting them pays for the fixes above.

### 3.4 Text fixes with wording and cuts

**OB1. Attainability.** Replace in the opening of 1.3

> The scientific criteria are tests with stated power and equivalence bounds, so a null result is also a finding.

with

> The scientific criteria are tests with stated power and equivalence bounds, so each objective is attained when its test is run as preregistered, whatever the result.

(Same length within a few characters.)

**OB2. Months.** Add to each parenthesis, for instance "(UEx, UHH, month 18)". A proposal for the owner and partners to correct: O1 month 18, O2 month 36, O3 month 36, O4 month 42, O5 month 30, O6 month 40, O7 month 48. These assume a four-year project, which I have not checked against the Work Programme. Cost about half a line in all, where a parenthesis wraps.

**OB3. O6.** Replace the primary criterion with

> Primary criterion: of about 40 non-expert users,<!-- EST --> at least 80 % correctly state what the robot learned and why from its explanation, against the same robot showing only its audit trail, and correct a planted wrong addition.

(About half a line longer.)

**OB4. O5, aphasia.** Replace "and about 20 people with aphasia" with

> and, in about 20 people with aphasia, learning of causes new in kind against each participant's measured inner speech.

(About half a line longer.)

**OB5. O7.** Replace "compared with the same robot without the engine" with "compared with the same robot running baseline (g)".

**OB6. Equivalence bounds as numbers.** In O4 write "within an equivalence bound of d = 0.5" and in O5 "within an equivalence bound of d = 0.2", both marked EST for the partners. With 40 children in the late-access group, a bound tighter than about d = 0.6 is not supportable at 80 % power by my normal-approximation calculation, so the partner may prefer to state the bound the sample allows.

Cuts that pay (about 2.5 lines against about 2 added): "Stretch: code in a general-purpose language, in simulation." in O2, "Stretch: additions from reflection." in O7, and the sentence of B4 in 1.2.

### 3.5 Can it reach 5?

Yes, and it is the aspect where text and agreed numbers are enough. It needs the partners' agreement on every EST and the grounding anchor for O1. Nothing here depends on a new experiment other than that anchor.

## 4. Impact, aspect 1: long-term global problem

### 4.1 What the form demands

Form: "How significant, pressing, and critical is the global problem whose solution could be facilitated by the envisioned new technology?"
Template: "Explain the global problem (e.g. economic, environmental, societal, etc.) ... Why is this problem significant, pressing, and critical to justify the efforts for its solution and the requested support?"

Four words are scored: global, significant, pressing, critical.

### 4.2 Current score

4.5 with the figures verified.

### 4.3 Gaps to 5, in order of effect

1. **"Global" is argued with European and OECD figures (text).** One sentence on the rest of the world closes it. Most of the world's older people will live in low- and middle-income countries by 2050 (I recall the WHO figure as about 80 % of people aged 60 and over, unverified, and the UN source already cited should carry an equivalent).
2. **"Critical" is not argued (text).** The text shows the gap is large and growing. It does not say what happens when it is not filled: care falls on relatives, most of them women, or people move to institutions earlier than they need to. The European Care Strategy already cited makes this point, as I recall (unverified).
3. **The causal claim rests on a 1993 paper and one study (text, one reference).** "Devices that do not fit a person's needs and routines are abandoned" needs a source from this decade next to Phillips and Zhao. A review of barriers to the adoption of robots in care would serve. I do not name one, because I cannot verify a reference today.
4. **"Projected to approach 30 %" has no year (text).** Add the year from the Eurostat projection cited.
5. **"[CHECK figures at source]" is printed.** Verification, no cost in space.

No evidence of ours and no organisation is needed for this aspect.

### 4.4 Text fixes with wording and cuts

**P1. Global.** Insert after the first sentence of "The care gap":

> By 2050 about [two thirds] of them will live in low- and middle-income countries, where formal care is scarcest {un2022}. [CHECK share at source]

(About 1.2 lines.)

**P2. Year.** "is projected to approach 30 % by 2050 {eurostat}" (verify the year at source).

**P3. Critical.** Replace

> About 69 % of the people who receive long-term care in OECD countries receive it at home {oecd2023}, which is also where most Europeans say they want to stay {eurobarometer2007}, so the need lies in millions of private homes, each different from the next.

with

> About 69 % of the people who receive long-term care in OECD countries receive it at home {oecd2023}, so the need lies in millions of private homes, each different from the next. Where formal care is missing, the work falls on relatives, most of them women, or the person enters an institution early {carestrategy2022}.

(Net about half a line longer in the body. The Eurobarometer reference of 2007 leaves the list, which returns about two thirds of a line.)

**P4. Recent source.** Add one citation key after {phillips1993}. Cost about half a line in the references.

Cut that pays the remaining 1.5 lines: in "Beyond care", delete the last sentence,

> About 199,000 professional service robots were sold in 2024 {ifr2025}, for hospitals, logistics, hospitality and inspection, and each is configured site by site.

The second review flagged its last clause as an unsourced assertion, and its figure adds little after the 20 million against 536 of Section 2.1.

### 4.5 Can it reach 5?

Yes, with text alone. It is the easiest of the five.

## 5. Impact, aspect 2: potential to provide building blocks

### 5.1 What the form demands

Form: "To what extent does the envisioned technology have the potential to provide the necessary building block(s) to contribute to the solution of the identified problem?"
Template: "Describe at a high level how the envisioned technology could provide the necessary building block(s) to contribute to the solution of the identified problem. Are there existing technologies which together with the one to be developed could provide the solution?"

Two things are scored: the blocks are necessary for the problem of 2.1 and the technology can supply them, and the complementary technologies are identified.

### 5.2 Current score

4.5 with the three organisations named and their roles stated, 3.5 to 4 with the placeholders printed.

### 5.3 Gaps to 5, in order of effect

1. **The three organisations (partners).** A care provider, a robot maker and an assessment body turn "could contribute" into "is wanted by those who would use it". This is the largest single move on Impact, and it decides whether this aspect is a 4 or a 5. What the text needs from each is a fact, not a name alone: what the organisation has agreed to do. The template's annex takes letters of commitment "from each organisation you plan to include in the consortium", so a letter from an outside supporter has no place in the submission as I read the template. An organisation that joins as a partner or associated partner does have its letter in the annex. The strongest form is therefore the care provider inside the consortium with a small role in O7. For the maker and the assessment body, a sentence in the text stating a written agreement is what can be shown. Candidates I can think of, all from memory and unverified as to interest or fit: the regional public service for dependency care in Extremadura as care provider, a European maker of mobile manipulators or assistive platforms, and a notified body or a certification unit of a technology centre for the opinion.
2. **No estimate of how much of the problem the blocks address (partners, then text).** The section says which tasks the robot could take and gives no share. The care provider can supply the number: the share of its home visits or calls that are checks and reminders of the kind listed. One sentence with that figure is worth more than any estimate from the literature.
3. **B2 claims bounded computation without a number (evidence, cheap).** The replay of 2,610 records over about 20 hours already exists. The share of that time in which a gap was open, or the number of engine calls per hour, is a measurement that can be taken from it now. It supports B2, the privacy claim and the cost argument together.
4. **"Shown on two different robots" overstates (text).** The second robot does the what-question stage and baseline (g).
5. **The doctoral networks carry a printed marker and claim more than membership shows (text).** Shorten to a clause.
6. **The path after the project names one instrument and no adopter (partners).** Same organisations as gap 1.

### 5.4 Text fixes with wording and cuts

**I1. Organisations, in the last paragraph of 2.2.** Replace

> The next step is an EIC Transition project, led by UEx, with [TODO: care provider] as prospective user and [TODO: robot maker] as platform supplier, to take the layer into homes served by that provider.

with

> [Care provider], which serves about [N] people at home in [region], has helped define the alerts and reminders measured in O7 and provides the staff who judge them. It estimates that [x] % of its home visits are for checks and reminders of this kind. [Robot maker] has agreed in writing to supply its platform for the validation. The next step is an EIC Transition project, led by UEx with both, to take the layer into homes served by that provider.

(About 2.5 lines longer.) In B4 replace "With an assessment body [TODO: name]," with "With [name], a notified body," at no cost.

**I2. Second robot.** Replace

> MURMUR is the layer between the models and the platform, and it is shown on two different robots (UEx, UHH), so it does not depend on one maker's hardware.

with

> MURMUR is the layer between the models and the platform. It reaches the platform only through the motion primitives, and its grounding stage is repeated on a second, different robot (UHH), so it does not depend on one maker's hardware.

(About half a line longer.)

**I3. B2 with its number.** Append to B2: "In the replay of Section 1.2 a gap was open in [x] % of the robot's time." (About two thirds of a line.)

Cuts that pay (about 4 lines against about 3.7 added):

- In "Beyond care", replace "UEx takes part in the Marie Skłodowska-Curie doctoral networks GreenBots, on agricultural robotics, and SWEET, on human-robot interaction, in which UHH is also a partner. These networks carry the results into both fields and train new researchers on them [CHECK: names, roles]." with "UEx works on agricultural robots in the doctoral network GreenBots, where the results will be tried." (Returns about 1.7 lines and one marker.)
- In "Existing technologies", delete "The engine has its own computer on the robot (Section 1.2)." (Returns about half a line. The statement is in 1.2, and here it works against the cost argument.)
- In "What the technology changes", delete "MURMUR supplies that block." (flagged as aphoristic in the last review) and join: "... which nobody can program in advance. With MURMUR the robot acquires the structure of its household on site, ...". (Returns about a third of a line.)
- In B5 delete ", the falling cost of each" (flagged twice, never defined).
- In "What the studies give outside the robot", delete "The study at UStA gives comparative cognition a task whose levels of cause do not depend on the materials and can be used across species." (Returns about 1.3 lines. It is the weakest of the three and is not about the global problem.)

### 5.5 Can it reach 5?

Yes, if the care provider is real, named and shown to have shaped O7, and the other two organisations are named with what they agreed. With all three, this is the aspect most likely to score 5 across evaluators. With names and no stated commitment it is 4.5. Without names it does not pass 4 with a strict evaluator.

## 6. Which aspects can reach 5, and which will likely stay at 4.5

| Aspect | Now (filled) | Reachable | What decides it |
|---|---|---|---|
| Vision | 4.5 | 5 | Text only (V1, V2) |
| Breakthrough | 4.5 | 4.5, or 5 with the loop result | Evidence, then partners |
| Objectives | 4.5 | 5 | Text, with partners agreeing the numbers |
| Global problem | 4.5 | 5 | Text only |
| Building blocks | 4.5 | 5 | Three organisations with stated commitments |

**Impact can reach 5.** Aspect 1 needs four sentences. Aspect 2 needs three organisations, of which the care provider matters most. Both are within reach before February, and neither needs a new experiment.

**Excellence will most likely be 4.5, and 5 only if the loop closes once before submission.** Vision and Objectives can be brought to the level of a 5 by text. Breakthrough cannot, for three reasons. The proposal states that the need for the engine is not yet shown, and only a result changes that sentence. The plan is broad for one Pathfinder project, with four populations and two robots, and an evaluator who doubts recruitment will say so whatever the text argues. And H1 takes a side in a contested debate, so one expert in three or four may hold the other side and mark the science down a half point for reasons no edit reaches. The first reason is in our hands, the second partly (cohorts located, breadth trimmed by B4), the third not.

My estimate of the outcomes, as judgement and not calculation: with text fixes and partners only, Excellence 4.5 and Impact 4.5 to 5, weighted 4.5 to 4.7. With the loop result, a real-robot fact and the care provider inside the consortium, Excellence 4.5 to 5 and Impact 5, weighted 4.7 to 5. Where the cut falls is unverified. The form says only that it depends on the volume of proposals.

## 7. What to produce before February, in order of value

1. **The loop result in simulation**: [k] of [n] planted causes new in kind acquired, compiled, transferred to a second instance without the engine, with the no-engine baseline failing. Moves Breakthrough, supports Vision and O2. Nothing else on this list moves Excellence as much.
2. **The care provider**, as partner or associated partner, with its number on checks and reminders. Moves Building blocks from 4.5 to 5.
3. **MPI, UHH and ULE confirmed**, each with its paragraph approved and its cohort or platform located. Without this the markers stay and Breakthrough is a 4.
4. **One real-robot fact and one grounding count.** Two sentences in Feasibility and the anchor of O1.
5. **The preprint (v2) posted**, so the feasibility numbers are cited and the two markers go. A short report on item 1 if time allows.
6. **Robot maker and assessment body**, each with one sentence of what was agreed.
7. **The engine duty cycle from the existing replay.** An afternoon of work, one number for B2.
8. **Optional**: the three-rival simulation of the shared task in a minimal form. An adult pilot only if UGA has the protocol and approval ready. No pilot with apes or children.

## 8. Space check

Every fix above is paired with a cut of equal or larger size by my estimate of about 110 characters to a line. The sums by section: 1.1 adds about 2.0 lines and cuts about 2.2. Section 1.2 adds about 5.5 (B1 net, B2, B3) and cuts about 7.3 (B1 cut, B3 cuts, B4), which leaves about 1.8 lines. Section 1.3 adds about 2.0 and cuts about 1.0, covered by the remainder of 1.2. Section 2.1 adds about 2.2 in the body and half a line in the references, and cuts about 2.2 across 2.1, 2.2 and the references. Section 2.2 adds about 3.7 and cuts about 4.0. These are estimates and the build will decide. If the build runs over, the next cuts I would take are "Learned structure is stored on the robot and can be inspected and deleted by its users." in 2.2 (the point is in Governed growth) and the clause "as in spontaneous thought, which is not driven by the task at hand {christoff2016}" with its reference.

## Not verified

The content of every cited source and every figure I suggest adding (the share of older people in low- and middle-income countries, the year of the Eurostat projection, what the Care Strategy says about relatives). The organisations suggested as candidates, and whether any has been approached. Where the partner's late-access cohort is. The project duration assumed for the months in OB2. How many evaluators read a stage-1 proposal and how their scores are combined. Where the cut falls. My reading that letters from organisations outside the consortium cannot be annexed rests on the template's wording for the annex and not on the Work Programme, which I did not find on disk. The line estimates are character counts and not a build.
