# MURMUR Part B stage 1: second panel review against the official form (2026-12-14, 20:08 build)

Read: `part-b-src.md` and the rendered `part-b-stage1.pdf` (both 20:08, 10 pages, references end at the foot of page 10), `figure1.pdf` and `figure1.tex`, `build.py`, the evaluation form `ef_he-eic-pathfinder-open-short_en.pdf` and the template `af_he-eic-pathfinder-open-short_en.pdf` in the same folder, and the first panel review. Only this file was written. This review reports what is new or still open and does not repeat the first one.

The source and the PDF were rebuilt at 20:15 while this review was being written. Sections 1 to 5 describe the 20:08 build. The differences of the 20:15 build are in the addendum at the end, and none of them changes a score.

Checked today by tool: the marker count in the PDF, the font sizes in the PDF, the phrase counts, the semicolons, the power of the three stated effect sizes. Everything said about the content of a cited paper, about source figures and about where the stage-1 cut falls is from memory and unverified.

## 1. Scores

The form is unchanged: three aspects under Excellence, two under Impact, half marks, threshold 4 on each, proposals judged as submitted.

The PDF now prints 19 editorial markers (4 TODO, 14 CHECK, 1 NOTE), against 29 before. The twelve TODO numbers of the objectives are gone. The four TODO that remain are the grounding result and the three organisations of Impact (assessment body, care provider, robot maker). The EST comments are not printed.

### Excellence 1, vision. 4.5 as written and filled.

Strengths. Unchanged from the first review: a concrete vision with three examples a non-specialist follows, a named limit, a named mechanism and bounds on change. The thesis paragraph now states the difference between the child and the robot in one sentence, which helps.

Weaknesses. Still seven long-term solutions with no horizon in years, two of them (rescue work, measures for aphasia) unsupported later. The privacy bullet still says the models run "on the robot or on a device in the home", while 1.2 and 2.2 now say the engine has its own computer on the robot.

### Excellence 2, breakthrough. 4 as written, 4.5 filled, range 4 to 4.5.

Strengths. The claim that carries the risk is now stated as a question of search, and the trivial part (a fixed-type system cannot add a type) is called true by construction. This is the single largest gain since the first review, because an expert no longer has to find the weak point alone. Seven rivals now include the strongest current opponent (language for communication, not thought) and a human-specific capacity without a public code, each with the study that separates it. Robot inner speech is positioned. The terminology box removes the kind and type confusion for a mixed panel.

Weaknesses. Feasibility is where it was. All measurements are from simulation, the only pipeline run concerned causes inside the closure and tied with a rule table, and no candidate has been tested by acting, compiled or kept on probation. The printed markers that remain in 1.2 are the ones an evaluator reads as "not agreed with the partner": one after each of the four studies, one after the reciprocity paragraph, one after the partner list. The sharpened H1 now collides more directly with a literature the text does not mention (see 3.8). The breadth of the plan is unchanged.

### Excellence 3, objectives. 4 as written, 4 to 4.5 filled and agreed, range 3.5 to 4.5.

Strengths. Every objective now has a number, a partner and a primary criterion. The opening of 1.3 separates the four objectives that deliver the technology from the three that test H1 and says what design option each of the three fixes, which answers the form's question on relevance. O2 is defined against an independent baseline.

Weaknesses. The criteria of O3, O4 and O5 are written as the result H1 predicts (an effect of at least a given size), so an objective fails when the hypothesis fails, while 1.2 says every outcome is a finding and a null result is publishable. An evaluator will call these objectives not attainable by effort. The times of O1, O2 and O7 do not fit inside each other (3.4). "Grounded" in O1 and "new structures" in O7 are not defined. No objective gives a rate or a denominator for the robot's additions, and five additions over a whole project will look small to a technology evaluator. This aspect rose from 3 to 4 and is now the one with the most room left.

### Impact 1, long-term global problem. 4.5 as written and filled.

Strengths. The three-paragraph form is clearer than the previous one: size of the gap, why technology has not relieved it, why now. The 20 million against 536 contrast and the two regulations remain the strongest points.

Weaknesses. Still argued with European and OECD figures under a heading that says global. The common-cause claim still rests on Phillips and Zhao 1993 and one study of a social robot. The share of the Union's population over 65 "is projected to approach 30 %" with no year. "[CHECK figures at source]" is printed.

### Impact 2, building blocks. 3.5 to 4 as written, 4.5 filled, range 3.5 to 5.

Strengths. Each block is now tied to an objective and to a class of user, the effect is measured by care staff, and the section says what the project does not solve. The paragraph on what the studies give outside the robot is concrete and modest.

Weaknesses. The three organisations are still placeholders, and they are printed as "[TODO: name]", "[TODO: care provider]", "[TODO: robot maker]". With these in the text a strict evaluator scores 3.5. The measure by care staff is called direct in 2.2 and is a secondary of O7, and the staff belong to the provider that is not yet named. B2 says the interface bounds computation so the model can run on the robot, and 1.2 now says the robot needs a second computer upgraded to 128 GB (3.5). "Shown on two different robots" overstates what the second robot does (3.6).

### Overall

As written: Excellence 4 (range 3.5 to 4.5), Impact 4 (range 3.5 to 4), weighted 4.0. It now passes both thresholds on my reading, with a real risk of 3.5 on Impact from an evaluator who applies "missing information" to the three unnamed organisations. It does not pass the stage-1 cut, which I still place near 4.5 (unverified, from the form's 2.5 times budget rule and remembered submission volumes).

With the markers gone, the three organisations named and the estimated numbers agreed by the partners: Excellence 4.5 (range 4 to 4.5), Impact 4.5 (range 4.5 to 5), weighted 4.5. This is on the line, as before, with somewhat better odds than a day ago because Impact can now reach 5 and the Objectives aspect is no longer the one that pulls Excellence down. To be above the line and not on it, the Objectives aspect must reach 4.5, which change A below is aimed at.

## 2. Findings of the first review, one line each

Contradictions (3.1 of the first review).
- Opening of 1.3 (core and stretch, "together the seven test H1"): resolved.
- "New in kind" with two meanings, O2 passable without testing H1: partly. O2 is narrower, but still counts first-order relation types, the closure paragraph still lists four things outside, and the box makes the phrase itself inconsistent (3.1 below).
- "Confirmed with the staff": resolved.
- Baseline (g), which robot and software: partly. (g) is now clear in the study, but O7 still says "the same robot without the engine" without saying whether UHH's structure learner is in it.
- Kind against type: resolved by the box, and reopened by "new in kind".
- Engine output (three languages against program or sentence, names from the vision model): resolved.
- Engine "runs on an embedded robot computer" against a TODO: partly. The TODO is gone and a separate computer is stated, but nothing is measured on the robot and a third model size appears (3.5).
- "On the robot or on a device in the home" against B2: open.
- R3 label: resolved.

Terms (3.2).
- Language agent introduced: resolved.
- Active Inference used in 1.1 before it is explained: open, minor.
- "Affordances" never glossed: open. The box does not include it.
- Four names for typed search: resolved.
- Four names for the mechanism: partly. "Interface" remains in B2, "loop" in the thesis, in comparison (a), in Governed growth and in the last paragraph of 2.2.
- "Core" in four senses: open, and the figure adds a fifth ("the core of the project").
- "Two kinds of mind" and "Four kinds of mind": open, and now beside a box that gives "kind" a technical meaning.

Leftovers (3.3).
- Stale header comment (PBS, core predictions P1 to P4, "interface"): open, not printed.
- "(e) Reflection, for P5." with no design: open.
- Auditory verbal hallucinations clause: open.
- B5 "the falling cost of each": open.
- Unused references in `build.py`: open, not printed.
- "[CHECK all against sources before submission]" and "[CHECK]" on reference 10 printed: open, and reference 26 now prints "[CHECK pages]".

Repetition (3.4).
- "Called only where the belief system cannot explain or plan": open, still four times.
- "Without the engine" and variants: open, fourteen occurrences by count.
- Inner voice defined three times: open, and the box is now a fourth.
- "Whether the engine is needed at all": partly, two left.
- "Notions its designers did not foresee" and variants: open, seven by count.

Numbers (3.5).
- Two language models for two results: worse, now three (72, 26 and 12 billion parameters).
- Weeks of O1, O2 and O7 must nest: open, and now a concrete conflict (3.4).
- Strokes times 30 % with an ischaemic-only source: open (my memory of the source is unverified).

Citations (3.6).
- Thompson, Oden and Boysen: resolved in the wording, pages still marked.
- Sumers et al.: resolved, the citation is now attached to the agents and not to the criticism.
- Özyürek 2014: resolved, removed.
- Christoff et al.: resolved, reworded.
- Grandchamp et al.: resolved for condensation. "And expands with difficulty" in the adults' study now leans on the same citation and should be checked with UGA.
- Fedorenko et al. as a rival: resolved.
- Friston 2017 under R3: resolved.
- Robot inner speech not cited: resolved.

Style (3.7).
- Semicolons in the partner and risk lists and in O1 and O2: open.
- Aphoristic sentences and colons: partly (section 5).

The five changes (section 4).
- Change 1, numbers and markers: partly. Numbers in, 19 markers still printed.
- Change 2, names for user, maker and assessment body: open.
- Change 3, one measured fact on the robot and one from the real robot: partly. The controller sentence was cut and the hardware sentence added, but the real-robot fact and the grounding result are still markers.
- Change 4, the claim that carries the risk and one meaning of "new in kind": resolved for the first half, partly for the second.
- Change 5, the two gaps in positioning: resolved.
- Optional cut of the partner list: not taken.

Weaknesses of the aspects that needed no edit elsewhere: no horizon in years, breadth of the plan, simulation-only evidence, European figures for a global problem, the 1993 source, and no estimate of the share of care work the robot could take. All open.

Outside the text (section 5 of the first review): letters, Work Programme rules, partner confirmations, ULE arrangement, measurements, generative-AI disclosure, Part A. I have no evidence that any changed. The header still lists MPI as "to approach" and UHH and ULE as "to be confirmed".

## 3. New problems introduced by the latest edits

### 3.1 The box defines "kind" and the text's central phrase breaks the definition

The box says a kind is a category of thing stored as data in an existing schema, and a type is a schema itself. By that definition a new kind is inside the closure and a new type is outside it. The phrase the whole proposal turns on, a cause "new in kind", means a relation between relations, which is a new type. It occurs sixteen times. O4 is titled "Learning of new kinds follows the fragile properties of language", the children's heading and the figure say "learning of new kinds", and by the box that would be learning of new categories of thing, which the belief system already does without the engine. The box also says typed search "differs with the kind of violation", step 1 calls what, why or how the question's "kind", and the box itself calls the same thing the gap's "question". "Kind" has six uses (category of thing, level of cause, kind of question, kind of violation, kind of mind, kinds of structure) and the box licenses one.

The cheapest repair is in the box and not in sixteen places: add "A cause is \emph{new in kind} for a learner when stating it needs a type the learner does not have, here a relation between relations", rename the question's "kind" to "form" in step 1 and in the figure, and change "learning of new kinds" to "learning of causes new in kind" in O4, the children's heading and the figure.

The box also calls the inner voice "the step of the connection", while the thesis calls it "the loop by which the robot's own answers return to it".

### 3.2 The box and the listing are below the template's minimum font size

Measured in the PDF: body text is 11 pt, the terminology box is 10 pt (`\small`), the code listing is about 9 pt (`\footnotesize`), and the figure's labels are about 5.5 to 6.5 pt at printed size. The template states "The minimum font size allowed is 11 points ... This applies to the body text, including text in tables." A framed paragraph of definitions is body text. The listing is arguable. The figure is exempt from the rule but most of its labels are too small to read on paper. Setting the box at 11 pt costs about one line and a half, and this must be paid before submission because the page is full.

### 3.3 TRL 3 is defined with the words of TRL 4

1.3 says the four technology objectives "take the technology to readiness level 3, an experimental proof of concept validated in the laboratory". In the Horizon Europe scale TRL 3 is experimental proof of concept and TRL 4 is technology validated in the laboratory (from memory, unverified today). The sentence joins the two, and O7, in an apartment the robot was not designed for with care staff judging its alerts, reads closer to 4 than to 3. A panel member who checks will see either an overclaim or an action that leaves the Pathfinder range. Suggested: "take the technology from readiness level 2 to level 3, an experimental proof of concept, with a first validation in a laboratory apartment (O7)". The starting level is not stated anywhere.

### 3.4 The estimated numbers

O1, O2 and O7 do not nest. O1 gives four weeks to ground a vocabulary in a place. O2 requires each addition to survive four weeks of probation. O7 lasts six weeks in an apartment the robot was not designed for, so by the proposal's own account the first four are spent on what-questions and no addition made in the last four can finish probation. Ten "new structures" in those six weeks is twice what O2 asks of the whole project (five additions) under harder conditions. Either the ten of O7 include grounded concepts and affordances, in which case ten is small beside the 120 words of O1 and the criterion shows nothing about the breakthrough, or they are additions new in kind, in which case the number contradicts O2. "Structure" is not in the box. Suggested: O7 over 12 weeks, "at least 5 additions new in kind accepted in the first 8 weeks and surviving probation", and O2 measured in the home laboratory before it.

O2. "That baseline (g) cannot represent" is true by construction if (g) has fixed types, and uncertain if UHH's learner uses program induction, which R6 allows. The empirical criterion is "that baseline (g) does not acquire in the same time". There is a bound on false rejection of true causes (below 10 %) and none on false acceptance, which is the error that matters for a robot in a home and the one a panel will ask about. Five additions has no denominator. A count of planted causes would give one: "at least 5 of 10 planted causes new in kind".

O1. Eighty per cent of 150 words in four weeks has no anchor, because the only grounding result is a printed TODO. "Grounded" needs its test in the sentence (for instance, the word is used correctly in at least 9 of 10 held-out situations). The vocabulary includes actions, and the text does not say the robot has an arm.

O3. I checked the arithmetic: a within-subject effect of d = 0.8 with 15 apes gives a power of about 0.82 at a two-sided 5 % level, so "which about 15 apes can detect" is correct. The problem is what the criterion tests. A difference between perceivable causes and causes new in kind is predicted by H1, by R7 and by plain difficulty, and it leaves out typed search, which is the other half of the dissociation the text calls its distinctive prediction. The criterion should be the conjunction: typed search above chance, and learning at level three below level one by the stated effect.

O4. A correlation of r = 0.3 with 150 children has power of about 0.96, so the sample is ample for that test. Two things are missing. Between three and seven years both language and learning rise steeply with age, and a raw correlation of 0.3 would be found under every rival, so the criterion must say "after controlling for age and non-verbal ability". The 150 are not divided among the three groups, and the group that decides the question (deaf children with late access to a sign language, aged three to seven) is rare. If it has 50 children, the equivalence test for typed search can exclude only differences larger than about d = 0.6 (my calculation, 80 % power), which is a loose bound for a claim of equality. A number for that group, agreed with MPI, matters more than the total.

O5. "An interaction of at least d = 0.4 in about 120 adults" does not say whether load is varied within or between participants. Within, 120 is far more than needed (about 52 would do). Between, with 60 per group, power is about 0.58. The criterion is in fact a three-way pattern (load by level, growing with difficulty) and d is not defined for it. Interaction effects of verbal interference in the literature are small and uneven (from memory, unverified), so 0.4 may be optimistic. The aphasia study has no number at all.

O6. Eighty per cent of an unstated number of users, on a criterion with three parts (state what was learned, state why, correct it), and no comparison condition.

All three scientific objectives state as their criterion that the effect exists. Reworded as tests ("a preregistered test with 80 % power to detect ..., and an equivalence bound that makes a null result informative") they become attainable whatever the outcome, which is what 1.2 already promises.

### 3.5 The hardware sentence

"The robot has a separate computer for the engine, upgraded in the project to 128 GB for a 72-billion-parameter open model. On the present one, CORTEX's language agent with a 26-billion-parameter model chose the right tool in 276 of 279 offline cases ... at about 0.9 s per answer."

The 72-billion-parameter model appears once, with no reason given for needing it, and it is the third model size on the page. A reader asks why a system whose results come from 26 and 12 billion parameters needs 72, and what the project will show if it does.

"On the present one" states that the 276 of 279 and the 0.9 s were measured on the robot's own engine computer. The project memory records a development machine with a shared 16 GB card and an Orin that was away (memory index, unverified against logs). If the measurements were made on the development machine, the sentence is false as written. Verify, or write "on a 16 GB graphics card".

The sentence weakens three claims made elsewhere. B2 says the interface "bounds computation, so that the language model can run on the robot". The list of existing technologies speaks of models "small enough to run on board". And 2.1 argues that the obstacle is cost at the scale of millions of homes, while a second computer with 128 GB is a cost the text does not mention. The adults' study says switching the engine off "reduces the computing the robot needs on board". One clause would hold these together, for instance that the engine's computer is idle except when a gap is open, with the measured share of time.

### 3.6 Smaller contradictions and overclaims

"The distinctive prediction is the dissociation of P1 and P2 in the same learner, which no rival makes" stands three paragraphs before "R7 ... the ape study cannot separate it from H1". Write "which no rival makes across the four studies".

"The strongest current form of R1 holds that language serves communication and not thought." R1 is defined as a private compositional code. The position of Fedorenko and colleagues does not, as I recall it, commit to one. Calling it a form of R1 invites a correction from anyone who knows the paper. "A position close to R1" is safer.

2.2 says MURMUR "is shown on two different robots (UEx, UHH), so it does not depend on one maker's hardware". By 1.2 and O1 the second robot is a table-top robot that does the what-question stage with a learned core and runs baseline (g). The full loop is not said to run on it.

2.2 says "The project measures the effect directly" of something O7 lists as secondary.

The figure labels the first stage "low risk, shown in part". The text shows no grounding result (it is a printed TODO), only that kinds are already created from vision-language proposals. The figure labels the last stage "high risk, high gain" while its comparison, (e), is still five words.

"Each is configured site by site", of 199,000 professional service robots, is an assertion without a source.

The doctoral networks keep a printed "[CHECK: names, roles]", and "these networks carry the results into both fields" claims more than membership shows.

### 3.7 The worked example can be read as a combined cause

The levels are defined so that a combined cause is "a conjunction of facts of kinds the learner already uses". The example's cause is that lunch in the dining room fails on days the physiotherapist visits. A visit is a fact of a kind the robot has, so a reviewer can say this is a level-two cause, that a structure learner adding one context factor to the routine model would find it, and that the flagship example sits inside the closure. The same holds for the agricultural rule "this treatment does not work when the soil is waterlogged", which 2.2 calls a relation over relations "of exactly the kind MURMUR builds". The defence exists and is not written: the metaconcept takes a routine as its argument, so once built it applies to any routine of any resident at first sight, and a context factor does not. One clause after the listing would say so ("Unlike a new factor in one routine's model, the metaconcept applies to every routine, so the next exception is recognised from a single failure"), and it gives O2 a sharper criterion, transfer to a second instance without the engine.

### 3.8 The sharpened H1 and relational matching in animals without language

H1 now says that closing a gap with a relation over relations needs a compositional code learned from others, and the task's example of such a cause is "the same pairing as yesterday". The corrected Thompson citation helps (the chimpanzees had token training). But there are reports of relational matching to sample in animals with no such training: hooded crows, baboons, and newly hatched ducklings for same and different (Smirnova and colleagues 2015, Fagot and Thompson 2011, Martinho and Kacelnik 2016, all from memory and unverified). A comparative evaluator will know them, and they bear on the centre of H1 and on the level-three items of the shared task. The usual reply, which Penn and colleagues make and which the text already cites, is that such performance can rest on the perceptual variability of the displays. One sentence in the ape study should say this and say how the task excludes it. Without it, the most novel claim of the proposal looks unaware of its nearest counter-evidence.

## 4. The three most valuable remaining changes, each with its cut

### A. Rewrite the criteria of O2 to O5 and O7 as decisive tests, and make the weeks fit (Objectives from 4 to 4.5)

O3: "Primary criterion: a preregistered within-subject test of the dissociation, typed search above chance together with learning of causes new in kind below learning of perceivable causes, with 80 % power for d = 0.8 in about 15 apes." O4: "... predicts learning of causes new in kind after controlling for age and non-verbal ability, with 80 % power for a partial correlation of 0.3, in about 150 children of whom at least [N] have late access." O5: "... with 80 % power for a within-participant interaction of d = 0.4, and a non-verbal load that produces none within an equivalence bound". O2: "at least 5 of 10 planted causes new in kind acquired, which baseline (g) does not acquire in the same time, with no planted false cause accepted". O7: twelve weeks, five additions new in kind that complete probation, plus the staff judgement promoted to a co-primary criterion so that 2.2 can truthfully say the effect is measured directly. Add the TRL wording of 3.3.

Cut to pay for it: the "Exploratory" clauses of O3 and O5 and the "Stretch" clauses of O2 and O7 (about two lines), and "Core: the formal statement of the closure", which 1.2 now calls true by construction.

### B. Remove every printed marker, name the three organisations, and bring the box to 11 pt (Impact 2 from 4 to 4.5 or 5, and a formal risk removed)

The 19 markers are now the main difference between the score as written and the score filled. Each "[CHECK with partner]" can be deleted the day the partner approves its paragraph, at no cost in space. The three names need a sentence each of what was agreed, as proposed in the first review. The grounding result and the real-robot fact need one measured sentence each, and the hardware sentence needs the check of 3.5.

Cut to pay for the box at 11 pt and for the names: shorten the box to the four terms the text does not define elsewhere (kind, type, closure, new in kind), since gap, public compositional code and inner voice are each defined where they are first used. Then delete the partner list that opens "Partners, risks and contribution" (three lines, four semicolons, every role already stated in the studies and in 1.3), and the two long-term solutions that nothing later supports (rescue work, measures for aphasia).

### C. Defend "new in kind" where an expert will attack it (Breakthrough held at 4.5 with a narrower range)

Three additions of one sentence or clause each: the definition in the box (3.1), the transfer clause after the worked example (3.7), and the sentence on relational matching in untrained animals in the ape study (3.8). Soften "which no rival makes" and "the strongest current form of R1" as in 3.6.

Cut to pay for it: the clause on auditory verbal hallucinations in "What the robot experiments give the science", comparison "(e) Reflection, for P5." merged into (d) as "and, for P5, the share of questions posed without a surprise", the sentence "The engine is slow and handles one thing at a time. It is called only when ..." at the end of "The connection" (its content is in the thesis, in the privacy bullet and in B2), and "the falling cost of each" in B5.

## 5. Semicolons, "honest", "arms", aphoristic prose

"Honest" does not occur. "Arms" does not occur. No dash is used as punctuation in the source.

Semicolons in the body, ten in all. "Partners, risks and contribution" has four in the partner list, where they join elliptical sentences ("UGA brings ...; MPI, research on ...; UStA, ..."), and four in the risk list. O1 has one in its Secondary line and O2 has one. None joins two full sentences. Outside the running text: three inside the code listing (they belong to the motion language), one in reference 63, one inside the printed marker "[CHECK: cite preprint v2; add one real-robot fact]", and about ten in the figure's labels ("candidates and names; supply no likelihoods", "self-talk; aloud to a person", "confirmation; explanation", "new types; run in parallel, without language", "a learned regularity breaks; its cause is ...").

Aphoristic sentences still present. "The robot invents a skill in words and perfects it without them." "What is missing is a way of learning that is open in what it learns and fixed in the form the learning takes." "Why- and how-questions then build relations and procedures, without end." "a serial machine on a parallel substrate". "MURMUR supplies that block." "The connection is built and can be taken apart." New since the last review: "What is new is a division of labour. Asking needs no words, but answering with a relation over relations needs the code." and "They propose which candidates are considered, and the robot's own models judge which are true." (the second is a rewrite of a sentence flagged before and keeps its balanced form).

Colons of the aphoristic type still present. "Its limit is that it is closed under its own types: whatever it learns or plans combines ...". "What sets the level is the structure of the cause, not the objects used: a relation between relations is new in kind whether ...". "It also learns without language: skills become faster ...". "The project measures the effect directly: in an apartment ...". "... or reflective: a mature engine composes hypotheticals ...". The colons flagged last time in "is not a counterexample", "They will not foresee every case", "Agriculture is the clearest case", "is ordinary" and "a problem of time" have all been rewritten.

## Addendum: the 20:15 build

Compared by tool with the 20:08 build. Still 10 pages and the same 19 printed markers.

Added: a framed box "MURMUR in brief" after the first paragraph of 1.1. Cut: the last sentence of "Two kinds of mind" ("MURMUR specifies the connection ..."), two long-term solutions (unforeseen situations and rescue work, and the design principle for hybrid intelligence), the "Precision" item of "What the robot experiments give the science" (which now says three ways), the opening sentence of the state of the art on agents and tools, the clause that HUME's authors leave concept discovery to future work, and the sentence on the relational gap citing Penn and colleagues.

Effect on this review. The weakness "rescue work asserted and not supported" under Vision is resolved, and the aphasia bullet remains. The cut of the two solutions proposed in change B is half taken. The sentence on Penn and colleagues is gone from the state of the art, so the reply to 3.8 can no longer lean on it there (the reference survives under R7).

New problems in the box. It is set in `\small`, so there are now two boxes of body text at 10 pt (3.2). Its first two list items end in semicolons. It introduces "higher-order answers", a fourth name for what the text calls relations over relations, relations between relations and causes new in kind, and the terminology box does not define it. It says "three kinds of living mind", one more use of "kind" (3.1). It states the four links a fifth time (thesis, terminology box, figure caption, step list, and now this box, which stands directly above the thesis paragraph that says the same in more words). If the box stays, the thesis paragraph can lose its middle three sentences ("The belief system points at the gap ... cannot explain or plan on its own"), which pays for setting both boxes at 11 pt.

## Not verified

Where the stage-1 cut falls. The definitions of TRL 3 and 4. The content of every cited paper, including the three animal studies named in 3.8 and my description of Fedorenko and colleagues. The source figures of Section 2. Where the 276 of 279 and the 0.9 s were measured (the doubt comes from the project memory index, not from logs). Whether any item outside the text (letters, partner confirmations, Work Programme rules) has moved since the first review. The power figures are my own normal-approximation calculations, not a run of a power program.
