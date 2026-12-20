# MURMUR Part B stage 1: third review, draft 3b (2026-12-13)

Reviewed: `docs/notes/pathfinder-2027/part-b-stage1.md` (draft 3b, file of 15:13) and its rendered PDF, against draft 2, draft 3, the two earlier reviews, the template V5.1 and the stage-1 evaluation form; `figure1.tex` and `figure1.pdf`, read as source and as an image; the partner concept note `docs/notes/2026-12-13-pathfinder-concept-note.md`; and Section 11 of `docs/notes/2026-12-13-inner-voice-theory-full-v2.md` for the preliminary result. No file was edited. The authors' decisions (six partners, no Luxembourg partner, the acronym and its expansion, numbers as TODO or CHECK) are taken as given.

The rendered PDF has 7 pages, of which the last holds half a page of references and the first loses a quarter to the pandoc title block: about 6.3 pages of 10 are used. Excellence takes about 4.6 pages including the figure, Impact about 1.1, references 0.4. There are 12 TODO and 15 CHECK markers. The subtitle still says "draft 3".

## Verdict

Draft 3b answers almost everything the second review raised, and the balance the authors wanted holds: the first heading, the first sentence, the contribution sentence and four of seven objectives say technology, while the science partners now have results "that stand on their own" and a named first each. A panel will read the technology as the goal. One phrase in the objectives leans too far the other way and is easy to fix.

The problems that remain are fewer and sharper. Three matter most. The re-entry argument now has a mechanism, but the mechanism is a free pre-filter by the concept agents, and the baseline in comparison (a) is defined so that it lacks that filter, so the prediction follows almost by construction and does not test what the title names. The preliminary result is stated more favourably than the theory document's own Section 11 allows. And Impact, though now real prose, is one page where three are available, with a regulatory hook that is stated more strongly than the Regulation supports and that pulls against the vision.

## 1. Status of the second review's items

**A to K.**

A, the reason the biological arms exist: resolved. "What each side gives the other", the phrase "the robot's counterpart of articulatory suppression" and the contribution sentence do the work. Residue: no arm's task is ever named, so "the same family of tasks" is asserted and not shown.

B, the ethics logic layer: partly. It has a state-of-the-art sentence, three references, the norms-over-grounded-vocabulary argument, a source for the norms, and the Luxembourg name is out of the running text. ULE's own capability still has no reference, and the new argument overreaches (section 2).

C, why re-entry should help: resolved in form, with a new problem in substance (section 2).

D, the proto-loop: resolved. It is defined, and responses by gaze or a single touch remove the manual confound. How a gestural or vocal channel is "occupied" in an ape is still open, correctly left to UStA.

E, contradiction with the state of the art: resolved. The sentence in 1.1 is bounded and the Steels sentence is right.

F, "weeks": resolved as wording. A related ambiguity is new: the text says both phases are completed in weeks, while phase 2 is the learning that continues after deployment (section 3).

G, breadth and recruitment: partly. A recruitment risk and an MPI fall-back are in; the cohorts are CHECK; the breadth itself is unchanged and the objectives went from six to seven.

H, privacy: resolved as a position (model on board by default, the person concerned or a legal representative confirms). It now conflicts with the project's own measurement of on-board memory (section 2).

I, template fit: resolved. The contribution is labelled, the "why now" claim about inner-speech measurement is gone, and 2.1 opens with world figures.

J, letters of commitment: not resolved, and outside the text. MPI is "to approach", UHH and ULE "to be confirmed". It remains the only item that makes the proposal ineligible.

K, unused space: partly. A figure and one result were added, but 3.7 pages are still free and Impact received only 1.1.

**The four partly-resolved earlier findings.**

Finding 11, the kind of thing learned: resolved with a residue. The door case is now stated as "a relation between a kind of person, a kind of room and the state of a door". "Higher-order structure" survives once in the principle and once as "higher-order concepts"; the chimpanzee task cited [15] is a relation over relations, the door case a relation over kinds, and the text treats them as one.

Finding 12, terms for the language side: resolved. "Language model" and "language agent" are two distinct things used consistently, and "compositional code" is the only term. Reference [12] was removed and the list jumps from 11 to 13.

Finding 14, objectives: resolved in structure. Seven objectives, each with one primary criterion slot, O3 split. O6's criterion measures explanation and not the ethics layer, and O7 has no comparison; see section 2.

Finding 15, feasibility: partly. There is now a figure and one preliminary result, but the result is overstated and the grounding number is still a TODO.

## 2. New problems in draft 3 and 3b

### 2.1 The re-entry mechanism and comparison (a)

The paragraph "Why re-entry should help" says that a direct call returns candidates the robot must test by acting, while re-entry lets every concept agent test a candidate first at no cost in action, so there will be fewer physical tests per accepted addition.

The first prediction does follow, but for a weak reason. Step 4 folds the concept agents' check into the definition of re-entry, and comparison (a) gives the direct-call arm "the same compilation of candidates, the same tests", so the baseline has no such check. Any free filter that rejects anything reduces physical tests. The comparison therefore measures the value of a pre-filter, and a reviewer from robotics will say in one line that the same filter can be had without an inner voice: write the compiled candidates straight into working memory as typed hypotheses and let the concept agents score them. Nothing in the text says what the sentence, its suppression and its passage through comprehension add to that. Since step 3 already produces candidates "in a typed vocabulary that the robot can compile", the passage through comprehension looks like a formatting step.

So comparison (a) is fairer than in draft 2, because calls, tokens, tests and memory access are matched, but it is not yet a test of re-entry. It needs three arms: direct call with every candidate tested; direct call with candidates written to shared memory in typed form and checked by the concept agents; and the full loop through comprehension. The first against the second measures the filter. The second against the third measures re-entry proper, and the text must say what the third has that the second lacks. The architecture offers honest candidates: the comprehension path already rejects sentences with ungrounded words, so the grounding rule is enforced by the same code that handles people's speech; the self tag gives the robot's own proposals a learned reliability; and the sentences are the audit trail and the explanation, at no extra cost. If the authors believe the benefit is mainly the last two, say so, because then the prediction is about governance and explanation as much as about test counts.

The text should also say why a language model that can query the memories does not do the same filtering. The answer is available and good: the model reads stored facts, while the concept agents hold generative models and can compute how probable a candidate's consequence is. One sentence.

The second prediction, fewer accepted additions removed on probation, follows only weakly. A candidate that contradicts current beliefs would usually fail its physical test as well, so the accepted sets differ only when tests are few or noisy. Say that, or drop it to a secondary measure.

There is a hazard the paragraph does not face. The question arises because the robot's beliefs were wrong about something. Setting aside candidates that "contradict what the robot already knows" filters by the beliefs that produced the surprise, and it can remove the true cause. The measure needs a third number beside tests and removals: the rate at which a planted true cause is rejected before any test. Without it, fewer tests can be bought by missing more.

"At no cost in action" is true; the cost is in computation and time, and the contribution sentence says re-entry must "earn its cost". Name the cost that is measured.

Comparison (d) predicts no improvement. A null prediction needs an equivalence bound stated in advance, or it cannot fail.

The closing sentence, that if the direct call matches the loop "the simpler design is adopted", is candid and suits a high-risk call. Keep it, and add that the governance and explanation benefits of step 4 are assessed separately, so that the project's technology does not depend on one outcome.

### 2.2 "What each side gives the other" and the balance of science and technology

The paragraph works and is the right place for the partners' firsts. Four points.

"The human and ape studies give the technology evidence that re-entry is a general principle" presumes the result. Draft 3 said "establish whether"; write "evidence on whether".

"A running implementation of UGA's predictive-control model of inner speech" claims more than step 4 delivers. The loop shares one construct with that model, the predicted sensory consequence of a planned utterance; the model itself has several control levels and comparators. Write "an implementation of the core of" or let UGA choose the words.

"The first dissociation of inner speech between learning and use in adults" will meet a literature the draft does not cite: verbal interference during rule-based category learning (Waldron and Ashby 2001; Miles and Minda 2011), verbal labels in task switching (Emerson and Miyake 2003), and the review of verbal interference paradigms by Nedergaard, Wallentin and Lupyan (2023). The claim can probably stand if it is narrowed to the same relational rule, learned and then used, with a matched non-verbal load and the form of inner speech measured. Cite two of these in the state of the art and narrow the "first". All references to be checked at source.

In 1.3, "O3 to O5 are scientific objectives in their own right" is the one softening that goes too far for the panel. The evaluation form asks how relevant the objectives are "for achieving an experimental proof of concept or the validation in the lab of the technology". Three of seven objectives declared independent of that invite the comment that they are not relevant to it. Suggested wording that keeps both readers: "O3 to O5 test in humans and apes the principle on which the technology rests, and each is a result in its own field."

Elsewhere the balance holds. "Tests alongside the technology", "results that stand on their own" and "no robot experiment alone can show" give the partners standing without displacing the technology from the first sentence of 1.1, the heading of 1.2, the contribution sentence and Impact.

One addition would help the shared design. Neither the text nor the note gives an example of the relational-rule task for any arm. One sentence naming it for humans and apes (for example relational matching with a new relation), and one saying what the robot's version is, would turn "one design" from a claim into a description.

### 2.3 The ethics logic layer

The paragraph is much stronger. Remaining points.

"Norms are written over the grounded vocabulary … so norms written before deployment apply to structure the robot creates afterwards" proves that a norm can be evaluated on new structure, not that the norms cover it. A relation composed of harmless grounded words can be sensitive although no norm mentions the combination: "resident, alone, bathroom, night". Say that norms apply by construction, that coverage is not guaranteed, and that this is why additions about a person require confirmation. That turns a weak proof into a reasoned design.

The care examples in 1.1 are health data. Learning when a resident takes medication falls under the special categories of the GDPR, and "one spoken question" is not consent for that, nor is it workable for a resident with dementia. One clause on the legal basis and on capacity is needed, and the medication example may pull the robot towards medical-device rules; the walking-frame example carries the point with less exposure.

Tests in a home are interventions on people. The text says tests are checked, which is right; one example of a test the layer would refuse would make it concrete.

"Adapted with the household through confirmations" does not say which norms a household may relax. Regulatory defaults should be fixed and only preferences adjustable.

The state of the art cites ethical governors and verification but no normative-reasoning work, which is what ULE brings, and the capability itself rests on a CHECK. A citation to published work on deontic or normative reasoning frameworks, co-authored where possible by ULE, closes it without naming any institution in the text. Arkin's book on lethal autonomous robots is an odd first citation in a care proposal; a machine-ethics reference from assistive robotics would read better.

O6 states that every test and addition is checked, which is a property of the design, and measures only whether users understand what was learned. Add a secondary criterion for the layer itself: no planted norm violation passes, on a test set written by someone outside the team.

### 2.4 The preliminary result

The sentence reads: "In an offline replay of nine days of simulated operation (2,610 records) its surprise detector flagged 12 subjects for explanation, and a 12-billion-parameter language model given the robot's predicates proposed the known cause in 4 of 7 cases."

Against Section 11 of the theory document, each clause is more favourable than the source.

"Nine days of simulated operation" is nine calendar days of development runs spread over a month: 124 controller sessions and about 20.6 hours of activity. Section 11.1 says the archive is "a sequence of short test runs and not of long operation".

"Flagged 12 subjects for explanation": Section 11.3 says twelve subjects carry positive accumulated evidence, that the sum over all twelve is 1.4 nats, and that none reaches a Bayes factor of 3. Nothing was flagged in the sense of crossing a level.

"Proposed the known cause in 4 of 7": this is the second run. The first gave one hit and two partial hits. The gain came after three predicates were added with the causes already known (11.6), and a hand-written rule table also scored 4 of 7. All seven known causes are faults of the robot's software or explorations ended by design; Section 11.5 says no incident has a documented world cause "of the kind an inner voice could explain and test". Section 11.8 concludes that the results "are not a verdict on the language model".

As written, the sentence would not survive a partner or a stage-2 evaluator reading the source, and it also undercuts the proposal on its own terms, since the enumerator of comparison (b) tied the language model. It should be restated as what it is, a demonstration that steps 2 and 3 run on the robot's own records. A fair version: "In an offline replay of the robot's episodic archive (2,610 records from 124 simulated development sessions, about 20 hours of activity), the surprise detector ran end to end and ranked the subjects whose models fit worst. Given the robot's predicates, a 12-billion-parameter language model returned well-formed candidates in all ten cases examined and included the known cause in 4 of 7, the same as a hand-written rule table; the causes were faults of the robot itself, and adding predicates about the robot raised the model from 1 to 4. The pipeline runs and the vocabulary matters; whether a language model beats enumeration on causes in the world is what comparison (b) decides, on planted causes." That is modest, true, and it motivates a comparison the proposal already contains.

The same section reports a peak of 12.2 GB of graphics memory for the model, which "fits when perception is not running and would be tight beside it". Impact states that "by default the language model runs on the robot". The compute sentence still marked TODO must reconcile these, or the default should be "on the robot or on a device in the home".

The grounding result is still missing, and it matters more than this one: O1 and the whole of phase 1 have no evidence. Any measured agreement between a word and a model from the running system belongs here. Feasibility of the architecture itself would also gain from one figure already measured on the existing robot system (for example a multi-room autonomous run), which shows that step 1 is real.

### 2.5 Impact

2.1 is now a real argument in three steps and the world and EU figures match the sources as I know them (10 and 16 per cent for the world; about 21 and 30 per cent for the EU; 30.8 to 38.1 million people needing long-term care). The care-worker sentence has no number; the European Care Strategy's estimate of additional workers needed by 2050 should be added. All to be verified at source as marked.

The barrier claim rests on de Graaf and colleagues. Their long-term home study concerned a small social robot, not an assistive one, and the reasons people gave for stopping were mainly that it was not useful or enjoyable enough. That supports "robots that do not prove useful in the particular home are abandoned"; it does not directly support "do not fit their household and its routines". Reword to what the study shows, and note that the relevant paper is probably the 2017 one on reasons for non-use and not the 2019 acceptance model. One source on assistive robots or assistive technology abandonment would strengthen the step.

The AI Act hook is the right idea and is overstated in three places. The rule on systems that continue to learn (changes pre-determined at the initial conformity assessment and documented do not count as a substantial modification) applies to high-risk systems; the text says "a system". Whether a home care robot is high-risk depends on its product classification, which should be said in a clause. "The AI Act now makes the documentation of learning after deployment a legal requirement" in "Why now" is too strong for the same reason, and the obligations for product-embedded high-risk systems are not yet in application. And B4's "each change is pre-determined in kind" is an interpretation no notified body has accepted: write it as what the project will examine with ULE and an assessor. The Machinery Regulation (EU) 2023/1230, which addresses machinery with self-evolving behaviour and applies from January 2027, is a second and perhaps closer hook for a robot.

The hook also pulls against the vision. Excellence sells structure the designers could not foresee; Impact sells changes foreseen and documented in advance. The reconciliation is available and should be written once: what is fixed in advance is the grammar of change (the typed vocabulary, the compilation rules, the norms, probation and the audit trail), and what is open is the content. That sentence is the bridge between sections 1 and 2 and is currently missing.

"Today no robot meets that condition, and without it the problem above cannot be solved by robots at all" is an absolute an evaluator will mark. "Without it, robots that learn in homes will not be accepted" says enough.

2.2 is thin. B3 and B5 name no piece of the problem and B5 names no taker. Nothing says which care tasks the robot would do, so the distance between "learns routines" and "relieves a shortage of care workers" is not covered; two sentences on the tasks (monitoring, fetching, reminding, alerting) and on what adaptation changes for them would do it. No care provider, living lab or company is named. The path after the project is a list of four intentions.

Impact is 1.1 pages of a proposal with 3.7 pages free, and carries 40 per cent of the score.

### 2.6 Smaller points

The text says development is compressed "into two phases that we aim to complete in weeks", while phase 2 is the open-ended learning after deployment. Say where deployment falls: grounding in weeks before deployment, building from then on.

Breadth: seven objectives across two robots, adults, aphasia, deaf children and apes. The fall-backs help. One sentence giving the share of effort (the robot arm as the larger part) would reassure the panel, if the partners accept it.

No mention of people who report little or no inner speech. The concept note opens with them, and they are a natural and cheap individual-differences test of H2 for UGA.

The pandoc title block costs a quarter of page 1; the generative-AI disclosure is still undecided; the reference list needs renumbering.

## 3. Figure 1

**Match with the text.** The figure shows the belief system of step 1 correctly, the question and candidates of steps 2 and 3, suppression, comprehension with the self tag, re-entry into working memory, tests, retention on probation, the ethics layer acting on tests and additions, the two phases and the three kinds of mind. Nothing in it contradicts the text. It does not match it exactly:

- The steps are not numbered. The text is organised as steps 1 to 6 and the reader cannot map them onto the boxes.
- The figure and its caption say re-entry is "checked by every concept agent"; step 4 says each agent evaluates candidates "that mention its kind of thing".
- The Language agent box "formulates the question and the candidates"; in the text the language model proposes candidates and the agent formulates the question.
- "Surprise accumulates" leaves from working memory; in the text the concept agents report it.
- The arrow into "Tests by acting" starts at the lower edge of the belief-system frame with no label. It should carry "surviving candidates".
- "New structure written to memory" ends on long-term memories. In the text an accepted candidate becomes a variable, relation or model, which is a change to the concept agents and the working graph.
- The loop is not closed through the world: tests have no arrow to an environment and back to perception, so "testing by acting" is not visible as acting.
- There is no person. The text has heard sentences, confirmations by the person concerned and explanations on request; the comprehension box says "same path as heard sentences" with nothing heard.
- Phase 1, grounding, appears only on the time bar. Nothing in the diagram shows words being tied to models.
- H1 and H2 do not appear. The time bar ends at "weeks" although phase 2 does not end, and deployment is not marked.
- The line on humans merges UGA's adults and MPI's children, and the robot line, "loop against direct calls with re-entry removed", is hard to parse.

**Readability.** At text width the figure is scaled by about 0.98, so box text is about 8 pt and readable, the grey italic labels about 7 pt and faint, and the "re-entry" label, set in `\tiny`, under 5 pt: the label of the project's central concept is the smallest text on the page. "Generative mod-els" is hyphenated inside the first box. The colours are reused with other meanings at the bottom (the red of the voice for humans, the purple of ethics for apes). In greyscale the red and blue arrows are not distinguishable. The caption runs to about 85 words and repeats the steps.

**Concrete fixes.**

1. Put circled numbers 1 to 6 on the boxes and arrows, matching the steps, and cut the caption to two sentences that refer to them.
2. Set the re-entry label at `\footnotesize`, bold, on the horizontal segment of the thick arrow, and reword to "re-entry: checked by the concept agents concerned". Widen the gap between the belief system and the language column by about 10 mm to make room.
3. Widen the concept-agent box to 36 mm or rewrite its third line as "generative models; free-energy updates; report surprise" to remove the hyphenation.
4. Move the origin of "surprise" to the concept agents, or label the arrow "accumulated surprise (from concept agents)".
5. Change the Language agent text to "formulates the question; voices the candidates as sentences".
6. Add a small "World / home" box at the left or bottom, with an arrow from Tests by acting to it and from it to Perception. Add a "Person" node at the right with a thin arrow into Comprehension ("heard sentences") and a dotted arrow from the ethics layer ("one spoken question; explanation").
7. Label the arrow into Tests "surviving candidates", and end the retention arrow on the belief-system frame, not on long-term memory.
8. Show grounding: a thin green double arrow between Language model and Concept agents labelled "phase 1: words tied to models", or shade the grounded part of the vocabulary.
9. On the time bar, mark "deployment", make the phase 2 bar fade out with an arrow labelled "continues after deployment", and move "weeks" under phase 1.
10. Replace the three lines of text at the bottom with three small boxes in neutral grey, one per kind of mind, each with its manipulation and the hypothesis it tests: Robot, H1 and H2; Adults, H2; Children, H1; Great apes, H2. This removes the colour clash.
11. Use line style as well as colour for the voice path (it is already thick and dashed in part; make the whole voice path one distinctive style).

With the two added nodes the figure grows by about 10 mm in height, which the page budget allows.

## 4. The concept note

**Fit with the partners' perspective.** Good. It opens with the scientific question, gives each group its own question and its own gain, leaves the designs "to be reshaped by the group", and is candid about deadline, letters and money. A comparative psychologist or a psycholinguist can read it in three minutes and see their place.

**Consistency with Part B.** Three mismatches.

The predictions are numbered in the opposite order: the note has 1 build-not-use and 2 grounding-first; Part B has H1 grounding-first and H2 build-not-run. A partner who reads both will mix them. Use H1 and H2 in the note.

The note says robots, adults, children and apes all perform the learn-then-use task family. In Part B the children do a longitudinal test of H1 and no suppression design. Say which prediction each group tests, as Part B does.

The note says "their model implemented and tested in a machine", the same overclaim as in Part B (section 2.2).

**What a partner might object to.**

The opening lists "causation and other minds" among concepts humans build to a depth no other species reaches, in a note addressed first to Josep Call, whose work shows causal reasoning and belief tracking in great apes. The hedge "to a depth" is there, but number and kinship make the point without stepping on his results.

"How to read the format" tells partners that the technology goal is something the format "asks", and that the project "itself" is otherwise. It reassures, but it is written down, it can be forwarded, and it reads as though the technology were a costume. The same reassurance can be given without the contrast: "The proposal states the technology as its goal, as Pathfinder requires, and the technology is real: a robot built on this principle. Each arm also has its own scientific objective, publications, work package and budget."

Nothing says what would count against the hypothesis. Scientists will ask at once; Part B has the answer for the apes (equal costs for learning and use, or none) and it should be in the note, along with the sentence that a null result in any arm is publishable and foreseen.

Practical points a partner will raise and the note does not: that the ape work is non-invasive and voluntary; who the comparison group of deaf children is; roughly what share of the budget a partner can expect; and that the first paragraph mentions people with little inner speech who then appear in no study. "Occupying the gestural or vocal channel" will draw the question of how, and is rightly offered as a starting point.

The promise that "work-package leadership and budget will reflect that" is a commitment; make sure it is meant. The funding ceiling and the median figures should be checked against the 2027 work programme before the note is sent. At 764 words the note is at the limit of one page.

## 5. Predicted scores and the changes that would raise them

**Excellence, as the text stands: 4, in a range of 3.5 to 4.** It was 3.5 to 4 for draft 2 and now sits at the top of that range. The vision is clear and bounded, the mechanism is specified in six steps, the rivals and controls are unusually careful, the figure exists and the partners have reasons to be there. It is held at the threshold by criteria that are all placeholders, by a feasibility case that rests on one overstated offline result and no grounding number, and by the fact that an expert can dissolve the central comparison in one sentence.

The three changes that would raise it most:

1. Make comparison (a) a three-arm test that separates the concept agents' filter from re-entry through comprehension, say what the sentence adds, and add the false-rejection measure (section 2.1).
2. Replace the preliminary result with the fair version and add one measured grounding result and one measured fact about the running robot system (section 2.4).
3. Fill the criteria with numbers, reword the O3 to O5 sentence so that they bear on the proof of concept, and name the shared task (sections 2.2 and 1.3).

With these, 4.5 is realistic.

**Impact, as the text stands: 3.5, in a range of 3 to 3.5.** It was 2.5 to 3. The problem is now global, sourced in outline and argued in three steps, and the building blocks are tied to it. It is below the threshold because it is one page, the figures are CHECK, the barrier claim rests on one study that says something slightly different, the regulatory hook is overstated, and no taker is named.

The three changes that would raise it most:

1. State the AI Act hook exactly (high-risk systems, pre-determined changes, classification of the robot), add the Machinery Regulation, and write the sentence that reconciles pre-determined change with unforeseen structure: the grammar is fixed, the content is open (section 2.5).
2. Grow 2.2 to about two pages: the care tasks the robot performs and what adaptation changes for them; for every building block the piece of the problem it removes and a named kind of taker; a named care provider, living lab and at least one robot maker for the advisory board; the on-board compute sentence consistent with the 12 GB measurement.
3. Verify and complete the evidence in 2.1: the worker-shortage number, a correct reading of the home-robot study, and one source on abandonment of assistive robots or technology; remove the absolute sentence at the end of 2.1.

With these, 4 to 4.5 is realistic.

## 6. Order of work

First, the letters of commitment and each partner's wording, as before. Second, Impact, which has the largest gap between its weight and its length. Third, comparison (a) and the preliminary result, which are the two places where an informed reader can object on substance. Fourth, the figure fixes 1 to 7, which take an hour. Fifth, the concept note: renumber the predictions, soften the first sentence for Call, rewrite the format paragraph, and add what would count against the hypothesis, before it is sent.
