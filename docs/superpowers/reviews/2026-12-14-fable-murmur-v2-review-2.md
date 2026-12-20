# MURMUR Part B stage 1: second review of version 2 (2026-12-14, afternoon)

Reviewed: `docs/notes/pathfinder-2027/part-b-src.md` (file of 14:01), the rendered `part-b-stage1.pdf` read page by page as images, `figure1.pdf` and `figure1.tex`, the reference list in `build.py`, the stage-1 evaluation form in the same folder, and the previous review of this morning. No file was edited except this one.

The PDF has 9 pages. Excellence takes about 6.6 pages with the figure, Impact about 1.55, references 0.75. Page 9 ends about 85 % of the way down, so about 1.1 pages are free. The source has 17 TODO and 10 CHECK markers; 14 TODO strings are visible in the PDF. The words "honest" and "arms" do not occur. The University of Luxembourg group is named only in the header comment and does not reach the PDF.

Statements from memory and not from the files are marked "unverified" where they occur and are listed at the end.

## Verdict

The morning's review was applied carefully and almost completely. The proposal now opens on the technology in plain words, the closure is stated with a concrete fact about CORTEX, the task has the third level it needed, the rivals have their own comparisons, the neighbours are cited, and typed self-coding has a worked example and five safety rules. The science partners are visible from the subtitle to the figure. The document is a better proposal than it was at noon.

Four problems remain or are new, and they decide the score.

First, "new in kind" is defined by what the learner lacks, and nothing in the text says how one knows what an ape, a four-year-old or an adult lacks. Without an independent test, either outcome can be explained away, and the claim that the three levels "mean the same thing for every kind of mind" is not true as written.

Second, the one worked example contradicts the definition next to it. `wants_privacy(p: Person, r: Room)` is declared a metaconcept, and three lines earlier metaconcepts are "nodes that take relations as arguments". It takes two objects. A reviewer who reads only the example will conclude that the thing claimed to be outside the closure is a hidden variable, which the state of the art paragraph says structure learning already adds.

Third, the effort to reassure the science partners has produced repetition that a panel will read as padding: the shared question verbatim twice, the three study questions four times, "a result in its own field" four times, "a principle of minds or one architecture" three times. And the one thing the evaluation form asks about objectives O3 to O5, how relevant they are to the proof of concept of the technology, is still answered only by that repeated phrase. No sentence says what the robot would be built differently if a study came out one way or the other.

Fourth, the paragraph "What the robot experiments give the science" makes five claims of which two are sound, two overreach and one is wrong as written (section 4).

All four can be repaired inside the free space, most of them by cutting.

## 1. The findings of the previous review, one by one

Technology first in 1.1: resolved. The first paragraph is plain and good.

Vision examples that lie outside the closure: resolved (owning, exceptions, wishes), with the one sentence on why watching is not enough.

Missing neighbours (world models as code, predicate invention, program induction, structure learning after 2020, Soar, ACT-R, CLARION): resolved by citation and one contrast each. The contrast sentence for the code-writing systems is overloaded (section 5).

"Reflection" as a term of art, and Dennett's autostimulation as the ancestor of re-entry: both resolved.

Closure made exact: partly resolved. The fixed schemas, the operations and the CORTEX fact are there, "however large" is gone, and the language model is dealt with. The central sentence is still close to a tautology (reaching new types requires a code that adds types), and the formal statement is still a promise, now with an owner.

Comparisons for R6 and R1: resolved as (g) and (b). Two soft spots: "given time" in R1 has no bound, and "the best structure learning its own types allow" names no method.

Third level of cause: resolved in the task, in P2, in the studies and in the objectives. The definition itself is the first remaining problem (section 2).

Owner of the formal analysis: resolved (UEx, O2, core).

Thinkers split into three clauses, "locate the difference" removed: resolved.

"Five predictions" followed by six, and H1 without a compiling clause: both resolved.

O2 criterion counting additions the baseline cannot represent; a criterion for self-coding: resolved in form, numbers still TODO.

Order of the four minds: resolved everywhere, objectives renumbered.

"Slot type" and "one spoken question": resolved. One new small mismatch: the figure labels the gap "focus, type, answer condition" and the text says "focus, kind, answer condition".

Electromyography given a job: resolved (P6).

Unused references: Thompson and Spaepen are used again. Twelve keys in `build.py` are now unused (`manso2010`, `ma2024`, `wilson1997`, `carruthers2002`, `piriyakulkij2024`, `detinguy2025`, `pipitone2021`, `huang2022`, `crosby2020`, `webb2023`, `campbell1960`, `runco2012`); harmless, they are not printed.

Draft label in the title: resolved.

Building blocks rebuilt, "why now" extended, general-purpose code excluded from the product: all resolved.

Call. Apes as minds without a public code, O-title changed: resolved, with one residue in the first sentence of "Two kinds of mind" (section 3). Both directions of the result stated: resolved. Within-subject criterion primary: resolved. "Typed search" explained for a non-verbal animal: resolved, but the explanation comes a page after the first use. Thompson and Oden: resolved.

UGA. Aphasia promoted to a named study: resolved, but no prediction is given for it. The three dimensions named: resolved, mapping to be agreed. Interaction growing with difficulty: resolved. Adult P5 and little inner speech exploratory: resolved.

MPI. Homesign faced with the resilient and fragile distinction, Pyers and Senghas and Schick cited, gesture as part of the code, the non-verbal load chosen with MPI, homesign corpora cut: all resolved. Which existing cohorts serve as fall-back: not resolved ("existing cohorts of UGA and MPI").

Self-coding. Worked example: present, but mislabelled (above). Difference from an ontology entry, where the line of the closure runs in CORTEX, what type checking guarantees, the five safety rules, grammar-constrained generation, measures in an objective: all resolved. Which body runs which programs: partly; the table-top robot is admitted, the simulated arm against the mobile base is not mentioned.

Scope. Second robot demoted, reflection demoted, adult studies trimmed, tests per solution exploratory: resolved. Assessment body: not resolved, still a TODO. Core and stretch marked: partly; the first sentence of 1.3 says every objective marks them and only O2 and O7 do.

Feasibility evidence: mostly resolved. Five measured facts are in; the grounding result is a TODO; every number is from simulation.

Impact. Blocks: resolved. Names of the care provider, living lab and robot maker: not resolved. The paragraph on what adaptation changes: added and sourced on abandonment; no second market.

Figure. "Closed under its own types", "new types" on the return arrow, the grounding arrow removed, the speech box, ordinary action, hypotheticals, the leftovers: all resolved. The smallest labels are still about 5.5 points at page width.

## 2. New problems

### Order and definitions

The new order is Closure, The scientific question, The core, The interface, Typed self-coding, One task. The scientific question now uses six things before they are defined.

"Typed search" in P1 is explained only in the ape paragraph on page 4.

"Perceivable", "combined" and "new in kind" in P2 are defined in "One task" on page 4. P2 glosses only the third.

"Closure by the answer" in P1 uses "closure" for a search that ends when the answer arrives, two sentences after the paragraph has opened with "Closure is not only a property of robots" in the other sense. The same double use returns in P3 ("gaps a learner closes"), in the children's study ("closure measured by re-asking") and in comparison (d). One word carries the thesis and a quite different measure. Keep "closure" for the type system and write "the search stops when the answer explains" for the other.

"The gap as a typed object of a generative model" is explained in link 1, half a page later.

"The mature engine" and "gaps opened without surprise" in P5 are explained on page 4.

"A mind's closure" in H1. The closure was defined for a designed system with a fixed list of schemas. For a living mind no such list is given, and "Closure is not only a property of robots" is asserted, not argued. This is the hinge between the technology and the science and it has one sentence.

The repair does not need a change of order. Move the sentence that defines the three levels from "One task" into "The scientific question", before P1; add the six-word gloss of typed search there; and replace the hinge sentence by one that says what is being supposed: any learner at a given moment has a repertoire of kinds and relations, and the question is what it takes to add to the repertoire and not only to fill it. That costs three lines.

"The core" now reads as an interruption between the question and the interface, but it works, because Spelke links the two. Its first words are "The interface needs something to start from", and this is the first time the word "interface" appears in the body; until then the text has said "the connection". The text now has connection (9 times), interface (3), loop and inner voice for overlapping things, and "inner voice" is defined in the thesis and never used again. Choose "connection" for the whole and use "inner voice" once more, at link 3, where it belongs.

### "New in kind" is relative to the learner

The task says a cause new in kind is one "needing a variable or relation the learner lacks". For the robot this is exact, because its registry can be read. For the others it raises three questions the text does not answer.

How is lack established? If apes learn such a cause, a defender of H1 can say they already had the relation; if they fail, a defender of R1 can say the task was merely hard. The ape paragraph presents the two outcomes as decisive, and neither is, without a test made before the task of what each learner can already do with the relation (a pretest or a transfer test on new materials), and a difficulty control matched in number of elements and steps. One clause in "One task" is enough: "what each learner already has is established by pretest, and the levels are matched in the number of elements".

What is new in kind for an educated adult? An adult has relations over relations. For the UGA study the third level can only mean a relation of higher order that must be built for this task from materials never seen, which is a definition by structure and not by lack. The definition should say so for all four: the level is fixed by the order of the relation, and novelty of the materials ensures that nobody arrives with it.

"A state that is not seen" is given as an example of new in kind. A hidden state is what a belief system infers all day, and the state of the art paragraph says structure learning "adds states, factors and levels". By the proposal's own account an unseen state is inside the closure. The closure paragraph says "states that are absent or wanted", which is different (a state defined by negation or by an agent's goal). Use that wording, or drop the example and keep the relation between relations.

### The worked example

`wants_privacy(p: Person, r: Room)` is labelled a metaconcept and takes no relation as argument. It is a new relation type between a person and a room, which the closure paragraph does place outside CORTEX today, so the example is defensible, but under the wrong label. Either relabel it (a new relation type, entered through the run-time registry) or change it to something of higher order in the same space, for instance an exception: `metaconcept exception(rule: Routine, when: visit(physiotherapist))`, which takes a rule as argument and matches the second example of the first paragraph. The second is the stronger choice, because it shows the one thing no neighbour does.

Two smaller points in the same passage. "Tested on later evenings" introduces evenings that were not mentioned. And the affordance speaks and waits for an answer, while the next sentence says the motion language "has no input or output beyond the primitives"; say that `say` and `heard_answer` are among the primitives, or a careful reader sees a contradiction.

### Repetition

The shared question appears word for word in "Two kinds of mind" and again in "The scientific question". The three study questions appear in the headings of the three studies, again in the sentence "Each study stands in its own field: in apes …; in children …; in adults …", again as the titles of O3 to O5, and again in the figure. "A result in its own field" or a variant appears four times in three pages. "A principle of minds … or a feature of one architecture" appears in the robot paragraph, in the contribution sentence of the feasibility paragraph and in the first lines of 1.3. "Whether the engine is needed at all" appears three times and in the figure.

Once in the text and once in the figure is enough for each. Delete the sentence "Each study stands in its own field …" (three lines), shorten the second statement of the shared question to "The question of page 1 can now be put exactly", and keep the principle-or-architecture phrase only in 1.3. That frees eight to ten lines, and the partners lose nothing, because the headings of their studies and the titles of their objectives already carry their questions.

### Claims that overreach

"No amount of watching will give it one" (first paragraph). Acceptable in a vision, since 1.2 argues it.

"Humans also step outside what they can represent" (first sentence of "Two kinds of mind"). Set against "many minds … without a public language", it says again that the others do not (section 3).

"A probabilistic belief system based on Active Inference is the right core for a robot." "The right core" is an opinion stated as a fact in the thesis paragraph. "A sound core" or "the core we build on" loses nothing.

"Safe robots that change after deployment." Limits on speed and force, termination and rollback bound the harm a program can do; they do not make the robot safe (a slow robot can still wake a resident at night or stand in a doorway). Title the bullet by what is delivered: "Robots that change after deployment within fixed safety limits". It also overlaps the bullet before it, which ends "learn within explicit ethical limits".

P2 says suppression or lack of the code "stops causes new in kind", and O5 says suppression "stops learning of causes new in kind more than of perceivable ones". "Stops" is falsified by one participant who learns under suppression, and "stops more than" does not parse. Write "impairs most" in P2 and "reduces" in O5.

"Tests it across species" at the end of the state of the art. The robot is not a species and the adults and children are one. "And tests it in apes, children and adults."

"The robot also implements the predictive core of UGA's model." See section 4.

R2 (public labels without questions) has no test named. Every other rival is tied to a comparison or a design. One clause: R2 predicts that a robot given the names without the question learns as well, which is comparison (c), and that children's learning follows vocabulary and not self-answering.

### Numbers

The feasibility paragraph now carries real numbers, which is the largest single gain since the morning. Five remarks.

It opens "UEx runs CORTEX in simulation and on a real robot" and every number that follows is simulated. A reviewer will notice. Add one fact from the real robot, however modest, or say in so many words that the measurements are in simulation and the real robot runs the same software.

"Every tour in three successive versions of the system completed 6 of 6 legs" does not say how many tours. It reads as three tours. Give the count and the denominator. The project's memory index records tour series with failures (13 of 15, 19 of 20; unverified here, from the index and not from the run logs), and it carries a standing warning to check what an overlap figure scored before quoting it. If the 0.98 is a figure from complete tours with the whole room seen, say so; if a series had failures, the series figure is the safer one to print.

Two language models appear, a 26-billion-parameter one for the language agent and a 12-billion-parameter one for the replay, and Impact gives the memory of the smaller. The reader cannot tell which is the engine. Name one as the engine of the project and give the other as a second data point.

"Which fits on current robot computers when perception is not running at the same time" (Impact, existing technologies). This is the most damaging sentence in Impact. The whole architecture rests on a belief system that keeps running in real time while the engine is called now and then; the sentence says they cannot run together. Replace it with the budget planned for O7 (a robot computer on which both run), and until that number exists delete the clause.

The 276 of 279 and 70 of 72 are about choosing tools and writing missions. Their relevance to the thesis should be said in a clause: the language model already writes well-formed typed output under a grammar, which is the form every candidate program takes.

The feasibility paragraph is 404 words and holds evidence, partners, risks and the contribution. Break it after the evidence.

### Layout

The figure floats to the top of page 2 and cuts the list of long-term solutions in two, three bullets on page 1 and three under the figure. Placing the figure after the list costs nothing.

## 3. Balance, and each partner as a reader

The robotics still leads. The first paragraph, the thesis, the figure, about 2,100 words of 1.2 against about 1,200 for the question and the three studies, four of seven objectives, and all of Impact are technology. A panel will read this as a technology proposal with a scientific question behind it, which is what Pathfinder asks.

The risk has moved to the other side. The evaluation form asks of the objectives "how relevant are they for achieving an experimental proof of concept or the validation in the lab of the technology". For O3 to O5 the text answers three times that they decide "whether the technology rests on a principle of minds or on one architecture". A technology reviewer will ask what changes in the robot either way, and the text does not say. It can, and each answer is one clause. If apes learn causes new in kind, a private code is enough, and the engine need not be a language model: typed search with a learned prior would do, which matters for cost and privacy. If children's learning of new kinds follows the fragile properties, the robot should take from people exactly those kinds of structure and may find the resilient ones alone, which sets when it asks and when it answers itself. If suppression impairs new kinds in adults and compiled skills survive it, the engine can be switched off for everything compiled, which is the on-board budget argument. If people with aphasia cannot build new kinds but keep the old, a robot that loses its engine degrades in the same graceful way, which is a safety property. Three or four such clauses in place of the repeated phrase are the change that most helps both criteria.

**UEx.** Would sign. Should worry about the numbers above and about being the only owner of both the theory (the formal statement) and the baseline that the theory is tested against.

**UStA, Josep Call.** Would probably sign after one more pass. His question is now stated as his, both outcomes are given, the criterion is within-subject, and the vocabulary no longer takes Povinelli's side. What he would still object to: the first sentence of "Two kinds of mind", where "humans also step outside what they can represent" tells the reader the answer to his question before it is asked; write "humans, who have such a code, build notions they could not represent before; whether other minds do is open". The absence of any way to establish what an ape lacks, discussed above, which is his daily methodological problem. The missing third outcome: if apes do not show typed search at all, P1 fails, and the text should say that this counts against the pointing clause. The word "loses" for a clause of a hypothesis. And practical matters the text leaves open: where the apes are and how many (St Andrews keeps none itself; unverified), and that the token-trained chimpanzees he is asked to cite are an intervention by training, which the robot paragraph then says is not possible in apes.

**UGA, Lœvenbruck and Perrone-Bertolotti.** Would sign with corrections to three sentences. The aphasia study is named but has no prediction; H1 predicts that building new kinds is impaired in proportion to the loss of inner speech while reasoning with structure already built is spared, and that requires measuring inner speech in each participant, since it is preserved in some people with aphasia (unverified). Electromyography "as a new procedure is practised" is not tied to the shared task; say which procedure. "The robot also implements the predictive core of UGA's model" claims too much: their model predicts the sensory consequences of articulation through motor commands and efference copies, and the robot passes a sentence to its own comprehension; "has a functional counterpart of" is what they would accept. Of their three dimensions, condensation and dialogality are mapped and intentionality is not; either map it (questions that arise unbidden against questions posed on purpose, which is close to P5) or name only two. They would also ask that "stops" become "impairs".

**MPI, Aslı Özyürek.** The framing is now one she would recognise as hers, and gesture is treated as part of the code. She is still "to approach", so this text is her first contact, and three things would make her hesitate. The title of her study asks whether learning follows the fragile properties of language, and the design compares three groups by time of access; nothing measures the fragile properties in each child. Add a clause: each child's command of them is measured (complement clauses, number words, mental-state terms) and is the predictor. The prediction for P1 is equality across groups, a null as part of a primary criterion, in rare populations; it needs an equivalence bound or should move to secondary. Children with late access differ from the others in conversation, schooling and family circumstances as well as in language, and the text names no control. Smaller: Pyers and Senghas report that false-belief understanding came with mental-state vocabulary, not with "richer grammar" (unverified; check the paper); children with late access to sign are few in the Netherlands (unverified), and the fall-back cohort is still unnamed.

**UHH, Stefan Wermter.** As written he has one sentence, no objective, no question in the figure, and the phrase "a neural method". I doubt he would sign for that, and a panel will see a partner without a role. There is a real question available that only he can answer and that the proposal needs: does the connection depend on a core designed by hand, or does it work when the core's generative models are learned by a neural method? That is the generality of the technology across belief systems, and it answers the objection "this works only on CORTEX". He is also the natural independent builder of baseline (g): the rival to the thesis is far more credible if it is built by a group that does not hold the thesis. Give UHH both, in O1 and O2, and a clause in the robot box of the figure.

**ULE, Vicente Matellán.** Would sign. The exposure is for the panel: the ethics logic layer is "from ULE", the two citations are to other groups, and the marker asks for a ULE publication. Since the collaborating group may not be named, say how its competence enters (for instance "with a specialist group in normative reasoning that takes part as an associated partner", or whatever the arrangement is), or the layer looks like a promise without an owner. O6 measures what users understand, which is ULE's own strength; the secondary criterion on planted violations is the one that needs the unnamed group.

## 4. "What the robot experiments give the science"

The paragraph is 376 words, the longest in 1.2 after feasibility. Its opening, "in five ways that no study of a living mind can", is stronger than it needs to be in a paragraph meant to reassure the people who study living minds. "In five ways" is enough.

*Interventions.* Sound, with two corrections. "Possible only through load, development or injury" omits training, which the proposal itself cites in apes, and comparison of populations, which is the whole children's study. And what an intervention on the robot shows is what each link contributes in a system where the connection exists; whether living minds have that connection is what the other studies ask. Say it that way and the claim cannot be attacked.

*Full observation.* Overreaches. The robot's record is the truth about the robot. It cannot be the ground truth for coding a child's private speech. What it can do is narrower and still useful: the coding scheme can be tried first on the robot's transcripts, where the true source and kind of every question is known, which shows what the scheme can and cannot recover from utterances alone. That is a check of the scheme's power, made before it is applied to children.

*Precision.* The first half is the standard and correct argument for computational models. The second half promises "quantitative predictions, such as the shape of the rise of self-answers", and that is not defensible: the robot does not acquire its language, it "receives it whole", so the rise of self-answers in the robot is produced by varying the strength of the language model (comparison d), and mapping that axis onto a child's age has free parameters. What the robot can give is ordinal: which measure moves first, which levels separate, whether a curve is gradual or stepped. Write "ordinal predictions".

*Rivals as machines.* The idea is the best of the five and the timing defeats it. The comparisons (b) and (g) need the whole connection built, which is the work of O2 and cannot be finished before the ape and child studies must begin, if the children are to be seen in two waves. "Shows in advance" is then not true. It becomes true with one addition: in the first nine months the shared task is run in simulation with three simple learners standing for H1, R1 and R6, before any study is preregistered. This is cheap, it is a deliverable a panel likes, and it forces the definition of the three levels to be operational. Two further weaknesses: enumeration without a prior is a weak stand-in for a private code, and a defender of R1 will say so; and "given time" needs a bound.

*A common definition.* Wrong as written, for the reason given in section 2. The levels are operations on the robot's model, and for the robot they are exact; that they "mean the same thing for every kind of mind" is what the pretests would have to establish. The claim that survives: the levels are defined by the order of the relation and not by the materials, and the robot shows that the definition can be applied mechanically.

The sentence on UGA's model is discussed above. The sentence "Each study stands in its own field …" repeats the study headings and should go. "A null result in any of them is foreseen and publishable" is fine but belongs with the risks.

Rewritten along these lines the paragraph is about 220 words, makes five claims that hold, and frees six lines.

## 5. Prose

Sentences that are overloaded or opaque, each with a plainer version. The versions keep the content and can be shortened further.

"*H1:* building structure outside a mind's closure requires a belief system that points at the gap and a compositional code that fills it, first from other people and later from the mind's own model of its community's language, whose answers re-enter as if heard; and what is built is compiled back into the parallel system, where it runs without the code."
Plainer: "*H1.* To build a notion it could not represent, a mind needs two things. Its belief system must point at the gap, and a compositional code must fill it. The answers come first from other people and later from the mind's own command of their language, returning as if heard. Once built, the new notion runs in the parallel system without the code."

"*P1, pointing:* aimed, typed search and closure by the answer are present without language and precede each acquisition."
Plainer: "*P1, pointing.* Without any language, a learner searches where the violation was, in a way that depends on its kind, and stops when the answer explains it. This comes before each thing learned."

"We claim that reaching them, under the system's own operations whatever its size, requires a code that adds type constructors and terms taking relations as arguments, that is, a compositional and recursive code; UEx will state this formally (O2)."
Plainer: "No amount of data or size takes the system there by its own operations. It needs a code that can define new types and can treat a relation as a thing, that is, a compositional and recursive code. UEx will prove this for the model class of CORTEX (O2)."

"Its *kind* (what, why or how), inferred as a posterior that always includes the robot's own state among the candidate causes; and its *answer condition*, an observation the agent's model can predict for a what-question, or for a why-question a variable that, once conditioned on, restores the model's fit to the surprising record."
Plainer: "Its *kind* is what, why or how; the robot infers it, and always considers that the cause may be its own state. Its *answer condition* says what would count as an answer. For a what-question it is an observation the model can predict. For a why-question it is a variable which, once known, makes the surprising record expected again."

"The engine is slow and works on one thing at a time, so it is called only where the closure fails, at a cost in computation paid against the information it is expected to bring."
Plainer: "The engine is slow and handles one thing at a time. It is called only when the belief system cannot explain or plan, and only when the information expected is worth the computation."

"Safe robots that change after deployment, in which every new skill is checked before it runs, cannot exceed speed and force limits set below the language it is written in, and can be rolled back."
Plainer: "Robots that change after deployment within fixed safety limits. Every new skill is checked before it runs and can be undone, and no skill can make the robot move faster or push harder than its built-in limits allow."

"If apes learn causes new in kind, composition does not need a public code and the "public" clause of H1 loses; if they show typed search and learn perceivable and combined causes but not those new in kind, pointing and filling come apart as H1 says."
Plainer: "If apes learn causes new in kind, composition does not need a public code, and H1 is wrong on that point. If they search by kind and learn the first two levels but not the third, pointing is present without filling, as H1 predicts. If they do not search by kind, H1 is wrong about pointing."

"A crossed design: level of cause by load (articulatory suppression, a non-verbal task of matched difficulty), with difficulty varied in three steps."
Plainer: "Adults learn causes at the three levels while repeating a syllable, which blocks inner speech, or while doing a non-verbal task of the same difficulty. Difficulty is varied in three steps."

"(g) Closure, for P2 and R6: the same robot with the best structure learning its own types allow and no engine, given equal time, which should learn perceivable and combined causes but not causes new in kind."
Plainer: "(g) Closure, for P2 and R6. The same robot without the engine, using [named method] to learn structure within its own types, is given the same time. It should learn the first two levels and not the third."

"These extend a model or a library for tasks given from outside, from task failures, without a generative model for each new type, probation by evidence or a parallel system that takes it over."
Plainer: "In all of these the task comes from outside and the trigger is a failure at it. The new item has no generative model, is not kept on probation by evidence, and is not handed to a parallel system that runs it."

"Norms are written over the grounded vocabulary, so they can be evaluated on structure the robot creates; but that they apply does not mean that they cover every case, since a relation built from harmless words ("resident, alone, bathroom, night") can be sensitive."
Plainer: "Norms are written in the robot's grounded words, so they can be checked on anything the robot builds from those words. They will not foresee every case. A relation built from harmless words ("resident, alone, bathroom, night") can still be sensitive."

"The robot also implements the predictive core of UGA's model, in which the self tag is the counterpart of the attribution of agency whose failure UGA's account places behind auditory verbal hallucinations, and re-entry the counterpart of dialogality."
Plainer: "Two parts of the robot have counterparts in UGA's model of inner speech. Its tag for self-produced sentences corresponds to the attribution of agency, which in UGA's account fails in auditory verbal hallucinations. Re-entry corresponds to dialogality."

"Unlike an infant's, it comes with its words, a pre-trained language model and an open-vocabulary vision-language model; this is where its development is compressed."
Plainer: "An infant has to acquire its words. The robot starts with them, in a pre-trained language model and a vision-language model, and this saves it the years."

"O5 … articulatory suppression stops learning of causes new in kind more than of perceivable ones, increasingly with difficulty, by at least [effect size], with no such interaction for the non-verbal load."
Plainer: "Under articulatory suppression, learning of causes new in kind falls more than learning of perceivable ones, and the difference grows with difficulty, by at least [effect size]. The non-verbal load produces no such difference."

Aphorisms and colon constructions. Four paragraph headings are built on a colon ("The parallel system: a probabilistic belief system", "Its limit: closure", "Typed self-coding: compiling into the parallel system", "The condition: learning after deployment that people and regulators can accept"). In running text: "Closure is not only a property of robots."; "The robot invents a skill in words and perfects it without them."; "Both point the same way: learning after deployment must be foreseeable in kind and documented."; "MURMUR reconciles this with structure nobody foresaw: what is fixed in advance is the *grammar* of change (…), and what is open is its content."; "this continuous loop of prediction and correction keeps the robot's situational awareness" (after a semicolon, as a tag line). The second is memorable and I would keep it as the only one. Plain versions of the others: "The belief system and its limit"; "Living minds have repertoires too"; "Both require that learning after deployment be foreseeable in kind and documented"; "MURMUR fixes in advance the grammar of change (…) and leaves its content open, so structure nobody foresaw can still be documented in kind."

Jargon a generalist panel member will not have: "amortised", "proposal distribution", "type constructors", "rollouts in belief space", "raise the order of one", "conditioned on". Each occurs once or twice; a three-word gloss at first use is enough ("amortised, that is, stored as ready plans").

## 6. Predicted scores

**Excellence: 4.5, in a range of 4 to 4.5**, on the assumption that the placeholders in the objectives are filled with defensible numbers; with the placeholders as they stand, 4. The morning's ceiling has been reached: the vision is memorable, the thesis is exact enough to attack, the neighbours are answered, and there is measured evidence. What keeps it from 5 is that the central contrast still has no independent definition for living minds, the single worked example is mislabelled, the objectives carry no numbers, and the science objectives are not tied to the technology by anything a robot designer could act on.

The three changes that would raise it most:

1. Make "new in kind" independent of the result. Define the level by the order of the relation, with new materials and a pretest of what each learner already has; drop "a state that is not seen"; make the worked example a true relation over a rule; state the prediction for aphasia and the third outcome for apes; move the definition of the levels and of typed search into "The scientific question".
2. Tie each study to a design decision, and make "in advance" true. Replace the three repetitions of "a principle of minds or one architecture" by one clause per study saying what the robot does differently for each outcome, and add the month-nine simulation of the shared task with the three rival learners before preregistration. Give UHH the learned core and the independent baseline (g).
3. Fill the objectives and spend the freed lines on evidence. Numbers in O1 to O7 with the effect sizes agreed with each partner; core and stretch marked in every objective or the sentence removed; one fact from the real robot and the grounding result in the feasibility paragraph; the repetitions and the long robot paragraph cut by about 15 lines to pay for it.

**Impact: 4, in a range of 3.5 to 4.5.** The building blocks now match the thesis and the regulatory argument is the best part of the section. It is held at the threshold by three TODOs where names should be, by the sentence that says the engine and perception do not fit together on the robot, and by 1.55 pages for 40 % of the score while a full page stands empty.

The three changes that would raise it most:

1. Names: the care provider, the living lab, the robot maker and the assessment body, each with a letter. This alone moves the score.
2. The on-board budget. One engine model named throughout, the robot computer on which it runs together with the belief system, and the clause "when perception is not running at the same time" removed.
3. Half of the free page on the potential of the technology: one sourced figure on false alarms or abandonment in home monitoring to support "alerts too often or misses what matters"; one sentence on a second market, since the long-term solutions list field and service robots and Impact never returns to them; the shared task and the measures of B5 offered as an open benchmark for robots that learn after deployment, which gives test laboratories something to take up; and one sentence on what exists at the end of the project (laboratory validation in an apartment, the open release) so that the step to EIC Transition is concrete.

With both sets of changes, 4.5 on each is realistic, and a 5 on Excellence is possible from a reviewer who likes the idea.

## 7. Figure 1

The figure now carries the thesis and matches the text. Remaining points: "gap: focus, type, answer condition" should read "kind"; UHH has no words of its own in the robot box; the smallest labels are near 5.5 points in print, and the development bar and its five labels could be set one size larger at no cost in height. The four boxes at the bottom are the right place for the partners' questions, and they are the reason the sentence "Each study stands in its own field …" can be cut from the text.

## Not verified

From memory or from the project's memory index, not checked at source today: the details of the Grenoble predictive-control model of inner speech (motor commands, efference copies) and the exact meaning of its dialogality and intentionality dimensions; that inner speech is preserved in some people with aphasia; that Pyers and Senghas 2009 tie false-belief understanding to mental-state vocabulary; that children with late access to a sign language are few in the Netherlands and that Özyürek's late-exposure cohorts are elsewhere; that St Andrews keeps no apes on site; ULE's publication record in normative reasoning; the tour series with failures (13 of 15, 19 of 20) and the warning about overlap figures, which come from the memory index and not from the run logs; the memory footprint of the 26-billion-parameter model. The estimate of free space (1.1 pages) is read from the rendered pages, not computed.
