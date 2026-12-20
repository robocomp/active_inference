# MURMUR Part B stage 1: review of version 2, draft 1 (2026-12-14)

Reviewed: `docs/notes/pathfinder-2027/part-b-src.md` (file of 12:28), the rendered `part-b-stage1.pdf`, `figure1.tex` and `figure1.pdf` read as an image, the reference list in `build.py`, the template V5.1 and the stage-1 evaluation form, version 1 draft 5, the third review and the questioning-engine opinion with its two addenda, and the five reference checks of today. No file was edited. The authors' decisions are taken as given: the six partners, no claim that apes lack the engine, no Vygotsky-against-Chomsky debate, the acronym and its expansion, numbers as TODO.

The PDF has 9 pages. About 8.3 are used: Excellence 6.4 pages with the figure, Impact 1.6, references 0.6. There are 16 TODO and 11 CHECK markers. About 1.6 pages are free, which matters for what follows.

Literature named in this review that is not in the reference list is from memory and is listed at the end as not verified.

## Verdict

Version 2 has what version 1 lacked: a thesis a generalist can repeat after one reading. "A belief system is an animal-like mind closed under its own types; a language engine lets it step outside; we build the interface, and what crosses it is compiled back as typed programs" is a stronger and more original statement than "surprise turned into a question", and self-coding in three typed languages gives the technology a concrete product and gives the regulatory argument in Impact something exact to rest on. The paragraphs on the parallel mind, the interface and self-coding are the best writing the proposal has had.

The new thesis also brings three new exposures that version 1 did not have, and they are where the score will be decided.

First, three absolute claims that an expert can break in one sentence each: that none of the seven thinkers says how the two systems connect, that nobody has built the connection, and that the things listed lie outside the closure of any typed belief system "however large".

Second, the thesis and the experiment have come apart. The thesis is about what lies outside a closure (new types, relations over relations, absent and possible states). The shared task still contrasts a perceivable cause with a "composed" one defined as a relation between two facts, which is a conjunction of existing variables and lies inside the closure of any structure learner. As written, no prediction and no arm tests the closure.

Third, the framing of the animal mind contradicts the decision about apes. The first paragraph says thinkers locate the difference between animal and human in the engine, the belief system is "a good model of the animal mind", apes are "the richest parallel minds available", and O5 is titled "How far a parallel mind goes". The disclaimer "no prediction is made about what apes lack" comes after the reader has been told four times what they lack.

All three can be repaired inside the free space, and the repairs make the proposal sharper, not weaker.

## 1. The breakthrough: punch, distinctness, the closure claim, the thinkers

### Punch and position in 1.1

The punch is there, but it arrives in the wrong order for this panel. The evaluation form asks first for "the vision of radically new technology". The first paragraph of 1.1 is now "Two kinds of mind", five sentences of cognitive science with seven names, and the technology starts in the second paragraph. The third review credited version 1 with saying technology in its first heading and first sentence; that has been lost. Put "The technology we envision" first and "Two kinds of mind" second, cut to three sentences, or fold the thinkers into "Our thesis". The subtitle already does the job well and should stay.

The examples in the vision no longer illustrate the thesis. A walking frame in the corridor meaning that its owner sits nearby, and a resident who rests after lunch with her door closed, are first-order statistical relations between objects, people, places and times. Section 1.2 says that such relations "fit the same framework", that is, the belief system learns them without the engine. So the two flagship examples are, by the proposal's own account, inside the closure. They were written for version 1. Replace them with examples that need a new type: ownership (the robot has no "belongs to" relation), a rule about rules ("on the days the physiotherapist comes, the usual routines do not hold"), an absent or wanted state ("the door is closed because she does not want to be disturbed"), a procedure treated as a thing ("the way the night nurse does the round"). One sentence should then say why counting co-occurrences does not get there.

### Distinctness from neighbours

Against language-model robot agents the position is clear and well put: they are "put in charge of perception and action that they do not model", and here the language model "serves a mind that keeps its own account of the world". Against HUME the sentence is accurate after today's fix. Against Code as Policies, Voyager and Eureka the contrast ("these extend a skill library for tasks given from outside; MURMUR extends the type system of a belief system, from the robot's own gaps") is the best single sentence in the state of the art.

Four neighbours are missing, and each is closer than the ones cited.

World models written as code and predicate invention with language models. WorldCoder builds a world model by writing and revising code from interaction, and a line of work in task and motion planning has language or vision-language models invent new predicates and operators that are then scored by planning (VisualPredicator, InterPreT, Ada, and predicate invention for bilevel planning before them). New predicates and operators are new types and new affordances. A robotics reviewer will name these before Voyager. What survives the comparison is real: the trigger is the belief system's own gap with a typed question and an answer condition, not a task failure; tests are chosen by information gain and additions live on probation by model evidence; each new type comes with a generative model, so the robot can be surprised by it; the result is handed to a parallel system that optimises it; and the whole is governed. Cite two of them and say this.

Program induction and library learning. DreamCoder grows its own library of abstractions and trains a recognition network on them, which is "compiling" in the proposal's sense, with no language model. Bayesian program learning and nonparametric models create new variables and categories from data. These are the serious form of rival R6, and they are discussed under the closure claim below.

Current structure learning in Active Inference. The text cites 2011 and 2020 and says that structure is grown "from candidates the designer enumerated". Friston and colleagues have since published structure learning that adds states, factors and hierarchical levels as data arrive, without an enumerated list (supervised structure learning; renormalising generative models, "From pixels to planning"). A reviewer from that community, which the keywords will attract, will say the claim is dated. The correct distinction is available: those methods add instances within one model class, more states and factors of a given form, and cannot produce a relation over relations or a program. Say that and cite them.

Cognitive architectures that compile. Soar's chunking turns the result of deliberation into a rule that fires without deliberation. ACT-R's production compilation does the same and is the built form of the Anderson 1982 paper the text cites only for humans. CLARION has an implicit and an explicit level with learning in both directions between them. A reviewer from cognitive architectures will read "nobody has built the connection" and stop trusting the rest. The scoped claim is still strong: those systems compile within a fixed symbolic vocabulary, have no generative belief system that can state what it cannot explain, and do not extend their own types.

Two smaller ones. "Reflection" is a term of art in language-model agents (Reflexion, generative agents), where it means a model summarising its own text log; one clause should say that here it means the engine putting to a generative model a case it cannot answer. And Dennett's autostimulation (below) is the direct ancestor of re-entry.

### The closure claim

The claim is the centre of the proposal, and it is defensible in a narrower form than the one written.

The first attack is that it is trivial. Every system is closed under its own operations, including the robot with the engine: the self-coding paragraph says that the three typed languages "fix the kinds of change the robot can make in advance". So MURMUR's robot is closed too, under a larger grammar, and the difference looks like one of degree. The answer is that the difference is exact and can be stated: the belief system's model space is a fixed set of typed schemas, and its operations (parameter learning, adding and pruning instances of those schemas, sequencing known affordances) never raise the order of a type; concept cards with a type registry add type constructors, and metaconcepts add terms that take relations as arguments, so the space becomes generative and of unbounded order. Two sentences of this kind in 1.2 would replace "we state as a hypothesis, and will make precise", which a panel reads as "we have not done it". CORTEX offers a fact that makes this concrete: today its attribute and relation types are fixed when the software is built, and the project makes them objects the robot can create while running.

The second attack is "however large". The engine in MURMUR is a language model, which is a large, parallel, distributed predictive system that acquired a compositional code from data. A critic will say that the proposal's own engine is a counterexample to its universal claim. The reply turns the attack into support, and should be written: the language model acquired its code from a community's public language, which is what H1 says, and it runs that code one token at a time, a serial machine on a parallel substrate, which is Dennett's picture exactly. Drop "however large" and say "under its own operations, whatever its size".

The third attack is rival R6 in its strong form: nonparametric Bayes, program induction and latent-variable world models create new variables and abstractions without any language. The proposal's answer to R6 is "comparison (b) and the formal analysis of the closure". Comparison (b) sets the language model against candidates enumerated by the designer; it does not test R6 at all. And program induction is not really R6: it is a compositional, recursive code without a public language, which is R1. The defensible structure is this. That escaping the closure needs a compositional recursive code is close to an analytic claim, and the formal statement carries it. That the code must be a public one is the empirical claim for biology (R1 against H1). That in a robot a language model is needed is a claim about time: search in a typed program space without a strong prior does not finish in the weeks a deployment allows. Each then has its own comparison. For R6 proper, the same robot with the best structure learning its own types allow and no engine, given equal time: this is already the baseline of O7 and should be lettered as a comparison and named under R6. For R1 in the robot, the typed languages searched by enumeration without the language model against the same languages with it, measured in tests and time per accepted addition; this is a cleaner comparison (b) than "designer-enumerated candidates", which is the designer's public knowledge and not a private code. The preliminary result should be read in this light: 4 of 7 for both the language model and the rule table is parity on causes inside the closure, stated candidly, and it is no evidence yet for anything outside.

The fourth attack is the one that matters most: the shared task does not test the closure. "Composed" is defined as "a relation between two facts neither of which explains alone". That is a conjunctive cause over existing variables. A structure learner finds it by adding an interaction term; preschoolers learn conjunctive causes readily, and great apes infer causes from patterns of covariation in Call's own work. So the central contrast of every arm is between two things that both lie inside the closure, and P2 could fail for a reason that has nothing to do with the thesis. Version 1 could live with this, since it had no closure claim. Version 2 cannot. The repair is a third level of cause, defined before any data like the other two: perceivable (seen at one place); combined (a conjunction of facts of kinds the learner already has, inside the closure); and new in kind (the cause needs a variable or relation the learner does not have: a relation between relations such as "the same pairing as yesterday", an absent state, a new category of thing or person). The prediction then has the form the thesis needs: blocking or lacking the code spares the first, may slow the second, and stops the third; and the robot without the engine solves the first two and not the third, which is the direct test of the closure and of R6. This costs a third condition in each arm, and it is the change that makes the proposal's main claim testable. If the authors prefer two levels, then "composed" must be redefined as new in kind, and the conjunction kept only as the difficulty control.

Last, nobody owns the formal analysis. It is promised twice, has no objective, and none of the six partners is a theory group. Give it one line in O2 with UEx as owner, or name who does it.

### The thinkers, one by one

The sentence says that all seven "locate the difference" between animal and human "in a serial engine that composes symbols recursively, running on top of a parallel, distributed mind". Today's reference check already marked four of the seven as "partly". Name by name:

Dennett fits entirely: a serial "Joycean" virtual machine installed by language on a parallel brain. He goes further than the proposal credits. His account of how it got there is autostimulation, a creature that asks a question aloud when nobody is there, hears it and answers, so that speaking to oneself connects parts of the brain that were not connected. That is re-entry. It should be cited at link 3 as its ancestor, next to Vygotsky and Steels, and it makes "none of them says how the two systems connect" false for Dennett.

Dehaene fits on both counts: the global workspace is a serial broadcast over parallel processors, with a stated mechanism, and the 2022 paper proposes recursive mental programs as the human singularity. Two caveats. He too says how the systems connect, in outline. And his languages of thought are several and internal (geometry, music, mathematics), not the public language, so he supports the engine and leans to R1 on the code.

Chomsky fits for recursion and for human uniqueness. "Serial" and "on top of a parallel, distributed mind" are not his terms, and he would not accept the second.

Fodor does not fit, and he is the one an expert will pick. For Fodor the language of thought is not what separates humans from animals: animals and infants have it, and it is the medium of all thought. He also argued, with Pylyshyn, that a distributed network is not a cognitive architecture at all. And he is the source of rival R1. As written he is cited as a supporter in 1.1 and his position is the first competing hypothesis in 1.2. Cite him for the requirement that thought be compositional and systematic, not for the animal and human difference.

Vygotsky fits for the origin of inner speech in social speech and for higher functions mediated by signs. He says nothing of recursion or of serial against parallel.

Kahneman fits for slow and serial over fast and parallel. He says nothing of symbols or recursion and makes no claim about animals.

Bengio fits for a low-dimensional serial state selected by attention from a high-dimensional parallel one. He does not speak of recursive symbols, and he does propose a mechanism.

So no single predicate is true of all seven. The fix keeps the convergence and makes it accurate, in one sentence with three clauses: that deliberate thought is serial and limited, running over parallel processes (Dennett, Kahneman, Dehaene, Bengio); that it composes symbols recursively (Chomsky, Fodor, Dehaene); and that it is carried by language of social origin (Vygotsky, Dennett). Then the claim about what is missing: "None of them specifies the connection in a form that can be built: what the parallel system sends, what comes back, how it is tested, and how it becomes part of the parallel system." That is true, and it is the proposal's contribution stated exactly. The same sentence should lose "locate the difference", which is the first of the four places that say apes lack the engine.

## 2. Coherence

The thesis carries through 1.1 and 1.2 and reaches the titles of O2 and O5 and the baseline of O7. It weakens in the criteria of 1.3 and thins out in Impact.

Leftovers and slips, in order of importance.

"It gives five predictions" is followed by six, P1 to P6, and the header comment of the source also says P1 to P5.

P5 and P6 do not follow from H1 as stated. H1 speaks of pointing, a public code and re-entry; it does not mention compiling or the sources of gaps. Add a clause to H1 ("and what is built is compiled back into the parallel system, where it runs without the code"), so that P6 follows, and present P5 as a prediction about the mature engine. Presenting P1 to P4 as the core and P5 and P6 as two predictions about maturity also helps with scope.

The primary criterion of O2 is the version 1 criterion under a new title. "Learning beyond the closure" is measured by "fewer tests per accepted addition than a direct call" and a false-rejection rate: that is the economy of re-entry, P4. The first clause, "new relations, concepts and procedures … that the belief system alone cannot represent", has no number. The criterion should count accepted additions at each of the three levels that the baseline provably cannot represent, that survive probation for a stated time, and that run without engine calls. The re-entry numbers become secondary.

Self-coding has no criterion of its own. The text says "the interface and its self-coding are the core of the technology", and in the objectives it appears once, as a secondary item of O2.

The four minds appear in three different orders: apes, adults, children, robot in the bullets of 1.2; apes, children, adults, robot in the figure and in "What each side gives the other"; adults, children, apes in O3 to O5. Use the intended order (apes, children, adults, robot) everywhere, which means swapping two bullets and renumbering O3 to O5.

"Slot type" survives in the adult bullet and in the figure ("slot type × load"). The term is from the opinion and is never defined in version 2; "kind of cause" is what the text calls it elsewhere.

"One spoken question" in the figure is unexplained in the text.

Electromyography is listed among what UGA brings and is no longer used in any study.

`huang2022`, `manso2010`, `spaepen2011`, `thompson1997`, `carruthers2002`, `crosby2020` and `webb2023` are in `build.py` and unused; harmless, but two of them (Spaepen, Thompson and Oden) are worth using again, see section 3.

The title line still carries "(Part B, version 2, draft 1)".

Impact. The updated figures and the rewritten "grammar of change" sentence fit the new thesis well; that sentence is now the strongest link between Excellence and Impact, because the three typed languages are exactly a pre-determined kind of change with open content. But the building blocks are still version 1's. There is no block for self-coding, which is the headline of the technology. B2 is "structural learning from surprise", which covers reactive gaps only and says nothing of types. B3 is retitled "the interface" but its stated benefit, ruling out wrong explanations before acting in a person's home, is the benefit of re-entry alone. Suggested set: B1 grounding; B2 the interface that knows when to call the engine (cost and benefit; the language model is silent most of the time, which is also the privacy and compute argument); B3 typed self-coding (what makes change after deployment foreseeable in kind and the result fast and language-free); B4 governed growth; B5 measurement. "Why now" could add in half a sentence that belief systems of this kind have only now run whole robots, with the preprint as the reference.

One point of consistency between the frontier and Impact: code in a general-purpose language "run in isolation" is outside the fixed grammar on which the regulatory argument rests. Say in the same sentence that it is explored in simulation and in the laboratory only and is not part of what a deployed robot may change.

## 3. The science partners

### Josep Call (UStA)

What he gets is potentially the most interesting question in the project, but the text does not state it. "Results are informative in both directions" does not say what each direction means. It should: if apes learn causes that are new in kind, with typed search, then composition does not need a public code, R1 gains and the "public" clause of H1 loses, while pointing and the interface stand; if apes show typed search and learn perceivable and combined causes but not those new in kind, pointing and filling come apart as H1 says. Either result is a paper in comparative cognition, and the first would be the more cited. That is a first-class question: where composition without a public code ends.

What he would object to. The framing, as said: "animal-like mind", "richest parallel minds", "how far a parallel mind goes", "the boundary of the closure in nature", and the first paragraph. These assert that apes are the parallel system without the engine, which is the position of Penn, Holyoak and Povinelli, against whom Call has argued in print. The citation of Penn and colleagues as "argued at length" is neutral enough, but the proposal's own vocabulary takes their side. What apes certainly lack is a public compositional code; whether they have a private one is the open question. So call them "minds without a public code" throughout, retitle O5 accordingly ("How far a mind goes without a public code"), and present the belief system as "a model of what a mind does without such a code", not "of the animal mind". The thesis loses nothing.

The primary criterion of O5 is a correlation across individuals. Ape samples are small, and an individual-differences correlation as the one preregistered criterion is the weakest design available to him. Make the within-subject effects primary (search directed at the place and kind of the violation; perceivable against the other levels) and the correlation secondary.

"Typed" search needs one clause for a non-verbal animal: search that differs with the kind of violation, for instance looking where the object should be against handling the mechanism. Thompson and Oden's work on relational matching in symbol-trained chimpanzees is the classic evidence that a token system changes what an ape can learn about relations; it is in `build.py`, supports H1 in apes without saying what untrained apes lack, and deserves its sentence back.

### Hélène Lœvenbruck and Marcela Perrone-Bertolotti (UGA)

They get three things: the robot as an implementation of the predictive core of their model, the crossed design, and P6 as condensation with practice. That is a good offer. Three additions would make it first-class.

The aphasia study is stronger than the text makes it. The standard evidence against language as necessary for thought (Fedorenko and colleagues, cited) concerns reasoning with structure already built. Whether people with aphasia can build new structure that is new in kind has not been tested in this form. Move it up from "the design is repeated in" to a named question, and it becomes the study their field will notice.

Use their dimensions by name. In their model inner speech varies in condensation, dialogality and intentionality. Condensation is P6. Dialogality is the proposal's "answers return as if another person had given them". The self tag is the robot's counterpart of the attribution of agency, whose failure is their account of auditory verbal hallucinations, already in the long-term solutions. One sentence that maps the three is worth more to them than "the construct at the core of UGA's model".

Give electromyography a job or remove it. The natural job is P6: orofacial muscle activity during a newly learned procedure falling with practice is an objective measure of condensation and is their method.

What they would object to. Articulatory suppression blocks the expanded form; by their own model condensed inner speech may pass under it, so a null does not count against H1. The dose effect of difficulty is the right answer and is in the text; say explicitly that the prediction is an interaction that grows with difficulty because difficulty expands inner speech. P5 in adults has no maturity variable: experience sampling in adults gives a level, not a rise, and makes sense only as the end point of the children's curve with the same coding scheme at MPI and UGA; and coding the "source" of a self-question from sampled reports is soft, as they know better than anyone. Finally the arm now holds five studies (crossed design in three steps, experience sampling, practice, people with little inner speech, aphasia). Keep the crossed design, the practice study and aphasia; make the rest exploratory.

### Aslı Özyürek (MPI)

She gets modality: an engine whose code "need not be speech", children with early and late sign, private sign. She will see a question, but she will also see two problems.

Homesign cuts against H1 as written, and the proposal cites the book that shows it. Goldin-Meadow's finding is that deaf children without a language model invent a system with words, ordering and some recursion: the code is not only "received from a community". The text uses the book only as a source of video. Face it directly, because the literature already has the distinction H1 needs: some properties of language are resilient and appear without a model, others are fragile and depend on a community. Exact number in homesigners (Spaepen and colleagues, in `build.py`) and false-belief understanding in the first and second cohorts of Nicaraguan Sign Language (Pyers and Senghas) are fragile ones. The second is the best existing evidence that a public code builds new structure in the mind, in adults, and it is not cited. The prediction then becomes: learning of causes new in kind follows the fragile properties. This uses Özyürek's own expertise in emerging sign languages and turns her arm from a replication into a test. The delay of theory of mind in deaf children with late access to language (Schick, de Villiers and colleagues) is the established precedent for "typed exploration on time, composed learning delayed" and should be cited for P1 and P2.

Gesture is in her view part of the code, not a secondary corpus measure. Hearing children and adults gesture to themselves while solving problems. This has a consequence for UGA: a manual task such as tapping, the usual non-verbal control, occupies the hands and may block a gestural code. The non-verbal load must be chosen with MPI. Stating this in the text shows the arms were designed together.

Practical objections she will raise: children with late access to a sign language are a small and ethically sensitive group, mostly outside the Netherlands (her cohorts on late exposure are in Turkey); three groups in two or three waves is heavy for a rare population; the base rate of question and answer in private sign is unknown. The fall-back "existing cohorts and datasets" should say which. The homesign "video corpora" sentence cites a book, as today's check noted; cite the corpora or cut it.

## 4. Self-coding

It is well bounded for stage 1. Three levels of rising power, a general-purpose language named as the frontier and not as a deliverable, each program checked before it runs, and the sentence that the languages "fix the kinds of change … and leave their content open". The line "the robot invents a skill in words and perfects it without them" is the most quotable in the document. Level 1 is credible because CORTEX already creates concepts from vision-language proposals; levels 2 and 3 are plans.

What a robotics reviewer would ask.

Show me one. There is no worked example anywhere in version 2: no robot instance of the shared task, no card, no metaconcept, no affordance program. Version 1 at least had the door, the wedge and the kind of person. One running example carried through the four links and ending in three or four lines of typed program would do more for credibility than any paragraph. There is room for it.

Is each level new? Taken alone, no: concepts as data with a dynamic schema, reified relations (knowledge representation has had them for decades, and robot ontologies such as KnowRob extend types at run time), and skill scripts written by language models. The answer should be in the text: an ontology entry has no generative model and cannot be surprised, while here every new type predicts observations and stays only while its evidence exceeds its complexity; and the three are produced by one gap-driven loop and compiled into one parallel system.

Is a concept card outside the closure? If a card is parameters read by a common engine, a new kind is a new setting of an existing type, which by the proposal's own definition is inside. And if CORTEX "already creates concepts in this way", it already steps outside, without the project. Say exactly where the line is: kinds are data today, attribute and relation types are not, metaconcepts do not exist; the project adds the last two.

What does "type-checked" guarantee? Form, not meaning. The semantic checks are the rollout in belief space and in simulation. For a program about a thing the model has just acquired, what is simulated, and who builds the simulation? Say that the rollout uses the generic model fitted during grounding and that simulation covers the robot's body and known geometry only.

Which body? The precision controller is on a simulated Kinova arm; the home robot is a mobile base; NICO is a child-sized humanoid that works at a table and does not move through rooms and doors. Which affordance programs run on which robot, and which motion primitives exist on the real one? "The same interface runs on a second robot" needs a second core (objects on a table) and the text should admit it in a clause.

Is it safe? The chain of checks is good. Five things are missing and each takes a clause: the motion primitives enforce speed and force limits below the language, so no program can exceed them; the motion language has no input or output beyond the primitives and always terminates; every addition is versioned and can be rolled back, alone and in combination, since additions tested one by one can interact; the engine's output is only ever a typed program or a sentence, never a motor command; and heard or read text (a television, a label) enters as a candidate with a speaker's reliability and passes the same tests, which is the answer to injected instructions. A reviewer will also ask whether a 12-billion-parameter model writes valid programs; generation constrained by the grammar of the typed languages guarantees form at no cost, and should be said.

The word. "Self-coding" has punch and will also remind some panel members of self-modifying software in a care home. Keep it, and never let it appear without "typed" or "in three typed languages", in the figure as well.

How is it measured? Programs accepted at each level, their survival on probation, engine calls per use falling to zero, execution time falling with practice. These belong in an objective (section 2).

## 5. Feasibility and scope

It is too broad for one Pathfinder as written: six predictions, four kinds of mind, two robots, three levels of self-coding and a frontier, three sources of gaps with a theory of creativity, governance with user studies and a conformity body, five adult studies, three groups of children in waves plus corpora. Stage 1 has no implementation section, but "how feasible is it" and "attainable" are in the criteria, and the breadth is visible on the page. The shared task is the mitigation and it is a good one. A core and stretch marking in each objective would show the authors know where the edge is.

What to cut or demote first, in this order, keeping every partner:

1. The second robot as a full replication. Keep UHH for neural grounding and a port of the what-question stage in O1; take it out of O7.
2. Reflection as a prediction for children and adults, and most of the "Three sources of gaps" paragraph. Keep the three sources in three sentences, keep comparison (e) and "some from reflection" as a stretch, and drop variation and selective retention and the definition of creativity. This is the most speculative part and the least measured; it frees six lines and two references.
3. In the adult arm, people with little inner speech and experience sampling become exploratory; aphasia stays.
4. The homesign corpora.
5. Tests per solution in apes (P4), exploratory.
6. The conformity-assessment body in B4, unless one is named.

Do not cut: levels 1 and 2 of self-coding, comparisons (a) to (c) and the engine-less baseline, the crossed adult design, the three levels of cause.

Feasibility evidence is the thinnest part. Two of the three facts that would carry it are TODO (autonomous multi-room operation, a grounding result), and the one measured result shows parity with a rule table. The memory of this project holds numbers that would fill both: tours through three rooms, concepts created from vision-language proposals and recalled across starts. One number each, with the second preprint as the reference, is worth half a point.

## 6. Predicted scores

**Excellence, as the text stands: 4, in a range of 3.5 to 4.5.** Version 1 draft 3b was 4 in a range of 3.5 to 4. The ceiling is higher, because the vision is now memorable and the technology has a concrete product. The floor is unchanged, because an expert in Active Inference, cognitive architectures or comparative cognition each has a one-sentence objection, the task does not test the thesis, there is no worked example, and every criterion is a placeholder. Since the stage-1 cut is set by budget and not by the threshold, 4 is unlikely to be enough.

The three changes that would raise it most:

1. Make the closure claim exact and testable. Two sentences of formal statement; examples in the vision that lie outside the closure; a third level of cause in the shared task; the engine-less robot as the lettered comparison for R6 and typed enumeration without a language model for R1; the three absolute claims scoped, with the missing neighbours cited (structure learning after 2020, world models as code and predicate invention, Soar, ACT-R and CLARION, Dennett's autostimulation), and the thinkers' sentence split in three.
2. One worked example through the four links ending in a typed program, and the two measured facts in the feasibility paragraph.
3. Objectives that measure the thesis: numbers filled; O2 counting additions the baseline cannot represent; a criterion for self-coding; core and stretch marked; the apes framed as minds without a public code with a within-subject criterion; the order of arms and "six predictions" corrected.

With these, 4.5 is realistic and 5 is possible from a reviewer who likes the idea.

**Impact, as the text stands: 4, in a range of 3.5 to 4.** It was 3.5. The figures are now sourced and filled, the regulatory hook is exact, and the grammar-of-change argument is stronger with the typed languages. It is held at the threshold by building blocks that do not include the headline technology, an advisory board with no names, and 1.6 pages for 40 % of the score.

The three changes that would raise it most:

1. Rebuild the building blocks around the new thesis, with typed self-coding as its own block tied to pre-determined change, the interface block resting on when the engine is called, and the general-code frontier excluded from the deployed product in so many words.
2. Name the care provider, the living lab, the robot maker and, if possible, an assessment body; give the on-board budget sentence its number.
3. Use half a page of the free space on what adaptation changes, with one sourced figure on false alarms or abandonment in home monitoring to support "alerts too often or misses what matters", and one sentence on a second market outside care, since the long-term solutions list field and service robots and Impact never returns to them.

With these, 4.5 is realistic.

## 7. Figure 1

It is readable at page width and its structure matches the caption: belief system on the left, engine on the right, four numbered links, development and the four minds below. The red dashed re-entry path is the first thing the eye follows, which is right. The smallest labels come out near 5.5 points on the page; legible on screen, small in print.

Mismatches with the text and suggestions:

The thesis word is missing. Nothing in the figure says "closed under its own types", and the self-coding arrow says "runs in parallel, without language" but not that it extends the types. Add "closed under its own types" under the belief system's title and "new types" on the return arrow, and the figure carries the thesis by itself.

The green "grounding" arrow joins the language models directly to the concept agents, around the interface. It contradicts "the engine is called only where the closure fails" and "supply no likelihoods", and it is not one of the four links. Remove it, or show grounding as what the first what-questions produce through link 4.

The robot never speaks aloud in the figure. The only speech box says "suppressed", and the question to a person leaves from the ethics layer, while in the text it comes from comprehension (an ungrounded word) and from confirmation. Label the box "speech output: suppressed for self-talk, aloud to a person" and draw the arrow to the person from there.

The robot acts only to test. There is no arrow from planning to the world, so ordinary action is absent from a figure whose left half is about situational awareness and planning.

Reflective gaps have no path. All gaps leave working memory at link 1; the text says the engine composes a hypothetical that the belief system cannot answer. A short label on the re-entry path ("also hypotheticals") is enough.

Step 1 floats between the gap label and the language models and is attached to nothing; put it on the gap arrow.

"One spoken question" and "slot type × load" are leftovers; the order of the four boxes differs from the bullets; "Self-coding" should read "Typed self-coding". The four boxes repeat the text and could give their two centimetres to the worked example if space is needed, though the partners will want to see themselves there.

## Not verified

From memory, not checked today: Dennett's autostimulation passage in *Consciousness Explained*; Fodor and Pylyshyn 1988; Soar chunking, ACT-R production compilation, CLARION; DreamCoder (Ellis and colleagues); WorldCoder (Tang, Key, Ellis); VisualPredicator, InterPreT, Ada and predicate invention for bilevel planning (Silver and colleagues); Friston and colleagues on supervised structure learning and on renormalising generative models ("From pixels to planning"); Reflexion and generative agents; KnowRob; Völter, Sentís and Call on covariation in apes; conjunctive causal learning in preschoolers (Lucas, Gopnik and colleagues); Call's published disagreement with Penn and Povinelli; Pyers and Senghas 2009; Schick, de Villiers and colleagues on theory of mind in deaf children; Özyürek's Turkish cohorts with late sign exposure; co-thought gesture (Chu and Kita); orofacial electromyography of inner speech at Grenoble. Each should be checked at source before it enters the reference list. The statement that the stage-1 cut will sit well above the thresholds is an inference from the evaluation form's rule on the budget ratio, not a published figure.
