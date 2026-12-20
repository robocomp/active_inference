# MURMUR Part B stage 1: panel review against the official form (2026-12-14, evening)

Read: `part-b-src.md` (19:28), the rendered `part-b-stage1.pdf` (10 pages, references end at the foot of page 10), `figure1.pdf`, `build.py`, and the two latest reviews (impact advice, H1 assessment) plus the scores of v2 review 2. No file other than this one was edited.

## 0. The form and the rules used

The criteria are taken from the local copy of the official form, `docs/notes/pathfinder-2027/ef_he-eic-pathfinder-open-short_en.pdf` (Evaluation Form, HE EIC Pathfinder Open stage 1, short proposal, V1.0, 16.11.2026), and they match the application template V5.1 in the same folder. The form lists three aspects under Excellence and two under Impact, scores 0 to 5 with half marks, threshold 4 on each, weights 60 % and 40 %. It instructs evaluators to judge the proposal as submitted and not on its potential, and to reflect shortcomings in the score. It also states that after evaluation an overall threshold is set so that the budget requested by invited proposals is as close as possible to 2.5 times the available budget and never below 2 times.

Checked online today, from secondary sources only (Zabala, TCD, FFG pages, and a search summary): stage 1 deadline 25 February 2027, stage 2 on 16 September 2027, indicative budget 166 million euros, grants of up to 4 million considered appropriate. The same sources say that the composition of the consortium is not assessed at stage 1, and one says the consortium information and letters are not made available to the evaluators. I did not reach the Work Programme text itself, so these points are unverified at source. They matter for section 5 below.

What the cut means, from the form plus arithmetic: 2.5 times 166 million is about 415 million, which at 3 to 4 million per proposal is roughly 105 to 140 invitations. Recent Pathfinder Open calls received well over a thousand proposals (unverified, from memory). The cut will therefore sit near 4.5 weighted, and possibly higher. A proposal at 4 on both criteria passes the thresholds and is not invited.

## 1. Scores by aspect, as a panel would write them

Scores are given twice where the placeholders change them: as written (the PDF prints 17 TODO markers and 12 CHECK or NOTE markers), and with the placeholders filled by defensible content.

### Excellence, aspect 1. "Vision of radically new technology and the potential solutions it would enable in the long term: how convincing and well-defined?"

Score 4.5 as written and filled.

Strengths a panel would write. The vision is concrete and memorable: a robot that keeps learning after deployment and acquires notions its designers did not give it, illustrated by three examples (owning, exceptions, wishes) that a non-specialist understands at once. The vision is well defined and not only desirable, because the proposal names the limit of present systems (a belief system closed under its own types), the mechanism that overcomes it (four links between a parallel belief system and a serial engine) and the bounds under which the robot may change. Safety, privacy and accountability are part of the vision and not an annex.

Weaknesses a panel would write. The list of seven long-term solutions is broad, and two of them (robots for rescue work, measures for aphasia) are asserted and not supported later with the same care as assistive robots. The vision of a technology is interleaved with a question about minds in general, and some evaluators will find that the technological vision alone, a language model serving a belief system, is an ambitious integration and less clearly a radically new technology. No horizon in years is given for any of the long-term solutions.

### Excellence, aspect 2. "Science-towards-technology breakthrough: how novel and ambitious with respect to the state of the art, and how feasible?"

Score 4 as written, 4.5 filled, in a range of 3.5 to 4.5.

Strengths. The breakthrough is stated in concrete and refutable terms: one hypothesis, one distinctive prediction (the dissociation of P1 and P2 in the same learner), seven named rivals each with the comparison that decides it, and a rival baseline built by a partner that does not hold the thesis. The state of the art is recent and specific, and the differences claimed against code-writing agents and against structure learning in Active Inference (generative model for every new type, probation by evidence, hand-over to a parallel system) are precise. Preliminary evidence is given with denominators, and the proposal says plainly what its replay result does not yet show.

Weaknesses. Feasibility is the main one. All measurements are from simulation, and the only run of the gap-to-candidate pipeline concerned causes inside the closure, where a 12-billion-parameter model did no better than a hand-written rule table (4 of 7 each). No candidate has yet been tested by acting, compiled or kept on probation, so the breakthrough itself has no preliminary result. The work plan implied is very wide for one Pathfinder grant: studies in great apes, in three groups of children including a rare cohort, in adults and people with aphasia, two robots, a normative-reasoning layer and a validation apartment. The statement that a fixed-type system cannot add a type is true by construction, so the announced proof adds little, and the claim that carries the risk (that a typed program space cannot be searched in useful time without a language model) is left to comparisons (b) and (g) and is where DreamCoder-style library learning, cited as R6, is a serious competitor. The link from the ape, child and clinical studies to the technology rests on one "For the robot" sentence each, and the design options they select are ones the robot experiments could select alone. Prior work on robots with inner speech is not cited (see 3.6). The text is dense for a mixed panel: six predictions, seven rivals and seven comparisons in under five pages, with visible editorial markers.

### Excellence, aspect 3. "Objectives: to what extent specific and attainable? How relevant for achieving an experimental proof of concept or the validation in the lab of the technology?"

Score 3 as written, 4 to 4.5 filled.

Strengths. Seven objectives, each with one primary criterion announced as quantitative and preregistered, each assigned to a partner. O2 defines success against an independent baseline that cannot represent what the robot adds, which is the right proof of concept for the thesis. O7 is a validation in an apartment the robot was not designed for, compared with the same robot without the engine, which is what the form asks.

Weaknesses. As submitted, no objective states a number: twelve quantities read "[TODO: N]" or "[TODO: effect size]". Under the instruction to evaluate as submitted, the panel cannot judge specificity or attainability, and this alone holds the aspect at 3. The opening sentence says each objective marks its core and its stretch, and only O2 marks a core and only O2 and O7 a stretch. O3 to O5 are objectives of comparative, developmental and clinical science, and their relevance to "an experimental proof of concept of the technology" is stated in one clause ("decide whether the technology rests on a principle of minds or on one architecture"), which a technology evaluator will not accept as relevance. Seven objectives across four populations and two robots raise the attainability question again.

### Impact, aspect 1. "Long-term global problem: how significant, pressing and critical?"

Score 4.5 as written and filled.

Strengths. The problem is quantified from primary institutional sources (UN, Eurostat, Commission, OECD, IFR) and each figure is tied to the argument: the workforce gap, the share of care given at home, and the contrast between 20 million domestic robots and 536 care robots sold. The step from the size of the gap to the reason technology has not helped (every home differs) is argued and not assumed. Urgency is dated by two regulations that apply to machines that keep learning.

Weaknesses. The problem is called global and argued almost wholly with European and OECD figures. The claim that lack of adaptation is the common cause of failure rests on two studies, one from 1993 and one of a small social robot, while cost and manipulation are conceded only later in 2.2. One source is from 2007. The marker "[CHECK figures at source]" is printed.

### Impact, aspect 2. "Potential of the envisioned technology to contribute to the solution: to what extent can it provide the necessary building blocks?"

Score 3.5 as written, 4 to 4.5 filled.

Strengths. Five building blocks, each mapped to an objective and to a class of user, answer the question in the form's own vocabulary. The proposal says what it does not solve (manipulation, hardware cost) and names the existing technologies that complete the solution, as the template asks. The regulatory block is original: a fixed grammar of change examined with an assessment body as "change determined in advance", with a written opinion as a result.

Weaknesses. Every organisation that would make the potential credible is a placeholder: the assessment body, the care provider and the robot maker. The consortium is six academic groups and the text names no user. The chain from "the robot learns what is usual in this home" to relief of the care workforce is measured only by whether staff judge alerts warranted, and no estimate is given of the share of care work this could take. Running the models on board, on which the privacy block depends, is asserted in 1.2 and marked as unmeasured in 2.2. The extension to agriculture rests on doctoral networks whose link to this project is not shown, and the benefits for aphasia rehabilitation and for early intervention in deaf children are plausible and one step removed from the technology the form asks about.

## 2. Overall scores and the cut

As written, with the markers printed: Excellence 3.5 (range 3.5 to 4), Impact 3.5 (range 3.5 to 4). I expect it to fail at least one threshold. The reason is procedural more than scientific: evaluators are told to score what is submitted, and unspecified objectives and unnamed organisations are exactly "missing or incomplete information".

With every placeholder filled by defensible numbers and real names, and nothing else changed: Excellence 4.5 (range 4 to 4.5), Impact 4.5 (range 4 to 4.5), weighted 4.5 (range 4.0 to 4.5). This passes both thresholds. Whether it passes the stage-1 cut is uncertain: 4.5 is my estimate of where the cut falls, so the proposal would sit on the line. To be safely above it, one criterion must reach 5, and the realistic candidate is Impact, because its remaining weaknesses are named organisations and one measured fact, while those of Excellence are structural (breadth, simulation-only evidence). The five changes in section 4 are chosen with that in mind.

## 3. Consistency check after today's edits

### 3.1 Contradictions

The sentence opening 1.3, "Each objective has one primary quantitative criterion ... and marks its core and its stretch", is false for O1 and O3 to O6. The next sentence, "Together the seven objectives test H1", is contradicted by the one after it, which says four of them build the technology (O6 tests nothing in H1).

"New in kind" has two meanings. In the shared task it is a relation between relations. In O2 it is "types, metaconcepts or affordance programs". "Its limit" lists "sequencing known affordances" among the operations inside the closure, and an affordance program is described as composing core motion primitives, so a reader can argue that the third item of O2 lies inside the closure and that baseline (g) can represent it. H1 was narrowed today to relations over relations, while the closure paragraph still lists four things outside (new attribute and relation types, relations over relations, negation, goals), and the three examples of the vision are of the wider kind (owning is a first-order relation type). The robot can therefore meet O2 without testing H1. Say so, or restrict O2's primary criterion.

The worked example ends "confirmed with the staff". "Governed growth" says every addition about a person requires confirmation by that person or a legal representative. The exception concerns resident 3.

Comparison (g) is "the same robot without the engine", and the next sentence says UHH builds (g) independently and works on a second, table-top robot. It is not clear on which robot and software the baseline runs. O7 uses "the same robot without the engine" again.

"Its operations ... never add a new type" stands two sentences before "In CORTEX today kinds of thing are data", and "Typed self-coding" says CORTEX already creates kinds from vision-language proposals. The reader cannot tell whether a kind is a type. The text uses type, kind, notion, concept, structure and schema without fixing which are the same.

"Everything the engine produces is a program in one of three typed languages" is followed, among the five rules, by "the engine's output is only ever a typed program or a sentence", and step 2 has the vision-language model proposing names.

Feasibility states as fact that the 26-billion-parameter engine "runs on an embedded robot computer". Section 2.2 carries "[TODO: measured on-board budget]". The 0.9 s per answer has no hardware attached. The project memory notes a measured footprint of 21 to 23 GB for that model on a 32 GB Orin (from the memory index, unverified against logs), which leaves little for perception, and the previous review removed a sentence admitting this. The claim needs the measurement or a weaker verb.

1.1 says the models run "on the robot or on a device in the home". B2 says "on the robot".

R3 is called "undirected exploration" and cites the Active Inference paper that defines the robot's own planner, which step 4 uses to choose actions by expected information gain. The rival is exploration directed by uncertainty without a typed question, and the label should say that.

### 3.2 Terms used before definition, or under several names

"Language agent" appears in step 2 with no introduction (the figure shows it, and "CORTEX's language agent" comes two pages later). "Active Inference" is used in the thesis of 1.1 and explained in 1.2. "Affordances" is never glossed. "Closure" is defined in 1.1 and redefined in the H1 paragraph, which is acceptable, and "public compositional code" is used in 1.1 and defined in 1.2.

One measure has four names: "typed search", "typed exploration", "search by kind", "searches according to the kind of violation". The mechanism has four: "the connection" (throughout), "the interface" (B2 only), "the loop" (2.2, last paragraph) and "the inner voice". "Core" has four senses: the belief system ("the core we build on"), the designed concept agents ("The core"), "the core of the technology", and the core of an objective. "Two kinds of mind" heads a paragraph of 1.1 and "Four kinds of mind" a paragraph of 1.2, with different meanings.

### 3.3 Leftovers from older versions

The header comment still calls P1 to P4 the core predictions, while the text now makes P1 and P2 distinctive and P3 to P6 secondary, and it keeps the abbreviation PBS, which the text never uses. Comparison "(e) Reflection, for P5." has no design at all and reads as a stub. The clause on auditory verbal hallucinations survives in "What the robot experiments give the science" although no study addresses them, a point the impact advice already made for Section 2. B5 lists "the falling cost of each" addition, a measure defined nowhere else. `build.py` holds twelve unused references (manso2010, gauvain2013, ma2024, wilson1997, piriyakulkij2024, detinguy2025, pipitone2021, huang2022, crosby2020, webb2023, campbell1960, runco2012). They are not printed. The printed reference list ends with "[CHECK all against sources before submission]" and reference [10], Bustos et al. 2019, prints "[CHECK]".

### 3.4 Repetition (each costs lines on a full page)

"The engine is called only where the belief system cannot explain or plan" appears four times (thesis, fourth long-term solution, end of "The connection", B2). "Runs without the engine" or "without language" appears at least six times (thesis, H1, step 4, after the example, O2, the adults' "For the robot"). The inner voice is defined in the thesis, again in the H1 paragraph and again in step 3. "Whether the engine is needed at all" appears in the robot study heading, at the end of Feasibility and at the end of "Partners, risks and contribution". "Notions its designers did not foresee" and its variants appear five times across 1.1 and Section 2. The three levels of cause are defined in "How it is tested" and re-glossed in the figure.

### 3.5 Numbers

Internal agreement is good where numbers exist: three tours and 18 legs, nine months and month 9, ages three to seven in text and figure, five rules, three languages, seven objectives, seven comparisons, seven rivals, and the predictions per study in the figure match the text. Three points remain. Two language models (26 and 12 billion parameters) are still used for two results, and the second is the only result on the pipeline. When the TODO numbers are filled, the weeks of grounding in O1, the weeks of probation in O2 and the weeks of O7 must fit inside each other. The 1.1 million strokes and the 30 % with aphasia are multiplied implicitly, and the aphasia source, as I recall it, concerns ischaemic stroke only (unverified).

The Impact figures agree with what I remember of the sources (UN 10 % to 16 %, 30.8 to 38.1 million people needing care, 6.3 and 1.6 million workers, 13.5 million and 60 % for the OECD, Machinery Regulation from 20 January 2027, Article 43(4) of the AI Act). All of this is from memory and unverified today. The 536 care robots and the 69 % at home I could not check at all.

### 3.6 References cited for claims they may not support (all from memory, unverified)

Thompson, Oden and Boysen 1997 carries "language-naive chimpanzees" in its title. The text cites it for chimpanzees "trained with tokens" learning what untrained ones do not. A comparative reviewer will raise the title against H1, and the untrained comparison comes mostly from Premack's earlier work.

Sumers et al. 2024 is a framework paper for language agents. It is cited for the criticism that such agents "do not know what they do not know" and are put in charge of perception they do not model, which it does not argue.

Özyürek 2014 is about the comprehension of speech and gesture together. It is cited, with Chu and Kita 2011, for self-directed gesture carrying part of the re-entry. Only Chu and Kita supports that, and this is the partner's own paper, which she will read first.

Christoff et al. 2016 is about mind-wandering as spontaneous thought. It is cited for a mature engine composing hypotheticals the belief system cannot answer.

Grandchamp et al. 2019 presents the dimensions of inner speech. In "Typed self-coding" it is cited for the condensation of inner speech as a skill is mastered, which is Vygotsky's claim and not a result of that paper.

Fedorenko, Piantadosi and Gibson 2024 is cited for preserved reasoning in aphasia. Its thesis, that language is a tool for communication and not for thought, is the strongest current position against H1 and appears nowhere among the rivals. A panel member who knows the paper will note the selective use.

Friston et al. 2017 under R3: see 3.1.

Missing: robot inner speech has prior work (Pipitone and Chella 2021 is in `build.py` and unused, and Steels 2003 is cited only for re-entry). A cognitive-robotics evaluator will expect one sentence that separates MURMUR from it.

### 3.7 Words and constructions the owner dislikes

"Honest" does not occur. "Arms" does not occur. There are no dashes used as punctuation.

Semicolons remain in two sentences of "Partners, risks and contribution" (four in the list of partners, four in the list of risks), in the Secondary lines of O1 and O2, and in reference [68]. They separate list items and not full sentences, but the partner list uses them to join elliptical sentences ("UGA brings ...; MPI, research on ...").

Aphoristic sentences that remain: "The robot invents a skill in words and perfects it without them." "They decide which candidates are considered, but they do not decide which are true." "Type checking guarantees form." "These workers are not in sight." "An infant has to acquire its words. The robot starts with them ... and this saves it the years." "What is missing is a way of learning that is open in what it learns and fixed in the form the learning takes."

Colon constructions of the aphoristic type: "is not a counterexample: it is a large parallel system", "They will not foresee every case: a relation built from harmless words", "Agriculture is the clearest case: every farm", "The work a home robot could take from carers is ordinary: noticing", "meets a problem of time: a child needs years".

## 4. The five changes that would raise the score most, each with its cut

### Change 1. Fill every number in 1.3 and remove every printed marker (Objectives from 3 to 4 or 4.5)

No space is needed. The numbers must come from the partners and from a power calculation, and the forms below are suggestions with invented values.

O2: "at least 5 accepted additions of a new attribute type, relation type or metaconcept that baseline (g) cannot represent, each surviving 4 weeks of probation and then used without engine calls". O5: "a load by level interaction of at least d = 0.4, the smallest effect of interest fixed in the preregistration". O6: "at least 80 % of non-expert users".

Replace the first two sentences of 1.3 with: "Each objective has one primary criterion, to be preregistered. O1, O2, O6 and O7 deliver the proof of concept and the laboratory validation of the technology, whatever O3 to O5 find. O3 to O5 test H1 in great apes, children and adults, and each selects one design option fixed in advance: the kind of engine (O3), when the robot asks a person and when it answers itself (O4), and what can run with the engine switched off (O5)." This removes the false "core and stretch" sentence, answers the form's question on relevance, and costs about one line, paid by deleting "Together the seven objectives test H1."

### Change 2. Name the user, the maker and the assessment body, with what each has agreed (Impact, aspect 2, from 4 to 4.5 or 5)

Secondary sources say evaluators do not see the letters, so the names must be in the text to count. Suggested wording for the last paragraph of 2.2: "[Provider], which serves [N] people at home in [region], has agreed to host the validation of O7 and to take part in the Transition project as first user. [Maker] supplies the platform, and [body], a notified body under the Machinery Regulation, has agreed to give the written opinion of B4."

Cut to pay for it: in "Beyond care", the two sentences on the doctoral networks GreenBots and SWEET (about three lines, with their CHECK marker). They show training and not potential, and they are the least supported claim of the section.

### Change 3. One measured fact about the engine on the robot, and one from the real robot (aspect 2 of Excellence, and B2)

Replace "The project's engine is a 26-billion-parameter open language model that runs on an embedded robot computer" and the TODO of 2.2 with one measured sentence in each place, for example: "The project's engine is a 26-billion-parameter open language model. On the robot's 32 GB embedded computer it occupies [N] GB and answers in [N] s with perception running." If the two do not fit together today, write what was measured and move the claim to O7 as a target. Add the real-robot fact that the CHECK asks for, and the grounding result.

Cut: the sentence on the self-optimising controller (10.1 s to 5.3 s), which is evidence for learning without language and not for the breakthrough, and the clause "which shows that it already produces well-formed typed output under a grammar, the form every candidate program takes", shortened to "under the grammar that every candidate program will use".

### Change 4. State the claim that carries the risk, and make "new in kind" one thing (aspect 2 of Excellence)

In "Its limit", replace "No amount of data or size takes the system there by its own operations. ... UEx will prove this for the model class of CORTEX (O2)." with: "That a system of fixed types cannot add a type is true by construction, and UEx will state it formally for CORTEX (O2). The open question is one of search. Without a code that already carries structure, the space of typed programs may be too large to search in the time a robot has, and comparisons (b) and (g) measure this."

In O2, replace "(types, metaconcepts or affordance programs)" with "(attribute types, relation types or metaconcepts, and affordance programs that use them)". In the worked example, replace "confirmed with the staff" with "confirmed with the resident". In (g), write "the same software without the engine, on both robots, with the structure learner built by UHH".

Cut: the last sentence of "Typed self-coding" ("Learning as writing programs has been proposed for children ... as a skill is mastered"), about three lines. It removes one of the weakly supported citations and repeats what P6 and the adults' study already say.

### Change 5. Close the two gaps in the positioning that an expert will find (aspect 2 of Excellence)

Add to "State of the art", after the sentence on cognitive architectures: "Robots have been given inner speech to make their decisions transparent {pipitone2021}, with the speech describing rules the robot already has and adding no type." (My description of that paper is from memory and must be checked.) Add to "Competing hypotheses", inside R1 or as its variant: "The strongest current form of this position holds that language serves communication and not thought {fedorenko2024}. It predicts no selective cost of suppression or of aphasia for causes new in kind."

Cut: in the same paragraph of the state of the art, the clause "and children's questions {chouinard2007} and exploration {schulz2012} and curiosity about gaps in knowledge {loewenstein1994} are well studied", which positions nothing, and one of the four repetitions of "called only where the belief system cannot explain or plan" (the last sentence of "The connection, step by step" can lose its first half).

A further cut is available if the Work Programme confirms that consortium composition is not assessed at stage 1: the partner list that opens "Partners, risks and contribution" (three lines, with its semicolons) earns nothing, since every partner's role is already stated in the studies.

## 5. What must be done outside the text, in priority order

1. Letters of commitment from all six organisations, on letterhead, on the Portal template, concatenated as the annex. The template states that a proposal without them is ineligible. MPI is still "to approach" and UHH and ULE "to be confirmed" in the header of the source. This is the only item that can remove the proposal before it is read.

2. Read the Pathfinder Open section of the EIC Work Programme 2027 itself on the Funding and Tenders Portal. Confirm the stage-1 rules I could only take from secondary sources: whether evaluators see consortium information, whether Part B may name partners and people, the maximum grant, and the consortium rule (at least one entity in a Member State). Confirm that a UK entity is eligible for funding in this call (I believe so, unverified).

3. Names and agreements for Impact: a care provider, a robot maker and an assessment body, each with a short written statement of what it will do, so that the sentence of change 2 can be written truthfully.

4. Partner confirmations behind each CHECK. UStA: where the apes are and how many (St Andrews keeps none itself, unverified). MPI: access to deaf children with late access to a sign language, and where. UGA: the aphasia design and the clinical wording. UHH: acceptance of baseline (g) and of the learned core, and whether UHH is in fact a partner of the SWEET network if that sentence stays. Each partner should approve its own paragraph and the effect size or count in its objective.

5. ULE: the arrangement with the normative-reasoning group in a form that can be written without naming it, and one ULE publication to cite. Check that Part A and the letters do not name the group either.

6. The numbers the text promises: the on-board measurement of the engine with perception running, one fact from the real robot, one grounding result, and version 2 of the preprint posted so that the cited figures are public before the deadline.

7. The generative-AI disclosure. The template requires applicants to state which tools were used and how, to verify every citation, and to list the sources. Decide the wording and where it goes, and check all 81 references at source, starting with the seven listed in 3.6 and the figures of 2.1.

8. Part A: abstract, budget within the ceiling, and the ethics self-assessment, which here covers non-human primates, children, deaf children, adults with aphasia, personal data in homes and a learning robot near vulnerable people. Ethics approvals are not needed at stage 1 (unverified), but the plan for them will be asked at stage 2.

## Not verified

The Work Programme 2027 text itself was not reached, and every call rule not in the two local PDFs comes from secondary web pages. Submission volumes of earlier calls, the UK's eligibility, the location of the apes, and every statement about the content of a cited paper or source figure are from memory. The memory-index figure for the engine's footprint was not checked against logs. The feasibility numbers in the proposal (0.98, 18 of 18, 12 of 12, 276 of 279, 70 of 72, 2,610 records, 4 of 7) were not checked against run data.

Sources consulted online: https://www.zabala.eu/news/eic-pathfinder-open-2027/ and https://www.tcd.ie/physics/funding/news-and-active-calls/eic-pathfinder-open-2027/ and search summaries citing https://www.ffg.at/europa/heu/eic/calls/pathfinder_open_2027.
