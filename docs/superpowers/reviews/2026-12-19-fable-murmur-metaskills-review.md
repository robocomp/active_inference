# MURMUR Part B stage 1: review of the metaskill extension against the official form (2026-12-19, 17:38 build)

Read for this review: the rendered `part-b-stage1.pdf` (10 pages, Figure 1 included), `part-b-src.md` for exact wording, the stage-1 evaluation form, the outside evaluation `MURMUR_Pathfinder_Evaluation.md`, the presentation research, and the first half of the 12-16 panel review. No proposal file was edited. Only this file was written.

As instructed, every placeholder and marker is treated as filled with a plausible value, and references are not verified. Everything said below about the content of papers that the proposal does not cite (Byrne and Russon, Emerson and Miyake, Fernyhough and Fradley, behaviour-tree libraries) is from memory and unverified. The owner should check each before using it.

## 1. Scores

### Excellence: 4.5 (range 4 to 4.5)

- **Vision: 5.** The first paragraph is concrete, a non-specialist follows it, and the new sentence on a skill that works on other skills ("doing any of its rounds in another order when a resident is asleep") lets the vision end in action and not only in knowledge. The limits on change are part of the vision. Shortcomings are minor.
- **Science-towards-technology breakthrough: 4 to 4.5.** Novelty is clear and the four-part claim can be checked against each cited system. Seven rivals each have a study that separates them. Two things hold it below 5. First, the evidence concerns new kinds in an existing schema, and nothing yet concerns a relation over relations or a metaskill (the text says so itself). Second, the procedural extension is defined well for the robot and badly for the behavioural studies (finding W1), and its novelty sentence against skill libraries overreaches (W3).
- **Objectives: 4.5.** Specific, dated, each with a partner and a number, attained when the preregistered test is run. Shortcomings: O2's primary criterion is now two thresholds in one sentence, the procedures have no counterpart of "no planted false cause accepted", and the procedural form is announced for O3 to O5 in the preamble but appears in none of their criteria.

**The single change most likely to raise Excellence:** define a procedure over procedures behaviourally by transfer, and replace the two behavioural examples (W1). As written, a comparative psychologist on the panel can say in one line that the "new in kind" procedural level is passed by any animal with feedback control, and that sentence would be read as a flaw in H1 and not in an example. (If placeholders were not ignored, the answer would be one measured result beyond the closure, as every review since 12-14 has said.)

### Impact: 4.5 (range 4 to 4.5)

- **Long-term global problem: 5.** Significant, pressing and critical are each answered with a sourced figure, and the two regulations give a date.
- **Potential to provide building blocks: 4 to 4.5.** The chain from new notions to carers' time is stated, O7 measures it with staff blind to the robot, the project says what it does not solve, and the route goes through residences with named first users. The metaskill extension helps here more than anywhere: an alert is knowledge, and help is a skill. Shortcomings: the section never uses the extension it now has (the lunch example in 1.2 ends in the robot doing something for the resident, and 2.2 still speaks mostly of alerts and reminders), and the opinion of the assessment body is a deliverable of B4 without being a criterion of O6.

**The single change most likely to raise Impact:** one sentence in "What the technology changes" that names the exception-handling metaskill as the thing that saves staff time, tied to O7's secondary measure. Proposed wording, replacing "New notions let the robot adapt to each household, which makes its alerts and help more relevant and reduces the configuration work and the burden on carers.":

> New notions make the robot's alerts fit each household. New metaskills let it handle the exceptions of each household with skills it already has, which is the work staff would otherwise do by hand. O7 measures both.

The length is about the same as the sentence it replaces.

### Overall

Weighted 4.5. Both thresholds are passed on my reading. The margin over 4 on Excellence is thinner than on 12-16 because the extension added one exposed claim (W1) and one overreaching sentence (W3). Both are removable with text.

## 2. The metaskill extension

### Verdict

It strengthens the technology and the impact, and it mildly dilutes the science unless three things are fixed. Keep it. Make it asymmetric: central in the robot (O2, O7), secondary in adults and children, exploratory in great apes.

### What it adds

1. A robot proposal that spoke only of concepts left the reader asking what the robot does with them. The lunch example now ends in an act, and the closing sentence ("the next exception, for another routine or resident, is recognised from a single failure and handled with skills the robot already has") is the best statement of practical value in the document.
2. The symmetry is clean. A metaskill is to an affordance what a metaconcept is to a relation. The terms box says so in one sentence and the closure paragraph lists both.
3. The motor core gives the safety argument a floor. Rule (a) and "no new skill can make the robot move faster or push harder" now follow from the architecture and are not only promised.
4. For children and adults the procedural form connects to an older literature than the causal form does. Private speech was first studied in children solving procedural problems such as tower tasks, and it rises with difficulty there. Verbal interference in adults has been shown to hurt task switching and rule use. Both would support the procedural form in O4 and O5 (from memory: Fernyhough and Fradley 2005, Emerson and Miyake 2003).

### Coherence with H1 and the closure argument

**H1.** The sentence "To close such a gap with a relation over relations or a procedure over procedures, a mind needs a compositional code learned from other people" is coherent as logic. As an empirical claim the procedural half is much more exposed than the relational half. Skill learning is the textbook case of learning without words. Great apes are described as running hierarchical food-processing programs in which a subroutine is repeated until a criterion is met (from memory: Byrne and Russon 1998 on gorillas). A reviewer will read H1's procedural clause against that background.

The defence exists and the text does not make it. What H1 denies is not hierarchy or iteration in the execution of an action. It denies an abstraction with a procedure-valued variable, which shows only when the learner applies it at first trial to a procedure it was not learned on. The relational form already has this safeguard for apes ("test transfer to new elements"). The procedural form needs the same sentence.

**The two behavioural examples do not operationalise the definition.**

- "Repeating one step until a part moves" is closed-loop persistence. A rat pressing a lever until food arrives does it. If this item stands for "new in kind", apes pass it, and by the proposal's own outcome table "H1's claim that the code must be public fails" for a reason that has nothing to do with H1.
- "Undoing another sequence in reverse order" is better, but any single execution of it is a new sequence of known actions, which is the definition of the combined level. Only transfer to a second sequence separates the two.

**The closure argument.** Two points.

- The terms box defines a type as "a form of program that a system can represent". The motion language is designed with a metaskill form, and Figure 1 lists metaskills under typed self-coding. A reader can conclude that the designers supplied the second-order schema and the robot fills in instances. The answer is in the box ("not yet part of that learner's parallel system") but it should be said once in "Typed self-coding": the forms belong to the engine's languages, and the belief system has none of them until one is compiled.
- Rule (b) says the motion language "always terminates". "Its limit" lists "repeat any procedure until a condition holds" as a procedure over procedures. Unbounded repetition and guaranteed termination cannot both hold. Say "repeat a bounded number of times until a condition holds", or drop the repeat example, which W1 asks for anyway.

**The listing.** `on_exception(r: Routine, s: Affordance)` takes one robot skill and one routine. In the metaconcept above it, a routine is a regularity of the resident (`predicts not holds(r)`). In the metaskill the same `r` is executed (`else r`). So `Routine` is both a predicted regularity and a robot procedure, and a careful reader sees a metaskill with one procedure argument, which is a callback. Fix inside the listing with no added lines: `do offer(s, person(r)); if accepted then s else serve(r)`, and in the sentence below it say "the metaskill takes any routine and any skill of the robot". `exception_active` is also never defined. `pre exception(r, c) and c` would use what the metaconcept just introduced.

### Coherence with the objectives

- O2: "at least 5 of 10 planted causes and 3 of 6 planted procedures" is a conjunction under a preamble that says each objective has one primary criterion. Either call the procedures co-primary, as O7 does for its second measure, or state the criterion as "8 of 16 planted additions new in kind, at least 3 of them procedures".
- O2 has "no planted false cause accepted" and nothing equivalent for procedures. The procedural counterpart is cheap to state: "and no planted procedure that violates a norm accepted".
- Comparison (g) "should learn the first two levels and not the third, for causes and for procedures". If UHH's structure learner is given a language without procedure-valued arguments, its failure is by construction and a panel will say the baseline cannot win. The text already separates construction from search for relations. One clause would extend it: "(g) searches the same typed languages as (b) under the same time".
- O7: "additions new in kind (types or metaskills)" is consistent.
- O1: the new secondary on the robot's model of its own capacities is well placed and measurable.

### Is the procedural form convincing for each population, and does it overload the studies?

- **Robot.** Convincing, and it belongs in the primary criterion. This is where a metaskill is a typed object that can be counted.
- **Adults (UGA).** Convincing and nearly free. The study already has participants practise "the procedure learned in the shared task" for the electromyography measure, so a procedure is already in the design. With 120 adults a secondary test has power.
- **Children (MPI).** Plausible, and it fits the private-speech tradition. The load is the concern. Children of three to seven, three cohorts, two waves, a language battery, a non-verbal ability measure, the relational task and private-speech coding already fill a session. A second task form with three levels risks the primary measure. State it as run in the second wave only, or in the hearing cohort only.
- **Great apes (UStA).** This is where the extension can hurt. With about 15 apes and d = 0.8 the primary test is already at the edge, and the procedural form doubles the trials per animal. The prior evidence on ape action hierarchies makes a pass likely on badly chosen items. Box-opening sequences are also a paradigm apes are good at. Label it exploratory here, with first-trial transfer as the only criterion.
- **Tools excluded.** The exclusion is sound and should be stated with its reason in half a sentence, because a primatologist will otherwise ask why the best-known case of ape procedure is absent: "without tools, so that the level is set by the structure of the procedure and not by the object used".

The preamble sentence "Each study runs the procedural form of the task as a secondary test" overloads as written, because it promises the same thing of 15 apes and 120 adults. Proposed replacement, same length:

> The procedural form of the task is primary in the robot (O2), secondary in adults and children, and exploratory in great apes.

Figure 1's bottom line can keep both forms.

### Is the motor-core and self-model claim sound?

As a design position it is sound, and it is the right one for a care robot. Designed primitives hold the limits, the self-model learns what they achieve in this body, and the engine only composes. Adolph's infants are a good analogy, and O1's calibration on held-out trials makes it testable. Four cautions.

1. "Language can propose new uses of the body, never new capacities" reads as a claim about minds in general, placed between two sentences on infants. A motor-learning reviewer will object that coaching in words does lead people to new capacities. Scope it to the robot: "In the robot, language proposes new uses of the body and never new capacities."
2. The sentence is a colon-free aphorism of the kind the owner's style rules discourage, and it is quoted nowhere else. The scoped version above reads as a design rule.
3. "Before a candidate skill is tried, the robot's model of itself plays it out and rejects what this body cannot do" depends on a self-model that Feasibility does not list among what exists, what is under development or what is new. Add "the model of the robot's own capacities" to one of the three lists.
4. Speed and force limits bound physical harm. The harm a metaskill can do in care is one of order and omission, and the proposal's own first example is of that kind (doing rounds in another order when a resident is asleep). The ethics layer covers it ("checks each planned test and each proposed program"), but rule (a) is the one a reader remembers. Add four words to the Governed growth sentence: "each proposed program, metaskills included".

One open question the text raises and does not answer: on UHH's second robot "the core's generative models are learned by a neural method". Whether the motor primitives there are also learned is not said. If they are, the limits of rule (a) no longer sit below the language on that robot.

## 3. Weaknesses a panel would write, most damaging first

**W1. "The procedural level 'new in kind' is not operationalised. The examples given (repeating a step until a part moves) are within the reach of any animal with feedback control, and a single execution of a procedure over procedures cannot be told from a new sequence of known actions."**

Fix: in "How it is tested", replace from "or a procedure over procedures (new in kind), such as" to the end of that sentence with:

> or a procedure over procedures (new in kind), such as undoing a sequence in reverse order or swapping two of its steps, counted only when the learner applies it at the first trial to a sequence it was not learned on. Hierarchy and repetition within one action do not count.

This adds about 25 words. Pay for it by cutting "a relation between relations is new in kind whether it involves cups, lights or sounds" (15 words, the clause before it already says it) and "for instance looking where an object should be rather than handling the mechanism" (13 words, typed search is defined in the box).

**W2. "The programme is very large for 48 months, and the procedural form adds a second task to four populations."** This is the outside evaluation's point on scale, which still stands and has grown.

Fix: the replacement preamble sentence in section 2 above (primary, secondary, exploratory). No added length.

**W3. "The claim that skill libraries and options 'do not learn procedures that take procedures as arguments' is not accurate. Program-induction systems learn higher-order library functions, behaviour trees ship with retry and fallback decorators, and language models write higher-order code routinely."** The proposal cites DreamCoder as R6's method, and DreamCoder's library learning produces higher-order functions (from memory). The lunch metaskill is also what a roboticist would call a recovery behaviour.

Fix: claim what is new, which is where the metaskill comes from and what it must survive. Replace the sentence with:

> Skill libraries and options in reinforcement learning {options} reuse procedures as units, and program induction can learn procedures over procedures in a language that already has them {dreamcoder}. In none of them does the system find that it lacks one, test it against its own generative models, and keep it only while it predicts.

About 20 words longer. Pay for it by cutting "Robots have been given inner speech to make their decisions transparent {…}, but their knowledge is fixed by the designer and the speech adds no new concept" down to "Robots given inner speech for transparency {…} gain no new concept from it" (saves about 15 words), and by deleting "to our knowledge" hedges elsewhere if any remain.

**W4. "The designers supply the metaconcept and metaskill languages, so the second-order forms are designed in. It is not clear in what sense the robot adds a type."**

Fix: one sentence in "Typed self-coding" after "which its closure prevents it from doing alone":

> The forms of these programs belong to the engine's languages. The belief system has none of them until one is compiled into it.

About 22 words. Pay for it by cutting "The robot invents a skill in words and perfects it without them", which is the same point as P6 and as "run without language" (12 words), and "described above" plus "After they pass the checks" in the sentence before it.

**W5. "The preliminary evidence does not reach the claimed breakthrough, for concepts or for skills."** The outside evaluation's first priority. It stands, the text states it openly, and no wording removes it. The extension widens the gap slightly, because affordance programs written by the engine are listed as new in MURMUR, so the procedural half has no existing component at all. The cheapest mitigation is one clause in Feasibility saying which parts of the motion language exist today (for example, that missions are already written as typed programs under the same grammar, which the 70 of 72 figure supports). The sentence "under the grammar that every candidate program will use" nearly says this. Make it explicit: "Missions are already typed programs over affordances, so a metaskill adds a parameter type and not a new mechanism."

**W6. "O2's primary criterion is two criteria, and the procedural half has no false-acceptance bound."** Fix as in section 2. Net length zero.

**W7. "The illustrative metaskill uses one type for a resident's habit and a robot procedure, and repetition until a condition contradicts guaranteed termination."** Fix as in section 2 (`serve(r)`, `pre exception(r, c) and c`, "bounded"). Net length zero. Small, but the listing is the one place a technical reviewer reads character by character.

**W8. "The motor claim is stated as a universal."** Fix: the scoped sentence in section 2. Net length zero.

**W9. "The impact section does not use the new capability."** Fix: the replacement sentence in section 1. Net length zero.

### Status of the outside evaluation (3.5 / 3.5)

- Priority 1, evidence for O2: stands (W5).
- Priority 2, novelty made unmistakable: answered by the four-part sentence. The new skills sentence reopens it in a small way (W3).
- Priority 3, feasibility separated into existing, under development and new: answered. The self-model and the motion language are not placed in any of the three lists.
- Priority 4, impact pathway: answered. The causal chain, El Cuartillo, Fundesalud, the Cluster and a platform supplier are in the text.
- Regulatory overclaim: answered ("does not settle compliance, but makes adaptive behaviour assessable").
- Agriculture dilutes: answered by the cut.
- Type checking does not establish meaning: answered, with a criterion.
- Programme too ambitious: stands and has grown (W2).
- "Attained whatever the result" does not cover technological feasibility: answered by the readiness-level sentence and the person-as-source fall-back.

## 4. Clarity for a tired generalist

### Hard passages

1. **"How it is tested" (page 3).** One paragraph of about 250 words now carries both forms of the task, three levels each, the control for difficulty and typed search. The procedural sentence is over 70 words with three parentheses. Break the paragraph in two at "In a second, procedural form". Give each level of the procedural form its own short sentence.
2. **The brief box, scientific bullet.** "a public code is needed only for answers that need a relation between relations or a procedure over procedures" is the first thing a reader meets on the science, on page 1, two pages before either phrase is defined. Proposed: "We test whether questions are formed without words, and whether a shared language is needed only for answers of a new kind, such as a rule about rules or a skill that works on other skills." The glosses "a rule about rules" and "a skill that works on other skills" both already exist in the text.
3. **"Its limit", last sentence.** "a parallel system that acquired its code from a public language and runs it one token at a time, a serial machine on a parallel substrate" is for a specialist. It also cites comparisons (b) and (g) three pages before they are defined. Add "(defined under Robot below)" or name them: "the comparisons with enumeration and with a structure learner".
4. **H1 paragraph, end.** "We also make the gap an object of a generative model, and build the connection in a machine that can be taken apart." Two unrelated claims in one sentence, the first opaque. "In the robot the question is itself part of the model, and each link can be removed to see what it contributes."
5. **"What the robot experiments give the science", last sentence.** "The robot's tag for its own sentences corresponds to the attribution of agency in UGA's model, which fails in auditory verbal hallucinations, and re-entry to dialogality." Flagged in three earlier reviews. The final clause has no verb. Cut the hallucinations clause or write "and re-entry corresponds to dialogality".
6. **The merged R4 and R5 bullet.** "and R5, a capable language model is enough, comparisons (a) and (c)" reads as a fragment. "R5 holds that a capable language model is enough, and comparisons (a) and (c) test it."
7. **Risks.** "the levels read as an ordering" and "the design read as an interaction" are statistician's shorthand. "the three levels are then analysed as an ordered scale", "the test is then of the interaction alone".
8. **Page 9, "stays in that niche".** After the cuts "that niche" has no near antecedent. "stays confined to tasks that do not depend on the household."
9. **Comparison (e).** "(e) Reflection, for P5." is still the only comparison with no design.
10. **Page 5,** "the precision learning described above" refers to a sentence three pages back.

### Terms

- **One thing, six names.** "A skill that works on other skills" (page 1), "a procedure over procedures", "procedures over procedures", "a metaskill", "a way of acting on any skill", "affordance programs that take affordances as arguments". Likewise "relation between relations" (6 times) and "relation over relations" (5 times). Pick "between" or "over" and use it everywhere. Use "metaskill" for the robot's object and "procedure over procedures" for the task level, and say so once.
- **The action vocabulary has seven nouns:** primitive, affordance, skill, procedure, routine, way of acting, program. The box defines the first two and metaskill. "Skill" and "procedure" are not defined, and "routine" means a resident's habit on pages 1, 5 and 8 and the robot's own rounds on page 1 and in the listing. Add to the box: "A skill or procedure is an affordance the robot has learned." Keep "routine" for people only.
- **"Core"** now has seven senses: "the core we build on", "The core", "motor core", "core systems", "learned core", "designed, labelled core" in the figure, and "Core: the simulation of the shared task" in O2. Rename the O2 use ("First milestone") and "the core we build on" ("the base we build on").
- **"Typed search"** is defined as "search whose direction depends on which expectation failed", which a generalist cannot picture. The example that makes it clear ("looking where an object should be rather than handling the mechanism") is on the same page but 30 lines later. If W1's cut removes that example, move it into the box.
- **"Typed self-coding", "closed under its own types", "public code"** all appear on page 1 before the box on page 3. The thesis paragraph glosses the second. The brief box glosses neither of the others.
- **"Affordance"** is now defined in the box but used four times before it (pages 1 and 2 and the figure).
- **"Active Inference"** is still used on page 1 without a gloss. Six words would do: "a theory of perception and action as prediction".
- **Figure 1.** The timeline and the four population boxes print at about 5 to 6 pt and now carry more text (metaskills, procedures). The bottom line "One question, one shared task, four kinds of mind" runs the full width in the smallest type of the page.

### Style-rule check on the new text

No semicolon joins sentences in the added passages (the risk list uses them as separators). "Arms" does not appear. The word "honest" does not appear. The four studies are each headed by their own field's question and that framing survived the extension, with one exception: the new preamble sentence "Each study runs the procedural form of the task as a secondary test" gives no field question for the procedural form. For great apes the field question exists and is a good one (whether apes abstract over procedures or only run hierarchies), and half a sentence in the ape bullet would state it.

## 5. Summary

- Excellence 4.5 (4 to 4.5), Impact 4.5 (4 to 4.5), weighted 4.5, placeholders assumed filled.
- The metaskill extension is worth keeping. It gives the technology an output in action, strengthens the safety argument and helps Impact. It exposes H1 on the procedural side, where the prior evidence on animals and on wordless skill learning is strongest.
- Three fixes make it safe: define the procedural level by first-trial transfer and drop "repeat until" (W1), grade its weight by population (W2), and claim novelty in the origin and testing of a metaskill and not in its existence (W3).
- Net page cost of all fixes proposed: about zero, with each addition paired with a named cut.
