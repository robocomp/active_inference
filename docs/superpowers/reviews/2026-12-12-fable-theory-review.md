# Peer review: "The inner voice and fast grounding" (full version and summary, 2026-12-12)

Reviewer: Fable, 2026-12-12. Read in full: `docs/notes/2026-12-12-inner-voice-theory-full.md` (Parts I and II, reference list) and `docs/notes/2026-12-12-inner-voice-theory-summary.md`. Neither file was edited. One code claim was spot-checked (the return value of `update` in `common/ai_belief/recursive_laplace.h`, which is a mean per-point energy as Section 8.5 says). Every literature statement below is from memory, as are the references I propose to add; they must be checked before they enter a paper. References dated after mid-2026 (HUME, BeliefAct, EvoBelief, Skeptic, GLANCE, Pathak and Krishna, and the other 26xx arXiv items) are beyond what I can verify at all, and I say nothing about their accuracy.

## Overall assessment and verdict

The document is unusually candid about what is built, what is designed and what is only hoped for, its controls (enumerator, uninformative card, held-out world, pass bounds written before the run) are stronger than what most papers in this area use, and Section 11 reports results that go against the authors' interest. The engineering proposal, a surprise ledger that opens questions, a language model that only names candidates, and the belief system's own evidence as the acceptance test, is sound and worth building. The theory wrapped around it is not yet at the level of a top cognitive-science or cognitive-robotics venue. The central equation says the language model is the prior, while the mechanism of Section 6 fixes its likelihood ratio at one and takes the prior from the owning agents, so contribution 3 and contribution 4 describe two different systems. The sufficiency claim is redefined to a property that is called open-ended, is bounded by the authors' own account, has little room to show a falling curve, and is not tested by any experiment in the plan. The notion of meaning uses Fodor in a way Fodor argued against, and never says which symbol is the one that gets grounded. The speech loop, as specified, is an identity mapping with a tag, and the reasons given for rejecting a global workspace do not hold. The necessity argument leans on comparative evidence that the document's own main authority (Penn, Holyoak and Povinelli) rejects. None of this is fatal to the project, and most of it can be repaired by claiming less and by choosing one reading where the text now holds two. Verdict: **major revision**. As an engineering proposal with a pilot study it would be a minor revision.

## Findings, ranked by severity

### 1. The language model is a prior in Section 5 and has no weight in Section 6

Location: Section 5.1 equation (8) and condition 3, Section 5.3, against Section 6.4 (speaker "self" with likelihood ratio fixed at one, "the prior of each hypothesis comes from the belief of the process that owns it"), Section 6.8 condition 1, and open decision 3 in Section 14.

Problem: Equation (8) and Section 5.3 say the language model's proposal, calibrated by its confusion matrix, is the prior, and that "its weight in the equation is what its record has earned". Section 6.4 says a proposal "moves no belief", that the prior comes from the owning agent, and that the likelihood comes from episodic counts. Under Section 6 the language model contributes only the support of the candidate set, so $p_{\mathrm{LLM}}(m \mid w, c)$ is an indicator function over the proposed candidates and equation (8) reduces to the belief system's ordinary posterior restricted to that set. Open decision 3 shows the authors know the point is unsettled, but Part I is written as if it were settled in favour of the prior, and the summary carries only the prior reading.

Why it matters: Contribution 3 ("Bayesian model selection with a language-model prior") and the title of Section 5 depend on the reading that Section 6 forbids. A reviewer will ask which system the experiments test. The cost estimate of equation (9) also depends on it, because the claim that "the language-model prior reduces the numerator" is false if the prior is flat on the proposed set.

Suggested fix: Choose one. Either (a) state that the language model defines the candidate set and nothing else, call it a proposal mechanism and not a prior, and rewrite (8) with the owning agents' prior on a restricted support plus residual; or (b) keep the prior reading, drop the fixed ratio of one, and say how the calibrated weight enters and how it is protected against the double counting of finding 2. Option (a) matches the evidence of Section 11 and the "may propose and may not decide" rule. If the weight is to become non-trivial later, present that as a staged change with its own acceptance test.

### 2. Equation (8) is Bayes' rule, the stated assumptions are not the ones that carry the risk, and the data are counted twice in the inner-voice use

Location: Section 5.1, equations (6) to (8), the sentence "This independence assumption is the only approximation in the derivation", condition 3; Section 9.3 (content of the request); Section 6.4 (likelihood of "the surprising outcome").

Problems, in order of weight.

First, the derivation is algebraically correct, but it is Bayes' rule with $w$ carried along, so it cannot by itself support the weight the text puts on it ("carried by one equation"). The factorisation in (6) is described as "the order in which the process runs: the words come first, a model is proposed from them, and the data are generated by the model". That describes the language model's sampling process, not the world. In a joint distribution over world structure, $p(m \mid w)$ is the true conditional of the structure given the words. Identifying it with what a language model emits is a second and much larger approximation than conditional independence, and it is the one the document's own evidence speaks against (Section 5.2: foundation models are not calibrated; Section 11.7: the ordering is biased toward world causes). A proposal distribution in the sampling sense and a prior are different objects. With samples from an unknown proposal and no token probabilities, the importance weights that would turn one into the other are not available.

Second, the confusion matrix of Section 5.3 is a likelihood, $P(\text{named} \mid \text{true})$, as in Dawid and Skene. Used correctly it enters as $p(m \mid D, \ell) \propto p_0(m)\, P(\ell \mid m)\, p(D \mid m)$, with the proposal $\ell$ as an observation from a noisy annotator and $p_0$ the robot's base rates. That is coherent, and it is what Section 5.3 in fact describes ("ranked under that matrix and under the robot's own base rates"). But then the language model is treated exactly as the person who reports a fact, and the distinction of condition 1 (words that propose go in the prior, words that report go in the likelihood) disappears: both are speaker likelihoods. "Uniform over the proposed candidates before any record exists" is also not a calibrated prior, it is a flat one on a support chosen by an uncalibrated source.

Third, conditional independence fails in the main use. In Section 9.3 the request contains "the story of the failed record, the facts before and after, the owning agents' current beliefs" and an image. The context given to the model is therefore a function of $D$. Any ordering or weight the model returns is already conditioned on the surprising outcome, and Section 6.4 then multiplies by the likelihood of the same outcome. Condition 1 covers a person's factual report and misses this case. The same holds when a person describes an object while looking at it. The fixed ratio of one hides the problem today and it returns the moment open decision 3 is answered with yes.

Fourth, the posterior over causes is computed on the outcomes that triggered the question. Conditioning on the trigger inflates the evidence for "something changed" (a selection effect on the question, distinct from the one in Section 6.6).

Fifth, $m$ ranges over "the definition of a new kind, a cause of a failure, a conditioning variable or a relation". "The door is shut now" is a state hypothesis, not a model with parameters to marginalise, and under the definition at the end of Section 5.1 a single confirmed state hypothesis would count as grounding the word "shut", which contradicts the stricter definition of predicate grounding in Section 5.4 (two rates calibrated on a held-out world).

Sixth, "This is the architecture of Wong et al. (2023)" overstates the match. In that work the language model translates sentences into a probabilistic program and inference runs there; the translation is not a prior over models that the data then reweigh. Closer formal precedents exist and are missing (finding 17).

Suggested fix: Present (8) as a definition of the comparison, not a derivation. Separate three objects in the notation: the robot's base-rate prior, the annotator likelihood of the language model's output, and the marginal likelihood of the data. State the two real assumptions (the model's record is stationary and transferable across contexts; the prompt contains no data that also enter the likelihood) and say what is done when the second fails, for example a prompt built only from pre-outcome facts, or a held-out split of the record. Give the residual's prior mass a stated origin, since everything downstream depends on it. Restrict "grounded" to the definitions of Section 5.4.

### 3. "Open-ended grounded growth" is not open-ended, is hard to refute as designed, and is not tested by the plan

Location: Section 3.5 (final three paragraphs), Section 6.5 ("bounds the depth at three by construction"; new templates require code), Section 6.9 (last paragraph), Section 8.3 (last paragraph), Section 10.6 (list of what stays out of reach), Section 10.7, Section 12 and 12.6, Section 13.

Problems.

The property is bounded by the authors' own account: growth is limited to what the language model proposes, what the injected templates express and what the detector can label, and a new template needs a developer. A system that enumerates instances of a fixed template family is closed in the sense the open-endedness literature uses the word. The name promises more than the definition delivers.

"Each addition makes the next one cheaper in experience" cannot hold indefinitely, since cost is bounded below by one instance, and it has almost no room to hold at all: Section 5.6 puts a class card at two or three instances (and its own arithmetic, 5 to 7 nats per instance, puts it at one). A curve that starts at the floor cannot fall. The refuting observation and the confirming one are close to indistinguishable in instance counts for the 6 to 10 classes planned.

The test has uncontrolled confounds: order and heterogeneous difficulty of concepts, the learning of the language model's confusion matrix (which lowers cost without any compositional reuse), and the choice of later concepts by the same system. No arm without the fragment library is specified for the curve itself.

Rescue routes are already written into the text. Section 13 lists inadequate templates, the detector vocabulary and the 12 GB model, and open decision 10 leaves the model size open. Worse, Section 8.3 ends by placing metacognition, values, other minds and development "outside the scope of this proposal", so the tested system will lack four of the eight requirements, and a flat curve can be attributed to them. (This sentence also contradicts Section 6.1, which says the inner voice supplies requirements 5, 6 and 8, and Section 10, which is requirement 8.)

A falling curve would not show sufficiency either. It would show that this instance improved over a handful of concepts. Nothing in the design shows that any of the eight requirements is needed for the property, since there is no ablation per requirement.

Finally, the curve is the acceptance test of stage 6 (Section 10.7), stage 6 is named as future work in the eleven-week plan (Section 12.6), and none of the "three falsifiable experiments" of contribution 6 measures it. The central claim of Part I has no scheduled test.

The sentence "it is the precondition for the rest" is asserted without argument.

Why it matters: The summary and the introduction promise an answer on sufficiency. What is delivered is a weaker property whose refutation condition is not operational.

Suggested fix: Say plainly that the answer to the original sufficiency question is "not shown, and we do not claim it". Rename the property (for example "cumulative grounded growth within a template family"). Define the curve operationally before any run: the unit of cost (instances, corrections by a person, nats to acceptance), the number and order of concepts with counterbalancing, the no-library and no-language-model arms, the size of the fall that counts, and the list of excuses that are ruled out in advance (model size, detector vocabulary, template adequacy are fixed before the run). Use a cost measure with headroom, such as corrections by a person per card or nats to a fixed posterior, not instance counts at the floor. State which requirements the tested system has and restrict the claim to them. Either schedule the curve or remove the claim that the proposal is refutable by it.

### 4. The notion of meaning: Fodor is used against his own position, and the bearer of meaning is never identified

Location: Sections 3.2, 5.1 (definition of grounded), 5.4, 5.5; summary Section 2.

Problems.

The gloss of informational semantics ("tokens occur when instances of the property are present and tend not to occur otherwise") is a covariation theory of the Dretske and Stampe kind. Fodor's own work from 1987 onward is an attempt to repair that view, because covariation cannot distinguish error from disjunctive content (the disjunction problem), and his repair is asymmetric dependence: the wrong tokenings depend on the right ones and not the reverse. He also insists on robustness, that tokens of a symbol occur constantly in the absence of its instances (in thought), which the gloss denies. The proposed measurement, a hit rate and a false-alarm rate, is the covariation view with numbers. The document's own example shows the problem: Section 8.3 notes that nothing in the door agent distinguishes "stuck" from "shut". A test that answers yes to both has good rates for "shut or stuck", and the rates cannot say which the word means. The inner voice itself tokens "shut" as a hypothesis with no shut door present, which is robustness, and the theory of Section 3.2 has no place for it.

The two rates are measured against "later confirmation by the robot's own sensors", that is, by the same owning process or one built by the same people, or against simulator ground truth. In the first case the rates measure agreement of the system with itself. In the second the content is fixed by the designer's interpretation, which is the dependency Harnad's paper sets out to remove.

Harnad and Fodor do not combine in the way stated ("a symbol has meaning when two conditions hold"). Fodor's semantics is atomistic: the mechanisms that mediate the symbol-world relation, including recognitional capacities, theories and experts, are explicitly not constitutive of content (this is the point of the experts-as-instruments passage, and of his later rejection of recognitional concepts). Harnad's condition makes a recognitional capacity constitutive. The consistent way to hold both is the sustaining-mechanism reading (Margolis 1998; Laurence and Margolis 2002): the nomic relation is what content consists in, and the sensorimotor test is one mechanism that sustains it. The text comes close to this ("Harnad describes the mechanism, Fodor what the connection must achieve") and then states the two as joint conditions.

Harnad's condition is also weakened without notice. He requires categorical representations learned from sensory projections, bottom up. Here the categories are injected: the templates and tests are written by people and the detector is trained on human labels. A critic in Harnad's tradition will say the grounding is borrowed from the designers and annotators. Taddeo and Floridi's zero-semantic-commitment condition states this objection formally, and the proposal violates it by design. That is a defensible choice, but it has to be made openly.

The expert analogy leaves open which symbol is grounded. In Fodor's elm case the speaker's own symbol is brought under the control of the property through the expert. Here the language model's word is not: the model is frozen, and the door's state does not control its tokenings (Section 13 concedes this). What is under control is the working-memory predicate, which people wrote together with its test. For predicates, then, the engineered symbol was tied to its test at design time, and what experience adds is a pair of reliability numbers. The claim that "part of a language model's conceptual system" is grounded quickly reduces, at this depth, to calibrating engineered detectors plus a word-to-predicate translation.

Kind grounding (Section 5.4) uses a third and unrelated criterion: the template instance predicts better than the uninformative member. That is not covariation with the property. A card for "coat stand" beats a uniform prior on any tall thin object. The specificity that Fodor's condition requires appears only as a secondary measure in Experiment 1 (false births on confusable objects), not in the definition. The Bayes factor against a broad null also depends directly on the breadth of the null (the 2.2 m range gives the 2.4 nats), so the criterion is as easy or hard as the range chosen.

The attribution "Barsalou ... a literal instance" is also doubtful. A render from a symbolic template is the amodal kind of representation Barsalou wrote against.

On the accuracy of the Fodor citation itself: as far as I recall, the treatment of deference to experts as an epistemic and instrumental relation, not a semantic one, is in Lecture 2 of The Elm and the Expert, so the description is fair and the [check] flag is about location only.

Suggested fix: State the constitutive condition as nomic control with an explicit specificity requirement (the test must separate the property from its nearest confusable alternatives in the robot's world, measured on instances labelled independently of the owning agent). Present the sensorimotor test as a sustaining mechanism and cite Margolis. Address the disjunction problem directly, using stuck against shut as the worked case. Say in one sentence which symbol is grounded (the robot's typed predicate and card, not the model's word) and adjust the title claim. Make the definition of kind grounding discriminative: better than the nearest competing card, not only better than the null. Acknowledge the departure from Harnad's bottom-up requirement and from the zero-commitment condition.

### 5. Fodor's argument against concept learning by hypothesis testing applies directly to grounding as selection and is not addressed

Location: Sections 1.3, 3.5, 5.1, 5.5, 6.5 ("concepts are predefined templates and the robot learns how they are instantiated"), 13.

Problem: Fodor argued from 1975 to LOT 2 (2008) that hypothesis formation and confirmation cannot be how a primitive concept is acquired, because the hypothesis must already be expressible, so the learner must already have the concept. Grounding as selection is the case he describes: every candidate $m$ is written in the typed language from injected templates and predicates. By his argument the robot acquires no concept. It fixes beliefs with concepts it had. The authors half agree, in Section 6.5 and Section 13 ("what the robot learns in weeks is instantiation and selection"), but the document also speaks of "new kinds", "structure learning", adding "grounded symbols", and of CORTEX not being able to "learn a new kind as a rat can". Fodor is cited as an ally on meaning while his best-known consequence, which bears on the central mechanism, goes unmentioned. His atomism adds a second difficulty: for Fodor COAT STAND is not the conjunction "thin pole about 1.7 m on a wide base", so a class card is at best a stereotype that helps lock a symbol to a property, not the concept.

Why it matters: A reviewer who knows Fodor will raise this first. It also touches the authors' best argument. Fodor's nativism supports injection, and Carey's bootstrapping (cited only as what the path does not reach) is the standard reply to Fodor, built on placeholder symbols whose relations are learned before their content. The language model's words and the open labels of Section 6.4 are placeholders in exactly that sense.

Suggested fix: Add a subsection that states the argument and takes a position. Three coherent options exist. Accept Fodor's conclusion and describe the result as belief fixation over a fixed conceptual base, with cards as sustaining mechanisms (consistent with Sections 6.5 and 13, and it removes "new kind" language). Or argue with Piantadosi, Tenenbaum and Goodman (2012) and Piantadosi and Jacobs (2016) that selection in a compositional hypothesis space does yield concepts that are new in the relevant sense, and say in which sense. Or adopt Carey's placeholder account for open labels and make the creation of a new template the place where genuine acquisition would occur, outside the present claim. Whichever is chosen, use "kind", "concept" and "structure learning" consistently with it afterwards.

### 6. The speech loop has no function that the experiments could detect, and it contradicts the document's own evidence on language and thought

Location: Sections 3.5 requirement 4, 3.6, 6.7, 6.8, 9.3, 9.6, open decision 8; against Section 3.3 (aphasia) and Section 8.1.

Problems.

The re-entered prediction is "the text the recogniser would produce", which is the text that was written. The re-entered claim has likelihood ratio one and "cannot move any belief". Chains are forbidden (depth one, Section 6.7; open decision 8). The loop is therefore one pass of an identity mapping with a tag through a shared validator. What inner speech does in Vygotsky, Carruthers, Dennett and Steels (iterated self-stimulation, joining module outputs, rehearsal, self-regulation over several steps) is excluded by the bounding rules. An ablation that replaces the loop by a direct function call gives the same behaviour by construction, so requirement 4 is met in name only, and the only test offered ("the condition that the tag is never lost can be tested") is an engineering invariant and not an empirical prediction.

Sections 9.3 and 9.6 describe two different routes. In 9.3 the request goes to the language agent as "a third kind of request" and the answer returns as a claim on a node, with no speech agent involved. In 9.6 the text-to-speech agent composes and suppresses and the recogniser path carries the re-entry. Section 8.1 says the speech agents do not exist and have no design. It is also not said where in the loop the language model sits, or whether its hypotheses are themselves utterances that re-enter.

Section 3.3 uses the aphasia evidence to conclude that "language is not the online engine of adult thought". Requirement 4 then makes a speech loop the serial engine of the system. People with severely impaired inner speech, and the sizeable minority of people who report little or no inner speech at all (Hurlburt's sampling studies; Nedergaard and Lupyan 2024 on anendophasia), reason well. On the authors' own reading of the evidence, the necessary serial process cannot be a speech loop.

The inference from deaf signers to "a text channel to a language model is, in this respect, one more modality" does not follow. The cited findings (handshape confusions, disruption by moving the hands) show that the loop is tied to the articulators of whatever language the body produces. They are evidence that inner language is embodied in a motor system, and a text channel has no motor system and no forward model of one.

The obvious competing implementation is missing. An autoregressive language model already perceives what it produces through its ordinary input channel, one token at a time, with a capacity limit (the context window), and chain-of-thought is a monologue in exactly Dennett's sense. A reviewer will ask why an external loop is needed and how it compares. Section 3.1 says large language models have a strong version of the third capacity and an uncertain version of the second, and says nothing about the first.

"This design is a direct implementation of the corollary-discharge account" is not accurate. In those accounts the discharge is compared with the incoming signal and attenuates or tags it. It is not parsed by the comprehension system as if heard. The idea that inner speech is monitored through the comprehension system is Levelt's perceptual-loop theory (1983, 1989), which is not cited, and which Pickering and Garrod (cited here in support) present forward models as an alternative to.

Suggested fix: Either give re-entry a function and a test, or demote it. To give it a function, allow a bounded number of iterations under a stated budget and specify a case where the parse of the robot's own utterance differs from what was intended (ambiguity, a failed name resolution) so that re-entry can change the outcome, then test the loop against a direct call and against the model's own chain-of-thought. To demote it, present the shared route as an implementation convenience (one vocabulary, one validator, free transparency when the gate is open), remove it from the list of requirements for sufficiency, and cut the claim of implementing corollary discharge. Reconcile 9.3 with 9.6 in either case, and resolve the conflict with the aphasia evidence by saying that the serial process is not required to be linguistic.

### 7. The rejection of global workspace theory rests on a misdescription, and the design contains both a broadcast and a competition

Location: Section 3.5 requirement 4, Section 3.6 ("without an attentional competition"), Section 6.3, Section 6.8, Section 8.3 (serial loop).

Problem: The stated reason is that a workspace "requires a broadcast mechanism separate from the channels through which the system ordinarily perceives". In Dehaene's neuronal version the broadcast is carried by ordinary long-range recurrent connections, and in Baars's original version inner speech is one of the main contents of the workspace, so the two families of account are complementary. One explains availability to many consumers, the other the sensory content and the self-attribution of inner speech. Carruthers, cited here for the inner-speech view, holds in his later books that rehearsed speech is globally broadcast. Baddeley's later model adds an episodic buffer that he relates to the workspace, and the capacity limit and the control in his model sit in the central executive and not in the loop. The cited authors therefore do not support the opposition the text draws.

The design itself has a broadcast: the utterance "is written into the working memory", which Section 8.3 describes as "a store that every agent can read at all times". That is a blackboard, the architecture the workspace descends from. It also has a competition: Section 6.3 says "questions compete with each other and with every other action", ranked by expected free energy, for a channel that carries one at a time. The claim that "no separate competition is needed" is contradicted two sections later. The number of open questions is also inconsistent: "one question per subject at a time" (6.1, 6.7), which allows many in parallel, against "one open question and the model idle" (6.3).

Why it matters: A claimed theoretical choice (contribution 1, summary Section 2, "in place of a global workspace") turns out to be a preference between descriptions of the same design. Reviewers from the consciousness-science side will reject the dichotomy.

Suggested fix: Drop the rejection. Say that the design has a shared store (broadcast without a capacity limit), a ranking that selects one question (competition), and a serial channel, and that the corollary-discharge account is used for the origin tag only. Cite Shanahan (2006, 2010), who combined a workspace with an internally closed sensorimotor loop in a robot architecture, which is the closest precedent for this combination. Fix the count of open questions.

### 8. The necessity argument proves less than it states, and the two components are not cleanly separable

Location: Sections 1.1, 3.1 to 3.4, 4.1, 8.4.

Problems.

"Human-level intelligence" is never defined, so necessity and sufficiency have no criterion. The evidence offered is about humans and other animals, which shows what is the case in biological systems and not what any system must have. The question presupposes the decomposition into two components. A monolithic multimodal model trained end to end on action is the standard counter-position and is not discussed.

Section 1.1 asks about a belief system that is distributed and driven by memories. Section 3.2 argues only that a grounded predictive model is needed, in one paragraph that begins "Few authors dispute". Neither distribution nor memory is argued for. The position of those who do dispute it (meaning from conceptual role in text-only systems: Piantadosi and Hill 2022; Pavlick 2023; Mollo and Millière 2023; against them Bender and Koller 2020) is not engaged.

The necessity of the compositional function is close to analytic. Human-level intelligence is characterised by relational and generative reasoning, and the format is then defined as what allows it. The necessity of seriality is not argued at all. The deaf-signer evidence shows independence from modality, not that a serial process is needed. Seriality is also already in the definition of the second component in Section 1.1 ("operate on them serially"), so requirement 4 repeats the definition.

Section 3.3 concludes that the necessary format is one in which relations can be "recombined without limit", then says the argument does not depend on recursion, and Section 13 says the path delivers no open recursion. These three statements need one consistent wording.

The line between the components is unstable. Structured probabilistic models (Kemp and Tenenbaum's structural forms, probabilistic programs) are already compositional. Section 8.4 grants that the working memory has explicit roles and "is, in its format, more than Penn and colleagues grant a chimpanzee". And Fodor, cited in Section 3.3 for a compositional format of thought distinct from public language, attributes that format to animals and to infants before language. If he is right, animals are not belief-only systems, and Section 4's identification of the two fails. Quilty-Dunn, Porot and Mandelbaum (2023) make the same case with recent evidence.

Contribution 1 claims to separate three capacities. The evidence of Section 3.3 separates public language from mature reasoning (aphasia) and modality from function (signers). It does not separate the serial process from the format, and "animals have the first without the third" is stated without evidence.

Suggested fix: Define the target by a list of capacities that can be tested. Present necessity as conditional ("in every known system that has these capacities") and drop "necessary" for distribution and memory unless an argument is added. State what distinguishes the compositional system from a structured belief system (the candidate is: symbols can be coined at run time and bound as arguments of existing relations), and use that criterion consistently, including for animals.

### 9. The use of Penn, Holyoak and Povinelli, and of the comparative evidence, is selective

Location: Section 3.3 (third line of evidence), Section 4.1, Section 4.2, Section 12.2 (last sentence), Section 12.3 (last sentence); summary Section 3.

Problems.

Penn, Holyoak and Povinelli do not attribute the discontinuity to language, and they explicitly deflate the token-training result used in Section 3.3: they argue that relational matching in trained chimpanzees can be solved by sensitivity to perceptual variability (entropy) and is not evidence of relations between relations. The document treats them as the most precise statement of the limits in Section 4.2 and relies in Section 3.3 on evidence they reject, without noting the conflict. Later comparative results also weaken the claim that "the label alone changed what the animals could do": baboons pass relational matching after long training without symbol training (Fagot and Thompson 2011), crows after identity matching only (Smirnova et al. 2015), and ducklings imprint on same and different (Martinho and Kacelnik 2016).

The same authors rejected the mentalistic reading of the chimpanzee data in Call and Tomasello's tradition (Penn and Povinelli 2007). The document sets Call and Tomasello and Krupenye et al. against them as if the question were settled by the later findings. Both citations are summarised accurately (knowledge and perception but no evidence of false-belief understanding in 2008; anticipatory looking in 2016), but the 2016 result has a deflationary reading (Heyes 2017 on submentalizing; the reply in Kano et al. 2019), and implicit false-belief measures have a mixed replication record in humans. More important for internal consistency: Section 3.3 uses Pyers and Senghas to say that language is needed for false-belief understanding, and Section 4 uses Krupenye to say that tracking false beliefs does not need language. The implicit and explicit distinction (Apperly and Butterfill 2009) reconciles them and should be stated.

Section 4.1 cites honeybees that "transfer the distinction across modalities" as a belief-only competence. Section 4.2 then lists as a limit of any belief-only system that "a regularity learned in one domain cannot be transferred to another". The two statements conflict as written.

The five limits in Section 4.2 are introduced as what remains of Penn and colleagues' list, and the summary attributes them to those authors outright ("the limits Penn, Holyoak and Povinelli (2008) describe: coining symbols for new relations, relations between relations, learning by being told, and transfer across domains"). Their list is of relational capacities (same and different, analogy, rules, transitive and hierarchical relations, causal relations, theory of mind). Generativity by coining symbols, learning by being told, and counterfactual depth are the authors' additions.

"Learning by being told, which no animal and no belief-only system has" (12.2) is too strong. Dogs learn object names by exclusion and retain them (Kaminski, Call and Fischer 2004; Pilley and Reid 2011), and language-trained apes and parrots follow novel instructions. Robot architectures have learned objects and actions from a spoken description for years (Scheutz et al. 2017 in DIARC; the interactive task learning line of Laird and colleagues, including Rosie), which also bears on the novelty of Experiment 1.

Section 4.1 moves from "these competences do not need public language" to "a belief-only system has an intelligence of the animal type". The step assumes animals have no compositional format (see finding 8).

Suggested fix: Report Penn and colleagues' position on language and on token training, and say where the document departs from it. Attribute the five limits to the authors and mark which follow Penn. Restate the transfer limit so that it excludes what bees do (for example, transfer of a relation that has to be bound to new roles, not of a perceptual abstraction). Add the implicit and explicit distinction. Weaken the sentence in 12.2 and cite the robot precedents.

### 10. The surprise signal: two unrelated quantities, a threshold placed inside the alternative model, and a trigger that fires on noise

Location: Section 6.2 equations (10) to (14), Section 6.3 equation (15), Section 6.1 ("no trigger threshold"), summary Section 4 ("a natural zero and no threshold"), Section 11.3.

Problems.

The "two corrections" do not compose. The excess $e$ of (10) and (11) does not appear in the filter (12) or in $\Lambda_T$ of (13), which use $p_0$ and $p_1$ directly. The excess is used only in $V$. There are two currencies, not one.

The zero of $\Lambda$ is set by the alternative. For the Gaussian case with ten times the variance, the per-event log ratio changes sign at a normalised innovation squared of about $2.56\,k$, not at $k$. For the binary case with $p_1 = 0.5$, a subject with a predicted rate near 0.5 can never be detected, and any failure on a reliable subject counts for change. The hand-chosen breadth is a threshold in another form. Section 13 admits the hazards and the breadth are hand priors, but Sections 6.1 and 6.3 and the summary say "no threshold". Given the project's rule against thresholds, the correct statement is that the threshold has been moved into a model whose parameter is so far chosen by hand.

"A subject with positive evidence opens one why-question" is a threshold at zero. With a prior switch probability of 0.02, the expected step of $\Lambda$ under a calibrated $M_0$ is negative but of order $10^{-4}$ nats, and a single early failure gives about $+0.08$, so the sign of $\Lambda$ is close to chance for any subject with an early failure. The measurements agree: 12 of 124 subjects positive, a maximum of 0.66 nats, a sum of 1.4 nats, none at a Bayes factor of 3. Opening a question on these would be asking about noise. The decision the authors want (value of asking against cost) needs the prices that do not exist, and in the meantime the operative rule is the sign of a near-zero quantity.

The scale is not common across levels. For a $k$-dimensional Gaussian the excess has variance $k/2$, so "a single positive value is noise" covers about ten nats for a scan of two hundred points and about one nat for a binary event, before any correlation between points.

The attribution to Adams and MacKay is loose. Their method keeps a run-length posterior and resets parameters at a change. Equation (12) is a two-state hidden Markov filter with a fixed broad alternative, closer to Shiryaev's quickest detection. In addition $p_0$ keeps learning from all outcomes whatever the state, which is why chronic failures disappear, and that approximation is not stated.

$V = \bar e\, \rho\, T_h$ assumes an explanation removes the whole mean excess, has a free horizon $T_h$, and is negative for well-calibrated subjects. "Future weight" means $V$ (nats) in Section 6.3, where it multiplies an entropy and gives nats squared, and it means the number of encounters $w$ in equation (15). Multiplying the mutual information about a cause by the number of future encounters has no derivation. Information about a cause is gained once, and its worth is the expected reduction in future loss given what the robot would then do differently (a value-of-information calculation). $G = \lambda d - g$ is a useful heuristic and is not "the standard form of expected free energy".

The dark-room sentence is wrong as stated. That problem concerns surprise minimisation favouring unstimulating states. Weighting by encounter rate does not address it, and a system credited for less future excess can gain by lowering $\rho$, that is, by avoiding the subject, which the expected behaviour in Section 12.5 (preferring the other route) resembles. What the excess does address, when the model is calibrated, is the noisy-TV problem of curiosity-driven exploration, and that is the right thing to claim.

Suggested fix: Use one quantity for both detection and value, the log ratio against a stated alternative, and present the alternative's breadth and the hazards as the parameters that set sensitivity, learned per kind when data allow and reported with a sensitivity analysis. Do not open questions on the sign of $\Lambda$. Rank by posterior probability of misfit times value against cost, and until prices exist say plainly that a provisional cut is used and where. Replace the reference or add Shiryaev. Derive the value of a test from an expected reduction in future surprisal under a stated policy, or call it a heuristic. Remove the dark-room claim. Relate the excess to Bayesian surprise (Itti and Baldi 2009) and to the taxonomy of Modirshanechi, Brea and Gerstner (2022).

### 11. The escalation rule is defeated by parameter learning, and the boundedness argument does not show that the loop stops

Location: Sections 6.5, 6.7, 9.5, 11.3, 11.4.

Problems.

The inner voice "moves up only when the cheaper level leaves surprise unexplained". The parameter level removes surprise by learning the rate. Section 11.3 shows this: a door failing 36 percent of the time produces zero excess once the Beta has learned it. A structural cause that shows up as a stable rate is therefore absorbed at the parameter level and never reaches the structure trigger. The authors note that chronic failures are invisible, but not that this disables the rule by which structure is supposed to be reached.

Sequential escalation is called "the ordinary Occam argument of Bayesian model comparison". Bayesian comparison would score the three explanations together under a prior. Trying them in order of cost is a greedy procedure and can stop at the wrong level.

"Three levels" becomes four in Section 6.5 (the intermediate procedure) and in Section 9.5 (State, Parameter, Procedure, Structure). The standard Active Inference reading of the three time scales (inference, learning, structure learning; Friston et al. 2016; Schwartenbeck et al. 2019 for the two kinds of exploration) is not cited and should be, since it is the same division.

On boundedness: depth one bounds a chain, not the total. A self mission produces new encounters on other subjects (it crosses doors), each of which can open a question under the sign rule of finding 10, so the number of questions per question can exceed one. The two terms that would bound breadth are the prices, which do not exist, and habituation, which is a multiplicative factor without derivation defined "per context" with context undefined. "A system that generates its own questions must be shown to stop" sets a standard the section does not meet. It gives reasons to expect decay, not a bound. The rule that a pre-empted self mission "is not resumed, only offered again" invites the offer churn that Section 11.4 measured (731 of 1083 claims in ten bursts), and the argument does not mention it. A subject is defined by day (Section 11.2), so "one question per subject" resets daily.

Suggested fix: Add a chronic channel to the escalation (a subject whose learned rate is far from the rate of its kind is a candidate for structure, using the hierarchical prior already tried in Section 11.2). Describe escalation as greedy and say what is lost. Give a budget that bounds self missions per unit time independent of any learned quantity, state it as a provisional hard limit, and present habituation as a prior on resolvability with its own derivation. Address churn explicitly.

### 12. "Weeks and not years" does not survive the comparison it invites

Location: Sections 1.3, 3.5 (second paragraph), 5.6, 10; summary Section 5.

Problems.

The rates are not better than a child's. Five years at twelve waking hours a day is about 22 000 hours. A common estimate of vocabulary at age five to six is of the order of 10 000 words, which gives about two hours per word. The stage budgets sum to about 85 simulation hours for roughly ten predicates, six to ten classes and three regularities, which is about four hours per item (back-of-envelope on the document's own figures). The robot is faster in total because it learns three orders of magnitude fewer items, with perception, templates and tests supplied. The claim as worded suggests a difference in rate.

The contrast between acquisition and selection is overstated. A large part of developmental theory already describes the child's learning as selection in a structured hypothesis space (Xu and Tenenbaum, cited; Tenenbaum et al. 2011; Gopnik's theory-theory; fast mapping since Carey and Bartlett 1978). The "five years" figure has no source.

The account of what the years are spent on changes between sections: three things in Section 3.5 (core models, language, the tie) and four in Section 5.6 (perception and motor control, core knowledge, a lexicon, the tie). The paragraph in 3.5 says both that part of the time "builds the core models" and that they are "largely given by evolution".

The claim that the tie "cannot be received from outside ... because it depends on the particular body, sensors and world" is contradicted by the design. The detector's label vocabulary, the predicate tests and the templates' sensor models are ties between words and sensors, and all are injected. Requirement 2 says so: "the tests and the verbal forms are injected". What experience supplies is rates and choices among cards.

Spelke's core knowledge is used as licence for injecting explicit symbolic templates with metric parameters. Core systems in Spelke's and Carey's accounts are perceptual input analysers with signature limits, not explicit object models, and the nativist reading is contested. Spelke and Kinzler list four systems (objects, actions, number, space) and suggest a fifth for social partners. The document's list of five ("objects, places, agents, number and geometry") does not match.

Equation (9) and its worked cases compare against the weakest null. Selection among live candidates is governed by the divergence between the true candidate and its nearest competitor (a coat stand against a floor lamp), not against a uniform prior, and by measurement noise at first sighting, which is absent from the arithmetic. The first case yields one instance by its own numbers and the text says two or three. The second case needs 25 to 50 scored cases per rate, per predicate, per source, with separate cases where the predicate holds and where it does not, and a rate "within 0.1" is of little use for a false-alarm rate near 0.02 because the likelihood ratio depends on its relative error. Stage 2's budget of 30 to 50 events per predicate for three sources looks low by a factor of several. Sequential-test theory (Wald) gives the right form for (9) and should be cited.

"Data supply every number" (summary) and "the language model writes no number" overstate. The hazards, the breadth of the alternative, $\lambda$, $T_h$, the Beta priors, the residual's prior mass and the 0.3 to 2.5 m range are set by hand, and a person's "about 1.7 m" passes through the language model on its way to a claim.

Suggested fix: State the claim as "a small vocabulary within injected templates can be calibrated in tens of hours" and give the per-item rate beside the child's. Rewrite the inject and learn split to say that the tie is mostly injected and that experience calibrates and selects. Redo the worked cases against the nearest competitor with first-sighting noise, and size the rate budgets for both rates and all sources. List the hand-set numbers in one place.

### 13. Labels of evidence: several "supported" statements are not supported at the sample sizes given, and one control may be circular

Location: Sections 1.4, 6.1 (third caution), 8.3 (coupling), 11.1, 11.5 to 11.8, 13; summary Section 6.

Problems.

"We stated this as a prediction before any measurement, and Section 11 reports that it held" (6.1) and "We predicted its direction from the interface before making the measurement" (8.3) are claims of prior registration with no pointer to where and when. A tie on ten cases does not confirm a prediction of equality.

Section 11.8 lists as supported that the model's ordering "carries a little information (0.53 against 0.43 when shuffled)" and "is worse than a fixed prior order" (0.53 against 0.62). With six cases neither difference can be distinguished from zero, as the next paragraph of the same section says. The first two statements of the four are fair as descriptions. The last two should be reported as observations without direction. The shuffled baseline should be the analytic expectation over orders, not one shuffle, if that is what was done.

"Step zero found a tie with a rule table three times" (Section 13): the three runs use the same ten cases with changed prompts, so they are not independent, and the third was not a tie.

The summary says the three added predicates "raised the hits on known causes from 1 to 4 of 7 for both". The full text gives the enumerator's score only for the second run. Its first-run score is not reported.

The known causes were assigned by "a rule table in which every rule cites the run note it comes from", and the enumerator is "a table from outcome word to predicates". If the same person wrote both from the same notes, and added the three predicates after seeing that the true causes were software faults, the enumerator's 4 of 7 is partly built in, and the vocabulary was fitted to the ten cases. The second run also changed three things at once (predicates, observation catalogue, example).

Small numerical points: mission outcomes in Section 11.1 sum to 791 (388 + 27 + 255 + 72 + 49) against 814 missions, leaving 23 unaccounted. "124 subjects" at level A equals the "124 controller sessions" and should be checked for coincidence. The explanation of the mean excess of $-0.09$ ("because early Beta distributions are wide") is not an argument for calibration. A reliability diagram over the 552 events would be.

Section 1.4 confines "measured" to Section 11 and to the code reading of Section 8.5. A code reading is not a measurement under the document's own definition ("a number obtained from the archive or from a model run"). A fourth label is needed, or the definition widened.

Suggested fix: Remove or document the claims of prior prediction. Reword 11.8 and the summary so that only descriptive statements are called supported. State who wrote the ground-truth table and the enumerator, and plan the planted-cause set so that a different person plants and attributes. Fix the arithmetic.

### 14. The eight requirements are neither independent nor shown complete, and the inject and learn labels are uneven

Location: Section 3.5, Section 4.2, Section 6.1, Section 8.1, Section 8.3.

Problems: Requirement 4 repeats the definition of the second component. Requirement 3 is something Section 4.2 says a belief-only system can have. Requirement 5 is defined by the ledger, an artefact of the proposed mechanism. Section 6.1 has one mechanism deliver requirements 3, 4, 5, 6 and 8. The five limits of a belief-only system in Section 4.2 are never mapped onto the eight requirements. Generativity maps to requirement 1 and learning by being told to requirement 2, but higher-order relations over beliefs, counterfactual depth and binding across domains have no requirement, and analogy appears only as stage 6. Candidates a reviewer would expect and not find include planning and counterfactual depth, control of attention and of computation as such, continual learning and consolidation without interference, motor skill, and abstraction beyond the templates (Carey), which the authors place outside the claim without making it a stated non-requirement. In requirement 6, "the prices that make them comparable with information are obtained from experience" is not explained: a price is a preference parameter, and learning it needs a criterion one level up, which is not given. Treating a person's answer as "evidence about the prior preferences" needs a hierarchical model with a hyperprior over preferences, which should be cited or written down. "Without needs that have a price, no question can matter more than another" sits oddly beside $V$ in equation (14), which ranks questions without any need. In requirement 7, applying one's own perception model at another's position gives level-1 perspective taking only.

Suggested fix: Present the eight as a working list, derive each from a limit in Section 4.2 or from the time constraint, state the dependencies, and say what would count as a ninth.

### 15. Internal inconsistencies between sections

Location and content, each with its fix.

Section 14 opens with "the episodic agent owns the question node" as settled, open decision 4 in the same section asks who owns the questions, and Section 9.3 recommends a new small agent. Choose one and state it once.

Section 8.3 ends by placing four requirements outside the scope while Sections 6.1 and 10 address three of them. Rewrite the scope sentence.

Section 8.1 lists learned rates for the language model's proposals as "missing without a design", and Sections 5.3, 6.4 and 10.3 design them. Section 8.1 lists the person as speaker with learned rates as "designed and not built", while Sections 8.2 and 9.1 describe it in the present tense ("the claims follow a design", "already treats"). Section 8.1 lists the speech agents as missing without a design, and Section 9.6 describes the loop running on them. Align the three lists with the later sections.

"Claim" has two meanings: a proposition asserted by a speaker over a fixed predicate (Sections 5.1, 6.4, 8.2) and an agent's offer of an informative action with promised and delivered information (Sections 9.2, 11.4). The 1083 "claims" of Section 11 are the second kind, and a reader who learned the word in Section 6.4 will misread the whole of 11.4. Rename one of them.

"Level" names four things: levels A to D of surprise, the three (or four) levels of change, the "second level of dynamics", and "the structure level" at which residual mass persists. There are also three "depths" of grounding and seven "stages". Keep "level" for one of them.

Section 5.1 and Section 5.4 give different definitions of "grounded" (finding 2).

Contribution 6 counts three experiments and Section 12 has three plus the live loop.

The summary's Section 2 uses "the owning agent's test" and "class card", and its Section 5 uses "enumerator", with no definition. In the full text, "surprise ledger", "probation", "open label", "enumerator", "unplug", "step zero", "glimpse", "residual field", "perception cards", "metaconcept" and "engine freeze" are used before, or without, definition.

### 16. Part I contains implementation detail and project notes

Location: Section 1.1 opens with CORTEX before the general question. Section 2.1 says "the concept agents use a Laplace approximation" and introduces $G = \lambda d - g$. Section 5.2 gives an injected list that is the CORTEX vocabulary item by item ("the conditioning of a count by a covariate", "existence by log Bayes factor, permanence") and cites "our own ranking result". Sections 6.1, 6.4, 6.5 and 6.8 speak of working-memory entities, owning processes, class agents and the loudspeaker gate. Section 7 opens with a search log ("Google Scholar could not be reached", "items 63 to 69") and Section 7.4 has "no primary reference for it was confirmed". Section 7.1 compares HUME with CORTEX by name. In Part II, Sections 12.5 ("the controller's mission intake was not read and this item needs sizing"), 12.6 and most of Section 14 are a project plan.

Why it matters: Part I claims generality "for the pair as such". A reader who does not know CORTEX cannot tell which parts of the theory are forced by the argument and which by the existing code. The inventory of Section 5.2 in particular reads as derived from the robot and not from the theory.

Suggested fix: Start Part I with the general question. Move the Laplace form and the simple ranking to Part II. In Section 5.2 derive the injected list from the core domains and state the CORTEX instance in Section 9.1 only. Move search notes to an appendix or a footnote of the reference list. Move the plan and the open decisions to a separate project note.

### 17. Missing literature that a reviewer would demand

All from memory and to be checked.

Formal precedents for a language model as proposal with Bayesian reweighting, which weaken the statement in Section 5.5 that no line of work "provides the distribution from which candidates are drawn" and the novelty of the equation: Ellis (2023), human-like few-shot learning via Bayesian reasoning over natural language; Piriyakulkij and Ellis (2024), experiments chosen by information gain over hypotheses proposed by a language model; Wang et al. (2024), hypothesis search; Li, Fox and Goodman (2024), automated statistical model discovery with language models; Tang, Key and Ellis (2024), WorldCoder; Li et al. (2023), LaMPP, language models as probabilistic priors for perception and action. In robotics, SayCan (Ahn et al. 2022) multiplies a language-model score by a grounded affordance score, the same product form, and Kambhampati et al. (2024) argue for the propose-and-verify division under the name LLM-Modulo. SayPlan (Rana et al. 2023) couples a language model to a scene graph.

Symbol emergence and grounding: Cangelosi and Harnad (2001) on symbolic theft against sensorimotor toil, which is the time-constraint argument and which already uses a description to ground a new category from grounded parts (as Harnad's 1990 zebra example does, and Experiment 1 repeats); Taddeo and Floridi (2005); Roy (2005); Taniguchi et al. (2016, 2019) and the collective predictive coding hypothesis (Taniguchi 2024), including the Metropolis-Hastings naming game in which a listener accepts a proposed name by its own likelihood, structurally the same acceptance rule; Steels's Talking Heads; Bisk et al. (2020); Harnad's recent papers on large language models; Tellex et al. (2020).

Language as a cognitive tool, which the necessity argument needs: Clark (1998, 2006); Gentner (2003, 2010) and Christie and Gentner (2014) on relational labels; Lupyan (2012) and Lupyan and Clark (2015), who place words as priors within predictive processing, the closest cognitive-science statement of the present architecture; Dove (2014, 2020); Mirolli and Parisi (2011), "Towards a Vygotskyan cognitive robotics".

Inner speech: Levelt (1983, 1989); Oppenheim and Dell (2008, 2010) on the abstract form of inner speech, which bears on "the prediction is not audio"; Tian and Poeppel (2012); Loevenbruck et al. (2018); Hurlburt, Heavey and Kelsey (2013); Nedergaard and Lupyan (2024); Carruthers's later books. In robots and simulated agents, Clowes (2007), Clowes and Morse (2005) and Shanahan (2006) are precedents that Section 7.6 ("the only one with a working inner voice") should weigh.

Active Inference work on the same phenomena, expected from this group: Benrimoh et al. (2018, 2019) on auditory hallucinations; Friston and Frith (2015) and Friston et al. (2020) on communication; Sandved-Smith et al. (2021) and Hesp et al. (2021) on metacognition and precision; Schwartenbeck et al. (2019) on the two kinds of exploration; Pezzulo, Rigoli and Friston (2015) and Keramati and Gutkin (2014) for homeostatic values.

Critiques that Section 2.1 passes over: the first sentence about persistence and expected bounds is stated as established. Cite at least Colombo and Wright (2021), Bruineberg et al. (2022), Sun and Firestone (2020) and Millidge, Tschantz and Buckley (2021) on the derivation of expected free energy.

Compositionality and language of thought: Fodor and Pylyshyn (1988); Lake and Baroni (2018, 2023); Quilty-Dunn, Porot and Mandelbaum (2023); Piantadosi, Tenenbaum and Goodman (2012).

Developmental robotics is nearly absent in a document about replacing development: Weng et al. (2001), Lungarella et al. (2003), Asada et al. (2009), Cangelosi and Schlesinger (2015), Sugita and Tani (2005).

Learning from description and open vocabulary: Scheutz et al. (2017) and the interactive task learning line; attribute-based zero-shot recognition (Lampert et al. 2009) and open-vocabulary detectors. An open-vocabulary detector prompted with the same description is a strong control missing from Experiment 1, and it makes the "frozen vocabulary" limit of Section 13 a choice of the present export and not a general limit.

Evaluation bias: partial verification bias (Begg and Greenes 1983) for speaker rates scored only on tested hypotheses.

### 18. Accuracy of specific claims and references

Baddeley and Hitch (1974): the chapter described an articulatory loop; the phonological store with an articulatory rehearsal process, "read in the same way as heard speech", is from Baddeley's later work (Salamé and Baddeley 1982; Baddeley 1986). The chapter does not support the statement in requirement 4 that inner speech is "speech whose motor output is suppressed and whose predicted sensory consequences are perceived through the ordinary input path". Cite it for a serial rehearsal loop only.

Feinberg (1978) and Frith (1992): fairly described as proposals. "The voice is experienced as one's own because it arrives together with a prediction issued by the system itself" should be marked as a theory. It is disputed (hallucinations differ from inner speech in perceptual quality; Frith later moved to a comparator model with Blakemore and Wolpert; Wu 2012 gives a critique).

Scott (2013) and Whitford et al. (2017): described accurately as far as I recall. Both show that inner speech affects the processing of external sound in the way overt speech does. Neither shows that inner speech is parsed by the comprehension system, which is what the design needs.

Deaf signers (Bellugi, Klima and Siple; Wilson and Emmorey 1997; McGuire et al. 1997; Atkinson 2006; Atkinson et al. 2007): accurately summarised as far as I recall. The inference drawn from them is the problem (finding 6).

Vygotsky (Section 3.6): "become priors, counts and habits that need no language" is the authors' gloss. For Vygotsky inner speech remains verbal thought, condensed and predicative. Present the unplug criterion as the authors' own. The open loudspeaker gate corresponds to his private-speech stage, which could be said.

Dennett (2017): "competence without comprehension" is applied to a system whose understanding "resides in the people who designed it". Dennett's point is that competence can exist with no comprehension anywhere, the designer included. Minor.

Friston et al. (2025) is cited in Section 7.8 for a "model-level epistemic value used here to choose a test", but equation (15) is information gain about a categorical cause, not about models.

Reference list: the Zhang et al. (2025) entry stands out of alphabetical order at the top. I believe the classical entries are correct in venue and year, including those carrying [check] for Carruthers 2002, Friston and Penny 2011, Frith 1992, Ratliff and Newcombe 2008, Steels 2008, Taylor et al. 2007, DreamCoder, LILO and Friston et al. 2024, but they still need a catalogue check. I could not verify Friston et al. (2025) with both an arXiv number and a Nature Communications address, and the five-digit arXiv numbers above 30 000 for late 2026 (2611.37955, 2611.33560, 2610.35604) are worth a second look only because they are high.

### 19. The unplug test cannot fail where it is applied first

Location: Sections 3.6, 6.9, 12.1, 12.2, 12.6.

Problem: An accepted class card is a manifest in a memory and an accepted split is a stored entry. With the language model disconnected they keep working by construction. For Experiments 1 and 2 and for the proposed ECMR claim ("the gain remains with the language model unplugged") the phase cannot produce a negative result, so it is not evidence of internalisation. It is informative only in Experiment 3, where the label must be tied to a detector, as the text notes.

Suggested fix: Keep the phase as a sanity check and stop presenting it as the criterion that separates internalisation from prosthesis, except where it can fail. A sharper criterion would be that after unplugging the robot can still do something new with the item (apply the card to a novel instance class, reuse a fragment in a new proposal without the model).

### 20. Writing

The prose is mostly plain and in the first person plural. Remaining points.

Aphorisms and metaphor labels: "which would mean that the library is a list and not a language" (10.7); "Simulation flatters." and "The time budget is bought by the templates." (13); "so our work moves from writing agents to writing templates" (10.6); "the VLM was acting as a prosthesis" (3.6); "the loop could persuade itself" (6.8); "most of what the inner voice hears are modelling faults" (6.1, 9.7); "start-up software" without quotation marks (5.5); "The limits are equally plain." (11.8). The economic metaphor (currency, prices, pays, earned, bought) runs through Sections 5.3 and 6. It is acceptable for "price" where a real exchange rate is meant, and should go elsewhere.

"The language model writes no number" and "may propose and may not decide" are repeated at least six times in slightly different words. State each once.

The construction "X and not Y" ("designed and not built", "change and not wrongness", "a store ... and not by audition") is used so often that it reads as a tic. Vary or drop the negative half where it adds nothing.

Overclaims: "carried by one equation"; "This step is exact" and "the only approximation"; "provide all the parts ... except one, and ... our proposal supplies it" (5.5); "a direct implementation of the corollary-discharge account" (6.8); "a literal instance" (5.5); "also removes the ambiguity sometimes called the dark-room problem" (6.2); "bounds the depth at three by construction" (6.5); "stated most precisely by" (4.2); "Few authors dispute" (3.2); "which no animal ... has" (12.2); "Data supply every number" (summary); "as predicted before the runs" (11.8); "which is the argument we make here in another setting" (7.2).

Impersonal and note-like sentences that break the first person plural: "No work was found" and "No item found" (7.8, 7.9); "could not be extracted" (7.1); "no primary reference for it was confirmed" (7.4); "was not read and this item needs sizing" (12.5); "By our own rule, a fix found on this scenario is accepted on a model argument" (12.5), which is project jargon.

The summary has a stray comma and parenthesis in its first paragraph ("serially, (a language is one form)").

## What is strong

The discipline of marking statements as measured, designed or conjecture, and the repeated sentence that nothing in the loop has run, are rare and should be kept.

The controls are the right ones: a deterministic enumerator with the same interface, an uninformative card that separates having a slot from the content of a description, a held-out world built by someone else, bounds written before the run, and a planted-cause set before any scoring. Section 12.3's statement that a tie with a generalised enumerator will be reported as negative is exactly what a reviewer wants to read.

Section 11 reports against the authors' interest: no documented world cause in the archive, a tie with a rule table, a ranking bias toward world causes, a constant promised gain of 0.30 nats and claims that live a tenth of a second. The conclusion that the first product should be a developer report follows from the data.

Section 8.5 is a precise and useful diagnosis: the published quantity lacks the prior and the log-determinant and is evaluated after the update. The spot check of the code agrees.

Section 6.6 on selection bias after failure, the treatment of words that report against words that propose, the residual hypothesis with explicit mass, and the rule that an out-of-vocabulary proposal is counted and never acted on are good design decisions with a clear rationale.

The separation of a serial process, a compositional format and a public language is a useful analytical move even though the evidence does not yet support all three cuts, and the use of the deaf-signer literature to define inner language by function is well chosen.

The comparison with HUME in Section 7.1 is fair to the other work, concedes its lead in evaluation, and takes five specific things from it.

Section 13 already contains several of the objections raised here in short form (nothing is grounded inside the model; the grounded language is the robot's typed language; the budget is bought by the templates; the detector is a second ungrounded model). The revision would be stronger if these moved from the limits section into the statement of the theory in Part I, so that the claims are sized to them from the start.
