# Peer review of the second revision: "The inner voice and fast grounding" (full version and summary, 2026-12-13)

Reviewer: Fable, 2026-12-12. Read in full: `docs/notes/2026-12-13-inner-voice-theory-full-v2.md` (Parts I and II and the reference list), `docs/notes/2026-12-13-inner-voice-theory-summary-v2.md`, the earlier review `docs/superpowers/reviews/2026-12-12-fable-theory-review.md` and the revision notes `docs/notes/2026-12-13-inner-voice-revision-notes.md`. None of these files was edited. I rechecked the arithmetic of Sections 5.6, 6.2, 10 and 11 by hand and it is correct except where noted. I compared Section 11 with the first version to see which statements of fact are new. Every statement about the literature below, including the references I propose, is from memory and must be checked before it is used. I cannot verify any reference dated after mid-2026 and say nothing about those.

## Assessment and verdict

The revision is a real one. The largest contradiction of the first version, a language model that was a prior in one section and had no weight in another, is gone, and the text now says plainly which symbol is grounded, that sufficiency is not claimed, that the robot is not faster than a child per item, and that the thresholds are thresholds. The price of these repairs is that the paper has changed its centre without changing its shape. The new central thesis, that the inner voice is the scaffold with which higher cognition is built and is not needed to run what it built, is the most interesting claim in the document and the least supported. Its evidence concerns access to a public language and not a self-perceiving loop, the literature that speaks against the "not needed to run it" half is absent, two of the citations offered for the corollary point the other way, and the robot experiment that is said to test it removes the language model and not the loop. The speech-loop experiment compares a loop that may retry three times with a call that may not retry at all, so its conjecture is close to guaranteed and would not show that re-entry matters. The new Section 3.3 states Fodor's conclusion more strongly than Fodor did, contradicts the Margolis reading adopted one section earlier, and takes Carey's position in name while a developer does the bootstrapping. The cost-curve experiment uses a measure that is fixed by its own stopping rule. Around this, the paper has become so qualified (nineteen limits, about eighteen explicit disclaimers) that a reader cannot say in one sentence what is contributed beyond a design and a null pilot. Verdict: **major revision**. The engineering proposal with its controls would be a minor revision if it were submitted alone and at a third of the length.

## Findings, ranked by severity

### 1. The scaffold thesis is about a loop, its evidence is about a language, and its robot test removes the language model

Location: Sections 1.4, 3.1 (last paragraph), 3.5, 3.7 requirement 4, 12.6 (second half), 13; summary Section 3.

Problem. Section 3.1 separates three things: a serial process of limited capacity, a compositional format, and a public language learned from others. Section 3.5 then defines the inner voice as the first of these with re-entry ("a serial loop in which a system produces a compositional structure and perceives it through its ordinary channels of comprehension") and supports it with evidence about the third. Deaf children of hearing parents, the first cohort of Nicaraguan signers, homesigners and late first-language learners lacked a conventional language and the conversation that comes with it. None of the cited studies measured inner speech or manipulated it. The standard explanations of those results are access to conversation about mental states, the syntax of complements, and the count list as a cultural tool, and none of them needs a self-perceiving loop. The step from "people without a language did not build these skills" to "the loop is what builds them" is not argued. The paper's own Section 3.1 says that the evidence does not separate the serial process from the format, and Section 3.5 proceeds as if it had.

The robot version of the corollary inherits the confusion. In Section 12.6 the language model is disconnected and the rate of new grounding is predicted to fall "to that of the system without a language model". After disconnection the system is the system without a language model, so the prediction is close to a tautology. The direction in which it can be "refuted" (the rate does not fall) would show that the model had contributed nothing, which is a result about the model and not about scaffolding. The other direction (accepted items stop working) cannot occur for cards and splits, as the text says. The manipulation that would bear on the thesis is the removal of re-entry with the language model kept, and that is the first half of Experiment 5, discussed in finding 2. There is a further oddity. If the fragment library lets the system keep adding kinds after the model is unplugged, the text counts this against the scaffold, although on a Vygotskian reading it would be the clearest case of internalisation.

The ape item is not an instance of the corollary. The corollary is about losing the loop after development. Token-trained chimpanzees acquire labels and never have a loop of re-entry, so that item restates the label hypothesis of Gentner in a narrower form.

Finally, what the scaffold is said to build ("higher cognition", "new relational structure") is not what the robot acquires. By Section 3.3 the robot only selects cards, rates and splits within templates, and anything that would count as new structure is written by a person. The thesis and the mechanism of Part II share a name and little else.

Why it matters. This is contribution 2 and the stated organising position of the theory. A reviewer from developmental psychology will reject the inference, and a reviewer from robotics will notice that no experiment tests it.

Fix. Decide whether the thesis is about language or about the loop. If it is about language as a cognitive tool, say so, drop the claim about re-entry from Section 3.5, and present it as a restatement of Clark, Gentner and Carey with a robot instantiation. If it is about the loop, bring evidence that isolates the loop (articulatory suppression and verbal shadowing during the learning of new relational categories, private speech in children's problem solving, people who report no inner speech) and design the robot test so that the language model stays and only re-entry is removed, over a period in which new items are acquired. In either case remove the ape item or mark it as a separate hypothesis, and state that in the robot the thing built is selection within templates.

### 2. The speech-loop experiment confounds re-entry with retrying, and its conjecture is nearly guaranteed

Location: Sections 3.6, 6.7 (third bound), 6.8, 9.3, 12.6 (first half), open decision 10.

Problems.

The three cases in which re-entry "changes the outcome" (ambiguity, a name that does not resolve, a hypothesis the working memory contradicts) are all outputs of the validator. The direct-call arm also passes through the validator, and the only difference specified is that its failed lines "are discarded, with no further pass". The loop arm may make up to $R_{\max}$ passes. The comparison is therefore one shot against three shots with feedback from the validator. That feedback with retries beats one shot is known (Inner Monologue, Reflexion and the LLM-Modulo proposal of Kambhampati et al., all cited in the paper, are that result). The missing arm is a direct call that receives the validator's messages and may retry the same number of times without passing through the comprehension path. Only the difference between that arm and the loop would show that perceiving one's own output through the channel of comprehension does something.

The second conjecture, fewer hypotheses contradicted by the working memory than the model's own chain of reasoning with validation of the final answer only, holds by construction, since one arm filters against the working memory at each step and the other does not. The realistic competitor is absent. Section 8.2 says the language agent already gives the model tools, and Section 9.3 specifies that the inner-voice call has "no chat history and no tools". A model that can query the working memory with a tool during its own reasoning is the standard design and should be an arm.

Section 3.6 justifies the external loop by saying it is "the only place where a product of the process can pass into the robot's own memories". A tool call that writes to a memory does the same. The sentence should go.

Several details of the loop are unspecified or inconsistent. It is not said whether a pass is one utterance or one exchange of question and answer, and with $R_{\max} = 3$ the difference decides whether case 3 can run even once more after a rejection. It is not said whether utterances after a physical test count against the bound. The call has no chat history, yet case 3 "reports the rejection to the language model and asks for another candidate", which needs the history to travel in the utterance. Feeding refuted hypotheses back to the generator is part of the design in Section 6.8 and an open decision in Section 14 (item 10). Condition 3 of Section 6.8 treats a mismatch between the recogniser's input and the prediction as an interruption, while Section 3.8 says the design does not implement the comparison between predicted and actual sensation, and in the text form that is to be built there is no recogniser.

A chain of at most three steps cannot be what "allows a chain of steps, each of which is checked", in any sense that connects to the building of higher cognition.

Why it matters. Requirement 4 now rests on this experiment, and the paper promises to withdraw the requirement if the test fails. The test as designed cannot fail in the interesting way and cannot succeed in the interesting way.

Fix. Add the two arms (direct call with validator feedback and equal retries; model with a working-memory tool). State the unit of $R_{\max}$. Choose the primary measure before the run and make it one that the loop does not win by construction, for example the log score of the true cause at equal computation. Say in the text that the loop is, in engineering terms, a critique-and-retry loop with a shared intake, and reserve the cognitive vocabulary for what the added arms can show.

### 3. The literature against "not needed to run it" is missing, and some of the cited support points the other way

Location: Section 3.4 (first and second lines of evidence), Section 3.5 (second paragraph and the human corollary), open decision 12; summary Section 3.

Problems.

The claim that mature reasoning runs without language rests on Varley's patients and on Fedorenko's reviews. A second body of work finds that occupying the language system impairs adults online in the same three skills that Section 3.5 names. Hermer-Vazquez, Spelke and Katsnelson (1999), cited in Section 3.4 for Spelke's proposal, is a dual-task study in which verbal shadowing impaired adults' combination of geometric and landmark information, that is, the running of an acquired skill. To my memory, Newton and de Villiers (2007) found that verbal shadowing impaired adults on a nonverbal false-belief task, and Frank, Fedorenko, Lai, Saxe and Gibson (2012) that verbal interference impaired exact number. These are contested, as Ratliff and Newcombe show for the first, but a paper whose thesis is "needed to build, not to run" must discuss them, because they are the direct counter-evidence.

The two papers cited for the human corollary do not support it as described. As I recall them, Lupyan and Mirman (2013) found that people with aphasia were impaired in categorising familiar items by a single dimension, in proportion to their naming deficit, and Baldo et al. (2010) found that relational reasoning on matrix problems was associated with damage to left-hemisphere language regions. Both are about performance with existing knowledge. They are evidence that language supports the running of some relational and categorical tasks, which is the opposite of the first half of the thesis, and neither is about acquiring new relational categories.

Mayberry, Lock and Kazmi (2002) measured linguistic ability. Section 3.5 and the summary list "late first-language learners" among people impaired in higher-order skills, which that paper does not show.

The treatment of people who report no inner speech is not an answer. Section 3.5 says they are consistent with the thesis because "they developed with a language". They had the language and, by their report, not the loop, both during development and while learning new things as adults. On the loop reading of the thesis they are counter-evidence unless the reports are wrong or the loop ran unnoticed. Either reply should be made explicitly.

Aphasia is also not the loss of the loop. Inner speech can be relatively preserved in aphasia and impaired without it, so "adults with severe aphasia" is not the population in which the loop is absent.

Why it matters. Open decision 12 asks whether to review the literature on learning in aphasia before stating the corollary in a paper. The corollary is already stated in the introduction, in a contribution, in Section 3.5 and in the summary.

Fix. Do the review before the claim. Add the verbal-interference literature and say how the thesis survives it (one candidate: the loop is recruited online when a task requires combining representations under load, which weakens "not needed to run it" to "not always needed"). Replace or re-describe the two citations. Remove Mayberry from the list of higher-order impairments. Until then, present Section 3.5 as a hypothesis under examination and take it out of the list of contributions.

### 4. Section 3.3 misstates Fodor, contradicts the Margolis reading of Section 3.2, and uses Carey in name only; the separating criterion of Section 3.1 does not separate

Location: Sections 3.1 (third paragraph), 3.2, 3.3, 4 (opening), 4.2 (first paragraph), 8.1, 8.3, 8.4.

Problems.

Fodor's argument is that a primitive concept cannot be learned, where learning means rational hypothesis formation and confirmation. He did not say it cannot be acquired. In LOT 2 the acquisition of a concept goes through learning a stereotype and then a non-rational locking of a symbol to the property. A card is very close to such a stereotype. The sentence "under Fodor's argument it is not concept acquisition" therefore states more than Fodor did and gives away more than the authors need to.

Section 3.2 adopts Margolis (1998) and Laurence and Margolis (2002) for the sustaining-mechanism reading. Those papers were written against Fodor's nativism. Their thesis is that building a sustaining mechanism for a new primitive symbol is how a concept is acquired. Under the reading the paper itself adopts, a new kind symbol whose card brings it under the specific control of a property is an acquired concept. Section 3.3 then denies this. One of the two has to change.

Carey's bootstrapping is done by the learner: the placeholder structure is learned first and the content is built on it by the child's own modelling. In the proposal the placeholders (open labels, unmapped words) are stored and counted, and then a developer reads a diagnosis and writes a template. The system that bootstraps is the robot together with its developers. The text says this in one clause ("in our proposal a new template is written by a person") and still claims the position. Fodor's reply to Carey, and the later discussion by Rey, that bootstrapping by analogy and induction is itself hypothesis testing, is not mentioned. The combination also has a tension that should be named: Carey's account gives inferential role a part in content, and Fodor's atomism denies it.

By Fodor's own argument a new template would not be "genuine acquisition" either, so locating acquisition there does not answer him.

The criterion of Section 3.1 ("coin a symbol while it runs and bind that symbol as an argument of relations it already has") is satisfied by any system that creates an identifier for a newly detected object and attaches it by an existing relation, which every belief system with object tracking does. It is also satisfied by the nonparametric category growth that Section 4.2 grants to belief-only systems ("a new category or latent cause is added"), while the opening of Section 4 says such a system "cannot coin a symbol at run time". Section 4.2 phrases the limit differently, as coining a symbol "for a new relation". The two formulations are not equivalent and the first does not exclude what it is meant to exclude.

Applied to the robot the criterion gives an awkward result. Requirement 1 demands an interface that is "open, so that a new symbol can be added while the system runs". Section 8.1 lists exactly this as missing without a design, Section 8.3 calls the interface "typed and closed", and the scope paragraph says an open vocabulary "is not addressed". Yet Sections 3.7 and 8.3 say the tested system has requirement 1 in partial form. On the paper's own criterion the tested system either lacks the compositional function, or has it only through the start of a new class process by a person.

Fix. Restate Fodor with the distinction between learning and acquiring. Then choose: either keep Margolis and say that a card is how the robot acquires a new primitive kind symbol (a stronger and defensible claim), or drop Margolis. Describe the Carey route as bootstrapping by the robot and its developers together, and cite the replies. Reword the criterion so that it concerns symbols for kinds and relations that can themselves be arguments of further relations, apply it once to object identifiers and to nonparametric models, and state exactly what the tested system has of requirement 1.

### 5. Experiment 4 measures a quantity fixed by its stopping rule, has a position-linked confound that counterbalancing does not remove, and does not fit its budget

Location: Sections 3.7 (last paragraph), 10.7, 12.5, 12.8 (item 5).

Problems.

The second cost measure is "the nats of evidence gathered before the card reaches a posterior of 0.95 against its nearest competitor". The evidence needed to reach a fixed posterior is the log odds of the stopping rule minus the prior log odds. It is a constant apart from the prior and the overshoot of the last instance. It cannot fall through reuse. What reuse could improve is the quality of the generated card, which shows in the log score per instance relative to the hand-authored card, or in the number of instances, which the design sets aside. The earlier review suggested this measure. It was a poor suggestion and the revision adopted it without checking what it measures.

As kinds accumulate within a family, the nearest competitor gets nearer. The third seat has two close competitors and the first has none. By equation (11) the cost in instances rises with position for that reason alone. Counterbalancing the order of classes does not remove an effect that is tied to position. The arm without the library shares it, so the difference between arms is the usable test, but the outcome rule also demands an absolute fall in the full system, which crowding can cancel.

The analysis compares positions 7 to 12 with positions 1 to 6. The mechanism is reuse of fragments within a family. The informative covariate is the number of accepted kinds of the same family that precede a class (zero, one or two), and across families separately.

The first measure, corrections by the reviewing person, is taken by a person who sees the same twelve classes eighteen times (six runs, three arms), is not blind to the arm, and learns the cards. A fall in corrections can come from the reviewer.

Six runs cannot be drawn as rows of a Latin square over four families. The arm without the language model assembles cards "from the fragment library", which is empty at the first positions. The pass margin and the number of runs have no power argument.

Twelve classes in six orders and three arms are 216 acquisitions with review. Section 10.7 budgets "about 20" simulation hours for this, and Section 10.4 budgets about 10 hours for six to ten classes once.

The experiment follows the milestone and has no date, so the property that the paper claims still has no test inside the plan.

Fix. Replace the nats measure by the held-out log score per instance of the generated card relative to the hand card. Make the difference between the full arm and the arm without the library the primary outcome, analysed against the number of preceding kinds of the same family. Blind the reviewer to arm and use more than one reviewer, or score corrections against the hand card automatically. Fix the design (a square that the number of runs fits), define the enumerator arm for an empty library, and budget it.

### 6. Section 5.1: the language model's record already enters through the residual, the prior is not normalised, and the annotator stage is not specified well enough to estimate

Location: Section 5.1 (equations 6 to 10, assumptions 1 to 3), 5.3, 6.4, 10.3.

Problems.

The prior mass of the residual is "learned" as the frequency with which closed questions ended in the residual. That frequency is the rate at which the language model's lists failed to contain the accepted answer. It is a statistic of the language model's record. Equation (6) therefore already weights the proposal as a whole by the model's past coverage, and the sentences "it contributes no probability" and "being named by the model gives a candidate no advantage beyond being compared" are not accurate. Assumption 1 sets $p(\ell \mid m)$ equal for the named candidates and for the residual, which says the list is no more likely to contain the truth than to miss it, and the learned residual mass then says otherwise. This is a sensible thing to do, and it is a coarse version of equation (10), but the text presents (6) as free of the model's record.

The prior $p_0$ over the named candidates is a set of base rates, and $p_0(m_\varnothing)$ is a Beta mean kept elsewhere. Nothing says how the two are put on one scale. Base-rate mass of expressible models that were not named is either dropped by the normalisation of (6) or belongs in the residual. The clean form is $p_0(m_\varnothing)$ as the probability that the truth is not in the list and the base rates renormalised within the list.

The residual's likelihood is "a broad alternative", taken in Section 6.4 from the alternative of Section 6.2, with a hand-set breadth. A Bayes factor against a broad alternative depends on the breadth, which is the objection the earlier review made to the uninformative null in kind grounding. It was repaired there and has moved here. It matters because persistent residual mass is the trigger for a change of structure (Sections 6.4 and 6.5). A broad residual will rarely win, so "none of these" will rarely be concluded.

In equation (10), $A_k(\ell \mid m)$ is the probability of a list given the true model. The space of lists is combinatorial and a confusion matrix over it cannot be estimated. Dawid and Skene treat one label from a fixed set per item. The reduction that is meant (for example, the probability that the true candidate is named, and that a given false one is named, per kind of proposal) has to be written. The number of scored proposals needed to estimate it is not in any budget, although stage 2 must decide between (6) and (10).

Of the two protections against double counting, the first, a request built only from facts that held before the surprising outcome, cannot be used for a why-question, because the model cannot be asked why something failed without being told that it failed. The second, a split of the record, has no meaning when the record is one failure. For why-questions neither protection is available as described.

"Before any record exists, $p_0$ is uniform over the candidates" remains a flat prior on a support chosen by an uncalibrated source with the data in view. The text relies on acceptance from later data to contain this, which is right, and should say so at that sentence.

Fix. State that (6) uses the model's coverage record through the residual and call that the first stage of the annotator treatment. Define the normalisation. Tie the breadth of the residual to a stated quantity and report the sensitivity of structural triggers to it. Write $A_k$ as a small number of estimable rates. Replace the two protections by one that works for a single failure, for example scoring the model's record only on questions whose acceptance data were gathered after the proposal.

### 7. The surprise signal reintroduces the sign rule in two places and still has no operative decision

Location: Section 6.2 (after equation 13, equations 16 and 17), 6.3 (first decision), 6.5 (trigger of the structure level), 7.1, 11.

Problems.

Section 6.2 says the sign of $\Lambda_T$ is not a trigger. Section 6.3 then makes a subject a candidate "when its filter or its chronic report gives it a positive value $V$". With a hazard greater than zero $\pi_T$ is always positive, so $V$ is positive for any subject on which the alternative ever did better. Candidates are ranked "against the cost of the call", which does not exist, so the operative rule is that the top-ranked candidate gets a question whenever the model is idle and the hourly bound is not reached. On the archive of Section 11, where the largest subject has 0.66 nats, the robot would ask its permitted number of questions per hour about noise. The rate limits bound how often it asks and say nothing about whether a question is worth asking. A provisional cost of a call in nats would be a threshold in the right unit and would be more candid than the present arrangement.

Section 6.5 makes "a positive chronic report" a trigger for a change of structure. That is a sign rule on $\Lambda^{\mathrm{chr}}$. Equation (16) compares a subject's own rate with the pooled posterior of its kind, which is a nearly sharp hypothesis once the kind has many outcomes. If subjects of a kind differ at all, $\Lambda^{\mathrm{chr}}$ grows without bound with the number of outcomes for every one of them. The model needs a between-subject spread (a hierarchical Beta-binomial), and the report needs a ranking and not a sign.

The quantity $\bar\ell$ is a mean "over the encounters to which the filter assigns misfit", and reports are withheld from a process whose excess has a mean "far from zero". Both are cuts without a stated value.

$T_h$ has no value anywhere in the paper. With $\lambda$ at 0.2 nats per metre and evidence of a fraction of a nat per subject, whether any test ever outranks the cost of a few metres of travel in equation (18) is decided entirely by $T_h$ and $\rho$.

The chronic report is presented as a design that has not been run, yet the archive, the Beta counts and the motivating door (14 failures in 39 crossings) are at hand, and Section 11.2 already tried a hierarchical prior that moved the count of positive subjects from 12 to 32. A new mechanism introduced in answer to a finding should come with the offline check that costs an afternoon.

The noisy-TV argument is made for the excess, which the design now uses only as a diagnostic. It should be made for the log ratio, where it also holds when the model is calibrated. Section 7.1 still says the inner voice "starts from excess surprise".

Fix. Give a provisional cost of a question in nats and state it as a threshold. Replace equation (16) by a hierarchical comparison and rank by it. Give $T_h$ a value with a sensitivity analysis. Compute the chronic report on the archive. Correct Section 7.1.

### 8. The budget of 100 to 150 hours leaves out most of what the paper now proposes, and the first plan does not follow the staging

Location: Sections 5.6 (last paragraph), 6.9, 10 (all budgets and the closing sum), 12.5 to 12.8; summary Section 5; title.

Problems.

The stage budgets do sum to about 100 hours with three predicates and about 150 with ten, and the arithmetic of the three worked cases is right. The sum excludes Experiment 4 at its real size (finding 5), all of Experiment 5 (three arms, then a further period "with new planted causes and new classes" after disconnection), the live loop, the probation periods ("added" without a figure), the scored proposals needed for $A_k$, and the instances of each predicate's nearest confusable alternative that the specificity check needs. The 110 cases per predicate cover the two rates of one test against "holds" and "does not hold" and contain no stuck doors.

Section 5.6 says several sources can be scored on the same cases "when each of them gives an answer", and stage 2 lists the person as a source with two rates per predicate. That is of the order of a hundred answers by a person per predicate, and the total given for a person is three to five hours. If the simulated supervisor stands in for the person, the rate obtained is the one that was planted.

The false-alarm rate is taken as known "to within half its value" at one standard deviation, which leaves the log-likelihood ratio uncertain by about half a nat. The term $\ln K$ in equation (11) is a heuristic for several hypotheses and is not in Wald (1945). The multi-hypothesis sequential test has its own literature.

Section 6.9 says each stage consumes the products of the previous one. The plan of Section 12.8 runs stage 3 in weeks 3 to 5, before stage 2 in weeks 5 to 7, and has no stage 1. The claim proposed for the milestone (a described class beats an uninformative card and the nearest competitor) is started by a person and involves no inner voice, no surprise signal and no loop. The first result will therefore test none of contributions 2 and 5, and the order shows that the stages are less dependent than requirement 8 says.

The summary gives "100 to 150 simulation hours for some twenty items". A hundred hours covers three predicates, which is about fourteen items. It also states "a child needs about two hours per word" as a fact. The 22 000 hours and 10 000 words still have no source.

The title and the name of Section 5 keep "fast grounding" although Section 5.6 now says that the robot is not faster per item. The name promises what the text withdraws.

Fix. Add a budget line for every experiment and for the specificity instances and the annotator record, and give the total that results. State the full time required of the person, or drop the person as a calibrated source from the first version. Either reorder the plan or say that stages 2 and 3 are independent. Rename the process (grounding by selection, or grounding under a time budget).

### 9. Section 11: statements about who wrote the attribution table and the enumerator are new in this revision and are unverified

Location: Section 11.5 ("We wrote this table ourselves"), Section 11.6 ("We wrote the enumerator from the same run notes as the attribution table"; "The three predicates were added after the true causes of the cases were known, and the enumerator's rules for them were written with the same knowledge"; "The enumerator's score in the first run was not recorded"), Section 11.8 ("The attribution table, the enumerator and the added predicates come from the same people and the same notes"); revision notes, item 13.

Problem. The first version said only that incidents were attributed "with a rule table in which every rule cites the run note it comes from" and that the control was "a table from outcome word to predicates". The earlier review raised authorship as a conditional ("if the same person wrote both from the same notes"). The revision turned that conditional into statements of fact, and I find no source for them in the first version or in the revision notes. The same holds for the statement that the enumerator's first-run score was not recorded, which could equally be a score that exists and was not reported. Section 11 opens with "Everything in this section is measured", and these sentences are not measurements. They may well be true. They were written by the reviser and not by the people who did the runs.

Three smaller statements of the same kind should be confirmed with them: that no reliability diagram was produced (Section 11.2), that the equality of 124 subjects and 124 sessions was not checked (Section 11.3), and that the controller's mission intake has not been read (Section 12.7).

Why it matters. The interpretation of the tie between the model and the enumerator depends on these sentences. If they are wrong in either direction the paragraph misreports the experiment.

Fix. The authors confirm or correct each sentence from the run notes and the scripts, and recover the enumerator's first-run score if the output still exists. Until then mark the sentences as unconfirmed in the text. The summary's Section 7 reports the tie without this caveat and should carry it.

### 10. The paper is hedged to the point that its contribution is hard to state, and its length is not justified

Location: whole document; Sections 1.4, 1.5, 3.1, 4, 13.

Problem. The body has about 31 700 words and the reference list 4 400 more. I count roughly eighteen sentences of the form "we do not claim" or "does not show", nineteen paragraphs of limits in Section 13, and a list of decisions still open. What remains positively asserted is the following: that humans have both functions (which Section 3.4 concedes is close to true by definition); a property, cumulative grounded growth, whose test is after the milestone; a scaffold thesis whose evidence is not yet reviewed; a comparison rule that the paper says is not new (Section 7.7); a design of which nothing has run; and a replay whose result is that the archive holds no world cause and that a rule table ties the model. The answer to the first question of Section 1.1 is now conditional on one species. The answer to the second (Section 4) is a placement that the paper qualifies in the next paragraph. Section 3.1 defines human-level intelligence by seven capacities only so that a disclaimer has content.

The earlier review asked for claims to be sized to the evidence. The revision did that by subtraction in every place at once, and did not then ask what paper is left. Two papers are visible. One is a position paper on language, inner speech and scaffolding for a cognitive-science audience, which needs the literature of finding 3 and no robot detail. The other is an engineering paper on proposal by a language model and acceptance by a belief system with an enumerator control, which needs Sections 5, 6 and 11 at half length and the results of stages 0 to 3. The present document is both and neither, with a project plan attached.

Fix. Split, and write each to a length the venue takes. The cut list at the end says what can go.

### 11. Earlier findings that are not resolved in the text

I checked each of the twenty findings against the text and not against the revision notes. Findings 7 (workspace), 9 (Penn and the comparative evidence), 14 (requirements as a working list), 18 (specific claims) and 19 (unplug as general criterion) are resolved in the text, with the residue noted below for 9 and 18. The others are resolved in part. The parts that remain are these.

Finding 1 is resolved in its main point. The residue is finding 6 above: the model's record enters through the residual mass.

Finding 2. The request for a protection against double counting is answered by two protections that do not work for a single failure (finding 6). The request to give the residual a stated origin is met for its prior mass and not for its breadth.

Finding 3. The property is renamed and the experiment is designed, but it is outside the plan, its second measure is degenerate, and the statement that the tested system has requirements 1 to 5 conflicts with Section 8.1, which lists the open half of requirement 1, the second direction of requirement 2 and the specificity checks as missing without a design.

Finding 4. The text now states the disjunction problem and a specificity requirement. The requirement is relative to a set of alternatives chosen by the designers, so the disjunction returns for any alternative outside the set, and only shut against stuck is worked out. The other nine predicates have no named confusable alternative and no separating test. Kind grounding has no counterpart of "recorded as a disjunction" for a card whose nearest competitor has no card.

Finding 5. Addressed by a new section that has its own problems (finding 4 above). The notes say that statements about learning "new concepts" were removed. The word "kind" is now a defined term (a card), and the text still uses "new kind" in the ordinary sense in Sections 1.2, 3.1 (ii), 4.2 and 8.4 ("cannot add a category for a new kind of thing, which a rat or a bee can do").

Finding 6. The loop has been given a function that a direct call with retries would also have (finding 2 above). The conflict with the aphasia evidence is answered by the scaffold argument, which finding 3 above disputes.

Finding 8. The target is defined and necessity is conditional. The criterion that separates the components fails on object identifiers and on nonparametric models (finding 4 above). The reply to the monolithic counter-position ("such a model would still need to exhibit the two functions") assumes the decomposition it is meant to defend.

Finding 10. The sign of $\Lambda$ is no longer a trigger by name. A positive $V$ and a positive chronic report are (finding 7 above). $T_h$ is still free and now has no value.

Finding 11. The chronic channel exists on paper and is uncomputed. Habituation is asserted as a Beta per context and is not derived, whatever the notes say.

Finding 12. Resolved in the text of Section 5.6. The summary and the title still carry the old suggestion (finding 8 above). The list of hand-set numbers in Section 5.2 gives no values and omits the error probability of 0.05, the posterior of 0.95, the share of random tests, the length of probation and the hourly bound.

Finding 13. Resolved in the full text by statements that are themselves unverified (finding 9 above). The summary does not carry the caveat.

Finding 15. "Level" is still used for other things ("the levels of kind, transfer and structure" in Section 12.1, "concept-level surprise" in Section 9.6, "a meta level" in Section 7.4). Several project terms are still used without definition (see finding 15 below). Summary and full text disagree in places (finding 12 below).

Finding 16. The notes say that Section 14 and the milestone were kept on purpose. They remain a project plan inside a theory paper, with a conference deadline, week numbers and the sentence about the controller's mission intake.

Finding 17. The added literature is the list the earlier review proposed. What the new arguments need has not been added: the verbal-interference studies, the work on private speech in children, inner speech in aphasia, the complement-syntax account of false belief (de Villiers), Fodor's and Rey's replies to Carey, Spelke (2003) for the proposal that language combines core systems, Fodor and Pylyshyn (1988) in a paper whose second component is defined by compositionality, Lake and Baroni (2018), Clowes and Morse (2005), tool-using language-model agents as the competitor of the loop, and multi-hypothesis sequential testing.

Finding 18. The Dennett sentence was removed and Dennett (2017) is still in the reference list without a citation. Premack and Woodruff (1978) is also listed and never cited.

Finding 20. Mostly resolved. See finding 15 below.

### 12. Inconsistencies between Part I, Part II and the summary

Each is stated with its fix.

Requirement 1 is "typed and open" in Section 3.7, "typed and closed" in Section 8.3, and "in partial form" in the scope paragraph. State once what the tested system has.

Section 3.8 says the design does not implement the comparison of predicted with actual sensation. Condition 3 of Section 6.8 uses that comparison to detect an interruption. Remove one.

Section 6.8 feeds rejections back to the model. Section 9.3 gives the call no history. Section 14 item 10 leaves the feeding back of refuted hypotheses open. Align the three.

Section 6.9 says each stage consumes the previous one. Section 12.8 runs stage 3 before stage 2.

Section 7.1 says the inner voice starts from excess surprise. Section 6.2 says the excess is a diagnostic only.

Section 4.2 says a belief-only system can add categories. The opening of Section 4 says it cannot coin a symbol at run time. Section 8.4 says CORTEX cannot add a category "which a rat or a bee can do", and then calls this a limit of the design and not of belief-only systems. The three need one account of what a new category is.

Section 6.5 speaks of a "new model on probation" and Section 10.6 and the summary of a "new agent". The summary says that after unplugging "new grounding must stop", and Section 12.6 says its rate falls to that of the system without a language model. The summary lists four limits of a belief-only system and attributes the last to Penn and colleagues, and Section 4.2 lists five and attributes the second and the fifth. The summary uses "card", "owning process" and "enumerator" without defining them.

Experiment 1 has an arm with an open-vocabulary detector, for which the stated measures (existence log Bayes factor, pose and size error) are not defined. Its refutation rule says "not better than the uninformative card and the competing card" without saying whether both or either. Stage 3 in Section 10.4 lists five arms and Experiment 1 six.

"Class" in Part II and "kind" in Part I are the same thing and are never equated in a sentence. "Twelve kinds" in the summary is "twelve classes" in Section 12.5.

### 13. References marked [check]: those I believe are wrong in author, venue or content

The list has 74 marks. I believe the great majority are right in author, year and venue, including Apperly and Butterfill, Asada et al., Begg and Greenes, Bender and Koller, Bruineberg et al., Burda et al., Cangelosi and Harnad, Colombo and Wright, the DreamCoder and LILO author lists, Fagot and Thompson, the five Fodor books, Friston et al. (2016) and (2024), Friston and Penny, Gentner et al. (2013), Hagiwara et al., Heyes, Itti and Baldi, Kambhampati et al., Kaminski et al., Laurence and Margolis, Margolis, Mayberry et al., Millidge et al., Mirolli and Parisi, Modirshanechi et al., Nedergaard and Lupyan, Oppenheim and Dell, Penn and Povinelli, Piantadosi et al., Quilty-Dunn et al., Ratliff and Newcombe, Roy, Sandved-Smith et al., Scheutz et al., Schick et al., Schwartenbeck et al., Shanahan, Shiryaev, Smirnova et al., Spaepen et al., Steels (2008), Taddeo and Floridi, Taniguchi et al., Taylor et al., Wald and Wu. All still need a catalogue check. The following I believe are wrong or misused.

Piriyakulkij and Ellis (2024). As I recall, the paper has four authors (Piriyakulkij, Langenfeld, Le and Ellis). It should be cited as Piriyakulkij et al. in Sections 5.1, 5.5 and 7.7.

Lake and Baroni (2023), Section 3.6. The paper is cited for the statement that a language model's compositional behaviour is less reliable on deep or novel structures. Its main result is that a network trained by meta-learning achieves systematic generalisation like that of people. The limitation is the subject of Lake and Baroni (2018), and the 2023 paper reports it only for a large language model used as a comparison. Cite the 2018 paper or reword.

Lupyan and Mirman (2013) and Baldo et al. (2010), Section 3.5. Bibliographic details look right. The content does not support the corollary for which they are cited (finding 3).

Mayberry, Lock and Kazmi (2002), Sections 3.4 and 3.5. Details look right. The paper is about linguistic ability and is used in Section 3.5 and in the summary as if it showed impaired higher-order skills.

Clowes (2007), Section 7.6. The text describes "the self-directed speech of simulated agents studied by Clowes (2007)". The article in the Journal of Consciousness Studies is, as I recall, a theoretical model. The simulations are in Clowes and Morse (2005). Cite both or change the description.

Friston et al. (2016) and Schwartenbeck et al. (2019), Sections 2.1 and 6.5. They are cited for three time scales that include the learning of structure. The first treats inference and learning, and the second distinguishes two kinds of exploration. Structure learning as a third scale is in Friston et al. (2017a) and Smith et al. (2020), which are already in the list.

Spelke and Kinzler (2007), Section 3.4. It is cited for the proposal that language combines the outputs of core systems. That proposal is in Spelke (2003), "What makes us smart? Core knowledge and natural language", in the same volume as Gentner (2003).

Shiryaev (1963), Section 6.2. Shiryaev's problem is the optimal stopping of a process that changes once and does not return. A filter with a return hazard is an ordinary two-state hidden Markov filter. "Of the kind treated by Shiryaev" should become "related to".

Wald (1945), Section 5.6. The reference is right. The formula with $\ln K$ is not Wald's.

Levelt (1989). Right. The perceptual-loop theory was first stated in Levelt (1983), which could be added.

Dennett (2017) and Premack and Woodruff (1978) are in the list and not cited. The list is sorted by the punctuation after the surname in places (the Friston and Cox entries are out of the usual order).

### 14. Symbols: every one is defined, several are defined twice

Location: Sections 2.1, 5.1, 5.6, 6.2, 6.3, 6.5, 8.5.

$p_0$ is the prior over candidates in Section 5.1 and the predictive probability under $M_0$ in Section 6.2. The text says so in a sentence, and equation (6) is then used again in Sections 6.3 and 6.4 beside the other meaning. $k$ is the kind of proposal in equation (10), the dimension in equation (13), the number of successes in equations (16) and (19), and the index of a primitive in equation (21). $K$ is the number of candidates in equation (11) and of covariates in equation (19). $\ell$ is the proposal and $\bar\ell$ a mean log ratio. $c$ is the context in Section 5.1 and a cause in Section 6.3, and $C$ the preferences. $\pi$ is a policy in equation (4) and $\pi_t$ the probability of misfit in equation (14). $G$ appears in equations (4), (18) and (20). $d$ is a distance, $\bar d$ a divergence and $d_{ik}$ a signed distance. $m'$ is a summation index in equation (6) and the nearest competitor in equation (11). $R_{\max}$ is a count and $R_i$ a variance. Equation (4) is used by no later equation, since (18) and (20) are said not to be derived from it. $T_h$ and $\rho$ have no values or units. Fix by renaming (for example $q_0$ and $q_1$ for the two predictive models, $s$ for successes, $j$ for the kind of proposal).

### 15. Style

The prose is plain and in the first person plural, and I found no "the owner" and no "honest". Remaining points.

Project vocabulary without definition: "the engine review" and "the calibration items" (Sections 8.3, 9.2, 9.6), "once the shared engine is frozen" (12.8), "warm start" (12.7), "the supervisor" (10.2), "fleet action" and "the fleet" (9.5, 10.6), "a refusal rule exists" (10.4), "household vocabulary" (10.2), "campaign periods" and "campaign notes" (11.8), "the procedural-memory plan" (10.7), "affordances" (10.6), "the homeostasis designs" (8.3).

References to the history of the design: "This observation is the origin of the chronic report" (11.3), "were defined after it" (11), "Four designs exist outside this document" (8.1), "The following decisions have been taken in this document" (14), and the subtitle "second revision". The disclosure that the chronic report was not computed is needed. The narrative of how it arose is not.

Phrases that label and do not describe: "is where rumination would appear" (6.8), "This is its home stage" (10.3), "points the other way" (3.4), "We are not comfortable adopting the theory" (3.8), "a live possibility" (13). The run-in headings of Section 13 ("The evidence is thin.", "Supervision enters through the gates.") are short assertions of the aphoristic kind the authors say they avoid.

"X and not Y" still occurs about two dozen times. Several carry content. "a decision and not a fact about the language model", "as a likelihood and not as a prior" and "stored and not reused" could be plain sentences.

## What is strong

The paper says what it does not show, in the introduction and not only in a limits section, and the labels of evidence now include one for statements read from code.

The statement of which symbol is grounded, the worked case of shut against stuck, and the rule that a test which cannot separate two properties grounds only their disjunction are a clear and usable result. I have not seen the disjunction problem turned into a record-keeping rule for a robot's predicates elsewhere.

Section 5.1 is much better. The comparison is presented as a definition, the three assumptions are named with their risks, the annotator treatment is staged behind an acceptance test, and the double counting is stated where it occurs.

The controls remain the best part of the plan: the enumerator, the uninformative card, the card of the nearest competitor, held-out worlds built by someone else, pass bounds written before the run, and the promise to report a tie as negative. The new arm with an open-vocabulary detector in Experiment 1 is the right challenge to the whole approach.

Section 11 reports against the authors' interest and the revision made it more severe, not less. Section 8.5 is a precise diagnosis. Section 6.6 on selection after failure and the treatment of partial verification bias are correct and uncommon in this literature.

Section 5.6 now does the arithmetic against the nearest competitor with measurement noise, shows that the cost of a kind ranges from one instance to tens, and gives the comparison with a child that prevents the misreading. The worked numbers are right.

Section 3.6 faces the fact that an autoregressive model is already a serial self-perceiving process, and Section 3.8 no longer opposes the workspace. Both were weak points and are now fair.

## Recommended cuts

The following would bring the body from about 31 700 words to under half that without losing an argument.

Section 2.1. Remove equation (4) and its paragraph, which nothing uses, and equation (5), which is used once in a subordinate clause. Keep (1) to (3) only if Section 8.5 stays. About 500 words.

Section 3.1. Remove the seven-capacity definition of human-level intelligence, since nothing is claimed about it, and state the two functions and the criterion directly. About 400 words.

Section 3.4. Keep the aphasia and the developmental evidence. Reduce the comparative paragraph and the deaf-signer paragraph to three sentences each, since the first is now "only suggestive" and the second supports a conclusion (no particular modality) that the design does not use. Move recursion to one sentence in the limits. About 700 words.

Section 3.7. Reduce the eight requirements to those the tested system has, in a paragraph each, and list the rest in one sentence. The definition of the cost-curve test is repeated in Section 12.5 and can be given once. About 900 words.

Section 4. Reduce to two paragraphs inside Section 3 (what does not need language, and the five limits). About 500 words.

Section 5.5. Merge with Section 7.7, which repeats it. About 400 words.

Section 6.9 and Section 10. The stages are listed twice. Keep one table-free list with budgets, in Part II. Remove stage 5's six-step procedure and the fleet detail. About 1 200 words.

Section 7. Keep 7.1 (HUME) at half length, 7.6 and 7.7. Reduce 7.2 to 7.5 to one paragraph each of three sentences, and drop 7.9, whose content is in Sections 3.2 and 12.2. About 1 300 words.

Section 8. Sections 8.1 and 8.3 say the same thing in two orders. Keep 8.3 with the built, designed and missing labels inline. Move 8.5 to a technical note and cite it in one sentence. About 1 200 words.

Section 9. Keep 9.2 and 9.3. Fold 9.1, 9.4, 9.5 and 9.6 into Section 10's stage list. About 800 words.

Section 11. Keep 11.1, 11.5, 11.6 and 11.8. Reduce 11.3 and 11.4 to a paragraph each and move the churn analysis to the developer report it motivates. About 700 words.

Section 12. Remove 12.7's list of code changes and all of 12.8. Remove the caution on recursion after 12.4. About 700 words.

Section 13. Group the nineteen paragraphs into five (claims, grounding, mechanism, evidence, simulation). About 400 words.

Section 14. Move to a project note.

Reference list. Remove the two uncited entries and the entries that survive only in the reduced parts of Section 7.

If the document is split as finding 10 suggests, Sections 3.2 to 3.6 with the literature of finding 3 make the position paper, and Sections 5, 6, 11 and 12 with the cuts above make the engineering paper.
