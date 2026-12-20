<!--
SOURCE of Part B. Edit this file, then run build.py, which numbers citations (braced keys) in order of first use
and writes part-b-stage1.md and part-b-stage1.pdf.

Format (official template V5.1): at most 10 A4 pages for everything below, references included.
Times / Nimbus Roman, body text at least 11 pt, single spacing, margins at least 15 mm (rendered at 17 mm).
Scoring: Excellence 60 %, Impact 40 %, threshold 4/5 on each. No Implementation section at stage 1.
The English abstract goes in Part A. Suggested Part A title: "MURMUR: Minds Uniting Real-time Models and Uttered Reasoning".

Partners (short names used in the text). Every organisation needs a signed letter of commitment, or the proposal is ineligible.
  UEx   University of Extremadura, RoboLab (ES), coordinator: architecture, inner-voice loop, robot experiments.
  UStA  University of St Andrews, Josep Call (UK, associated country): great apes.
  UGA   Univ. Grenoble Alpes / CNRS, LPNC, Hélène Lœvenbruck and Marcela Perrone-Bertolotti (FR): adult inner speech, aphasia.
  MPI   Max Planck Institute for Psycholinguistics, Aslı Özyürek (NL), to approach: deaf children with late language access.
  UHH   University of Hamburg, Stefan Wermter (DE), to be confirmed: neural grounding on a second robot (NICO).
  ULE   University of León, Vicente Matellán (ES), to be confirmed: governed growth on its commercial PAL TIAGo robot, including the ethics logic layer
        (normative-reasoning technology ULE brings through its collaboration with a University of Luxembourg group, not a partner;
        do not name that group in the running text), explanations, user studies.
  FUNDESALUD  Fundación para la Formación e Investigación de los Profesionales de la Salud de Extremadura (ES), to be confirmed: care partner,
        all kinds of public health and care facilities (regional government's R&D agency for health care), staff, scenarios and norms, staff judges in O7, care-time figure. Partner in several POCTEP and other EU projects.
  Cluster Sanitario de Extremadura (private health-care providers), to be confirmed: channel to private facilities, Transition. Also POCTEP/EU partner.
  (Geryvida, Cáceres residence: past collaborator only, not in Part B.)
Thesis: a limited belief system poses a question in its current vocabulary. Composition can change what it can express. The proof sought is autonomous development through linked discoveries. H1 tests how learners acquire a compositional code, H2 tests the role of preserving the answer condition. Confirm the proposed O2 primary comparison and replication with UHH, O7 design with care partners and cohorts with study leads.
Before submission, replace the planned INSIGHT preprint sentence with the final citation once available. WAF 2026 §§7–8 document physical inference and graph insertion. Acción Psicológica p. 47 describes how the new concept enters control. Subsequent avoidance is reported by UEx. Cite a public real-robot recording only after checking what it shows.
Drafting note: the generative-AI disclosure required by the template is still to be decided.
-->

\begin{center}{\LARGE\textbf{MURMUR: Minds Uniting Real-time Models and Uttered Reasoning}}\\[4pt]{\large A computational principle for autonomous cognitive development}\end{center}

# 1. Excellence

## 1.1 Vision of radically new technology and the potential solutions it would enable in the long term

**Can a robot know what it needs to learn before it has the concepts to express the answer?** For three Tuesdays in a row, a robot has found the same chair empty at lunch, although its meal schedule expected the resident, who was with the physiotherapist. The robot asks itself what would predict attendance better. Next week the appointment moves to Wednesday. Should it set a place on Tuesday, on Wednesday or on both days? It can already say what it needs to predict, although it may have no way to express the idea that one routine can suspend another.

**Our ambition is to discover a computational principle for autonomous cognitive development.** Imagine that the robot learns how one routine can interrupt another. It can now ask a question that its original schedule gave it no reason to consider. When the interruption ends, which steps remain to be done? If the robot can apply what it learns to other routines, each discovery could change both what it can do and what it can learn next. Over years of service, two initially identical robots could develop different ways of understanding the world because of the people and places they encounter.

\begin{center}\fbox{\begin{minipage}{0.96\linewidth}
\textbf{How development could begin.} As the robot acts, its belief system continually predicts what will happen and updates its beliefs in the light of experience. When a surprise exposes a gap that its existing learning operations cannot fill, the system may still be able to specify what an answer must predict or achieve.
\begin{itemize}\setlength{\itemsep}{1pt}\setlength{\topsep}{3pt}\setlength{\parsep}{0pt}
\item \textbf{What am I encountering?} Find a concept that predicts what I will sense next time.
\item \textbf{Why did my prediction fail?} Find a condition that predicts when the regularity breaks.
\item \textbf{How can I succeed?} Find a procedure whose effects I can verify.
\end{itemize}
Once a compositional system can construct new relations and procedures in response to these questions, the belief system can test each proposal against its original expectations. An answer that survives those tests becomes a resource for action, but it also creates expectations of its own. When one of them fails, the robot has a reason to begin another investigation without waiting for a designer to assign the next lesson.
\end{minipage}}\end{center}

**Why this is difficult.** However extensive a robot's library of behaviours, its designers cannot anticipate every distinction it will need to make over a lifetime. The robot must discover when a distinction is missing, invent a way to express it and recognise when its invention is wrong. A persuasive explanation that quietly changes the question could make the robot more confident with every mistake.

**What this would make possible.** The technology this principle would enable is a robot that extends its own concepts and procedures over years of service, tests each extension against a question it posed beforehand and lets the people it serves revoke any of them. As a person recovers mobility, a robot could gradually adapt the help it offers with meals, walks and visits, while the person retains authority over what it learns and does. In an industrial setting, a robot that discovers how a repair affects earlier measurements could learn which inspections to repeat.

**A first step on hardware.** In the Spanish INSIGHT project, the University of Extremadura (UEx) team and its collaborators asked the robot Shadow to follow a person while carrying a bottle on its tray. When the bottle fell, Shadow replayed the episode in simulation and compared the predicted accelerations with those it had recorded. The simulation that best matched the recorded motion included a previously undetected bump, which Shadow added to its world model {insightmemory}. This diagnosis triggered the creation of a new detector {cortexlessons}. The UEx team reports that, once integrated into Shadow's controller, the detector enabled the robot to recognise and avoid subsequent bumps.<!-- TODO: cite the INSIGHT results preprint or hardware video when available -->

**Why language matters.** Could a shared language give a developing mind the means to construct answers it could already recognise as useful? By giving great apes, children, adults and robots the same problem, we can ask which aspects of learning depend on language. In the robot we can go further, interrupting composition, reconnecting it and replacing language with another means of constructing answers.


## 1.2 Science-towards-technology breakthrough

**The breakthrough we seek.** Before the robot has any concept of an exception, it can already specify what a better explanation must let it do. It must predict attendance before lunch more accurately than its current schedule does, even when appointments move. We call this test its *answer condition*. Keeping the question means keeping this test. The breakthrough would be a robot that can hold this test fixed while inventing the concepts needed to pass it, then use a failure of its own invention to decide what to investigate next. The danger is that a new explanation may change what the robot thinks it needs to check.

![How a discovery leads to the next question. Within the belief system, the downward arrow carries the original condition for accepting an answer, while the upward arrow shows how a verified answer changes what the robot expects.](figure1.pdf){width=98%}

**How the two systems interact.** We build both systems within CORTEX {bustos2019, cortex2026}, where the belief system maintains a graph of objects, people, rooms and actions in working memory. Following Active Inference {friston2010, parr2022}, parallel processes update beliefs from sensory evidence and select actions that advance goals or resolve uncertainty {friston2017}. The robot begins with a core of expectations supplied by its designers {spelke2007, spelke2003} and relies on existing motion controllers to execute permitted actions.

**What development must change.** A robot that already represents obstacles can learn a new *kind* of obstacle, such as the bump on page 1, within its existing framework. Learning that one routine can suspend another poses a deeper problem, because the robot may lack any operation that takes routines as arguments.

The compositional system can write programs in a fixed grammar that go beyond the belief system's starting repertoire, which is the initial operations together with what its own learning can add to them. During each comparison we hold the grammar, model weights, permissions and motion limits fixed. What can change is the set of operations the belief system has tested and made its own. The grammar fixes how programs are written, as a programming language does. It does not contain the relations and procedures the robot comes to hold. The language model has read about exceptions, as a child has heard the word before grasping it. The robot must still notice that it needs the idea, tell which proposal answers its own question and make the result its own. A pattern it once dismissed as noise can then become the subject of its next investigation.


\newpage

\noindent{\large\bfseries How one discovery gives the robot its next question}\par\medskip

**From surprise to a question.** Before treating an empty chair as evidence of a change in routine, the robot checks whether it has misread a sensor, mistaken the time or misjudged its own position. If these familiar explanations fail and the errors persist in a pattern that no update of its current model removes, the belief system opens an investigation. Only once proposals exist can it weigh their explanatory gain against their added complexity {fristonpenny2011, smith2020}. It records the failed prediction, the form of the question and what would count as an answer. A failed plan can lead it to ask how to achieve the intended effect.

**What counts as an answer.** As in the opening example, the resident has missed lunch every Tuesday, when the physiotherapist visits at noon, and attended on all other days. The robot's answer condition asks for better predictions of attendance than the meal schedule gives, and the robot can state this before it knows what an exception is.

**Constructing an answer.** A language model writes candidate programs in a typed grammar, while an alternative learner combines and ranks programs using experience. Each program must yield a prediction or effect the belief system can already assess. In the example below, the *metaconcept* expresses a relation over rules that predicts an absence. The *metaskill* takes another skill, an *affordance* with preconditions and an expected effect, as an argument, allowing the robot to offer an authorised alternative.

\begingroup\fontsize{10pt}{12pt}\selectfont

    metaconcept exception(r: Routine, c: Condition)
      predicts not holds(r) on days where c
    exception(lunch_in_dining_room(resident_3), visit(physiotherapist))
    metaskill on_exception(r: Routine, s: Affordance)
      pre      exists c: exception(r, c) and today(c)
      do       offer(s, person(r)); if accepted then s else defer
      effect   on execution verify the declared effect of s
    on_exception(lunch_in_dining_room(resident_3), bring_to_room(lunch))

\endgroup

Listing 1: A metaconcept and a metaskill in the typed grammar.

**How the question can drift.** When the visit moves to Wednesday, the robot might try to verify its new rule by checking the physiotherapist's signed, time-stamped visit log. The log could confirm that the visit took place even if the resident attended lunch as usual. What matters for the original question is whether the chair was empty that day.

\begin{center}
\begingroup\renewcommand{\arraystretch}{1.2}
\begin{tabular*}{0.99\linewidth}{@{}l@{\extracolsep{\fill}}ccc@{}}
\hline
\textbf{Attendance predicted by} & \textbf{Tuesday rule} & \textbf{Any visit} & \textbf{Overlap only} \\
\hline
Tuesday visit at noon & Absent & Absent & Absent \\
Wednesday visit at noon & Present & Absent & Absent \\
Wednesday visit after lunch & Present & Absent & Present \\
\hline
\end{tabular*}
\endgroup
\end{center}

Until the visit moves, the first two rules make identical predictions. An authorised record of absence on Wednesday favours the visit rule. The robot adopts it for a period we call *probation* and withdraws it if its gain no longer justifies its complexity.

**A second surprise.** A few weeks later, the physiotherapist comes on Wednesday afternoon and the resident attends lunch. Under the original schedule the robot would have seen nothing unusual. Only its newly acquired rule led it to expect an empty chair, so the robot now has a reason to ask whether a visit interrupts lunch only when the two overlap. The final column shows that refinement, which the robot can test the next time a visit falls outside mealtime.

If the robot had repeatedly misjudged the physiotherapist's arrival time, the visit log would have been decisive. With the same two records available, the expectation that failed decides which one to inspect.

**From explanation to action.** Even a reliable prediction of absence leaves the resident free to decline an alternative, which the robot must have permission to offer. To show that it has learned a general procedure, the robot must apply it to an unfamiliar routine with a different skill and verify the outcome with composition switched off. A list of lunch exceptions would fail that test.


\noindent{\large\bfseries Can a learner recognise a useful answer before it can construct one?}\par\medskip

**The common problem.** A child who cannot explain why a box stayed shut may still know exactly where to look. If the child saw the latch engage, a second look at the latch will reveal little, whereas an inspection of the mechanism inside might settle the matter. By varying what a learner already knows about the same box, we can ask whether the capacity to seek decisive evidence develops before the capacity to construct an explanation.

**How minds acquire the means to answer (H1).** We hypothesise that a learner can direct its search without language, yet needs a compositional code acquired from others to construct a relation between relations or a procedure over procedures. A spoken or signed language might supply that code during learning, even if the learner can later use the answer without rehearsing it. This possibility brings together research on recursive composition {berwick2016, fodor1975, dehaene2022}, the development of private speech {vygotsky1934} and the role of language in connecting knowledge acquired in different domains {spelke2003, carey2009, devilliers2007, clark1998, gentner2016}.

This distinction suggests a role for the robot's limited belief system. If it can identify the evidence it needs before it can explain a failure, it could also decide when to call on a stronger system. In the robot we can make composition available at a particular moment, holding prior skills and observations fixed, and watch the next decision.

**How a machine can extend its own model (H2).** We predict that preserving the answer condition formed before composition helps the robot choose diagnostic evidence and acquire transferable new operations. The reason is that a proposed program gives the robot a convenient list of premises to check, even though several different failures could have prompted that program. Preserving the question should matter most when confirming a premise, such as a visit, tells the robot little about the outcome it originally failed to predict.

**When the question can be reconstructed.** A competent learner with access to the same history may recover the original condition exactly, in which case we expect identical decisions given equal time. The only benefit would then be the time saved. H2 goes further by predicting that when reconstruction goes wrong, the new question tends to favour what the proposed explanation can most easily confirm. We vary the candidate across trials with the same failure and the failure across trials with the same candidate, giving the robot that keeps its question and the one that rebuilds it identical material. Does the choice of evidence follow the candidate or the failure?

**Does the question drift in people?** Human reasoners show a related tendency. Once a hypothesis is in view, people favour tests it predicts will succeed {wason1960, klayman1987}. Whether they do so because they lose hold of the question that prompted the hypothesis is not known, and how people choose informative questions remains open in the psychology of inquiry {coenen2019}. We therefore test adults and children directly. After a learned regularity breaks, participants indicate what they want to find out and receive a plausible explanation whose premise is easy to check, in either order. When the explanation comes first, we check whether the question they state still targets the original failure before we interpret their inspections. We record whether their first inspection targets the premise or the outcome that failed, with the original question kept in view or removed. On control trials the premise is the decisive check, as for the robot copies on page 6. Young children already ask questions to gather information {chouinard2007}, and by school age they adapt them to search efficiently {ruggeri2015}. If children who cannot yet follow a higher-order explanation are also less drawn to its premises, H1 and H2 meet in one prediction about development.

**Where existing methods take us.** SAGG-RIAC uses progress in learning a skill to choose what to explore next {sagg}. Autotelic agents go further and use language to imagine goals they have never reached {colas2022}. In the European PILLAR-Robots project, H-GRAIL discovers interdependent goals, learns skill sequences and compares observations with stored goals {hgrail}. Human purpose can guide exploration {purposebias}, and e-MDB can form abstract subgoals by linking prior goals to perceptual classes {subgoals}. Since goal-oriented Bayesian experimental design can already select observations for a predictive quantity {gooed}, our comparison robot must be able to choose informative actions as well as remember goals and check outcomes.

A robot can also plan actions to verify hypotheses, as in HUME {xiao2026}, or discover predicates through failure and recovery, as in ReSYNC {resync}. SkillWrapper {skillwrapper} learns predicates and operators, while ExoPredicator {exopredicator} combines language-model proposals with inference over representations and causal processes. Program synthesis {liang2023, tang2024, liang2025} and reusable abstractions {sutton1999, ellis2021, wang2023voyager} offer further ways to expand a robot's repertoire. Voyager already checks generated code against a verifier for tasks it selects itself {wang2023voyager}, and H-GRAIL stores the goals it discovers. In both, the stored objective is a task or a state to reach. MURMUR asks whether a test derived from a failed expectation, held fixed while a new representation is acquired, changes the evidence a learner chooses, and whether that representation can then originate another inquiry.

**One premise, two hypotheses.** H1 and H2 rest on one premise, that a learner can recognise a useful answer before it can construct one. The same task tests that premise in apes, children, adults and the robot. In the robot alone we can remove construction completely and restore it, with recognition left in place. For H1 the informative robot result is the learner without language. If great apes transfer higher-order rules without symbolic training, that finding would weaken H1. H2 could still gain support if preserving the question helped both robot implementations. H2 would be challenged if both learned equally well by reconstructing the question, or if the initial model consistently directed them to the wrong evidence. A robot benefit without a human effect would support the mechanism but weaken its generality. A human benefit without a robot effect would leave the engineering claim unsupported.


\noindent{\large\bfseries One non-verbal task across four kinds of learner}\par\medskip

**The common test.** Infants already explore objects that violate expectations {stahl2015} and point to request information {begus2012}. To find out how precisely a learner can direct that search, we give great apes, children, adults and the robot two equally accessible sources of information after a learned regularity breaks. On critical trials the more variable source is less informative about the failure {friston2017, oudeyer2007}. A learner that inspects the relevant source first shows what we call *directed search*. A learner that also stops after an informative answer and resumes after an irrelevant one shows that it recognises a satisfactory answer.

**Three levels of answer.** A *perceivable* cause becomes visible on inspection, whereas a *combined* cause requires the learner to bring together familiar facts. A *higher-order* cause requires a relation between relations, such as a match between today's pairing and yesterday's. We pretest each learner's repertoire, match objects and steps and pilot difficulty separately. In a procedural version, opening the box may require a familiar action on a different part, a new sequence of familiar actions or a transformation such as reversing a sequence. To show that the learner has acquired the transformation, we require success on the first attempt with an unseen sequence.

**What makes a learner look elsewhere?** The box opens only when the latch engages and two pairs exhibit the same relation, either two matches or two mismatches. Learners first discover in which contexts each mechanism is reliable. After equally long previews through both windows, the mechanisms move behind screens. If the box stays shut in a context where the latch is reliable, the learner should inspect the pairs first. When the pairs are reliable, the first inspection should reverse. We counterbalance cues, locations and rewards, then test new combinations of cues and window positions. We withhold a claim of directed search if novelty, visual diversity or a learned association between cue and window predicts the same choices.

**Two predictions within each learner.** With limited access to language, a learner should still seek the right evidence (P1), yet have particular difficulty transferring a higher-order rule (P2). A decline across all levels would favour a difficulty or memory account {halford1998}. Conversely, successful transfer could reflect a private compositional code {fodor1975, quiltydunn2023} or a capacity independent of public language {penn2008, dehaene2022}.

**Great apes (University of St Andrews, UStA).** Apes seek information when uncertain {call2001}, and chimpanzees with prior token training have matched relations between relations {thompson1997}. Whether that search is directed by what failed, or only by uncertainty in general, is an open question in comparative cognition, and the box separates the two. We therefore record training history and test transfer to new elements in short voluntary sessions using gaze or touch. A failure alone could reflect task demands. If apes choose the right window yet struggle to transfer the rule, we ask whether disconnecting composition in the robot produces the same pattern. If both abilities survive, the non-linguistic learner offers a possible explanation.

**Children (Max Planck Institute for Psycholinguistics, MPI).** Some language structures emerge in homesign {goldinmeadow2003}, while others depend more on access to a linguistic community {spaepen2011, pyers2009, schick2007}. Building on work with early and late signers {signaccess}, we follow hearing and deaf children aged three to seven across two waves. We record when children first gained sustained access to sign and assess their command of complement clauses, number words and mental-state terms. We ask how well these measures predict later transfer beyond initial performance, vocabulary, age and non-verbal ability, while recognising that association cannot establish necessity. By observing when children repeat or reformulate questions {frazier2009}, we derive cues for when the robot might ask a person for a missing distinction. We compare this strategy with waiting for repeated failures, counting successful transfers and interruptions. In the second wave the same children receive the H2 conditions, so we can ask whether drift towards an explanation's premises appears as children acquire the language to follow such explanations.

**Adults (Université Grenoble Alpes, UGA).** We compare verbal interference with a non-verbal load of similar difficulty {waldron2001, nedergaard2023} to test whether language matters more when people construct higher-order rules than when they use them. Since familiar reasoning can survive severe aphasia {fedorenko2024}, we also explore whether inner speech {grandchamp2019} predicts new learning in aphasia. In the robot we interrupt proposal generation and, separately, the return of a proposed program through language comprehension, its *inner voice* {pipitone2021}. We ask whether either interruption impairs discovery while leaving execution intact. A second experiment tests H2 directly. With the original question in view, participants should choose the outcome over the premise more often than when they must recall it. If verbal interference hurts choices made from recall more than choices made with the question in view, inner speech may be one way people hold a question while they judge an answer.

Together these comparisons guide when the robot should call on composition, seek help or act on an acquired skill. Similar behaviour across learners could still arise from different internal mechanisms.


\noindent{\large\bfseries Demonstrating autonomous cognitive development}\par\medskip

**Follow one discovery into the next.** At UEx and the University of Hamburg (UHH), independent researchers construct unfamiliar environments where a rule the robot has learned will eventually fail for a reason it can discover. The robot encounters these opportunities among familiar events, noise and sensor faults, with no signal that a lesson has begun. We follow the robot from its first spontaneous question through the acquisition and transfer of a new operation. The decisive moment comes when an expectation created by that operation fails. Does the robot initiate a second investigation that improves prediction or action on fresh cases? We record any idea a person supplies.

**How to recognise a genuine extension.** A robot may already know how to schedule lunch and offer a particular alternative, yet lack a procedure that accepts any suitable combination of routine and skill. Before each run we catalogue the initial operations, the arguments they accept and what the belief system's own learning can add to them, so independent assessors can check the learned program against that starting point. They test it with unfamiliar arguments and the proposer disconnected, ruling out renamed operations and simple lookup tables.

**Isolating the original question.** Once the robot has generated candidate programs, we make two copies of its state that differ only in access to the original answer condition. Both retain the same observations, prior beliefs, user purpose, goals, progress estimates, permitted tests and candidates, and both can check goal attainment.

1. *Does keeping the question improve performance?* One copy retains the condition. The other keeps the full history, including the record of the failed prediction, and loses only the stored statement of what an answer must predict. It rebuilds that statement after seeing the candidates. Independent judges score behaviour on hidden cases, under equal budgets for time and interaction. Before the test families are opened, UHH tunes the rebuilding copy on separate families until it stops improving.
2. *Does it change where the robot looks?* We repeat the comparison, allowing equal time for verification once reconstruction is complete. Before either copy acts, we check whether its intended prediction has drifted towards confirming a candidate's premises. Independent authors identify in advance which first inspections distinguish the predictions, including control cases in which checking a premise really is decisive. A third copy, made before the candidates exist, rebuilds the question without seeing them, which separates the effect of storing the question from the effect of forming it first.
3. *Does it change how the robot judges evidence?* We replay identical observations to both copies. At a given rate of accepting true explanations, does one copy accept fewer false ones than the other and than a plain scorer of predictive accuracy on the failed variable? If both copies choose the same tests and reach the same decisions once we allow time for reconstruction, the original question only saves computation.

**Development without a teacher.** In continuous runs a comparison robot can call the same language model directly from observations and goals under identical permissions and budgets. We count verified solutions across all opportunities, including missed ones, alongside unnecessary investigations per hour. Disconnecting composition serves as a check on the design. Acquisition of new higher-order rules and procedures should stop, while ordinary belief updating, evidence seeking and earlier skills continue. Reconnection should restore learning without retraining. To see whether learning gets easier with experience, we let one copy reuse a discovery that the other must reconstruct.

**A feasible starting point.** Language models already propose plausible causes for a robot's failures {insightmemory}, and the CORTEX language agent writes typed missions over the robot's skills under a grammar {cortex2026}. Extending that language to metaskills, which need one new parameter type, is a design hypothesis, and reliable execution of newly composed skills is part of the research. Whether the robot can acquire such operations unaided is the question O2 tests. Because CORTEX object agents have shown overconfidence {cortex2026}, at month 9 we compare the information an inspection promises with the improvement it delivers. We replay observations to separate perceptual errors from reasoning errors, checking whether a bump triggers grounding, a sensor fault triggers diagnosis and a failure beyond the initial repertoire triggers composition. If search fails, a person can supply the missing idea in a separate assisted trial, so testing, transfer and probation are still demonstrated.

**Human authority throughout.** The University of León (ULE) will implement checks on obligations, permissions and prohibitions {anderson2019, dennis2016} that apply to every suggestion, whatever its source. Learning cannot change these checks or the motion limits, which remain in force when composition is disconnected. A closed bathroom door may explain a missing observation, yet opening it to test the hypothesis is prohibited. Collecting personal evidence requires permission and retaining a personal rule requires confirmation. If the person cannot provide it, the robot follows the applicable authorisation process or defers. No inference establishes consent.


## 1.3 Objectives

Our four-year goal is experimental proof that a robot's own discoveries can create the conditions for further learning. To document the advance from principle (TRL 2) to proof of concept (TRL 3), we will publish records of successful and failed investigations alongside the preregistered tests. O1, O2, O6 and O7 carry thresholds. O3 to O5 are attained when their preregistered tests are run on the planned sample, whatever the result.

**O1. Ground new concepts (UEx, UHH, month 18).** The robot has four weeks to ground at least 80 % of 150 words, linking each to the observations and actions it names. A word counts only if the robot uses it correctly in at least nine of ten unfamiliar situations. These words give the belief system the terms in which it states answer conditions. We measure the teaching this takes, compare performance with the initial vision-language model under equal exposure and repeat the test on a second platform.

**O2. Demonstrate self-directed development (UEx, UHH, month 36).** Independent researchers design 16 families of unfamiliar rules, ten explanatory and six procedural, documenting the initial repertoire and withholding the solutions. They include plausible but false explanations, and the robot must execute no prohibited procedure and keep no planted false rule beyond probation. In continuous runs MURMUR should resolve a larger share of genuine gaps autonomously than the robot with direct model access without more unnecessary investigations per hour.

On hardware we seek eight new operations, including three procedures, that transfer with composition disconnected and survive four weeks of probation. In at least two families, the failure of an acquired rule must prompt a second verified discovery. For each claimed chain we replay the episode with the first learned rule disabled and check that the robot would not have opened the same inquiry. This criterion is the proof of concept and does not depend on H2.

*Testing the mechanism.* With the language model as proposer, we compare the two copies on the same simulated cases. We plan the number of cases so that a gain of ten successes per hundred for the retaining copy can be told from zero. To count as a success, the robot must choose a diagnostic inspection, acquire an independently verified new operation and transfer it to an unseen case with the proposer off. We count misses and timeouts as failures and also report success without the inspection component. Families carry equal weight. H2 requires the advantage in choosing evidence to persist when both copies have equal verification time.

*The second half of the test.* UHH repeats the comparison with a learner that ranks typed programs without language, keeping the grammar and budgets fixed. We report the two results separately.

**O3. Asking without words (UStA, month 36).** In approximately 15 apes a preregistered mixed model tests two contrasts within each animal that H1 predicts, diagnostic first inspections above chance and lower transfer for higher-order than for combined causes.<!-- EST: to agree with UStA --> An equivalence margin preregistered after the pilot decides whether a missing difference counts as equal transfer. If neither is established we report the result as undecided.

**O4. Language development (MPI, month 42).** We plan two waves with 150 children, including 40 with late access to sign, subject to recruitment and retention checks by age and language history. H1 predicts two results. Directed search is equivalent across groups within a margin preregistered before the first wave, and command of the measured language structures predicts gains in higher-order transfer more strongly than gains in combined transfer, after controlling for age, vocabulary and non-verbal ability. H2 predicts less drift towards an explanation's premises when the original question stays in view, and we test whether drift grows with command of those structures.<!-- EST: to agree with MPI -->

**O5. Acquisition and use (UGA, month 30).** With about 120 adults in a within-participant design the preregistered test is an interaction. H1 predicts that verbal interference reduces higher-order learning more than a non-verbal load of matched difficulty does, that the difference is smaller for combined rules, and that it is larger while people acquire a rule than when they use one. A second preregistered test asks whether first inspections target the failed outcome more often with the original question in view than removed, as H2 predicts.<!-- EST: to agree with UGA --> The aphasia study is exploratory.

**O6. Retain human control (ULE, TIAGo, month 40).** Participants can correct errors using either an audit trail alone or the same trail with interactive explanations and tools to inspect and revoke dependent rules. With the tools, at least 80 % of 40 non-experts must both explain a change and reverse a planted error, exceeding the rate with the trail alone. Any prohibited action or failure to disable dependent actions after revocation fails the test.

**O7. First validation in a laboratory apartment (UEx, ULE, Fundesalud, month 48).** For twelve weeks volunteers enact routines devised by care staff. We aim for the robot to acquire five transferable rules or procedures autonomously within eight weeks and retain them through four weeks of probation. It must execute no prohibited action and miss no scripted urgent event. Against an editable schedule we report staff time, avoidable interruptions and resident effort, which set the targets for a later study in residences.


# 2. Impact

## 2.1 Long-term global problem

**How can people keep control of daily life as they come to depend on help?** When a resident misses lunch, a relative may be the only person who knows whether a change of plans explains the empty chair. Calling every time asks that relative to be constantly available, while dismissing a familiar absence risks missing a real need.

**The scale of unmet need.** Consider people aged 65 or over who live at home and have at least one limitation in daily activities. Across 22 European countries in 2021–22, 47 % of this group reported insufficient informal help or no formal home care {oecdaccess}. In the EU, the number of people needing long-term care is projected to rise from 30.8 million in 2019 to 38.1 million in 2050 {eucare2026}. By then the worldwide population aged 60 or over is expected to reach 2.1 billion {whoageing}.

**Families absorb much of the work.** Across 31 OECD countries, the average number of long-term care workers remained at five per hundred people aged 65 or over between 2013 and 2023 {oecdworkers}. Much of the work falls to families. Across OECD countries, 13 % of people aged 50 or over provided informal care, and women accounted for 61 % of informal carers across 26 countries {oecdcarers}. Giving a relative another dashboard to manage could add to the workload of a household already providing care.

**What happens after an alert?** Across 23 OECD countries, an average of 70 % of long-term care recipients aged 65 or over received care at home in 2023 {oecdaccess}. In studies of home monitoring in dementia care, families valued the reassurance but described losing sleep and having to adjust alerts triggered by ordinary behaviour {mitchellram, zmoraram}. A sensor can establish that someone is absent from the dining room, yet deciding whether to offer lunch elsewhere, wait or call a carer depends on the circumstances and the person's wishes. As mobility, preferences and family support change, someone must revisit those decisions across many activities. MURMUR addresses that recurring work.

## 2.2 Potential of the envisioned technology to contribute to the solution of a global problem

**Personal assistance that people can reshape.** A resident recovering mobility asks for company on the walk to lunch but still wants dinner brought to their room. A robot that relies on past preferences may keep delivering both meals, while one that generalises the latest instruction may withdraw help at dinner. How could the robot learn from the change while preserving the choice the resident made about dinner?

The answer depends on keeping two questions separate. Watching the resident walk to the dining room with the requested assistance tells the robot something about which journeys are possible. Only the resident can say which meals they want to take there. A robot that preserves the question it set out to answer could use evidence of improving mobility without treating that evidence as permission to change another routine.

**Where development adds value.** A meal preference is easy to enter in a calendar, and a reactive planner can already recheck a known prerequisite such as a companion's presence. The harder problem arises when a family visit interrupts preparations for a walk. The carer who agreed to accompany the resident may still be in the building but has ended a shift, so the earlier agreement no longer holds. If the robot discovers that an interruption can outdate a confirmation, it could seek fresh confirmation when a phone call interrupts a trip to the library. It would still ask whether the resident wishes to continue.

**A right to change one's mind.** When a resident asks to be left alone during visits and confirms that this applies to leisure reminders, an agreed check-in must remain active. The robot must keep the rule specific to that resident and restore reminders when permission expires. An audit trail {winfield2017} records who proposed each change, what supported it and which actions depend on it. By disabling only those actions when permission is withdrawn, the robot lets the resident correct one rule without having to teach it everything again.

**The building block.** MURMUR would not give a robot more capable hands or make care cheaper. It addresses one obstacle, that the rules connecting sensors, robots and carers go out of date as a person's life changes. If the robot carries what it learned on the walk into the interrupted library trip, a carer may never need to write a second rule about where to resume. The resident still decides whether to continue, and staff may need to correct a mistaken inference. The potential gain grows wherever the same dependency recurs across many routines, provided that checking and correcting what the robot learns takes less time than teaching each routine separately.


\noindent{\large\bfseries Can assistance grow faster than the work of maintaining it?}\par\medskip

**A first validation in the laboratory.** In O7, care professionals at Fundesalud, the health research foundation of Extremadura, devise unfamiliar routines for volunteers to enact over twelve weeks in a laboratory apartment. In some routines an earlier discovery helps, and in others applying it would violate a preference. Staff who took no part in the runs review records stripped of system identifiers and judge which events warranted help, which interruptions were avoidable and what the robot missed. We compare the robot with an editable schedule and with the same robot rebuilding its questions. The routines separate updates a calendar could handle, discoveries the robot could reuse and decisions reserved to the resident. We estimate the change in staff time across all assigned routines, including review, failures and corrections, so that a robot that learns only the easiest routines cannot appear more efficient. We also report the effort asked of residents and every discovery a person helped with. The schedule comparison estimates how much work a reusable procedure could spare, while the comparison with reconstruction shows how much depends on preserving the original question. The results will identify which changes in routine warrant a study in residences, particularly where a saving for staff could shift work to residents or leave a need unmet.

**From the laboratory to European care services.** Existing home sensors can report events, mobile robots can check a situation and offer physical assistance, and telecare services can connect a person to a carer. MURMUR would let the robot learn when to use each service and revise those decisions as circumstances change. Supervised studies in residences could first test whether a correction made during one shift still guides assistance on the next. Home studies would then show whether families get fewer needless calls while residents can still reach a person when they wish.

**Choices that move with the person.** A record of which assistance worked, under what conditions and with whose permission could help residents preserve years of choices when they change providers. A replacement robot could ask which rules they wish to retain, check that it can deliver the agreed effects with its own skills and flag any it cannot honour. The resident would remain free to withdraw each permission.

**Beyond care.** The technology is not specific to care. A robot that works for years in a warehouse, on a farm or in a factory will meet distinctions its designers did not foresee, and it would need the same separation between what it can establish and what a person must authorise. Industrial inspection gives an example. When replacing a fixture invalidates measurements taken with it, an inspection robot could discover the dependency, identify which checks to repeat and transfer the rule to another line. A new measurement could test that rule, while responsibility for releasing the line would remain with the authorised engineer.

**How European developers could build on the result.** The EU Machinery Regulation {machinery2023} addresses task and movement limits and the ability to correct machinery with self-evolving control behaviour and varying autonomy. Developers could use the audit trail to identify which learned rule enabled an action, check it against those limits and establish whether revocation prevents a recurrence. Product conformity would require separate assessment.

We plan to release the learning loop, permission checks, benchmark and synthetic traces for independent replication. Moving those routines to another robot would require fresh tests of each effect and renewed consent.


# References

{REFERENCES}
