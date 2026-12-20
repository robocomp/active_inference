# MURMUR --- Independent Evaluation for the EIC Pathfinder 2027 Call

**Proposal:** *MURMUR: Minds Uniting Real-time Models and Uttered
Reasoning*\
**Basis:** Review of the submitted 10-page Part B, Stage 1 draft\
**Purpose:** Critical, realistic assessment against the relevant
Pathfinder Stage 1 evaluation criteria\
**Status:** Provisional evaluator-style assessment, not an official
evaluation

------------------------------------------------------------------------

## Executive assessment

I have reviewed the full 10-page MURMUR proposal, including the
architecture diagram, scientific hypotheses, experimental design,
objectives, impact section and references.

My overall assessment is that **MURMUR has a genuinely ambitious and
potentially competitive Pathfinder concept, but the current draft is not
yet submission-ready**. Its strongest feature is the attempt to turn a
scientific hypothesis about language and cognition into a testable
technological architecture. Its biggest vulnerability is whether the
proposal convincingly demonstrates that this architecture can be built,
validated and deliver a breakthrough within 48 months.

This assessment is deliberately conservative. It distinguishes
scientific ambition from evidence, feasibility and likely evaluator
confidence.

## 1. Evaluation framework

This review assumes the **EIC Pathfinder Open 2027**, rather than a
Pathfinder Challenge. The submitted document's format (10 pages,
Sections 1 and 2) is consistent with the Stage 1 procedure.

The Stage 1 assessment is based on two criteria:

  Criterion      Weight   Threshold
  ------------ -------- -----------
  Excellence        60%         4/5
  Impact            40%         4/5

Each criterion is assessed independently. Both must reach 4.0. The final
score is the weighted average. At least three evaluators assess the
proposal.

The official Stage 1 evaluation form identifies five assessment
questions: three under Excellence and two under Impact. The assessment
below follows those questions.

## 2. Estimated evaluation

### Overall provisional scores

  Criterion              Estimated score   Threshold Assessment
  -------------------- ----------------- ----------- -----------------
  Excellence                   **3.5/5**         4.0 Below threshold
  Impact                       **3.5/5**         4.0 Below threshold
  **Weighted total**           **3.5/5**         --- ---

These are independent estimates, not official scores.

### Diagnostic breakdown

The following sub-scores are diagnostic estimates to identify strengths
and weaknesses. They are not separate official Stage 1 scores.

  Assessment aspect                                  Estimated score
  ------------------------------------------------ -----------------
  Vision of radically new technology                       **4.5/5**
  Science-towards-technology breakthrough                  **3.5/5**
  Specificity and attainability of objectives              **3.0/5**
  Significance and urgency of the global problem           **4.5/5**
  Potential contribution of the technology                 **3.0/5**

------------------------------------------------------------------------

# 3. Excellence --- estimated 3.5/5

**Weight: 60% · Threshold: 4.0**

## 3.1. Vision of radically new technology --- 4.5/5

**Assessment: strongest aspect of the proposal.**

The central idea is clearly articulated: robots should be able to
acquire concepts and relations that were not anticipated by their
designers, rather than simply learning within a predefined ontology.

Three aspects are particularly strong:

-   The distinction between the parallel belief system and the serial
    compositional engine.
-   The four-step loop: identifying a gap, generating candidate
    explanations, re-entry and testing, and compiling successful
    explanations into the robot's model.
-   The claim that the resulting knowledge can operate without
    continuous language-model involvement.

The opening example of the care robot is effective. The walking frame,
the physiotherapist's visit and the resident's wishes make the
limitations of existing systems understandable without requiring the
evaluator to understand Active Inference.

Figure 1 on page 2 is also conceptually important. It gives the reader a
visual representation of the proposed breakthrough.

**What an evaluator might say:**

> The proposal presents a compelling and ambitious vision of robots
> capable of autonomously extending their conceptual repertoire beyond
> designer-defined representations. The integration of probabilistic
> belief systems and compositional reasoning offers an interesting
> direction towards genuinely adaptive robotic systems.

**Why not 5/5?**

The vision is more convincing than the technological demonstration
currently supporting it. The long-term application is attractive, but
the proposal still needs to establish that its central mechanism is
achievable.

## 3.2. Science-towards-technology breakthrough --- 3.5/5

**Assessment: promising conceptual breakthrough, but the evidence is not
yet sufficiently convincing.**

The proposal identifies a potentially interesting scientific and
technological gap:

-   Active Inference systems learn within predefined types.
-   Language models can generate compositional structures.
-   MURMUR connects both through a mechanism that tests and compiles new
    structures.

The distinction between adding new instances and adding genuinely new
types is particularly important. This is a credible foundation for a
breakthrough.

However, three questions are likely to arise.

### 1. Is the breakthrough sufficiently demonstrated?

The proposal contains encouraging preliminary results:

-   276/279 successful tool selections.
-   70/72 correctly written missions.
-   Approximately 0.9 seconds per answer.

These results demonstrate useful capabilities of the existing language
agent.

However, they do not demonstrate the central MURMUR breakthrough:
learning new relational types and metaconcepts beyond the closure of the
existing belief system.

This distinction is crucial. An evaluator might reasonably conclude that
the proposal demonstrates a capable language-model interface, but has
not yet demonstrated that the interface can produce genuine conceptual
expansion.

### 2. Is typed self-coding sufficiently specified?

Pages 4--5 describe concept cards, metaconcepts and affordance programs.

This is a good conceptual decomposition. However, the proposal needs to
make the distinction between syntactically valid programs and
semantically meaningful new concepts absolutely clear.

Type checking alone does not establish that a new relation is meaningful
or that it generalises.

The proposed simulated play-outs and probation mechanism help, but their
effectiveness remains to be demonstrated.

### 3. Is the proposed novelty sufficiently differentiated from program induction and structure learning?

The proposal discusses DreamCoder, Active Inference structure learning,
cognitive architectures and language-model-generated programs.

That is good. However, the exact difference between MURMUR and these
approaches should be even more explicit.

The critical novelty is not simply that an LLM writes programs. It is
that the system:

1.  Identifies its own representational gap.
2.  Requests a candidate explanation of the appropriate structural type.
3.  Tests that explanation against its own generative models.
4.  Compiles the surviving structure into a system that subsequently
    operates independently.

That four-part combination should be the centre of the novelty argument.

## 3.3. Objectives --- 3.0/5

**Assessment: measurable objectives, but their attainability is not yet
sufficiently established.**

The seven objectives are clearly numbered, have deadlines and mostly
contain measurable success criteria. This is good proposal writing.

However, there is a significant difference between having measurable
objectives and having objectives that are convincingly attainable.

O2 is particularly important.

The proposal aims to acquire at least five of ten planted causes new in
kind, which survive four weeks of probation and are not acquired by the
baseline.

This is an appropriate high-risk/high-gain objective. But there is
currently insufficient preliminary evidence to support its feasibility.

The feasibility section on page 7 is especially problematic:

-   The results for the four-link what-question loop still contain
    `[k]`, `[n]` and `[t]`.
-   The experiment demonstrating learning beyond the closure is still
    marked `[TODO: measure]`.
-   The alternative outcome with language models switched off is
    unresolved.

These are not minor editorial issues. They concern the central
technological hypothesis.

I would also question whether the experimental programme is too
ambitious:

-   Approximately 15 great apes.
-   Approximately 150 children, including children with different
    language-access histories.
-   Approximately 120 adults.
-   Approximately 20 participants with aphasia.
-   A complex robotic architecture implemented across three robotic
    platforms.

The programme is ambitious, but its feasibility depends heavily on the
partners' existing cohorts, access arrangements, task validation and
technical starting points.

The objectives need to convince the evaluator that the team can deliver
the proof of concept even if some of the scientific hypotheses are not
supported.

The statement that objectives are attained whatever the experimental
result is a good methodological principle, but it does not solve the
technological feasibility problem.

------------------------------------------------------------------------

# 4. Impact --- estimated 3.5/5

**Weight: 40% · Threshold: 4.0**

## 4.1. Long-term global problem --- 4.5/5

**Assessment: very strong.**

The ageing population and the shortage of care workers provide an
excellent starting point.

The proposal establishes a clear problem:

-   Increasing demand for long-term care.
-   Shortages of professional carers.
-   Growing dependence on home-based care.
-   The limitations of current domestic and care robots.

The figures on ageing, the care workforce and the number of care robots
are useful.

The argument on page 9 is particularly effective:

> What is normal, what is useful and what is allowed differ in every
> home and change with time.

This is a very good way of connecting the societal problem to the
technological limitation.

It explains why existing robots are insufficient and why a fundamentally
different learning architecture might matter.

The proposal also makes an important distinction: the problem is not
simply that robots need better perception or manipulation. They need to
acquire knowledge about the particular environment in which they
operate.

That is a strong impact argument.

## 4.2. Potential contribution of the technology --- 3.0/5

**Assessment: plausible contribution, but the pathway from the
technological result to real-world impact needs strengthening.**

This is the weakest part of the Impact criterion.

The proposal makes a convincing case that MURMUR could provide an
important building block for adaptive care robots.

However, the connection between that building block and a real solution
to the care problem is not yet sufficiently convincing.

Four issues stand out.

### 1. The technology is necessary, but not sufficient

The proposal explicitly acknowledges on page 9 that MURMUR does not
improve manipulation capabilities or reduce hardware costs.

That honesty is good.

However, the proposal needs to explain more clearly how the technology
integrates with the other components required for a useful care robot.

How does learning a resident's routine translate into a measurable
reduction in carers' workload?

The warranted-alerts experiment in O7 is a good beginning, but it is not
enough to establish the broader impact.

### 2. The pathway to real-world adoption is underdeveloped

The proposal mentions an EIC Transition project, a prospective care
provider and PAL Robotics.

However, several elements remain unresolved:

-   `[TODO: care provider]`
-   `[CHECK: agreed with PAL]`
-   `[TODO: name]` for the assessment body.

These gaps weaken the credibility of the long-term pathway.

### 3. The regulatory argument needs strengthening

The Machinery Regulation and AI Act are relevant to the problem of
systems that learn after deployment.

This is an interesting differentiator for MURMUR: controlled, reversible
and auditable learning.

But I would avoid implying that the proposed architecture automatically
solves regulatory compliance.

It is better to demonstrate how MURMUR could contribute to making
adaptive behaviour verifiable and assessable.

### 4. Agriculture potentially dilutes the impact argument

The section on agriculture is interesting, and I understand why it is
there: it demonstrates that the underlying technology is not restricted
to care robotics.

However, in a 10-page proposal, I would give priority to the care
application.

The proposal should establish one exceptionally convincing impact
pathway before expanding into additional applications.

------------------------------------------------------------------------

# 5. The five changes to prioritise before submission

These are the changes most likely to move the proposal from below
threshold to competitive.

## Priority 1 --- Complete and strengthen the preliminary evidence for O2

This is the most important change.

The proposal needs at least one convincing demonstration that the system
can acquire a relation type that was not present in its original
architecture.

I would prioritise:

-   One complete end-to-end example.
-   Quantitative results from the baseline comparison.
-   Evidence of generalisation to a new context.
-   Evidence that the resulting concept operates without further
    language-model calls.

Without this, the central breakthrough remains a hypothesis rather than
an emerging technology.

## Priority 2 --- Make the technological novelty unmistakable

I would strengthen the comparison with existing approaches.

A particularly useful comparison would be:

  -----------------------------------------------------------------------
  Existing approaches                 MURMUR
  ----------------------------------- -----------------------------------
  Learn within existing               Extend representational types
  representations                     

  Receive externally defined tasks    Identify internal gaps

  Generate candidate programs         Test candidates against generative
                                      models

  Retain predefined structures        Compile new structures into the
                                      belief system
  -----------------------------------------------------------------------

This would help evaluators understand why MURMUR is not simply another
LLM-based robotics architecture.

## Priority 3 --- Strengthen the feasibility argument

I would give more space to the existing CORTEX implementation and
explain exactly which components already exist and which must be
developed.

In particular, distinguish:

-   Existing capabilities.
-   Components currently under development.
-   New scientific and technological contributions.
-   The main technical uncertainties.

The evaluator must see a credible starting point, not just a
sophisticated architecture.

## Priority 4 --- Make the impact pathway more concrete

The care application should remain the central use case.

Explain the causal pathway:

**New conceptual capabilities → adaptation to individual households →
more relevant alerts and assistance → potential reduction in
configuration work and support burden for carers.**

Strengthen this with a committed care provider, a clearly defined
prospective user and a realistic route towards testing in actual homes.

## Priority 5 --- Remove every unresolved editorial and partnership issue

There are still numerous `[CHECK]`, `[TODO]` and `[NOTE]` annotations.

Particularly important:

-   Missing O2 feasibility measurements.
-   Confirmation of the partners' experimental cohorts.
-   Clarification of the ULE ethics collaboration.
-   Confirmation of PAL Robotics' involvement.
-   Identification of the prospective care provider.
-   Verification of references and statistical claims.

These must not appear in the submitted version.

------------------------------------------------------------------------

# 6. What evaluators are likely to find particularly interesting

There are three aspects I would absolutely preserve.

## 1. The distinction between pointing and filling

Your hypothesis H1 is more interesting than the general claim that
language helps people think.

You are proposing that a mind can identify the type of explanatory gap
without language, but may need a public compositional code to construct
certain new kinds of explanations.

That is a genuinely interesting scientific question.

## 2. The compilation mechanism

I think this is potentially the most important technological
contribution.

The robot does not need to use an LLM every time it performs a newly
learned task. It can compile what it has learned into its own
architecture.

This has implications for computational efficiency, autonomy and
reliability.

## 3. The connection between cognitive science and robotics

The comparative programme is ambitious, but it gives the project a
distinctive identity.

It is not simply using cognitive science as inspiration for an
engineering project. It uses the robot as an experimental model to
investigate a scientific question about the architecture of cognition.

I would protect this interdisciplinary dimension rather than simplifying
the proposal into a conventional robotics project.

------------------------------------------------------------------------

# 7. Final score projection

Here is where I think the proposal could realistically go.

  Criterion          Current draft   After substantial revision
  ---------------- --------------- ----------------------------
  Excellence                   3.5                     4.0--4.5
  Impact                       3.5                     4.0--4.5
  Weighted score               3.5                     4.0--4.5

These are estimates, not predictions of the actual panel outcome.

One important distinction: the official Stage 1 evaluation gives one
score for Excellence and one for Impact. The five diagnostic scores
above are intended to identify where those overall scores might be
gained or lost.

The minimum qualifying combination is 4.0 in both criteria. Even then,
passing the thresholds does not guarantee an invitation to Stage 2:
proposals are ranked, and invitations depend on the available budget.

------------------------------------------------------------------------

# 8. Overall verdict

## A strong Pathfinder idea, but an insufficiently evidenced breakthrough

My assessment is that MURMUR is worth pursuing seriously for the 2027
call.

I would not fundamentally change the scientific thesis, the architecture
or the interdisciplinary approach.

I would concentrate the revision on one question:

**Can you demonstrate convincingly that MURMUR learns something that its
original architecture could not represent, and that this new knowledge
subsequently operates independently of the language model?**

If you establish that, the proposal becomes substantially more
convincing in both Excellence and Impact.

One final strategic observation: the 2027 Pathfinder procedure is
particularly important here. Stage 1 is a 10-page selection exercise,
whereas Stage 2 allows 23 pages and evaluates implementation as well.
You should therefore make the first-stage document exceptionally
persuasive on the breakthrough, its feasibility and its societal
relevance, rather than trying to include every detail of the eventual
research programme.

## Final recommendation

Before polishing the writing, I would work on the preliminary evidence
for O2. That is the single issue most likely to determine whether MURMUR
crosses the Excellence threshold.

------------------------------------------------------------------------

*This is an independent, provisional evaluator-style review based on the
submitted Part B draft. Scores are reasoned estimates and should not be
interpreted as official EIC assessments or guarantees of the outcome.*
