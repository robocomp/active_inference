# MURMUR and Richard J. Duro's research on open-ended robot learning

20 December 2026 · Internal reading note for [Part B](part-b-stage1.pdf), pp. 4, 6 and 8 · [Previous draft](versions/2026-12-20-before-pillar-review/part-b-stage1.pdf)

**The strongest prior result for MURMUR is goal matching.** A robot that compares a sensory state with a stored goal already has a way to decide whether it succeeded. Richard J. Duro and colleagues have also shown how to discover goals, build abstract subgoals and learn which skills to combine. Claiming any of these abilities alone as the breakthrough would invite a convincing objection.

**The open question in the work reviewed here** is whether the specific condition a robot sets for resolving its own prediction error helps it select evidence after inventing a relation or procedure outside its starting repertoire. We can test that contribution while preserving purpose, goals, outcome checks, candidates and observations in both robots. A control that cannot remember goals would be too weak.

## Three papers to read first

| Paper co-authored by Duro | Result and implication for MURMUR |
|---|---|
| Romero, Baldassarre, Duro and Santucci, [H-GRAIL](https://doi.org/10.1109/TCDS.2025.3569352), IEEE Transactions on Cognitive and Developmental Systems 17, 1503–1519 (2025). See also the [open description of goal matching, §3](https://arxiv.org/html/2506.18454v1). | The architecture discovers goals, learns skills and adapts their sequences as dependencies change. It compares current observations with stored goals. **Keep this ability in both O2 branches.** |
| Fallas Hernández et al., [Autonomous Generation of Sub-goals for Lifelong Learning in Robots](https://arxiv.org/abs/2503.18914), IJCNN (2025). | In e-MDB, subgoals can be derived from broader goals or emerge from links between goals and perceptual classes learned in different domains. The real-robot experiments make this an especially relevant comparison. **Demonstrate an operation the starting controller could not express and test its transfer with the proposer disconnected.** |
| Morelli et al., [Purpose-driven Open-Ended Learning](https://doi.org/10.1109/ICDL63968.2025.11204395), ICDL (2025). [Author text](https://www.researchgate.net/publication/396742704_Purpose-driven_Open-Ended_Learning_biasing_OEL_through_external_guidance). | An external purpose biases H-GRAIL towards goals sharing features with earlier rewarded states. **Hold the user's purpose and information about progress constant.** Vary which prediction failed, then ask which evidence the robot seeks. |

## Further papers by Duro and colleagues

- [The Autonomy-Alignment Problem in Open-Ended Learning Robots](https://arxiv.org/abs/2403.02514), Baldassarre et al., version 3 (2025). Distinguishes human purpose, arbitration between purposes, grounding and competence. Particularly useful for separating a resident's authority from the robot's evidence about a routine.
- [A Perspective on Lifelong Open-Ended Learning Autonomy for Robotics through Cognitive Architectures](https://doi.org/10.3390/s23031611), Romero, Bellas and Duro (2023). Reviews cognitive architectures, motivation and contextual memory. Use it to frame cumulative reuse as a research area with a substantial history.
- [Using perceptual classes to dream policies in open-ended learning robotics](https://doi.org/10.3233/ICA-230707), Romero et al. (2023). Connects perceptual classes and policy learning. Relevant to the distinction between the UEx BUMP demonstration and higher-order learning.
- [A Definition of Open-Ended Learning Problems for Goal-Conditioned Agents](https://arxiv.org/abs/2311.00344), Sigaud et al. (2024 version). Useful for defining which parts of the task the experimenter withholds.
- [Autonomous Perceptual Categorization for Robotic Lifelong Learning in Dynamic Domains](https://doi.org/10.1109/IJCNN60899.2024.10650284), Martínez-Alonso et al. (2024). [UDC publication record](https://portalinvestigacion.udc.gal/documentos/6702bed70194ce418010ffe5). A lead for the comparison with BUMP.
- [Emergence of Hierarchical Utility Spaces Through Contextual Knowledge Reuse in Lifelong Open-Ended Learning](https://dblp.org/rec/conf/sab/BecerraRBD26), Becerra, Romero, Bellas and Duro, SAB 2026, pp. 233–244. The [conference programme](https://sab-conference.org/program/overview/) and [DBLP](https://dblp.org/pid/81/1902.html) establish the bibliographic record. The last two entries are leads only. No experimental conclusion here relies on their full texts.

## Which European project?

[PILLAR-Robots](https://cordis.europa.eu/project/id/101070381) was a Horizon Europe Cluster 4 Research and Innovation Action under HORIZON-CL4-2021-DIGITAL-EMERGING-01-11, grant 101070381. Universidade da Coruña coordinated the project. Its [contact page](https://pillar-robots.eu/contact/) names Richard Duro as coordinator. CORDIS gives 31 October 2026 as the end date. The [periodic report](https://cordis.europa.eu/project/id/101070381/reporting) available at review covered period 2. The technical reports below come from [CORDIS results](https://cordis.europa.eu/project/id/101070381/results). The [project publication list](https://pillar-robots.eu/publications/) is a useful index, although some links are duplicated.

| Technical report | Where it bears on the proposal |
|---|---|
| [D3.4 on goal discovery](https://ec.europa.eu/research/participants/documents/downloadPublic?documentIds=080166e512bd8a14&appId=PPGMS), pp. 13–17 | H-GRAIL, discovery, skill acquisition and changing dependencies. |
| [D3.6 on goal selection](https://ec.europa.eu/research/participants/documents/downloadPublic?documentIds=080166e51abdb069&appId=PPGMS), §§8–10, and [D3.8 on motivation](https://ec.europa.eu/research/participants/documents/downloadPublic?documentIds=080166e51abdaf1a&appId=PPGMS), §§7–9 | Purpose can influence exploration through prior experience and language models. |
| [D4.2 on representations](https://ec.europa.eu/research/participants/documents/downloadPublic?documentIds=080166e51abdaf1e&appId=PPGMS), §§6–7, and [D4.4 on purpose accomplishment](https://ec.europa.eu/research/participants/documents/downloadPublic?documentIds=080166e51abdcc5d&appId=PPGMS), §7 | Grounding model outputs in interactions and transferring skills to hardware are relevant precedents. |

## How to interpret O2

The proposed control isolates one piece of information inside MURMUR. It does not benchmark an implementation of H-GRAIL or e-MDB. In the example on page 6, the outcome to inspect is whether the resident attended lunch.

| Authorised record | Absence on Tuesdays | Absence on visit days | Absence only during an overlapping visit |
|---|---|---|---|
| Wednesday visit at noon | Attend | Absent | Absent |
| Tuesday visit after lunch | Absent | Absent | Attend |

The Wednesday record isolates the weekday rule. The Tuesday record isolates the overlap rule. Counterbalance order and surface cues. Withhold the outcomes and the experimenters' diagnostic labels. The robot must generate the question from its history.

- Faster solutions alone support a computational saving. More diagnostic first inspections after equalising verification time support improved evidence selection.
- Fewer false acceptances on identical replay at matched true acceptance support better verification. A gain with only one proposer limits the generality of the finding.
- Require an additional gain over direct model access on uninterrupted streams before claiming autonomous development. Count missed opportunities, unnecessary investigations and help. An observed absence of extra investigations alone does not establish statistical equivalence.

## What still needs validation

O2 proposes 16 independent families with 24 matched cases each, giving 384 pairs per proposer. Each family contributes one paired difference in rates. With 15 degrees of freedom the illustrative 95% half-width is 2.13145 times the standard deviation of those differences divided by four. Standard deviations of 10, 15 and 20 percentage points give half-widths of 5.33, 7.99 and 10.66 points. These are sensitivity calculations. The joint probability of meeting all criteria has yet to be estimated.

- UEx and UHH should pilot distinct families outside the evaluation set, check the proposed gain of one success per ten cases against costs, and preregister the decision rule, stream length, reconstruction limit and precision requirements. Retain the eight hardware additions as a separate engineering target.
- UStA should verify four blocks of six voluntary decisions per ape and the number of usable trials. MPI should verify eligible children by language history, sign-fluent staffing and two-wave retention. [Prior research on early and late signers](https://pubmed.ncbi.nlm.nih.gov/35301680/) establishes a methodological precedent only.
- Confirm institutional participation, letters, care scenarios and staffing separately. Keep BUMP attributed to the UEx team as preliminary evidence. The INSIGHT project reference identifies the project. The reported robot result comes from the team.
- Review the template's AI-use instructions with the applicants. Suggested disclosure for this revision, subject to their review, follows.

> The team used OpenAI Codex to search for and compare relevant literature, propose experimental controls and statistical checks, revise the English text and check the rendered document.
