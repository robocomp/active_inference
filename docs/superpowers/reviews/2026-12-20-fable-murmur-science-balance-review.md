# MURMUR Part B stage 1: science and balance re-review (2026-12-20, build of 20:10:35)

Reviewed as a demanding EIC evaluator against the evaluation form (V1.0, 16.11.2026) and the template (V5.1). Build reviewed: `part-b-stage1.pdf`, md5 `19fdaebf…`, 10 pages, 70 references. No proposal file was edited.

**How the checks were made.** Text from `pdftotext -layout`, all ten pages rendered and read, font sizes from `pdftohtml -xml`, line positions from `pdftotext -bbox-layout`. Every wording change in section 4 was trial-built in a temporary copy (`/tmp/murmur_build`, script `apply.py`) and the page count read back.

**Not checked.** No outside service was queried. The comments on Wason, Klayman and Ha, Coenen et al., Chouinard, and Ruggeri and Lombrozo rest on my memory of those papers. The probabilities are a reviewer's judgement.

## 1. Scores

| Aspect (evaluation form) | Last review | Now | Range | What holds it |
|---|---|---|---|---|
| **Excellence** | 4.5 | **4.5** | 4.5 to 5.0 | |
| Vision, convincing and well-defined | 4.5 to 5 | 5 | 4.5 to 5 | The technology is now named on page 1. |
| Breakthrough, novel, ambitious, feasible | 4.5 | 4.5 to 5 | 4.5 to 5 | Table row 3 and the O2 replay now show the second question being caused by the first rule. The Voyager and H-GRAIL claim is narrowed. Two faults in the new human H2 text (section 2) are of the kind a specialist writes down. |
| Objectives, specific, attainable, relevant | 4.5 | 4.5 | 4.0 to 4.5 | The preamble contradiction is gone and O2 is named as the proof of concept. O4 and O5 each carry one more test with no change of sample, month or session load, and the ape site and late-signer recruitment route are still unstated. |
| **Impact** | 4.5 | **5** | 4.5 to 5.0 | |
| Global problem | 5 | 5 | 4.5 to 5 | Unchanged, well evidenced. |
| Potential to provide the building block | 4.5 | 4.5 to 5 | 4.5 to 5 | "The building block" states the obstacle, what the project does not solve and the condition under which the gain exists. Page 9 separates calendar updates, reusable discoveries and resident decisions. |
| **Weighted (60/40)** | 4.5 | **4.7** | 4.5 to 5.0 | |

**Chance of 5, per evaluator.** Excellence: 5 about 35 % (was 25 %), 4.5 about 50 %, 4.0 about 15 % (was 25 %). Impact: 5 about 50 % (was 33 %), 4.5 about 45 %. Expected weighted mean about 4.65 now, against 4.5 to 4.6 at the last review. With the section 4 changes and the two owner facts, about 4.75.

The gain on Excellence comes from the external-review edits (row 3, the replay, the narrowed claim), not from the human H2 addition. That addition is close to neutral as written. It helps the evaluator who wanted the biological partners to test more than H1, and it gives a cognitive scientist two errors to find. Corrected, it is a net gain.

The ceiling is unchanged. A unanimous 5 on Excellence is not a realistic target for seven partners and four kinds of learner, and the objectives aspect cannot pass 4.5 without the cohort facts.

## 2. Does "H2 in people" hold up?

### 2.1 Four scientific faults, in order of cost

**S1. The inner-speech prediction on page 6 runs the wrong way.** The text says participants with the question in view should choose the outcome more often than those who must recall it, and then "If verbal interference removes that advantage, inner speech may be one way people hold a question". If inner speech holds the question, interference harms the people who must recall it and spares those who can read it. The advantage of having it in view then grows. Interference removing the advantage would mean that reading the question needs inner speech, which is a different claim. A reviewer from the inner-speech field will see this in one reading. The matched non-verbal load from the first experiment is also not carried into the second.

**S2. The opening sentence claims the result the study is meant to find.** "Human reasoners show the drift H2 predicts" is stronger than the citations allow and it conflicts with the falsifier on page 5 ("H2 would be challenged … if people chose the outcome over the premise without help"). If the literature had settled it, that outcome could not occur and the two new experiments would be unnecessary. What Wason (1960) and Klayman and Ha (1987) show is narrower: people test cases their hypothesis predicts will come out positive. Klayman and Ha argue this is often a sound strategy and not a bias. Neither paper shows that people lose the question that prompted the hypothesis, which is the content of H2. "Tests that its premises can pass" is also not their vocabulary. The correction is an opportunity. Whether positive testing reflects a lost question is open, and stating it gives the human studies a question of their own field, which the owner's rule requires.

**S3. The children prediction does not follow from its premise.** The text argues that young children rarely construct higher-order explanations, so they should be less drawn to an explanation's premises. In the paradigm the explanation is given to the participant. Whether the child can construct one is irrelevant. What matters is whether the child can follow the one supplied. The prediction is coherent once stated that way. It still has two rival accounts the text should not appear to ignore: a child who does not follow the explanation has nothing to be drawn by, and removing the question is a memory manipulation in a three-year-old. Page 4 and page 5 give the prediction a direction (drift appears with language), while O4 says only "whether drift changes".

**S4. The paradigm is under-specified in three places.** (a) "Before or after the question is stated" does not say who states the question. If the experimenter states it, the study does not test a question the learner formed. (b) There is no control trial in which checking the premise is the right choice. The robot design has one (page 6, test 2) and without it a participant who always checks the outcome scores perfectly. (c) "Kept in view" has no meaning for a non-reading three-year-old unless the question is shown as a picture, and the H2 conditions are added to wave 2 with no word on session length.

Citations. Coenen, Nelson and Gureckis (2019) is used correctly, since the paper is a list of open questions. Ruggeri and Lombrozo (2015) is cited correctly for school-age children. Its youngest group was seven, so it does not cover the MPI cohort of three to seven. Chouinard (2007) is a single-author monograph with commentaries by Harris and Maratsos, and developmental psychologists cite it as Chouinard alone. Check before changing `build.py`.

### 2.2 Breadth, and whose question the studies answer

The addition does not make the project look broader. It adds no partner, cohort or task, and it lets one premise carry two hypotheses in every human study. The cost is in attainability: O4 and O5 each gain a test with nothing else changed.

Two phrasings make the human studies read as serving the robot. "These conditions are the human counterparts of the robot copies on page 6" defines the human study by reference to the robot. The falsifier on page 5 lets a human result decide a hypothesis whose heading is "How a machine can extend its own model". Both are repaired in section 4. Two older sentences have the same direction and are acceptable because they come after each study's own question ("we derive cues for when the robot might ask", "Together these comparisons guide when the robot should call on composition").

### 2.3 Partner and science/technology balance

| Block | Share of the 9 text pages |
|---|---|
| Vision (page 1) | 1.0 |
| Robot architecture, worked example, demonstration, safety (pages 2, 3, 6, 7 top) | about 3.1, of which the figure 0.45 |
| Hypotheses and biological studies (page 3 foot to page 6 top) | about 2.2 |
| Objectives | 1.25 |
| Impact | 1.75 |

This balance is right for a call that asks for a science-towards-technology breakthrough. The science is no longer a supplier to the robot section, and Impact has the room it lacked. I would not move more space in either direction.

Partner balance is acceptable with two soft spots. UStA has seven lines and stays H1-only, which is correct, and its paragraph now states the field question clearly. UHH is the thinnest partner in running text for the weight it carries (the non-linguistic learner, the second platform, tuning the rebuilding copy). O2 covers it, so no change is needed at stage 1. INSIGHT appears once, which is the right number.

## 3. Regressions, inconsistencies, terminology, layout

**R1. "Directed search" is defined twice, differently (page 5).** First as a three-part pattern (inspect the relevant source, stop after an informative answer, resume after an irrelevant one), then "Looking in the right place shows directed search", then stopping is assigned to recognition. The external reviewer's distinction was added on top of the old definition. O4 tests "directed search is equivalent across groups", so the definition decides what O4 measures.

**R2. "Its answer condition" (page 3, "What counts as an answer").** The preceding sentence has the resident as subject, so "Its" attaches to the resident.

**R3. O5, "as H2 predicts" (page 8).** The sentence says a test "compares first inspections with the question kept in view or removed, as H2 predicts" and never says what H2 predicts.

**R4. Preamble (page 7).** "O3 to O5 are attained when the preregistered test is run". O4 and O5 now have two tests each.

**R5. "Without help" (page 5).** Undefined. It means "with the question removed".

**R6. Three names for one thing.** "Answer condition" (page 2, figure, page 6), "the original question" (pages 4 to 9), "original condition" and "stored condition" (page 4, figure). The human paragraph must say "question". One sentence on page 2 tying the two terms removes the doubt, and page 2 has room for it.

**R7. "Precondition" against "premise".** The H2 paragraph says "preconditions" twice and the next two paragraphs and page 6 say "premises". Minor. Using "premise" in the H2 paragraph would align them, and the listing keeps `pre`.

**Still open from the last review.** The ape site and the late-signer recruitment route. "User purpose, goals, progress estimates" on page 6 are not part of the system described on pages 2 and 3. O1 has no criterion for the comparison with the vision-language model. Reference [30] has no journal or year.

**Verified as applied.** Table row 3 and the "second surprise" paragraph, the O2 replay, the answer-condition opening of 1.2, the narrowed Voyager and H-GRAIL claim, the disconnection wording on page 6 and in Figure 1, the design-hypothesis wording, the hedged building-block paragraph, the three kinds of routine on page 9, the BUMP sentence, the Figure 1 label (no overprint in the render), and O7 as a lab validation. No "arms", no "honest", and no semicolon outside the code listing.

### Layout and formatting

**L1. The document is one line from an eleventh page.** This is the main formatting risk. Page 9 ends with the "References" heading and a single reference line. Adding one line anywhere on pages 3 to 9 pushes that line to page 10, LaTeX then moves the stranded heading with it, and page 10 has only about two free lines. I confirmed this in the trial build: one added line on page 4, or one on page 8, each gave 11 pages with the final reference line alone on the last one. Every change to pages 3 to 9 must be net zero or negative, and the page count must be read after each build.

**L2. One forced break remains** (`\newpage`, source line 70, end of page 2). It is harmless and useful. Because of it, page 1 (about 4.5 free lines) and page 2 (about 2.7 free lines) can take text without moving anything after them. Trial-confirmed for one added line on page 2.

**L3. Headings.** No heading is orphaned. "Can a learner recognise a useful answer…" at the foot of page 3 has two lines under it, which is the minimum that reads well. "References" at the foot of page 9 has one line under it, with reference [1] split across the page turn. It is legal and slightly untidy. Saving three lines on pages 3 to 9 (cuts B, P1 and P2 in section 4, without the additions) pulls three reference lines onto page 9.

**L4. Font sizes.** Body, table and reference list are at LaTeX 11 pt in Nimbus Roman, which the template names as the reference font. The table is 11 pt. The listing is 10 pt in Nimbus Mono and now carries the caption "Listing 1", which places it with captioned elements. Residual risk is small. Figure 1 labels are about 10 pt and 9 pt and are legible. Margins are 17 mm against a minimum of 15 mm. LaTeX "11pt" is nominally 10.95 pt, as in every LaTeX proposal, and I would not act on it.

## 4. Ranked changes, each trial-built

Budget rule from L1: pages 3 to 9 must not grow. The measured effect of each change is given. The full set below (A to I with cuts B and P1) builds to 10 pages with the same page breaks as the current build. Adding cut P2 leaves a spare line.

**1. Correct the inner-speech prediction (page 6, Adults). No line cost.**
Replace "If verbal interference removes that advantage, inner speech may be…" with:

> If verbal interference hurts those who must recall the question more than those who can see it, inner speech may be one way people hold a question while they judge an answer.

If UGA agrees, "verbal interference" can become "verbal interference, and not the matched non-verbal load," in a later pass. That version was not trial-built.

**2. Rewrite "The same drift in people" (page 4). Costs one line, paid by change 3.**
Replace the whole paragraph with:

> **Does the question drift in people?** Human reasoners show a related tendency. Once a hypothesis is in view, people favour tests it predicts will succeed [20, 21]. Whether they do so because they lose hold of the question that prompted the hypothesis is not known, and how people choose informative questions remains open in the psychology of inquiry [22]. We therefore give adults and children the test the robot receives. After a learned regularity breaks, participants indicate what they want to find out and then receive a plausible explanation whose premise is easy to check. We record whether their first inspection targets the premise or the outcome that failed, with the original question kept in view or removed, and with the explanation shown before or after the question is stated. On control trials the premise is the decisive check, as for the robot copies on page 6. Young children already ask questions to gather information [23], and by school age they adapt them to search efficiently [24]. If children who cannot yet follow a higher-order explanation are also less drawn to its premises, H1 and H2 meet in one prediction about development.

This removes the overclaim (S2), gives the human studies their own open question, says who forms the question and adds the control trial (S4a, S4b), and repairs the children argument (S3).

**3. One definition of directed search (page 5, "The common test"). Saves one line, which pays for change 2.**
Replace the four sentences from "We look for a pattern we call directed search." to "…recognises a satisfactory one." with:

> A learner that inspects the relevant source first shows what we call *directed search*. A learner that also stops after an informative answer and resumes after an irrelevant one shows that it recognises a satisfactory answer.

**4. Say what H2 predicts in O5, and give O4 its direction (page 8 and page 7). Costs one line, paid by the cut below.**
O5, replace "A second preregistered test compares first inspections with the original question kept in view or removed, as H2 predicts." with:

> A second preregistered test asks whether first inspections target the failed outcome more often with the original question in view than with it removed, as H2 predicts.

O4, replace "whether drift changes with command" with "whether drift grows with command" (same length).
Preamble, replace "when the preregistered test is run" with "when their preregistered tests are run" (no line cost).
**Cut that pays (P1), O3:** replace "If neither a difference nor equivalence is established we report the result as undecided." with "If neither is established we report the result as undecided." Saves one line.

**5. State the falsifier in the paradigm's terms (page 5, top). No line cost.**
Replace "or if people chose the outcome over the premise without help" with "or if people chose the outcome over the premise with the question removed". If the owner prefers that a human result should not decide a hypothesis about a machine, end the sentence after "wrong evidence" and add "People who chose the outcome with the question removed would confine H2 to machines." That alternative was not trial-built.

**6. Tie "answer condition" to "question" (page 2). Free, page 2 has the room.**
After "We call this test its *answer condition*." add:

> Keeping the question means keeping this test.

**7. Repair the pronoun (page 3). No line cost.**
Replace "Its answer condition asks for better predictions of attendance than the schedule gives, and the robot can state it before" with "The robot's answer condition asks for better predictions of attendance than the schedule gives, and it can state this before".

**8. Spare line as insurance (page 3, P2).** Replace "whether the chair was empty on Wednesday." with "whether the chair was empty that day." The paragraph loses its one-word last line.

**9. Owner and partner facts, unchanged from the last review and still the only route to 5 on the objectives aspect.** The ape site (UStA), the recruitment route for children with late access to sign (MPI), and, new with this build, MPI's agreement on how a pre-reading child keeps a question "in view" and which ages receive the H2 conditions. If MPI limits them to the older children, "the same children receive the H2 conditions" on page 5 becomes "the children aged five and over receive the H2 conditions" (plus 10 characters, to be rebuilt and checked). Each added clause on pages 3 to 9 needs its own cut. Page 1 can take about four lines if a fact fits the vision.

**10. Reference check.** Confirm whether [23] should read "Chouinard" alone, and complete [30].

## 5. Summary

- **Scores:** Excellence 4.5 (4.5 to 5.0), Impact 5 (4.5 to 5.0), weighted about 4.7. The Excellence floor rose again and Impact now earns a 5 from about half of evaluators. The chance of a 5 on Excellence went from about one in four to about one in three.
- **H2 in people:** a sound idea with four faults as written. The inner-speech prediction is reversed, the opening claims the result in advance and conflicts with the stated falsifier, the children argument rests on constructing an explanation that the paradigm supplies, and the paradigm lacks a control trial and does not say who states the question. All four are repaired within the page budget.
- **Balance:** right. About 3.1 pages of robot work, 2.2 of hypotheses and biological studies, 1.75 of Impact. No further shift recommended.
- **Formatting:** the build is one line from an eleventh page because of the References heading at the foot of page 9. Pages 1 and 2 have free lines that affect nothing downstream. Fonts, table and captioned listing are within the rules.
- **Top changes:** (1) correct the inner-speech prediction, (2) rewrite the people paragraph, paid by (3) the single definition of directed search, (4) say what H2 predicts in O5, paid by a cut in O3.
