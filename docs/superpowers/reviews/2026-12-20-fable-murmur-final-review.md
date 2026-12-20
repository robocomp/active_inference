# MURMUR Part B stage 1: final review (2026-12-20, build of 21:22:21)

Reviewed as a demanding EIC evaluator against the evaluation form (V1.0, 16.11.2026) and the application template (V5.1). Build reviewed: `part-b-stage1.pdf`, md5 `2f46948f…`, 10 pages, 70 references. No proposal file was edited. The md5 was the same after the review as before it.

**How the checks were made.** Full text from `pdftotext -layout`, pages 2 and 9 rendered and read, font sizes from `pdftohtml -xml`, line counts and last-line positions per page from `pdftotext -bbox-layout`. Every wording change in section 5 was trial-built in `/tmp/murmur_build` (script `apply.py`, a copy of the source and `build.py`). The unmodified copy rebuilt to text identical to the real PDF, so the measurements transfer.

**Not checked.** No outside service was queried. Every comment on a cited paper rests on my memory of it (list in section 4.4). The probabilities are a reviewer's judgement, not a measurement.

## 1. The seven applied fixes

| # | Fix | Reads correctly in the PDF? | New fault introduced? |
|---|---|---|---|
| 1 | Inner-speech prediction (page 6 top) | Yes. The direction is now right: interference should hurt recall more than reading. | A small one, see N3. The two sentences describe separate groups of people while O5 announces a within-participant design. |
| 2 | "Does the question drift in people?" (page 4) | Yes. The overclaim is gone, the field's own open question is stated, the control trial is there, the children argument rests on following an explanation. | **Yes, see N1.** The procedure and the manipulation contradict each other on the order of question and explanation. This came from my own replacement wording. |
| 3 | Single definition of directed search (page 5) | Yes. The later uses agree with it ("withhold a claim of directed search", O3 "diagnostic first inspections", O4 "Directed search is equivalent"). | No. |
| 4 | O5 wording, O4 "grows", preamble plural, O3 cut | Yes, all four. "If neither is established" is understood from the sentence before it. | No. |
| 5 | Falsifier "with the question removed" (page 5 top) | Yes, the undefined "without help" is gone. | A residue, see N2. The clause has no comparison, so it does not say what rate of outcome choices would count against H2. |
| 6 | "Keeping the question means keeping this test." (page 2) | Yes. It sits between the definition and "hold this test fixed" and ties the two vocabularies. Page 2 still ends with about two free lines. | No. |
| 7 | Page 3 pronoun and "empty that day" | "Empty that day" is correct and the one-word last line is gone. The pronoun is better and not fully repaired, see N4. | No. |
| + | "precondition" to "premise" in the H2 paragraph | Yes. "Premises" is now used throughout the H2 text and page 6. "Preconditions" survives only on page 3 for a skill's preconditions, which is the correct technical sense, and as `pre` in the listing. | No. |

## 2. Scores

| Aspect (evaluation form) | Last review | Now | Range | What holds it |
|---|---|---|---|---|
| **Excellence** | 4.5 | **4.5** | 4.5 to 5.0 | |
| Vision, convincing and well-defined | 5 | 5 | 4.5 to 5 | Unchanged. |
| Breakthrough, novel, ambitious, feasible | 4.5 to 5 | 5 | 4.5 to 5 | The human H2 text no longer hands a specialist an error. The reversed prediction and the overclaim were the two a cognitive scientist would have written down. N1 is the one remaining fault of that kind. |
| Objectives, specific, attainable, relevant | 4.5 | 4.5 | 4.0 to 4.5 | O4 and O5 now state what each test predicts. The ape site, the late-signer recruitment route and the children's H2 procedure are still unstated, and O1 has no criterion for the comparison with the vision-language model. |
| **Impact** | 5 | **5** | 4.5 to 5.0 | |
| Global problem | 5 | 5 | 4.5 to 5 | Unchanged. |
| Potential to provide the building block | 4.5 to 5 | 4.5 to 5 | 4.5 to 5 | Unchanged. No Impact text was touched in this round. |
| **Weighted (60/40)** | 4.7 | **4.7** | 4.5 to 5.0 | |

**Chance of each score, per evaluator.** Excellence: 5 about 40 % (was 35 %), 4.5 about 48 %, 4.0 about 12 % (was 15 %). Impact: 5 about 50 %, 4.5 about 45 %, 4.0 about 5 %, unchanged. Expected weighted mean about 4.67. With N1 to N3 corrected, Excellence 5 rises to about 43 %.

**What still stands between this and a 5.** Nothing that wording alone can supply.

1. The objectives aspect is capped at 4.5 by facts the text does not hold: where the apes are, how 40 children with late access to sign are recruited, and how a three-year-old keeps a question "in view". An evaluator who scores each aspect and takes the lowest seriously gives 4.5.
2. Seven partners and four kinds of learner in ten pages will read as too broad to some evaluators however well the text is written. That is a property of the project.
3. N1 is the only remaining item that a careful reader could mark as an error. It is cheap to remove.

The text is at the point where further rounds of rewording carry more risk of a new fault (N1 is an example) than expected gain. I recommend applying section 5 once, rebuilding, and then changing the text only for partner facts.

## 3. Fresh read: remaining faults

**N1. Page 4, order of question and explanation (logical contradiction, new).** "Participants indicate what they want to find out and then receive a plausible explanation" fixes the order. The next sentence then varies it: "with the explanation shown before or after the question is stated". Both cannot hold. The page-6 adult prediction ("especially when the explanation comes first") depends on the order being varied, so the "and then" is the part to change.

**N2. Page 5 top, the human falsifier has no comparison.** "If people chose the outcome over the premise with the question removed" does not say how often. O5 tests a difference between two conditions, so the falsifier should be the absence of that difference. The same paragraph says "both robot implementations, including the one operating without language", where "both" already includes it. Cutting that phrase with the falsifier rewrite saves one line (section 5, change 2).

**N3. Page 6 top against O5, between or within participants.** "Participants who keep the original question in view … than those who must recall it" and "hurts those who must recall the question more than those who can see it" describe two groups of people. O5 opens with "a within-participant design". The text can be made neutral on this until UGA decides.

**N4. Page 3, pronoun.** "The robot's answer condition asks for …, and it can state this". The grammatical subject is the answer condition, so "it" attaches to the condition before the reader corrects it.

**N5. Page 5, "construct" against "follow".** Page 4 now argues from children who cannot yet *follow* a higher-order explanation. The MPI paragraph still ends "as children acquire the language to construct such explanations". This is the residue of fault S3 of the last review.

**N6. Page 4, "We therefore give adults and children the test the robot receives."** The sentence before it states the question in the terms of the psychology of inquiry, which satisfies the owner's rule. This sentence then defines the human study by the robot's. It is the mildest case of that pattern left in the text, and "as for the robot copies on page 6" two sentences later already makes the link. Optional.

**Still open, status unchanged.** The ape site. The late-signer recruitment route. MPI's agreement on ages and on how a pre-reading child keeps the question in view. UGA and MPI agreement to the H2 experiments. Reference [23], still printed as "Chouinard, Harris, Maratsos". Reference [30], still without journal or year. "User purpose, goals, progress estimates" on page 6 are still not part of the system described on pages 2 and 3. O1 still has no criterion for the comparison with the vision-language model.

**Style rules.** No "arms" and no "honest" anywhere in the source. The only semicolon in the proposal text is inside Listing 1 (`offer(s, person(r)); if accepted …`), which is code. Line 17 of the source has one inside an HTML comment that does not print.

**Balance.** Unchanged from the last review and right for this call: about 3.1 pages of robot work, 2.2 of hypotheses and biological studies, 1.25 of objectives, 1.75 of Impact. UStA stays H1-only, which is correct. UHH remains the thinnest partner in running text and O2 covers it. No shift recommended.

## 4. Layout

**4.1 Page count.** 10 pages, 70 references. The "References" heading is at the foot of page 9 with one reference line under it. Reference [1] is split across the page turn. This is legal and slightly untidy.

**4.2 The build is still one line from an eleventh page.** Measured again on this build: one extra line added on page 4 gave 11 pages, with two lines alone on the last one. Page 10 has about two free lines, and they do not help, because the heading and its line move together. Lines of text per page (page number excluded): 44, 64, 62, 51, 50, 50, 49, 47, 48, 53.

**4.3 Change 2 in section 5 creates a one-line buffer.** It removes a line on page 5. LaTeX cannot pull the O5 paragraph back across the page 7 to 8 turn without leaving a single line at the top of page 8, so the saved line stays as free space at the foot of page 7 (48 lines, down from 49) and pages 8 to 10 are unchanged. I then repeated the one-extra-line test on page 4 with change 2 in place: 10 pages. So after change 2, one accidental extra line anywhere on pages 3 to 7 no longer costs a page. A line added on pages 8 or 9 still does.

**4.4 Fonts, headings, margins.** Body, table and reference list are LaTeX 11 pt in Nimbus Roman No. 9 L, the reference font the template names for Linux. Listing 1 is 10 pt Nimbus Mono and carries a caption, which the template allows to deviate. Figure 1 labels are about 10 pt and 9 pt and legible in the render. Margins are 17 mm against a minimum of 15 mm. No heading is stranded. "Can a learner recognise a useful answer…" at the foot of page 3 has two lines under it. The single forced break at the end of page 2 is useful: pages 1 and 2 can take text without moving anything after them.

**4.5 Claims I could not verify.** All from memory, none checked against a source in this review.

- [20, 21] Wason 1960 and Klayman and Ha 1987 as the source for "people favour tests it predicts will succeed". I believe this is an accurate reading of the positive test strategy.
- [22] Coenen, Nelson and Gureckis 2019 as a statement of open questions. I believe this is correct.
- [23] Chouinard 2007. My memory is that it is a single-author monograph with commentary by Harris and Maratsos, and that the field cites it as Chouinard alone.
- [24] Ruggeri and Lombrozo 2015. My memory is that the youngest group was about seven, so "by school age" is the right wording and it does not cover the MPI cohort.
- [30] Zhong et al. I could not recall the journal or year behind the DOI.
- [40] Voyager in *Trans Mach Learn Res* 2024, and the description of what Voyager and H-GRAIL store.
- [4] arXiv:2612.17694 and every figure in section 2.1 (47 %, 30.8 and 38.1 million, 2.1 billion, five per hundred, 13 %, 61 %, 70 %).

## 5. Ranked changes, each trial-built

Each row gives the measured effect when applied alone to the current source. Changes 1 to 5 applied together built to 10 pages, 70 references, with lines per page 44, 64, 62, 51, 50, 50, 48, 47, 48, 53. Adding change 6 gave the same result. Pages 3 to 9 do not grow under any of them.

**1. Remove the order contradiction (page 4). Measured: 10 pages, no line change.**
Replace

> After a learned regularity breaks, participants indicate what they want to find out and then receive a plausible explanation whose premise is easy to check. We record whether their first inspection targets the premise or the outcome that failed, with the original question kept in view or removed, and with the explanation shown before or after the question is stated.

with

> After a learned regularity breaks, participants indicate what they want to find out and receive a plausible explanation whose premise is easy to check, in either order. We record whether their first inspection targets the premise or the outcome that failed, with the original question kept in view or removed.

**2. Give the human falsifier its comparison and buy a spare line (page 5 top). Measured: 10 pages, one line saved, page 7 drops from 49 to 48 lines, one-line buffer confirmed (4.3).**
Replace

> H2 could still gain support if preserving the question helped both robot implementations, including the one operating without language. H2 would be challenged if both learned equally well by reconstructing the question, if the initial model consistently directed them to the wrong evidence, or if people chose the outcome over the premise with the question removed.

with

> H2 could still gain support if preserving the question helped both robot implementations. H2 would be challenged if both learned equally well by reconstructing the question, if the initial model consistently directed them to the wrong evidence, or if removing the question left people's first inspections unchanged.

The falsifier clause alone, without the cut of "including the one operating without language", measured 10 pages with no line change. The line is saved only when both parts are applied.

**3. "Follow", not "construct" (page 5, end of the MPI paragraph). Measured: 10 pages, no line change.**
Replace "as children acquire the language to construct such explanations" with "as children acquire the language to follow such explanations".

**4. Repair the pronoun fully (page 3). Measured: 10 pages, no line change.**
Replace "gives, and it can state this before" with "gives, and the robot can state this before".

**5. Make the adult H2 sentences neutral on design (page 5 foot to page 6 top). Measured: 10 pages, no line change. Apply only if UGA has not fixed a between-participant design.**
Replace

> Participants who keep the original question in view should choose the outcome over the premise more often than those who must recall it, especially when the explanation comes first. If verbal interference hurts those who must recall the question more than those who can see it, inner speech

with

> With the original question in view, participants should choose the outcome over the premise more often than when they must recall it, especially when the explanation comes first. If verbal interference hurts choices made from recall more than choices made with the question in view, inner speech

**6. Optional, the last robot-first phrasing in a human paragraph (page 4). Measured: 10 pages, no line change.**
Replace "We therefore give adults and children the test the robot receives." with "We therefore test adults and children directly."

**7. Owner and partner facts, unchanged.** The ape site, the late-signer recruitment route, MPI on ages and on keeping the question in view, UGA and MPI agreement to the H2 experiments, the [23] author check, the completion of [30]. Each added clause on pages 3 to 9 needs its own cut and its own rebuild. After change 2 there is one free line on pages 3 to 7. Pages 1 and 2 have about four and two free lines.

## 6. Summary

- **Scores:** Excellence 4.5 (range 4.5 to 5.0, about 40 % chance of a 5 per evaluator), Impact 5 (range 4.5 to 5.0, about 50 %), weighted about 4.7.
- **Applied fixes:** all seven read correctly. One introduced a contradiction on page 4 (the procedure fixes an order that the next sentence varies), and two left small residues (a falsifier without a comparison, a between-participant phrasing against a within-participant O5).
- **Distance to 5:** the objectives aspect is capped by cohort and site facts only the partners hold. The remaining wording faults are minor and listed above. Further rewording beyond section 5 is more likely to add a fault than a half point.
- **Layout:** 10 pages, fonts and margins within the rules, no stranded heading. The build is one line from an eleventh page. Change 2 creates a measured one-line buffer for pages 3 to 7.
- **Top changes:** (1) remove the order contradiction on page 4, (2) rewrite the falsifier and cut the redundant phrase to gain the spare line, (3) "follow" for "construct" on page 5, (4) the page-3 pronoun.
