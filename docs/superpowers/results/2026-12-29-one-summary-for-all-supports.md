# One data summary for all supports: tried once, failed, dropped

Spec: `../specs/2026-12-29-one-summary-for-all-supports-design.md`. One attempt, acceptance fixed before. Engine v2.8 is frozen without it.

| point | before | with the change |
|---|---|---|
| (1b) mask error drawn, r_table > 0.99 | 39 of 50, min 0.000 | 48 of 50, min 0.979: FAILS |
| (12) surface no agent models, 0.45 m | 0 of 20 | 20 of 20 (min 0.75) |
| (3) cup on the floor under the table | floor 1.000, H right | unmodelled 0.981, H 0.548 for 0.085 (+7.1 sigma): FAILS |
| (9) 50/50 prior, truth on the floor | 1.000 | 0.989, asked > 0.99: FAILS |
| the other cases (1a, 2, 4, 5, 6, 7, 10, 11) | pass | pass |

Points 4 and 5 of the acceptance (the gate's classes, byte identity) were not run: the change was already out.

Reading: the summary was taken from the unmodelled surface's belief, and in case (3) that belief itself holds the top near the table's
height, so every support was judged on a wrong height. The scratch check before the design (480 runs, 0 wrong) had objects on the table
only, as the spec said. What stays true: the summed evidences of separately fitted beliefs do not decide the support (139 of 480 wrong).

Consequence: monitor, cup and vase wait for the next engine version. The generator writes their cards but refuses to create the concept
and says why. The attempt and the unfinished resting part of the fit gate (which still needs the camera's depth noise in place of 5 cm
in every direction) are kept in `patches/2026-12-29-one-summary-and-resting-gate.patch`.
