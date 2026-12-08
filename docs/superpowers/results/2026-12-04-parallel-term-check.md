# OC1: is yaw calibrated without the object-parallel-to-wall term? (2026-12-04)

This is a measurement only, at HEAD f595d067 (WD1 round 3). No engine edits.

"Term off" means `wall_parallel_precision = 0`, which makes `accumulate_wall_prior` skip the parallel term. That flag is set on the replay
seed by a scratch copy of `tools/replay/replay.cpp`. The synthetic part sets it in its own params. Everything else, including the class
room-axis prior (`[prior.alignment] room_axis`, std 3°), is unchanged.

## Correction (2026-12-04, after the independent check `oc1-independent-check.md`)

**Part B is circular and is not evidence for the removal.**
- Its "class 3°" world is drawn from exactly the prior the term-off model carries, and its "stand-in" world from exactly the prior
  the term-on model carries.
- Each model is calibrated on its own world and miscalibrated on the other's: 1.158 vs 36.4, and 0.928 vs 0.282 (the term-off model
  on the 0.29° world is under-confident).
- Part B shows only that the engine is self-consistent. It says nothing about which alignment spread is true. Neither the 3° nor the
  σ_m/L is measured.

**The owner's removal (WD3) stands on the MODEL argument.**
- The term's σ, σ_wall/L, is the wall-corner error divided by the wall's length. That describes how well the room knows the wall's
  direction, not how furniture is aligned.
- As a yaw prior, it was a second, unsourced alignment prior on top of the class room-axis prior.
- The class's alignment spread is one prior and must be sourced. Every class manifest now carries `[prior.alignment] source`, flagged
  "uncited convention".

**In-sample (part A).**
- With the term on, every class shares a ≈ −0.5° yaw bias. That points at the staged wall's direction or a frame offset, not at object
  alignment.
- Removing the term inflates P_yy rather than improving accuracy: nightstand yaw rms 0.84° → 3.59°.

The verdict below is superseded by this note where they differ.

## Verdict

**Synthetically: YES. In-sample: PARTLY.**

- **Synthetically (part B), at first sighting.** The true yaw relative to the wall is drawn from the class spread (3°), and the wall
  from the WD1 stand-in prior.
  - Term ON: yaw NEES/DOF is **36.4**. The model claims σ_yaw 0.49° against an rms error of 2.93°.
  - Term OFF: it is **1.16**, inside the 99 % interval [0.761, 1.276]. The room-axis prior carries the class σ, so the wall's σ is not
    needed.
- **In-sample (part A): mixed.** Without the term the yaw term is not uniformly ≈ 1:
  - per-DOF yaw e²/P goes bed 4.23 → **0.82**, refrigerator 4.80 → **0.49**, nightstand 6.54 → **3.63**, toilet 1.71 → **2.51**;
  - no class's 6-DOF first-visit NEES enters its band, because H, w and cx carry the rest.
- **Why the in-sample residual differs from the synthetic.**
  - The Webots objects ARE aligned with their walls almost exactly. With the term on, the signed yaw rms is only 0.73–1.07°; with it
    off it is 1.0–3.6°.
  - So in-sample the term is right about the MEAN and wrong about its σ.
  - Without it, the remaining nightstand and toilet yaw excess is the camera channel's own overconfidence (the WD1 finding: data-only
    yaw NEES ≈ 1.5). It is not wall σ.
- **The chair quarter-turn regression (re-review 2, item 3).**
  - As a NEES regression it disappears with the term off: chair_59 553 → **4.47**, chair_70 900 → **17.9**, chair class 723 → 327.
  - But the quarter-turn ERROR persists: chair_59 ends −111° (on) / −80° (off) from the truth, and chair_26 is −92.7° off with the term
    off.
  - What the term does is turn a mode error into a huge NEES, by claiming sub-degree σ about the wrong quarter. The mode error itself
    comes from the mode decision (the four-face prior plus the data), not from the parallel term.
  - chair_9 is a half-turn error (+175° / +177°) either way.

## A. IN-SAMPLE replay S01–S12 (COUNTERFACTUAL, CB1 round-1 protocol; not the registered grade)

- Script: `2026-12-04-parallel-term-check.py` (`python3 -I`). It uses `first_visit_nees.score_tour` / `summarise` unchanged and adds the
  signed yaw error from the per-visit records.
- "on" reproduces the WD1 round-3 replay exactly (nightstand 2.647, chair 722.7).
- Band = the registered 95 % χ² interval for 6n DOF.

| class | term | n | NEES/DOF registered | NEES/DOF `--yaw-var=reported` | birth NEES (`--draw=birth`) | yaw e²/P | yaw e mean | yaw e rms | band |
|---|---|---|---|---|---|---|---|---|---|
| nightstand | on | 18 | 2.647 | 1.552 | 3.120 | 6.540 | −0.49° | 0.84° | [0.751, 1.284] |
| nightstand | off | 18 | 2.337 | 1.702 | 2.246 | 3.625 | +0.55° | 3.59° | |
| bed | on | 12 | 2.343 | 1.648 | 1.413 | 4.227 | −0.57° | 0.73° | [0.700, 1.352] |
| bed | off | 12 | 1.820 | 1.684 | 0.736 | **0.823** | −0.32° | 1.02° | |
| toilet | on | 9 | 3.640 | 3.358 | 3.924 | 1.714 | −0.25° | 0.75° | [0.659, 1.411] |
| toilet | off | 9 | 3.695 | 3.320 | 3.542 | 2.514 | −1.11° | 2.35° | |
| refrigerator | on | 4 | 2.863 | 2.101 | 1.716 | 4.796 | −0.56° | 1.07° | [0.517, 1.640] |
| refrigerator | off | 4 | 2.172 | 2.118 | 1.003 | **0.489** | −0.34° | 0.75° | |
| chair | on | 31 | 722.7 | 14.26 | 570.7 | 4216 | −0.51° | 67.6° | [0.807, 1.213] |
| chair | off | 31 | 326.7 | 20.13 | 26.8 | 1816 | −0.23° | 67.1° | |

**Per-DOF e²/P (registered draw), on → off:**

| class | cx | cy | H | w | h | yaw |
|---|---|---|---|---|---|---|
| nightstand | 1.69 → 1.46 | 0.49 → 0.81 | 3.64 → 3.64 | 2.64 → 3.36 | 0.71 → 0.75 | 6.54 → 3.63 |
| bed | 1.04 → 1.00 | 2.12 → 1.98 | 3.39 → 3.23 | 2.74 → 3.57 | 0.57 → 0.24 | 4.23 → 0.82 |
| toilet | 14.25 → 14.52 | 1.19 → 0.95 | 1.28 → 1.24 | 1.22 → 1.26 | 1.66 → 1.29 | 1.71 → 2.51 |
| refrigerator | 1.46 → 1.46 | 3.65 → 3.59 | 1.37 → 1.37 | 3.01 → 3.14 | 3.96 → 3.98 | 4.80 → 0.49 |
| chair | 15.9 → 31.5 | 16.7 → 32.0 | 29.9 → 25.2 | 3.46 → 6.56 | 17.0 → 25.0 | 4216 → 1816 |

**Listed visits** (NEES/DOF registered / reported / birth; signed yaw error; yaw e²/P):

| visit | on | off |
|---|---|---|
| chair_9 | 7337 / 93.6 / 2275; +174.8°; 43479 | 6376 / 90.5 / 8.04; +177.3°; 37773 |
| chair_26 | 122.7 / 12.4 / 3.24; +180.0°; 681 | 55.8 / 33.9 / 3.05; −92.7°; 130 |
| chair_59 | 553.0 / 34.8 / 5.84; −110.8°; 2412 | **4.47** / 3.72 / 180.1; −80.1°; 5.43 |
| chair_70 | 899.7 / 30.4 / 984.4; −135.6°; 5240 | **17.9** / 17.6 / 7.47; −49.6°; 2.08 |
| nightstand_6 | 2.47 / 1.79 / 0.108; −0.74°; 4.40 | 4.20 / 1.21 / 0.104; +10.45°; 12.6 |

## B. Synthetic (acceptance-style)

- Program: `2026-12-04-parallel-term-check-synthetic.cpp`, the `wall_direction_test` scene at HEAD with the class room-axis prior
  staged. The build line is in its header.
- Truth:
  - the box against a wall whose (δ, φ) are drawn from the WD1 stand-in prior (σ_φ 0.0071 rad, L 4 m);
  - its yaw relative to the TRUE wall drawn from the class spread (3°, `[prior.alignment] std_deg`, the only alignment spread any
    manifest declares), or from the parallel stand-in σ_m/L (0.29°) for reference;
  - the gap from the stand-off prior.
- 200 seeds, yaw NEES/DOF (1 DOF, within-mode Σ_yy), 99 % interval **[0.761, 1.276]**.

| scene | truth alignment | term | yaw NEES/DOF | rms error | rms reported σ | mean error |
|---|---|---|---|---|---|---|
| first sighting (σ_n 0.05 m, 1 update) | class 3° | ON | **36.36** | 2.93° | 0.49° | +0.21° |
| first sighting | class 3° | OFF | **1.158** | 2.72° | 2.53° | +0.49° |
| first sighting | stand-in 0.29° | ON | 0.928 | 0.47° | 0.49° | +0.03° |
| first sighting | stand-in 0.29° | OFF | 0.282 | 1.34° | 2.53° | +0.38° |
| data-heavy (σ_n 0.02 m, 3 updates) | class 3° | ON | 32.03 | 2.50° | 0.44° | +0.24° |
| data-heavy | class 3° | OFF | 1.770 | 1.22° | 0.91° | +0.42° |
| data-heavy | stand-in 0.29° | ON | 1.106 | 0.46° | 0.44° | +0.12° |
| data-heavy | stand-in 0.29° | OFF | 1.326 | 1.05° | 0.91° | +0.47° |

- With the term on, the model asserts 0.44–0.49° whatever the class says. It is calibrated only if the world really is aligned to
  ~0.3°.
- With it off, the class prior gives calibrated yaw at first sighting.
- The data-heavy excess with the term off (1.77) is the camera channel's known overconfidence: the WD1 finding, data-only yaw
  NEES ≈ 1.5 in this scene.

## What else changes if the term is removed

- **Containment:** nothing directly. It does not read the parallel term. It acts on the footprint corners, and yaw now moves within the
  class σ, so corners near a wall may touch it more often.
- **Mode prior (four-face, WD1 round 3):** it scores front_k·n and the size labels, not the parallel residual, so it is unchanged. It
  becomes the only wall-derived say on orientation, and only on the discrete faces.
- **Quarter turns:** the room-axis prior is 4-fold, so it still pulls the continuous yaw to the room axes. The mode prior picks the
  face.
  - Without the term, a mode error is no longer made "confident": chair_59 4.5, chair_70 17.9, chair birth NEES 571 → 27.
  - It is still a mode error: chair_26 −93°, chair_59 −80°, chair_9 +177°.
- **The WD1 direction latent φ:** most of its coupling to yaw went through the parallel term. Without it, φ reaches θ only through the
  stand-off's lever (δ + s·φ) and the containment. WD1's yaw-calibration machinery then becomes mostly moot. The room-axis prior's
  axis comes from the same staged outline, so it carries the same direction error, but at 3° ≫ 0.5° that error is small against it.
- **side_on_conv (I7):** the stand-off on a side-on back centre is untouched by this; it stays.
- **The in-sample yaw is LESS accurate without the term** (rms 0.84 → 3.59° on nightstands), because the Webots worlds align objects with
  their walls almost exactly. A real home's alignment spread is the class's question, and the manifests say 3°.

## Caveats

- The in-sample numbers are in-sample: S01–S12 were used to motivate WD1.
- The replay "off" changes only the seed's `wall_parallel_precision`. It is a counterfactual on recorded frames; a live run would also
  change the frames the agent staged.
- Only one manifest key (`[prior.alignment] std_deg = 3.0`, nightstand / bed / toilet / refrigerator) states an alignment spread. The
  chair has none, so part B uses 3° for the class σ.
- Part B's scene is wall_direction_test's: one wall, a front-only view, no LiDAR.
