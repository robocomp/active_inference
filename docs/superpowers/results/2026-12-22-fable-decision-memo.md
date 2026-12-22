# Decision memo: why the engine misses, and what to do (Fable, 2026-12-22)

Read-only. Nothing was run or edited; every number is from the result files named. One code check:
`countable_concept/src/countable_face_obs.h:16, 330`. Files are under `docs/superpowers/results/`.

## 0. Decision

**Do not add Boxer now, and do not patch the filter. Run one two-day gate: the joint minimum of the existing energy over
all looks, started from the engine's birth state, scored by the R2–R4 rules already fixed. Pass: replace the per-frame
update with a keyframe smoother on that energy. Fail: size stays at the class prior and the object work closes.**

The reason is one pair of numbers in `2026-12-21-truth-stationary.md`. Solved jointly over the looks with the latents free,
the energy puts the box within 0.5 cm of truth on synthetic and within 1.0 cm width / 3.5 cm depth on Webots (F1). The
engine, on the same frames and started at the truth, ends 6.4 / 2.5 cm away (synthetic) and 11.4 / 9.2 cm away (Webots,
true masks). The model holds the answer. The recursive update loses it.

This corrects my 12-21 note, which gave 85 % to "hand-written likelihoods do not deliver size". With LiDAR, this one does.
What I measured then was the filter's output.

## A. Why it does not work

The truth is the minimum of an energy the engine never minimises. The engine makes one Gauss-Newton solve per frame, then
compresses the result to a Gaussian. Three differences from the joint solve, ranked. They are not exclusive.

**1. The camera's shrink goes into the box instead of into its latent. About 45 %.**
- The mask term alone prefers a box 6.5 cm too narrow on exact geometry (camera-only rows). This is the trimmed quantile
  of rethink §1.4.
- In the joint solve the camera shape latent takes it: s_cam = −8.6 to −10.8 cm, θ stays put (follow-ups report).
- The engine's width error from the truth is 6.4 and 6.1 cm, the camera-only minimum (6.5 and 6.9 cm).
- More views make width worse: solid box at a wall, 0.4 cm at one view, 15.3 cm at five (`multiview-mask-experiment`, point 3).
  A zero-mean latent that resets at each new view cannot hold an error with one sign in every view.
- Inward size error in all six bench classes (`fable-data-driven-decision` §1.2).
- **Measurement:** replay the 40 synthetic cases from the truth with the camera's size rows off. Width error under 2 cm
  confirms; still about 6 cm kills.

**2. The engine stops where its own step is zero, which is not the energy minimum. About 25 %.**
- The face Jacobian holds the edge statistic's corrections and the weights m_k fixed (`countable_face_obs.h:330`). Both
  depend on θ: the statistic is taken in the estimate's frame and m_k is rendered from the estimate (rethink §1.2–1.3).
  This is not the EM identity, so the fixed point moves.
- Measured: camera step off by 15–35 %, against the energy in 1–2 of 16 Webots cases, 8× off at the flipped estimates;
  the LiDAR step is exact.
- It also fits the 10–15σ drift on 406 identical masks (`sofa_17`).
- **Measurement:** same replay, camera channel stepped along the energy's finite-difference gradient (the F1 code has it).
  The box stays at truth: confirmed.

**3. One Gaussian per frame commits too early. About 20 %; the main cause of the over-confidence, not of the bias.**
- σ reaches 1.65 cm in 1–3 updates (rethink §1.1) while errors are 6–9 cm.
- With true proportions the centre is inside 2 sd in 8–9 of 16, down from 15 (`oracle-proportions`).
- **Measurement:** the gate below. If the joint solve from birth is right and its Laplace σ passes R3, the recursion was the fault.

Outside the inference, and not cured by any of the above:
- **Webots depth, −3.5 cm at the joint minimum.** The card's box against a reclined back; legs ruled out (F2). About 60 %
  on the reclined back. Test: the exact-model synthetic with only the back tilted.
- **The large failures (0.98 m width) are class and shape.** The armchair is labelled sofa 43 of 43 times; true
  proportions cut the worst errors 4×. The fix is the label (retina top-3), already on the owner's list.

Caveat on the whole section: the probe used every 12th frame and final-belief parameters, and searched from the truth
only. "The minimum is at truth" is local. The gate tests exactly that.

## B. Usable as it stands?

- **Yes** for existence, centre, yaw and front: centre median 3 cm, front right in 24 of 24, axis 0.9° (`webots-masks-boxer`).
- **No** for size and inner parts with an honest σ: R2, R3 and R4 fail with true masks and with true proportions;
  size beat the prior in 25 of 122 bench numbers.
- **Boxer is not required.** At the median the two are equal (centre 3 cm both; chairs 4 / 3 / 2 against 3 / 1 / 2 cm).
  Boxer wins the tails (worst 0.12 m against 0.98 m), and the tails are the class and shape errors above. Boxer gives no
  front and no useful seat height (`box-detector-test`, "Inside the box"). The joint minimum of our own energy
  (1.0 / 3.5 cm) is as good as Boxer's median (4 / 3 cm), if it can be reached from birth.
- The chair evidence on Boxer is contradictory and should not carry a decision: size fails at 1.36 on 8 views
  (`box-detector-test`), and passes at 0.06 on the 24-scene test with YOLOE masks (`webots-masks-boxer`, R2).

## C. Options

| | cost | risk | buys | stop rule |
|---|---|---|---|---|
| **1. Smoother on the existing energy** (recommended) | gate 2 days; build 6–8 days | minimum not reachable from birth (free sofas face backwards in 11–14 of 20); σ too tight from per-ray LiDAR; run time unknown | size and depth from our own model, front and parts kept, no licence | gate fails → option 3, no second variant |
| 2. Boxer as a per-look box into the engine, raw size rows off | 5–7 days | research licence; cut views poor (width rms 0.374 m at a 25 % cut, though σ rises); error model measured on the three test objects | worst case 0.12 m; R2–R4 pass on 24 scenes | fails R2–R4 on one unused object → drop |
| 3. Size held by the prior; engine for centre, yaw, existence (rethink §3.1) | 1.5–2 days | armchair-as-sofa stays wrong until top-3 labels | closes the topic; state is honest | none needed |
| 4. Patch the filter in place (Jacobian, latent routing) | 3–10 days, open | this is the fix-after-fix loop; fixes cause 1 or 2 and leaves 3 | at best the synthetic 6 cm | not recommended |

## Recommendation: option 1, with option 3 written in as its failure branch

**First step (two days, offline, no engine code).** Reuse the F1 minimiser from `tools/webots_masks/`. On the same 40
synthetic and 16 Webots scenes:
- start from the engine's **birth state**, not the truth; run both front hypotheses and keep the lower energy (a model
  comparison, no threshold);
- minimise jointly over θ, shape latents and per-view biases, all looks at once;
- take σ from the Laplace curvature at the minimum;
- record milliseconds per energy evaluation.

**Rules, fixed now, all already in use:** synthetic within 2 cm / 2° in 19 of 20 per set; Webots R2 < 1 for sofa and
armchair, R3 ≥ 14 of 16 for width, depth and centre, R4 ≥ 14 of 16. The deciding arm uses true proportions, as the upper
bound; the card-proportion arm is reported, and the port needs it on an unused object.

Add the three arms of §A (camera size rows off; true-gradient camera step; engine as is) to the same run. They cost
hours and say which fault the smoother removes.

**What would change my mind.** The gate fails on R3 only (box right, σ wrong): the fault is the per-ray LiDAR count, and
option 2's measured covariance becomes the better buy. The gate fails on position from birth but passes from truth: the
model needs an initialiser, and a per-look box (Boxer or geometric) used as a starting point is the smallest addition.

**Confidence.** The gap is in the inference, not the likelihood: about 80 %. The gate passes: about 45 %. The decision
is right either way, because a fail ends the size work with a reason: about 75 %.
