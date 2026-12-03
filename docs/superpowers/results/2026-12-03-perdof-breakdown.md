# PD1: where the non-yaw NEES excess and the unmatched visits come from (2026-12-03)

Offline measurement on batch 1 (`g1x_tour_S01..S12`). No engine, scorer, grading doc or registry file was touched. Script:
`2026-12-03-perdof-breakdown.py` (`python3 -I`, about 15 s, deterministic). Every table below is **IN-SAMPLE** (the 12 tours that
produced the numbers; nothing here is a held-out grade). BASE is the cached batch binary the scorer's bit-identity gate accepts (it
reproduces `g1x_tour_nees.txt` exactly: nightstand 4.511, bed 3.060, toilet 4.093, per-DOF marginals identical). AFTER is the cache WD1
round 1 wrote for its replay (ee372a16, the 2-D wall latent; reproduces the WD1 report: nightstand 2.417, bed 2.456, toilet 3.640). The
AFTER cache lives in the WD1 scratch directory, so the AFTER half is skipped if it is gone.

## Verdict

**Nightstand: NO. Bed: ONLY WITH a fix to the H and w reference (the graded layer against the layer the sensors see) on top of WD1 + the
real wall sigma, and with the dump/log mismatch removed. Toilet (not graded, n 9): NO.**

1. **The yaw is the largest piece, not the only one.** Order-free attribution of the full-P NEES (terms sum to it): at BASE the yaw is
   17.7 of 27.1 for the nightstand (65 %) and 8.0 of 18.4 for the bed (44 %). After WD1 it is 5.4 of 14.5 (38 %) and 4.5 of 14.7 (30 %).
   What is left after yaw is mostly **H and w, which are a repeated per-instance BIAS, not spread**.
2. **H and w are biases that repeat every start.** Bed H: error -5.1 cm on average in 8 of 11 tours (each between -4.0 and -6.5 cm; the other three -2.9, -1.6, +0.2), against sigma_H 2.5 cm;
   10 of 11 negative. Bed w: -6.0 cm, 11 of 11 negative, 1.2 sigma. Nightstand_R H: +5.8 cm, 8 of 8 positive; nightstand_L H +2.3 cm, 9 of 9;
   nightstand w: R -2.8 cm 8 of 8 negative, L -1.1 cm 6 of 9. These are not class-prior errors for the nightstand: the two nightstands
   are the same mesh and have the same truth (H 0.616, w 0.505, prior 0.62 / 0.51) yet their H biases differ (+2.3 against +5.8 cm), so the
   offset depends on the instance and its view, not on a class constant. For the bed the truth is the graded layer (blanket top 0.72,
   frame width 1.766, AuRo A3), the class prior is the mattress layer (0.65, 1.75), and the estimate sits in between (H 0.679, w 1.706):
   the sensors see a layer narrower and lower than the graded one.
3. **Counterfactual ceiling (arithmetic on the order-free terms, no engine change).** To enter the registered band the mean needs **yaw and the
   H/w bias together**. BASE nightstand (n 17, band [0.745, 1.293]): yaw term -> 1 gives 1.728; with H -> 1 also 1.309; with w -> 1 too 0.991.
   AFTER (WD1) nightstand: yaw -> 1 gives 1.677; with H 1.252; with w too 0.951. AFTER bed (n 11, band [0.688, 1.369]): yaw -> 1 gives 1.875;
   with H 1.492; with w too 1.151. With the per-instance mean of H and w removed (in-sample) and the yaw term -> 1: nightstand 1.014, bed 1.099
   (AFTER); neither alone is enough (removing the H and w bias leaves AFTER nightstand 1.754 and bed 1.682). With YC1's measured wall
   direction (rms 0.74 deg) added to sigma_yaw the AFTER yaw term falls to 0.81 for both classes, so the arithmetic of "WD1 + real wall sigma"
   lands at about 1.64 (nightstand) and 1.84 (bed) before any H/w change: **above the band for both**.
4. **Unmatched visits are a separate failure, and WD1 + the wall sigma do not touch it.** Nightstand: 6 unmatched of 24 plus 1 "no full P"
   (S12 L), 7 visits that fail the registered rule whatever the mean. The six are: in 4 tours (S01 L, S03 R, S07 R, S08 R) only ONE of the
   two nightstands is ever born (the other is 2.4 m away, d2 1300 to 3600; the one node is matched to the other instance, d2 0.0 to 7.5);
   in S11 no nightstand node exists at all (the agent logs `countable_dets` in 4 of 11 samples, all near NIGHTSTAND_L, births 0, no ai2 log file). Bed: no
   unmatched visit; the one failing visit (S11) is a "no full P" from a **log-versus-dump row mismatch** at the node's birth (two ai2 rows with
   the same packet timestamp, the dump holds one), not a calibration failure; the draw found by cycle number scores 1.891. Toilet: 3
   unmatched (S02, S05, S06) with `countable_dets = 0` in the whole stay (0/16, 0/5, 0/14 samples): the toilet was never detected.
5. **Why NO for the nightstand.** It needs three things at once that are not all in the pipeline: births of both instances in every tour (7/24
   visits fail today, mechanism not diagnosed here), the yaw sigma from the real wall (in the pipeline), and the H/w bias (not in it). **Bed
   ONLY WITH** the H/w reference fix and the dump mismatch fix; its births are fine (12/12 matched) and its AFTER ceiling with both biases
   and yaw is 0.86 to 1.10, inside the band. Before 12-21 that is a plausible, narrow target for the bed and not for the nightstand.

## Q1. Per-DOF decomposition (IN-SAMPLE)

Four attributions are printed (Q1 table below), all sum to the full-P NEES except the registered marginal: `marg` e_k^2/P_kk (registered, not
additive); `sym` e_k (P^-1 e)_k (order-free, every cross term shared equally, can be negative for a visit); `chol` sequential Cholesky in the
order cx cy H w h yaw (the yaw is the conditional of yaw given the other five); `cholY` yaw first (marginal yaw, the rest conditional on it).
They agree to the first decimal on the non-yaw DOF, so the conclusions do not depend on the whitening. Class means (BASE):

| class | n | NEES/DOF | sym: cx | cy | H | w | h | yaw |
|---|---|---|---|---|---|---|---|---|
| nightstand | 17 | 4.511 | 2.01 | 0.17 | 3.51 | 2.91 | 0.77 | 17.70 |
| bed | 11 | 3.060 | 0.88 | 2.47 | 3.24 | 2.49 | 1.27 | 8.01 |
| toilet | 9 | 4.093 | 10.61 | 0.84 | 1.29 | 1.20 | 2.95 | 7.68 |

Concentration: nightstand median 2.73, the three worst visits (S03 L 18.4, S12 R 13.7, S06 R 8.9) carry 53 % of the sum; bed median 2.88, the three
worst 46 %; toilet median 2.96, three worst 56 % (S01 12.6). Per-visit terms are in the per-visit table below.

## Q2. Non-yaw DOF with mean z^2 > 1: bias or spread (BASE, IN-SAMPLE)

Read the Q2 table below (per instance: mean e^2/P_kk, median, the largest visit's share, the mean error, its sd, rms sigma, the ratios, the t of the
mean, the sign counts).

- **H (nightstand 3.5, bed 3.2): bias.** Bed H e = -4.1 cm mean, sd 2.0, sigma 3.0: mean/sigma -1.38, spread/sigma 0.67, t -6.9, 10/11 negative.
  Nightstand_L H +2.3 cm (9/9, t 5.0) is within sigma (mean z^2 1.12). The nightstand_R mean z^2 6.2 is **one visit** (S06 R, e +12.1 cm at
  sigma 2.1: 66 % of the sum; its median z^2 is 0.81), on top of a +5.8 cm bias (8/8 positive).
- **w (nightstand 3.0, bed 2.5): bias.** Bed w -6.0 cm 11/11 negative, sd 5.0 (mean/sigma -1.19, spread 0.99); nightstand_R w -2.8 cm 8/8 negative at
  sigma 2.5, sd 1.6 (mean/sigma -1.11, spread 0.65, t -4.8); nightstand_L -1.1 cm (spread 1.36 sigma, mean -0.50 sigma: mixed).
- **cx nightstand (1.8): spread.** Zero-mean (L -2.5 cm 2/7, R +1.2 cm 6/2), sd 6.2 / 5.8 cm along the wall against sigma 5.0: rms(e)/rms(sigma) 1.26 / 1.12.
  Sigma about 20 to 25 % too small; small excess (z^2 1.8).
- **cy bed (2.5): not a bias and not a mean-scale error.** Mean +0.6 cm, sd 5.3, rms sigma 7.9 (ratio 0.65), median z^2 2.46; but sigma_cy ranges 1.4 to 23.9 cm
  across tours and does not track the error (corr(|e|, sigma) +0.05): in 10 of 11 tours sigma is 1.4 to 5.5 cm against errors 0.6 to 11.3 cm, in the 11th (S10) sigma is 23.9 cm. Sigma varies
  between visits for reasons unrelated to the error, which is a calibration defect of a different kind.
- **toilet (not graded):** cx -6.7 cm 9/9 negative at sigma 2.5 (3.0 sigma ratio, t -5.0), h -5.8 cm; in the object axes the centre sits 6.6 cm toward the wall
  behind it (sd 3.9) and the depth is 5.8 cm short, i.e. the visible body ends about 9 cm short of the graded front: a layer/reference effect like the bed's.
- **Truth reference checks.** The bed's h interval rule is not the cause: est h 2.104 against [2.090, 2.120] contributes 0 to e for most visits (h z^2 mean 1.48,
  median 0.01: a few visits outside the interval carry it). The nightstand's reference point (centre of the mesh layer) matches the class prior (H 0.62, w = h = 0.51).

Sizes (m), truth / estimate / class prior: bed H 0.720 / 0.679 / 0.65, w 1.766 / 1.706 / 1.75, h [2.09, 2.12] / 2.104 / 2.10; nightstand_R H 0.616 / 0.673 / 0.62,
w 0.505 / 0.477 / 0.51; nightstand_L H 0.616 / 0.639 / 0.62, w 0.505 / 0.493 / 0.51.

## Q3. Counterfactual ceiling (IN-SAMPLE, arithmetic only)

"term -> 1" replaces a visit's term by 1, what a calibrated model gives in expectation; "bias removed" subtracts the per-instance mean error of the DOF
(in-sample; it also shrinks the scatter by (n-1)/n, a slight optimism). Class means of NEES/DOF:

| class (n, band) | BASE as measured | BASE yaw -> 1 | + H | + w | AFTER as measured | AFTER yaw -> 1 | + H | + w | AFTER bias(H,w) removed | AFTER bias(H,w) removed and yaw -> 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| nightstand (17, [0.745, 1.293]) | 4.511 | 1.728 | 1.309 | 0.991 | 2.417 | 1.677 | 1.252 | 0.951 | 1.754 | 1.014 |
| bed (11, [0.688, 1.369]) | 3.060 | 1.892 | 1.518 | 1.270 | 2.456 | 1.875 | 1.492 | 1.151 | 1.682 | 1.099 |
| toilet (9, [0.659, 1.411]; not graded) | 4.093 | 2.980 | cx + yaw -> 1: 1.379 | | 3.640 | 3.509 | cx + yaw -> 1: 0.873 | | 3.255 | 3.124 |

Greedy order in each case is the largest class-mean excess first (the full lists are in the Q3 tables below). The Cholesky, yaw-last version: yaw conditional -> 1 gives
1.729 / 1.901 / 3.012 (BASE nightstand / bed / toilet), the same story. The band is the registered chi-square 95 % interval for 6n DOF at the actual n
(`first_visit_nees.pass_band`). Yaw scale (yaw table below): AFTER rms e_yaw 0.78 / 0.76 deg against rms sigma_yaw 0.64 / 0.33 deg (nightstand / bed); BASE 3.94 / 2.13 deg against 1.11 / 1.25.
After WD1 the yaw error is the wall's direction error (YC1: rms 0.74 deg), so the remaining yaw excess is the missing wall sigma and nothing else.

## Q4. Unmatched visits (BASE)

One row per visit in the Q4 table below (the agent log samples every 3 s, so counts are samples, not frames; the log does not say why a candidate did not become a
birth, the tracker's per-frame trace would). Reading:

- **S01 NIGHTSTAND_L**: node nightstand_1 is NIGHTSTAND_R's (d2 0.0, 1 cm); L is 235 cm away (d2 1830). 3 detection samples within 0.6 m of L in the stay, one birth (R). L never born.
- **S03 NIGHTSTAND_R**: nightstand_4 is L's (d2 1.0); R 240 cm away (d2 2698). 1 detection sample near R. Seen too briefly (or not).
- **S07 NIGHTSTAND_R**: nightstand_11 is L's (d2 1.3); R 243 cm (d2 1327). 1 detection sample near R.
- **S08 NIGHTSTAND_R**: nightstand_12 is L's (d2 7.5); R 247 cm (d2 3625). 3 detection samples near R over an 83 s stay, one birth (L).
- **S11 NIGHTSTAND_L and R**: no node of the class, no ai2 log; 4 of 11 samples carry a detection, all near L, births 0 for the whole stay; none near R.
- **S02 / S05 / S06 TOILET_1**: no node; `countable_dets = 0` in 0/16, 0/5, 0/14 samples of the stay (S05 has one detection at (4.26, 3.37), outside the stay). Never detected.
- **no duplicates, no wrong-room nodes, no confusion**: in all 4 one-node tours the node is matched to the instance it sits on (d2 below 8), and the other instance has no node within metres. The
  two nightstands are not confused with each other; the second is missing.
- **"no full P" (S11 bed_14, S12 nightstand_18)**: the dump has one row fewer than the ai2 log (two ai2 rows with the same packet timestamp at the node's birth, cycles 4 and 5; the dump holds
  cycle 4 then 6). The registered rule counts it as a failure. Found by cycle number the bed draw scores 1.891; the nightstand_18 draw scores **15.09**, which would raise the
  nightstand mean to 5.10 at n 18.

## Q5. Verdict: see the top. What stays open

- Why a nightstand with 3 detection samples in its stay is not born (S01 L, S08 R): the console log cannot say; the tracker's birth-candidate trace is the evidence.
- The mechanism of the H/w bias: the same-mesh pair shows it is instance- and view-dependent for the nightstand; for the bed the graded layer (A3) and the sensed layer differ by
  construction. This note proposes no value and no threshold.
- The toilet's cx bias (-6.7 cm, 9/9) is a layer/reference effect of the same kind as the bed's, outside this verdict (n 9).

## Caveats

1. IN-SAMPLE throughout; n 8 to 17 per instance, and a handful of visits carry half of the sums (concentration above).
2. The counterfactuals are arithmetic on the observed errors with P fixed; "term -> 1" is the expectation of a calibrated term, not a result a fix delivers.
3. The AFTER numbers are WD1 round 1's replay (counterfactual replay, not the registered grade, ee372a16); the later WD1 rounds are not in this file.
4. The 3 s sampling of the agent log (Q4) bounds what the detection counts can say.
5. The AFTER cache is a scratch directory of the WD1 session, so the AFTER half is not reproducible from the repository alone.

---

# Tables (the script's stdout, verbatim apart from heading levels)

nightstand: graded 17  mean NEES/DOF 4.511  per-DOF marg cx 1.820 cy 0.184 H 3.519 w 3.014 h 0.748 yaw 17.392
bed: graded 11  mean NEES/DOF 3.060  per-DOF marg cx 0.978 cy 2.454 H 3.241 w 2.467 h 1.476 yaw 7.641
toilet: graded 9  mean NEES/DOF 4.093  per-DOF marg cx 9.569 cy 1.249 H 1.291 w 1.176 h 4.130 yaw 7.612
nightstand: median NEES/DOF 2.727; largest three visits 18.37, 13.66, 8.93 carry 53% of the sum
bed: median NEES/DOF 2.879; largest three visits 6.58, 5.18, 3.62 carry 46% of the sum
toilet: median NEES/DOF 2.964; largest three visits 12.60, 4.33, 3.72 carry 56% of the sum

#### Q1 [BASE, IN-SAMPLE] per-DOF decomposition of the first-visit NEES, class means (n graded visits)

| class | n | band | NEES/DOF | attribution | cx | cy | H | w | h | yaw | sum/6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nightstand | 17 | [0.745, 1.293] | 4.511 | marg | 1.82 | 0.18 | 3.52 | 3.01 | 0.75 | 17.39 | (not additive) |
| nightstand | 17 | [0.745, 1.293] | 4.511 | sym | 2.01 | 0.17 | 3.51 | 2.91 | 0.77 | 17.70 | 4.511 |
| nightstand | 17 | [0.745, 1.293] | 4.511 | chol | 1.82 | 0.22 | 3.52 | 3.07 | 0.74 | 17.69 | 4.511 |
| nightstand | 17 | [0.745, 1.293] | 4.511 | cholY | 2.26 | 0.24 | 3.52 | 2.89 | 0.76 | 17.39 | 4.511 |
| bed | 11 | [0.688, 1.369] | 3.060 | marg | 0.98 | 2.45 | 3.24 | 2.47 | 1.48 | 7.64 | (not additive) |
| bed | 11 | [0.688, 1.369] | 3.060 | sym | 0.88 | 2.47 | 3.24 | 2.49 | 1.27 | 8.01 | 3.060 |
| bed | 11 | [0.688, 1.369] | 3.060 | chol | 0.98 | 2.52 | 3.24 | 2.51 | 1.15 | 7.95 | 3.060 |
| bed | 11 | [0.688, 1.369] | 3.060 | cholY | 1.13 | 2.77 | 3.25 | 2.48 | 1.08 | 7.64 | 3.060 |
| toilet | 9 | [0.659, 1.411] | 4.093 | marg | 9.57 | 1.25 | 1.29 | 1.18 | 4.13 | 7.61 | (not additive) |
| toilet | 9 | [0.659, 1.411] | 4.093 | sym | 10.61 | 0.84 | 1.29 | 1.20 | 2.95 | 7.68 | 4.093 |
| toilet | 9 | [0.659, 1.411] | 4.093 | chol | 9.57 | 1.13 | 1.28 | 1.21 | 3.89 | 7.48 | 4.093 |
| toilet | 9 | [0.659, 1.411] | 4.093 | cholY | 9.95 | 0.66 | 1.28 | 1.22 | 3.84 | 7.61 | 4.093 |

attributions: marg = e_k^2/P_kk (registered per-DOF); sym = e_k (P^-1 e)_k (order-free, cross-terms shared equally, sums to the NEES); chol = Cholesky order cx cy H w h yaw (yaw = conditional on the other five); cholY = yaw first (yaw = marginal, the rest conditional on it).

#### per visit [BASE, IN-SAMPLE]: NEES/DOF and the order-free per-DOF terms (sym), plus marginal yaw e^2/P

| class | tour | instance | node | NEES/DOF | a_cx | a_cy | a_H | a_w | a_h | a_yaw | yaw e^2/P |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bed | S01 | BED_1 | bed_1 | 1.03 | -0.1 | 0.2 | 3.5 | 0.8 | 0.0 | 1.7 | 1.5 |
| bed | S02 | BED_1 | bed_3 | 2.88 | 0.2 | 2.1 | 2.7 | 4.4 | 4.8 | 3.1 | 2.2 |
| bed | S03 | BED_1 | bed_4 | 2.33 | 3.2 | 0.4 | 5.2 | 0.0 | 0.0 | 5.1 | 5.3 |
| bed | S04 | BED_1 | bed_5 | 6.58 | 0.5 | 4.4 | 4.5 | 0.4 | 1.0 | 28.6 | 28.7 |
| bed | S05 | BED_1 | bed_6 | 5.18 | -0.3 | 5.3 | 0.0 | 11.8 | 5.8 | 8.6 | 5.3 |
| bed | S06 | BED_1 | bed_8 | 2.53 | 2.0 | 3.6 | 4.8 | 2.1 | 2.2 | 0.4 | 0.6 |
| bed | S07 | BED_1 | bed_9 | 3.31 | 0.7 | 1.3 | 6.9 | 0.1 | 0.0 | 10.9 | 11.0 |
| bed | S08 | BED_1 | bed_10 | 2.03 | 3.0 | 2.8 | 4.8 | 0.3 | 0.0 | 1.3 | 1.3 |
| bed | S09 | BED_1 | bed_11 | 3.62 | 0.1 | 0.1 | 2.5 | 5.0 | 0.1 | 13.9 | 13.8 |
| bed | S10 | BED_1 | bed_13 | 0.70 | -0.0 | -0.0 | 0.1 | 2.2 | 0.0 | 1.9 | 1.9 |
| bed | S12 | BED_1 | bed_15 | 3.47 | 0.2 | 7.0 | 0.7 | 0.4 | -0.0 | 12.5 | 12.4 |
| nightstand | S01 | NIGHTSTAND_R | nightstand_1 | 1.91 | 0.0 | -0.0 | 3.8 | 6.9 | 0.6 | 0.1 | 0.0 |
| nightstand | S02 | NIGHTSTAND_L | nightstand_3 | 0.41 | 0.1 | 0.2 | 1.4 | 0.1 | 0.7 | 0.1 | 0.1 |
| nightstand | S02 | NIGHTSTAND_R | nightstand_2 | 0.30 | 0.5 | 0.1 | 0.1 | 0.5 | 0.0 | 0.7 | 0.5 |
| nightstand | S03 | NIGHTSTAND_L | nightstand_4 | 18.37 | 3.2 | -0.0 | 0.0 | 1.8 | 0.6 | 104.6 | 99.8 |
| nightstand | S04 | NIGHTSTAND_L | nightstand_6 | 6.10 | 6.5 | 0.1 | 1.0 | 0.7 | 1.6 | 26.8 | 27.0 |
| nightstand | S04 | NIGHTSTAND_R | nightstand_5 | 5.09 | 0.4 | 0.0 | 0.2 | 0.0 | 0.1 | 29.8 | 29.9 |
| nightstand | S05 | NIGHTSTAND_L | nightstand_8 | 0.36 | 0.2 | 0.3 | 0.2 | 1.3 | 0.3 | -0.0 | 0.0 |
| nightstand | S05 | NIGHTSTAND_R | nightstand_7 | 1.49 | 1.2 | 0.0 | 1.5 | 1.9 | 3.8 | 0.6 | 0.5 |
| nightstand | S06 | NIGHTSTAND_L | nightstand_10 | 2.16 | 4.0 | 0.5 | 1.5 | 2.1 | 1.1 | 3.7 | 3.7 |
| nightstand | S06 | NIGHTSTAND_R | nightstand_9 | 8.93 | 1.9 | 0.2 | 32.6 | 5.5 | 2.6 | 10.8 | 10.9 |
| nightstand | S07 | NIGHTSTAND_L | nightstand_11 | 4.54 | 1.5 | 0.0 | 3.4 | 12.1 | 0.3 | 9.9 | 9.7 |
| nightstand | S08 | NIGHTSTAND_L | nightstand_12 | 2.73 | 10.0 | 0.0 | 1.0 | 3.8 | 0.1 | 1.4 | 1.5 |
| nightstand | S09 | NIGHTSTAND_L | nightstand_13 | 0.76 | 0.0 | 0.9 | 1.4 | 1.6 | 0.1 | 0.4 | 0.2 |
| nightstand | S09 | NIGHTSTAND_R | nightstand_14 | 3.67 | 0.7 | 0.2 | 0.0 | 7.9 | 0.5 | 12.7 | 12.9 |
| nightstand | S10 | NIGHTSTAND_L | nightstand_17 | 1.08 | 0.2 | 0.0 | 0.1 | -0.0 | 0.0 | 6.2 | 5.9 |
| nightstand | S10 | NIGHTSTAND_R | nightstand_16 | 5.13 | 1.2 | 0.5 | 11.6 | 3.1 | 0.2 | 14.2 | 14.2 |
| nightstand | S12 | NIGHTSTAND_R | nightstand_19 | 13.66 | 2.4 | -0.0 | 0.0 | 0.1 | 0.5 | 79.1 | 79.0 |
| toilet | S01 | TOILET_1 | toilet_1 | 12.60 | 17.6 | 1.6 | 1.4 | 0.9 | 0.4 | 53.6 | 52.9 |
| toilet | S03 | TOILET_1 | toilet_2 | 4.33 | -0.0 | 1.1 | 1.7 | 1.4 | 15.6 | 6.2 | 6.2 |
| toilet | S04 | TOILET_1 | toilet_3 | 3.33 | 17.5 | 0.0 | 0.7 | 1.9 | -1.5 | 1.3 | 1.3 |
| toilet | S07 | TOILET_1 | toilet_4 | 2.96 | 15.9 | -0.0 | 1.3 | 0.5 | -0.3 | 0.3 | 0.4 |
| toilet | S08 | TOILET_1 | toilet_5 | 2.92 | 14.7 | 0.6 | 1.3 | 0.6 | -0.1 | 0.3 | 0.3 |
| toilet | S09 | TOILET_1 | toilet_6 | 3.72 | 13.0 | 1.8 | 0.3 | 2.3 | 2.3 | 2.6 | 2.6 |
| toilet | S10 | TOILET_1 | toilet_7 | 2.27 | 9.1 | 2.0 | 1.7 | 1.0 | -0.2 | 0.1 | 0.1 |
| toilet | S11 | TOILET_1 | toilet_8 | 1.88 | 7.5 | 0.4 | 2.0 | 0.8 | 0.5 | 0.0 | 0.0 |
| toilet | S12 | TOILET_1 | toilet_9 | 2.82 | -0.0 | 0.0 | 1.2 | 1.3 | 9.8 | 4.6 | 4.7 |

#### Q2 [BASE, IN-SAMPLE] signed error per DOF per instance: bias or spread (e = estimate - truth, published frame)

| instance | n | DOF | mean e^2/P_kk | median e^2/P_kk | largest visit share of sum | mean e cm | sd e cm | rms sigma cm | rms(e)/rms(sigma) | mean e / rms sigma (bias) | sd e / rms sigma (spread) | t of the mean | +/- |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NIGHTSTAND_L | 9 | cx | 2.50 | 1.14 | 0.45 | -2.5 | 6.2 | 5.0 | 1.26 | -0.49 | 1.23 | -1.2 | 2/7 |
| NIGHTSTAND_L | 9 | cy | 0.24 | 0.29 | 0.28 | 0.4 | 1.7 | 3.8 | 0.45 | 0.10 | 0.46 | 0.6 | 6/3 |
| NIGHTSTAND_L | 9 | H | 1.12 | 1.06 | 0.34 | 2.3 | 1.4 | 4.0 | 0.67 | 0.58 | 0.35 | 5.0 | 9/0 |
| NIGHTSTAND_L | 9 | w | 2.81 | 1.61 | 0.47 | -1.1 | 3.1 | 2.3 | 1.38 | -0.50 | 1.36 | -1.1 | 3/6 |
| NIGHTSTAND_L | 9 | h | 0.52 | 0.37 | 0.35 | -0.2 | 2.2 | 3.1 | 0.65 | -0.06 | 0.68 | -0.2 | 3/6 |
| NIGHTSTAND_R | 8 | cx | 1.05 | 1.05 | 0.28 | 1.2 | 5.8 | 5.0 | 1.12 | 0.24 | 1.17 | 0.6 | 6/2 |
| NIGHTSTAND_R | 8 | cy | 0.12 | 0.06 | 0.51 | 0.3 | 0.7 | 2.6 | 0.29 | 0.11 | 0.29 | 1.1 | 5/3 |
| NIGHTSTAND_R | 8 | H | 6.22 | 0.81 | 0.66 | 5.8 | 5.1 | 5.5 | 1.37 | 1.06 | 0.93 | 3.2 | 8/0 |
| NIGHTSTAND_R | 8 | w | 3.25 | 2.52 | 0.31 | -2.8 | 1.6 | 2.5 | 1.27 | -1.11 | 0.65 | -4.8 | 0/8 |
| NIGHTSTAND_R | 8 | h | 1.00 | 0.36 | 0.47 | 0.3 | 2.6 | 2.8 | 0.87 | 0.12 | 0.92 | 0.4 | 3/5 |
| BED_1 | 11 | cx | 0.98 | 0.39 | 0.31 | 0.7 | 3.0 | 4.2 | 0.71 | 0.16 | 0.72 | 0.7 | 6/5 |
| BED_1 | 11 | cy | 2.45 | 2.46 | 0.25 | 0.6 | 5.3 | 7.9 | 0.65 | 0.08 | 0.67 | 0.4 | 9/2 |
| BED_1 | 11 | H | 3.24 | 3.52 | 0.19 | -4.1 | 2.0 | 3.0 | 1.52 | -1.38 | 0.67 | -6.9 | 1/10 |
| BED_1 | 11 | w | 2.47 | 0.81 | 0.44 | -6.0 | 5.0 | 5.1 | 1.52 | -1.19 | 0.99 | -4.0 | 0/11 |
| BED_1 | 11 | h | 1.48 | 0.01 | 0.42 | -0.7 | 3.2 | 6.5 | 0.48 | -0.11 | 0.49 | -0.8 | 4/3 |
| TOILET_1 | 9 | cx | 9.57 | 9.14 | 0.19 | -6.7 | 4.0 | 2.5 | 3.03 | -2.64 | 1.58 | -5.0 | 0/9 |
| TOILET_1 | 9 | cy | 1.25 | 0.67 | 0.37 | 1.8 | 6.0 | 4.1 | 1.43 | 0.44 | 1.44 | 0.9 | 6/3 |
| TOILET_1 | 9 | H | 1.29 | 1.30 | 0.17 | -4.3 | 1.4 | 4.3 | 1.04 | -0.99 | 0.33 | -9.0 | 0/9 |
| TOILET_1 | 9 | w | 1.18 | 1.03 | 0.21 | -5.1 | 1.5 | 4.8 | 1.10 | -1.06 | 0.31 | -10.4 | 0/9 |
| TOILET_1 | 9 | h | 4.13 | 1.76 | 0.42 | -5.8 | 5.9 | 3.7 | 2.16 | -1.55 | 1.60 | -2.9 | 1/8 |

(units: cm; for cx, cy that is the published frame; H, w, h metres*100.)

##### [BASE] cx, cy error in the object axes (along = local x along the wall, back = toward the wall behind it), cm

| instance | n | mean e_along | sd e_along | mean e_back | sd e_back | rms sigma_xy (isotropic mean) |
|---|---|---|---|---|---|---|
| BED_1 | 11 | 0.7 | 3.0 | 0.6 | 5.3 | 6.3 |
| NIGHTSTAND_L | 9 | -2.5 | 6.2 | 0.3 | 1.8 | 4.4 |
| NIGHTSTAND_R | 8 | 1.2 | 5.8 | 0.3 | 0.7 | 4.0 |
| TOILET_1 | 9 | 1.8 | 6.1 | 6.6 | 3.9 | 3.4 |

##### [BASE] sizes: estimate against truth against the class prior (m)

| instance | n | H truth / est / prior | w truth / est / prior | h truth (interval) / est / prior |
|---|---|---|---|---|
| BED_1 | 11 | 0.720 / 0.679 / 0.65 | 1.766 / 1.706 / 1.75 | [2.090, 2.120] / 2.104 / 2.1 |
| NIGHTSTAND_L | 9 | 0.616 / 0.639 / 0.62 | 0.505 / 0.493 / 0.51 | [0.509, 0.509] / 0.507 / 0.51 |
| NIGHTSTAND_R | 8 | 0.616 / 0.673 / 0.62 | 0.505 / 0.477 / 0.51 | [0.509, 0.509] / 0.512 / 0.51 |
| TOILET_1 | 9 | 1.013 / 0.970 / - | 0.589 / 0.538 / - | [0.738, 0.738] / 0.681 / - |

#### Q3 [BASE, IN-SAMPLE] counterfactual ceiling (arithmetic on the order-free terms, no engine change)

Each term a_k = e_k (P^-1 e)_k; "term -> 1" replaces a_k by 1 in every visit (what a calibrated model gives in expectation), the NEES/DOF is (sum a - sum replaced + #replaced)/6, averaged over visits. Greedy order = largest class-mean excess first.

| class | n | band | counterfactual | mean NEES/DOF | vs band |
|---|---|---|---|---|---|
| nightstand | 17 | [0.745, 1.293] | as measured | 4.511 | above |
| nightstand | 17 | [0.745, 1.293] | yaw -> 1 | 1.728 | above |
| nightstand | 17 | [0.745, 1.293] | yaw + cx -> 1 | 1.560 | above |
| nightstand | 17 | [0.745, 1.293] | yaw + cy -> 1 | 1.866 | above |
| nightstand | 17 | [0.745, 1.293] | yaw + H -> 1 | 1.309 | above |
| nightstand | 17 | [0.745, 1.293] | yaw + w -> 1 | 1.410 | above |
| nightstand | 17 | [0.745, 1.293] | yaw + h -> 1 | 1.767 | above |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw -> 1 | 1.728 | above |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw+H -> 1 | 1.309 | above |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw+H+w -> 1 | 0.991 | IN BAND |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw+H+w+cx -> 1 | 0.823 | IN BAND |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw+H+w+cx+h -> 1 | 0.862 | IN BAND |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw+H+w+cx+h+cy -> 1 | 1.000 | IN BAND |
| bed | 11 | [0.688, 1.369] | as measured | 3.060 | above |
| bed | 11 | [0.688, 1.369] | yaw -> 1 | 1.892 | above |
| bed | 11 | [0.688, 1.369] | yaw + cx -> 1 | 1.912 | above |
| bed | 11 | [0.688, 1.369] | yaw + cy -> 1 | 1.646 | above |
| bed | 11 | [0.688, 1.369] | yaw + H -> 1 | 1.518 | above |
| bed | 11 | [0.688, 1.369] | yaw + w -> 1 | 1.644 | above |
| bed | 11 | [0.688, 1.369] | yaw + h -> 1 | 1.847 | above |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw -> 1 | 1.892 | above |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw+H -> 1 | 1.518 | above |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw+H+w -> 1 | 1.270 | IN BAND |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw+H+w+cy -> 1 | 1.024 | IN BAND |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw+H+w+cy+h -> 1 | 0.980 | IN BAND |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw+H+w+cy+h+cx -> 1 | 1.000 | IN BAND |
| toilet | 9 | [0.659, 1.411] | as measured | 4.093 | above |
| toilet | 9 | [0.659, 1.411] | yaw -> 1 | 2.980 | above |
| toilet | 9 | [0.659, 1.411] | yaw + cx -> 1 | 1.379 | IN BAND |
| toilet | 9 | [0.659, 1.411] | yaw + cy -> 1 | 3.006 | above |
| toilet | 9 | [0.659, 1.411] | yaw + H -> 1 | 2.932 | above |
| toilet | 9 | [0.659, 1.411] | yaw + w -> 1 | 2.947 | above |
| toilet | 9 | [0.659, 1.411] | yaw + h -> 1 | 2.655 | above |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx -> 1 | 2.492 | above |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx+yaw -> 1 | 1.379 | IN BAND |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx+yaw+h -> 1 | 1.054 | IN BAND |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx+yaw+h+H -> 1 | 1.006 | IN BAND |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx+yaw+h+H+w -> 1 | 0.973 | IN BAND |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx+yaw+h+H+w+cy -> 1 | 1.000 | IN BAND |

Same with the Cholesky terms, yaw LAST (yaw conditional on the other five replaced by 1; the others as measured):

| class | n | band | as measured | yaw|rest -> 1 | the five non-yaw terms alone /6 (yaw dropped) |
|---|---|---|---|---|---|
| nightstand | 17 | [0.745, 1.293] | 4.511 | 1.729 | 1.562 |
| bed | 11 | [0.688, 1.369] | 3.060 | 1.901 | 1.735 |
| toilet | 9 | [0.659, 1.411] | 4.093 | 3.012 | 2.845 |

#### Q3b [BASE, IN-SAMPLE] bias removed: full-P NEES/DOF with e_k replaced by e_k minus the instance mean of e_k, for the named DOF

This is what the SAME scatter would score if the repeated per-instance offset were zero (an in-sample ceiling, not a fix). Removing a mean of n visits shrinks the scatter by (n-1)/n by itself, so the number is slightly optimistic (n 8 to 11: 9 to 12 percent on those terms).

| class | n | band | as measured | bias removed: H, w | bias removed: H | bias removed: w | bias removed: cx, cy | bias removed: H, w, cx, cy, h | bias removed (H, w, cx, cy, h) AND yaw term -> 1 | bias removed (H, w) AND yaw term -> 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| nightstand | 17 | [0.745, 1.293] | 4.511 | 3.868 | 4.143 | 4.237 | 4.405 | 3.761 | 0.996 | 1.092 |
| bed | 11 | [0.688, 1.369] | 3.060 | 2.349 | 2.598 | 2.810 | 3.003 | 2.301 | 1.124 | 1.179 |
| toilet | 9 | [0.659, 1.411] | 4.093 | 3.716 | 3.903 | 3.905 | 2.893 | 2.306 | 1.200 | 2.603 |

#### yaw scale [BASE, IN-SAMPLE]: rms e_yaw against rms sigma_yaw, and the marginal z^2 if YC1's measured wall-direction rms were added to sigma_yaw in quadrature

YC1 (2026-11-27, 37 visits): the staged wall edge's direction error has rms 0.74 deg in room_3 (nightstand, bed) and 1.00 deg in room_2 (toilet); those two numbers are taken from that file, not fitted here. Marginal arithmetic only (the cross terms of P are ignored).

| class | n | rms e_yaw deg | rms sigma_yaw deg | mean e_yaw deg | mean e^2/P_yaw | median e^2/P_yaw | wall rms deg (YC1) | mean e^2/(P_yaw + wall^2) |
|---|---|---|---|---|---|---|---|---|
| nightstand | 17 | 3.94 | 1.11 | -1.44 | 17.39 | 5.90 | 0.74 | 5.74 |
| bed | 11 | 2.13 | 1.25 | -0.51 | 7.64 | 5.28 | 0.74 | 1.53 |
| toilet | 9 | 1.91 | 0.79 | -0.96 | 7.61 | 1.33 | 1.00 | 1.54 |

#### Q4 [BASE] unmatched visits (status unmatched; 12 tours x instances of nightstand, bed, toilet)

| tour | instance | room | stay | nearest d2 (gate 9.21) | agent log in the stay (3 s samples) | every node of the class at the end of the stay: distance of its posterior to each instance |
|---|---|---|---|---|---|---|
| S01 | NIGHTSTAND_L | room_3 | 21 s | 1785.7 | 3/8 samples with a det, 3 within 0.6 m of it, births 1, HELD 0 | nightstand_1 [in stay, 65 upd in stay, matched to NIGHTSTAND_R] NIGHTSTAND_L d2 1830.3 (235 cm); NIGHTSTAND_R d2 0.0 (1 cm) |
| S02 | TOILET_1 | room_2 | 50 s | inf | 0/16 samples with a det, 0 within 0.6 m of it, births 0, HELD 0 | (no node of the class exists) |
| S03 | NIGHTSTAND_R | room_3 | 25 s | 2698.3 | 6/10 samples with a det, 1 within 0.6 m of it, births 1, HELD 0 | nightstand_4 [in stay, 53 upd in stay, matched to NIGHTSTAND_L] NIGHTSTAND_L d2 1.0 (5 cm); NIGHTSTAND_R d2 2698.3 (240 cm) |
| S05 | TOILET_1 | room_2 | 15 s | inf | 0/5 samples with a det, 0 within 0.6 m of it, births 0, HELD 0 | (no node of the class exists) |
| S06 | TOILET_1 | room_2 | 41 s | inf | 0/14 samples with a det, 0 within 0.6 m of it, births 0, HELD 0 | (no node of the class exists) |
| S07 | NIGHTSTAND_R | room_3 | 38 s | 1326.6 | 5/14 samples with a det, 1 within 0.6 m of it, births 1, HELD 0 | nightstand_11 [in stay, 44 upd in stay, matched to NIGHTSTAND_L] NIGHTSTAND_L d2 1.3 (8 cm); NIGHTSTAND_R d2 1326.6 (243 cm) |
| S08 | NIGHTSTAND_R | room_3 | 83 s | 3624.7 | 6/29 samples with a det, 3 within 0.6 m of it, births 1, HELD 0 | nightstand_12 [in stay, 19 upd in stay, matched to NIGHTSTAND_L] NIGHTSTAND_L d2 7.5 (11 cm); NIGHTSTAND_R d2 3625.0 (247 cm) |
| S11 | NIGHTSTAND_L | room_3 | 31 s | inf | 4/11 samples with a det, 4 within 0.6 m of it, births 0, HELD 0 | (no node of the class exists) |
| S11 | NIGHTSTAND_R | room_3 | 31 s | inf | 4/11 samples with a det, 0 within 0.6 m of it, births 0, HELD 0 | (no node of the class exists) |

#### Q4b [BASE] the two "no full P" visits (counted as failures by the registered rule, same as unmatched)

| tour | instance | node | dump rows | ai2 updates | updates up to the draw | dump cycles against ai2 cycles | replay rc | time gap of the ai2 pair there | NEES/DOF of the draw found by cycle number (diagnostic, not the registered index rule) | scorer says |
|---|---|---|---|---|---|---|---|---|---|---|
| S11 | BED_1 | bed_14 | 123 | 124 | 124 | first mismatch at update 3 | 0 | 0 ms between ai2 rows 2 and 3 | 1.891 | the dump has 123 updates, the ai2 log 124 for bed_14 |
| S12 | NIGHTSTAND_L | nightstand_18 | 52 | 53 | 53 | first mismatch at update 2 | 0 | 0 ms between ai2 rows 1 and 2 | 15.087 | the dump has 52 updates, the ai2 log 53 for nightstand_18 |


### AFTER (WD1 round 1 replay, counterfactual replay, in-sample)
nightstand: graded 17  mean NEES/DOF 2.417
bed: graded 11  mean NEES/DOF 2.456
toilet: graded 9  mean NEES/DOF 3.640

#### Q1 [AFTER, IN-SAMPLE] per-DOF decomposition of the first-visit NEES, class means (n graded visits)

| class | n | band | NEES/DOF | attribution | cx | cy | H | w | h | yaw | sum/6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nightstand | 17 | [0.745, 1.293] | 2.417 | marg | 1.78 | 0.25 | 3.55 | 2.78 | 0.70 | 5.43 | (not additive) |
| nightstand | 17 | [0.745, 1.293] | 2.417 | sym | 1.84 | 0.19 | 3.55 | 2.81 | 0.68 | 5.44 | 2.417 |
| nightstand | 17 | [0.745, 1.293] | 2.417 | chol | 1.78 | 0.24 | 3.55 | 2.83 | 0.65 | 5.45 | 2.417 |
| nightstand | 17 | [0.745, 1.293] | 2.417 | cholY | 1.79 | 0.24 | 3.55 | 2.84 | 0.64 | 5.43 | 2.417 |
| bed | 11 | [0.688, 1.369] | 2.456 | marg | 1.13 | 2.14 | 3.29 | 3.05 | 0.62 | 4.51 | (not additive) |
| bed | 11 | [0.688, 1.369] | 2.456 | sym | 1.10 | 2.21 | 3.29 | 3.05 | 0.60 | 4.49 | 2.456 |
| bed | 11 | [0.688, 1.369] | 2.456 | chol | 1.13 | 2.15 | 3.29 | 3.07 | 0.65 | 4.46 | 2.456 |
| bed | 11 | [0.688, 1.369] | 2.456 | cholY | 1.06 | 2.20 | 3.29 | 3.04 | 0.64 | 4.51 | 2.456 |
| toilet | 9 | [0.659, 1.411] | 3.640 | marg | 14.25 | 1.19 | 1.28 | 1.22 | 1.66 | 1.71 | (not additive) |
| toilet | 9 | [0.659, 1.411] | 3.640 | sym | 16.81 | 0.88 | 1.27 | 1.25 | -0.16 | 1.79 | 3.640 |
| toilet | 9 | [0.659, 1.411] | 3.640 | chol | 14.25 | 1.10 | 1.27 | 1.26 | 2.26 | 1.69 | 3.640 |
| toilet | 9 | [0.659, 1.411] | 3.640 | cholY | 14.63 | 0.70 | 1.27 | 1.27 | 2.26 | 1.71 | 3.640 |

attributions: marg = e_k^2/P_kk (registered per-DOF); sym = e_k (P^-1 e)_k (order-free, cross-terms shared equally, sums to the NEES); chol = Cholesky order cx cy H w h yaw (yaw = conditional on the other five); cholY = yaw first (yaw = marginal, the rest conditional on it).

#### per visit [AFTER, IN-SAMPLE]: NEES/DOF and the order-free per-DOF terms (sym), plus marginal yaw e^2/P

| class | tour | instance | node | NEES/DOF | a_cx | a_cy | a_H | a_w | a_h | a_yaw | yaw e^2/P |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bed | S01 | BED_1 | bed_1 | 1.02 | 0.0 | 0.9 | 3.6 | 0.9 | 0.0 | 0.7 | 0.7 |
| bed | S02 | BED_1 | bed_3 | 2.18 | 0.6 | 0.1 | 3.3 | 4.6 | 2.1 | 2.4 | 2.3 |
| bed | S03 | BED_1 | bed_4 | 1.77 | 3.2 | 0.4 | 5.2 | 0.0 | 0.0 | 1.7 | 1.9 |
| bed | S04 | BED_1 | bed_5 | 3.49 | 0.5 | 4.6 | 4.5 | 0.4 | 1.1 | 9.9 | 9.8 |
| bed | S05 | BED_1 | bed_6 | 2.19 | 0.8 | 1.0 | 0.0 | 10.0 | 1.1 | 0.3 | 0.2 |
| bed | S06 | BED_1 | bed_8 | 3.12 | 2.2 | 2.8 | 4.9 | 2.0 | 2.2 | 4.5 | 4.7 |
| bed | S07 | BED_1 | bed_9 | 2.34 | 0.8 | 1.5 | 6.7 | 0.1 | 0.0 | 5.1 | 5.2 |
| bed | S08 | BED_1 | bed_10 | 2.00 | 3.5 | 2.7 | 4.8 | 0.2 | 0.0 | 0.8 | 0.8 |
| bed | S09 | BED_1 | bed_11 | 2.22 | 0.1 | 0.3 | 2.5 | 5.0 | 0.0 | 5.4 | 5.2 |
| bed | S10 | BED_1 | bed_13 | 3.57 | 0.2 | 2.9 | 0.2 | 9.8 | 0.0 | 8.3 | 8.4 |
| bed | S12 | BED_1 | bed_15 | 3.12 | 0.3 | 7.0 | 0.7 | 0.4 | 0.0 | 10.3 | 10.2 |
| nightstand | S01 | NIGHTSTAND_R | nightstand_1 | 1.89 | 0.0 | 0.0 | 3.8 | 6.9 | 0.6 | 0.1 | 0.1 |
| nightstand | S02 | NIGHTSTAND_L | nightstand_3 | 0.49 | 0.1 | -0.0 | 1.3 | 0.0 | 0.2 | 1.3 | 1.3 |
| nightstand | S02 | NIGHTSTAND_R | nightstand_2 | 0.31 | 0.5 | -0.0 | 0.1 | 0.8 | 0.1 | 0.5 | 0.3 |
| nightstand | S03 | NIGHTSTAND_L | nightstand_4 | 0.55 | 0.2 | 0.0 | 0.2 | 0.4 | 0.5 | 2.0 | 2.0 |
| nightstand | S04 | NIGHTSTAND_L | nightstand_6 | 2.72 | 6.6 | 0.0 | 1.0 | 0.6 | 1.7 | 6.5 | 6.7 |
| nightstand | S04 | NIGHTSTAND_R | nightstand_5 | 1.68 | 0.4 | -0.0 | 0.2 | 0.0 | 0.2 | 9.3 | 9.3 |
| nightstand | S05 | NIGHTSTAND_L | nightstand_8 | 0.27 | 0.1 | 0.7 | 0.2 | 0.5 | 0.2 | 0.0 | 0.0 |
| nightstand | S05 | NIGHTSTAND_R | nightstand_7 | 1.39 | 1.3 | 0.1 | 1.5 | 1.9 | 3.0 | 0.5 | 0.4 |
| nightstand | S06 | NIGHTSTAND_L | nightstand_10 | 2.92 | 3.8 | 0.3 | 1.3 | 2.4 | 0.7 | 9.0 | 8.6 |
| nightstand | S06 | NIGHTSTAND_R | nightstand_9 | 7.75 | 1.9 | 0.1 | 32.6 | 5.6 | 2.8 | 3.6 | 3.7 |
| nightstand | S07 | NIGHTSTAND_L | nightstand_11 | 3.60 | 1.5 | 0.0 | 3.4 | 12.1 | 0.3 | 4.3 | 4.1 |
| nightstand | S08 | NIGHTSTAND_L | nightstand_12 | 2.78 | 10.1 | 0.2 | 1.5 | 3.9 | 0.0 | 1.0 | 1.2 |
| nightstand | S09 | NIGHTSTAND_L | nightstand_13 | 1.14 | -0.0 | 0.5 | 1.2 | 1.3 | 0.5 | 3.3 | 3.4 |
| nightstand | S09 | NIGHTSTAND_R | nightstand_14 | 2.28 | 0.7 | 0.3 | 0.0 | 7.9 | 0.5 | 4.1 | 4.3 |
| nightstand | S10 | NIGHTSTAND_L | nightstand_17 | 2.30 | 0.4 | 0.7 | 0.5 | 0.3 | -0.0 | 12.0 | 11.9 |
| nightstand | S10 | NIGHTSTAND_R | nightstand_16 | 3.96 | 1.4 | 0.3 | 11.5 | 3.1 | 0.2 | 7.3 | 7.3 |
| nightstand | S12 | NIGHTSTAND_R | nightstand_19 | 5.06 | 2.3 | 0.0 | 0.0 | 0.0 | 0.2 | 27.8 | 27.7 |
| toilet | S01 | TOILET_1 | toilet_1 | 7.21 | 25.9 | 1.5 | 1.4 | 0.9 | -0.9 | 14.5 | 13.9 |
| toilet | S03 | TOILET_1 | toilet_2 | 2.95 | 11.5 | 1.3 | 1.7 | 1.6 | 1.3 | 0.3 | 0.2 |
| toilet | S04 | TOILET_1 | toilet_3 | 3.92 | 23.1 | 0.1 | 0.6 | 2.1 | -2.4 | 0.1 | 0.1 |
| toilet | S07 | TOILET_1 | toilet_4 | 3.58 | 21.3 | -0.0 | 1.3 | 0.5 | -1.9 | 0.3 | 0.3 |
| toilet | S08 | TOILET_1 | toilet_5 | 3.81 | 20.7 | 0.5 | 1.3 | 0.6 | -0.6 | 0.2 | 0.2 |
| toilet | S09 | TOILET_1 | toilet_6 | 4.59 | 18.5 | 2.1 | 0.3 | 2.2 | 4.0 | 0.5 | 0.5 |
| toilet | S10 | TOILET_1 | toilet_7 | 2.92 | 13.1 | 2.0 | 1.7 | 1.0 | -0.3 | 0.1 | 0.1 |
| toilet | S11 | TOILET_1 | toilet_8 | 2.44 | 11.3 | 0.5 | 2.0 | 0.8 | -0.1 | 0.1 | 0.1 |
| toilet | S12 | TOILET_1 | toilet_9 | 1.34 | 5.8 | 0.0 | 1.1 | 1.4 | -0.3 | 0.1 | 0.1 |

#### Q2 [AFTER, IN-SAMPLE] signed error per DOF per instance: bias or spread (e = estimate - truth, published frame)

| instance | n | DOF | mean e^2/P_kk | median e^2/P_kk | largest visit share of sum | mean e cm | sd e cm | rms sigma cm | rms(e)/rms(sigma) | mean e / rms sigma (bias) | sd e / rms sigma (spread) | t of the mean | +/- |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NIGHTSTAND_L | 9 | cx | 2.39 | 0.28 | 0.47 | -1.5 | 6.3 | 4.7 | 1.32 | -0.33 | 1.36 | -0.7 | 3/6 |
| NIGHTSTAND_L | 9 | cy | 0.36 | 0.33 | 0.26 | 0.0 | 1.5 | 2.2 | 0.62 | 0.01 | 0.65 | 0.1 | 6/3 |
| NIGHTSTAND_L | 9 | H | 1.19 | 1.19 | 0.32 | 2.3 | 1.3 | 2.4 | 1.11 | 0.99 | 0.54 | 5.5 | 9/0 |
| NIGHTSTAND_L | 9 | w | 2.33 | 0.49 | 0.56 | -1.3 | 2.6 | 2.4 | 1.19 | -0.54 | 1.12 | -1.4 | 3/6 |
| NIGHTSTAND_L | 9 | h | 0.49 | 0.35 | 0.38 | -0.2 | 2.1 | 2.6 | 0.76 | -0.07 | 0.81 | -0.2 | 3/6 |
| NIGHTSTAND_R | 8 | cx | 1.10 | 1.15 | 0.26 | 1.4 | 5.8 | 5.0 | 1.12 | 0.27 | 1.16 | 0.7 | 6/2 |
| NIGHTSTAND_R | 8 | cy | 0.12 | 0.11 | 0.28 | -0.3 | 0.8 | 2.5 | 0.31 | -0.12 | 0.31 | -1.1 | 3/5 |
| NIGHTSTAND_R | 8 | H | 6.21 | 0.82 | 0.66 | 5.8 | 5.1 | 5.5 | 1.37 | 1.06 | 0.92 | 3.2 | 8/0 |
| NIGHTSTAND_R | 8 | w | 3.28 | 2.52 | 0.30 | -2.7 | 1.7 | 2.5 | 1.26 | -1.09 | 0.67 | -4.6 | 0/8 |
| NIGHTSTAND_R | 8 | h | 0.95 | 0.30 | 0.41 | 0.0 | 2.4 | 2.8 | 0.81 | 0.02 | 0.86 | 0.1 | 3/5 |
| BED_1 | 11 | cx | 1.13 | 0.45 | 0.28 | 0.7 | 3.2 | 3.6 | 0.87 | 0.18 | 0.89 | 0.7 | 6/5 |
| BED_1 | 11 | cy | 2.14 | 1.50 | 0.29 | 1.9 | 2.4 | 2.1 | 1.42 | 0.89 | 1.16 | 2.5 | 9/2 |
| BED_1 | 11 | H | 3.29 | 3.59 | 0.18 | -4.1 | 2.0 | 2.6 | 1.73 | -1.57 | 0.78 | -6.7 | 1/10 |
| BED_1 | 11 | w | 3.05 | 0.91 | 0.30 | -6.0 | 4.9 | 4.3 | 1.76 | -1.39 | 1.13 | -4.1 | 0/11 |
| BED_1 | 11 | h | 0.62 | 0.00 | 0.33 | 1.0 | 1.6 | 2.5 | 0.75 | 0.41 | 0.66 | 2.0 | 5/1 |
| TOILET_1 | 9 | cx | 14.25 | 12.41 | 0.18 | -8.5 | 2.6 | 2.3 | 3.83 | -3.68 | 1.12 | -9.9 | 0/9 |
| TOILET_1 | 9 | cy | 1.19 | 0.78 | 0.28 | 1.8 | 5.8 | 4.2 | 1.37 | 0.42 | 1.38 | 0.9 | 6/3 |
| TOILET_1 | 9 | H | 1.28 | 1.31 | 0.18 | -4.2 | 1.3 | 4.3 | 1.02 | -0.98 | 0.31 | -9.4 | 0/9 |
| TOILET_1 | 9 | w | 1.22 | 1.03 | 0.20 | -5.2 | 1.6 | 4.8 | 1.13 | -1.08 | 0.33 | -10.0 | 0/9 |
| TOILET_1 | 9 | h | 1.66 | 0.94 | 0.33 | -3.1 | 3.7 | 3.6 | 1.30 | -0.86 | 1.03 | -2.5 | 1/8 |

(units: cm; for cx, cy that is the published frame; H, w, h metres*100.)

##### [AFTER] cx, cy error in the object axes (along = local x along the wall, back = toward the wall behind it), cm

| instance | n | mean e_along | sd e_along | mean e_back | sd e_back | rms sigma_xy (isotropic mean) |
|---|---|---|---|---|---|---|
| BED_1 | 11 | 0.7 | 3.2 | 1.9 | 2.4 | 2.9 |
| NIGHTSTAND_L | 9 | -1.5 | 6.3 | -0.0 | 1.5 | 3.7 |
| NIGHTSTAND_R | 8 | 1.4 | 5.8 | -0.3 | 0.7 | 3.9 |
| TOILET_1 | 9 | 1.7 | 5.9 | 8.4 | 2.5 | 3.4 |

##### [AFTER] sizes: estimate against truth against the class prior (m)

| instance | n | H truth / est / prior | w truth / est / prior | h truth (interval) / est / prior |
|---|---|---|---|---|
| BED_1 | 11 | 0.720 / 0.679 / 0.65 | 1.766 / 1.706 / 1.75 | [2.090, 2.120] / 2.126 / 2.1 |
| NIGHTSTAND_L | 9 | 0.616 / 0.639 / 0.62 | 0.505 / 0.492 / 0.51 | [0.509, 0.509] / 0.507 / 0.51 |
| NIGHTSTAND_R | 8 | 0.616 / 0.674 / 0.62 | 0.505 / 0.477 / 0.51 | [0.509, 0.509] / 0.509 / 0.51 |
| TOILET_1 | 9 | 1.013 / 0.971 / - | 0.589 / 0.537 / - | [0.738, 0.738] / 0.707 / - |

#### Q3 [AFTER, IN-SAMPLE] counterfactual ceiling (arithmetic on the order-free terms, no engine change)

Each term a_k = e_k (P^-1 e)_k; "term -> 1" replaces a_k by 1 in every visit (what a calibrated model gives in expectation), the NEES/DOF is (sum a - sum replaced + #replaced)/6, averaged over visits. Greedy order = largest class-mean excess first.

| class | n | band | counterfactual | mean NEES/DOF | vs band |
|---|---|---|---|---|---|
| nightstand | 17 | [0.745, 1.293] | as measured | 2.417 | above |
| nightstand | 17 | [0.745, 1.293] | yaw -> 1 | 1.677 | above |
| nightstand | 17 | [0.745, 1.293] | yaw + cx -> 1 | 1.537 | above |
| nightstand | 17 | [0.745, 1.293] | yaw + cy -> 1 | 1.812 | above |
| nightstand | 17 | [0.745, 1.293] | yaw + H -> 1 | 1.252 | IN BAND |
| nightstand | 17 | [0.745, 1.293] | yaw + w -> 1 | 1.375 | above |
| nightstand | 17 | [0.745, 1.293] | yaw + h -> 1 | 1.730 | above |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw -> 1 | 1.677 | above |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw+H -> 1 | 1.252 | IN BAND |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw+H+w -> 1 | 0.951 | IN BAND |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw+H+w+cx -> 1 | 0.812 | IN BAND |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw+H+w+cx+h -> 1 | 0.865 | IN BAND |
| nightstand | 17 | [0.745, 1.293] | cumulative greedy: yaw+H+w+cx+h+cy -> 1 | 1.000 | IN BAND |
| bed | 11 | [0.688, 1.369] | as measured | 2.456 | above |
| bed | 11 | [0.688, 1.369] | yaw -> 1 | 1.875 | above |
| bed | 11 | [0.688, 1.369] | yaw + cx -> 1 | 1.859 | above |
| bed | 11 | [0.688, 1.369] | yaw + cy -> 1 | 1.673 | above |
| bed | 11 | [0.688, 1.369] | yaw + H -> 1 | 1.492 | above |
| bed | 11 | [0.688, 1.369] | yaw + w -> 1 | 1.534 | above |
| bed | 11 | [0.688, 1.369] | yaw + h -> 1 | 1.941 | above |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw -> 1 | 1.875 | above |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw+H -> 1 | 1.492 | above |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw+H+w -> 1 | 1.151 | IN BAND |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw+H+w+cy -> 1 | 0.949 | IN BAND |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw+H+w+cy+cx -> 1 | 0.933 | IN BAND |
| bed | 11 | [0.688, 1.369] | cumulative greedy: yaw+H+w+cy+cx+h -> 1 | 1.000 | IN BAND |
| toilet | 9 | [0.659, 1.411] | as measured | 3.640 | above |
| toilet | 9 | [0.659, 1.411] | yaw -> 1 | 3.509 | above |
| toilet | 9 | [0.659, 1.411] | yaw + cx -> 1 | 0.873 | IN BAND |
| toilet | 9 | [0.659, 1.411] | yaw + cy -> 1 | 3.529 | above |
| toilet | 9 | [0.659, 1.411] | yaw + H -> 1 | 3.463 | above |
| toilet | 9 | [0.659, 1.411] | yaw + w -> 1 | 3.468 | above |
| toilet | 9 | [0.659, 1.411] | yaw + h -> 1 | 3.701 | above |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx -> 1 | 1.005 | IN BAND |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx+yaw -> 1 | 0.873 | IN BAND |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx+yaw+H -> 1 | 0.828 | IN BAND |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx+yaw+H+w -> 1 | 0.787 | IN BAND |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx+yaw+H+w+cy -> 1 | 0.807 | IN BAND |
| toilet | 9 | [0.659, 1.411] | cumulative greedy: cx+yaw+H+w+cy+h -> 1 | 1.000 | IN BAND |

Same with the Cholesky terms, yaw LAST (yaw conditional on the other five replaced by 1; the others as measured):

| class | n | band | as measured | yaw|rest -> 1 | the five non-yaw terms alone /6 (yaw dropped) |
|---|---|---|---|---|---|
| nightstand | 17 | [0.745, 1.293] | 2.417 | 1.676 | 1.510 |
| bed | 11 | [0.688, 1.369] | 2.456 | 1.880 | 1.714 |
| toilet | 9 | [0.659, 1.411] | 3.640 | 3.525 | 3.358 |

#### Q3b [AFTER, IN-SAMPLE] bias removed: full-P NEES/DOF with e_k replaced by e_k minus the instance mean of e_k, for the named DOF

This is what the SAME scatter would score if the repeated per-instance offset were zero (an in-sample ceiling, not a fix). Removing a mean of n visits shrinks the scatter by (n-1)/n by itself, so the number is slightly optimistic (n 8 to 11: 9 to 12 percent on those terms).

| class | n | band | as measured | bias removed: H, w | bias removed: H | bias removed: w | bias removed: cx, cy | bias removed: H, w, cx, cy, h | bias removed (H, w, cx, cy, h) AND yaw term -> 1 | bias removed (H, w) AND yaw term -> 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| nightstand | 17 | [0.745, 1.293] | 2.417 | 1.754 | 2.038 | 2.134 | 2.357 | 1.690 | 0.952 | 1.014 |
| bed | 11 | [0.688, 1.369] | 2.456 | 1.682 | 2.002 | 2.136 | 2.248 | 1.448 | 0.862 | 1.099 |
| toilet | 9 | [0.659, 1.411] | 3.640 | 3.255 | 3.450 | 3.445 | 1.451 | 0.873 | 0.751 | 3.124 |

#### yaw scale [AFTER, IN-SAMPLE]: rms e_yaw against rms sigma_yaw, and the marginal z^2 if YC1's measured wall-direction rms were added to sigma_yaw in quadrature

YC1 (2026-11-27, 37 visits): the staged wall edge's direction error has rms 0.74 deg in room_3 (nightstand, bed) and 1.00 deg in room_2 (toilet); those two numbers are taken from that file, not fitted here. Marginal arithmetic only (the cross terms of P are ignored).

| class | n | rms e_yaw deg | rms sigma_yaw deg | mean e_yaw deg | mean e^2/P_yaw | median e^2/P_yaw | wall rms deg (YC1) | mean e^2/(P_yaw + wall^2) |
|---|---|---|---|---|---|---|---|---|
| nightstand | 17 | 0.78 | 0.64 | -0.42 | 5.43 | 3.74 | 0.74 | 0.81 |
| bed | 11 | 0.76 | 0.33 | -0.59 | 4.51 | 4.68 | 0.74 | 0.81 |
| toilet | 9 | 0.75 | 0.55 | -0.25 | 1.71 | 0.18 | 1.00 | 0.42 |
