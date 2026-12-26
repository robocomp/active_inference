# Offline test of two ready-made 3D box detectors (Boxer, CuTR) — written before any scored view was run

Approved by the owner 2026-12-21 ("yes, write the test and download Boxer and CuTR"). No agent or engine code changes.

## Question
Could one network box per look replace the mask update of a countable object's GEOMETRY (masks keep identity and existence)?
That needs: size better than what the class prior already says, a centre better than the visible points alone give, and an
uncertainty that grows when the look is bad.

## Data (already recorded 2026-12-20, no new simulation)
`/tmp/sam3d/frames`, copied to `/home/pbustos/replay_tapes/box_detectors/`: Webots ZED RGB + noise-free depth, 1280×720,
f = 448.1 px, robot teleported, true pose, true mesh, true visible mask.
- sofa 5 views, armchair 5, chair on open floor 6, chair in clutter 3.
- DEVELOPMENT view (conventions may be debugged on it, never scored): `chair/v_d1.2_a+60`. Scored: 18 views.
- `sofa/v_d1.8_a-60` is cut by the image border by itself: it counts as a CUT view, not an uncut one. Uncut: 17 views.
- Truth boxes (mesh extents): sofa 1.80×1.00×0.805, armchair 1.10×1.00×0.805, chair 0.50×0.534×0.999 (w×d×H); front = +x.

## Conditions
1. FULL: whole frame, stretched to 960×960 (Boxer's own loader does this), 2D box = tight box of the true visible mask,
   depth points from Boxer's own sampler. Checkpoint: the README default `boxernet_hw960in2x6d768-c88128f8`, bfloat16.
2. TWIN / CUT: 720×720 windows of the same frame, an exact pinhole with a shifted centre. TWIN: object whole, centred as far as
   the frame allows. CUT: the window border removes 25 % or 50 % of the mask's width, from the left or the right. Only windows that
   lie inside the frame. Same scale and same stretch, so TWIN and CUT differ only in the cut.
3. JITTER (reported only): FULL with the 2D box edges moved by N(0, 5 % of the box size), 10 draws.
4. CuTR RGB-D (reported only, comparison): 960×720 window around the object, image 1024×768, depth 256×192; its detection of
   the object = the one with the largest overlap (projected 2D box vs true 2D box) with score ≥ 0.25 and overlap ≥ 0.5, else a miss.
5. BASELINE (no network): smallest-area upright rectangle around the masked depth points (1–99 % per axis), top = 99 % height.

## Matching
Both networks treat quarter turns as equal: yaw error is the smallest angle modulo 90°; the box axis nearest the true width axis
gives the width.

## Rules, fixed now
Prior sd is what the belief would hold without the measurement; a measurement worse than it adds nothing.
- **A, size:** per object, mean over uncut FULL views and over {w, d} of (error / prior sd)² < 1. Needed for ALL three objects
  (chair views pooled). Prior sd (w, d): sofa 0.35, 0.08; chair 0.0926, 0.0926 (cards); armchair 0.12, 0.08 (no card exists: a guess
  from general knowledge written here before the run, mean 0.85×0.88). Also reported: the error of the prior MEAN on each.
- **B, centre:** over uncut FULL views, mean of (Boxer centre error − BASELINE centre error) below 0, with the 90 % bootstrap interval
  over views excluding 0. Centre error = horizontal distance.
- **C, uncertainty:** (i) predicted log-variance higher in CUT than in its TWIN, sign test over views (one vote per view = the mean
  over its cuts), one-sided p < 0.05; (ii) over all FULL, TWIN and CUT results, Spearman correlation between predicted sigma and
  mean corner error > 0 with the 90 % bootstrap interval (resampling views) excluding 0.
  Also reported: error by cut fraction, ratio of corner error to sigma.
- Reading: A+B+C → candidate, next step is a design for replacing the mask geometry. A+B without C → the box is usable but needs
  our own view-dependent uncertainty. A or B failed → not a candidate as it is; no variants, thresholds or retuning on these views.
- Time per frame and GPU memory reported (the live constraint: it shares 16 GB with retina).

## Part 2: inside the box (front and seat height)
Points = depth pixels of the true mask, taken into the box frame. For each of the 4 quarter turns, and seat height fraction s on a grid,
place the card's parts (sofa card for the armchair) scaled to the box; energy = mean over points of min(r², τ²)/2σ² + (s − s̄)²/2sd²·(1/N_eff)
with r = distance to the surface of the union of parts, σ = 0.05 m (the cards' SigmaObs), τ = 3σ, N_eff = 100 fixed (one look is
about that many independent points; a stated guess). Lowest energy wins. s̄±sd: sofa/armchair 0.571±0.034, chair 0.588±0.0507.
Run on uncut views with (a) the true box, (b) Boxer's box. Reported: how often the front is right, seat-height error;
useful if (seat error / (sd·H))² averages < 1 and the front is right in more views than not, by sign test against chance ½ (p < 0.05).
Truth: seat 0.45, 0.45, 0.50 m; front +x.

## Limits known beforehand
Noise-free depth and true 2D boxes favour the networks; rendered images are unlike their training photographs and count against them.
3 objects, 18 views of one flat: a failure is informative, a pass only earns the next test (real ZED frames, YOLOE boxes).
