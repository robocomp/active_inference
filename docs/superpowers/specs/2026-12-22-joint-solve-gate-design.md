# Joint solve from birth: does the existing energy hold the object when the recursion is removed? (design)

Owner, 2026-12-22: "yes, write the design for the two-day check and run it" — the gate of Fable's decision memo
(`results/2026-12-22-fable-decision-memo.md`). Rules fixed here, before any solve from birth is run.

## Question
The truth-stationary follow-up (F1) found the joint minimum of the engine's own energy, over all looks at once with the shared latents
free, within 0.5 cm of the truth (synthetic) and 1.0 cm width / 3.5 cm depth (Webots), while the per-frame engine started at the truth
ends 6–11 cm away. F1 searched only FROM THE TRUTH. The gate asks whether that minimum is reached from what the engine actually has, and
whether its curvature gives an honest σ. Pass → design a keyframe smoother on this energy (option 1). Fail → size stays at the class
prior, the engine keeps centre, yaw, front and existence (option 3). No second variant either way.

## Data (the dumps of the truth-stationary test, unchanged)
- Synthetic, exact model, 5 looks: 20 wall + 20 free, camera + LiDAR (`dumps_syn/*_live.bin`). Deciding.
- Webots, TRUE part proportions, 8 sofa + 8 armchair scenes, camera + LiDAR, TRUE and YOLOE masks (`dumps_webots/*_live.bin`). Deciding.
- The `_cam` (camera-only) dumps of both: reported, not deciding.

## The solve (replay tool, `--joint-solve`; no engine change)
- Energy: J of F1 exactly — Σ_f E_f(θ + s_cam + b_cam^v, θ + s_L + b_L^v, θ) + the latents' priors (s: Δ²/12; b per view: the view's first
  frame's sig2), camera + LiDAR terms only (wall, room axis, outline removed, as in F1), every 12th update frame, final-belief parameters.
- Start: the engine's state after its FIRST update (the harness's "birth": first mask's centroid, prior size, the first frame's yaw),
  all latents 0. Two runs: that yaw and yaw + π (the two fronts). The one with the lower J at its minimum is the answer — a comparison of
  the two hypotheses' fits under the same model, no threshold. No truth is used anywhere in the solve.
- Solver: F1's Levenberg–Marquardt (gradient = central differences of each frame's energy per channel, the channels' GN information as the
  metric, energy acceptance), the iteration cap raised from 60 to 200 (the start is far; the cap is reported when hit).
- σ: Laplace — the full Hessian of J at the minimum by central differences of that gradient (steps 1 mm / 1 mrad), inverted; θ's block.
  A Hessian that is not positive definite gives no σ: the case counts as a miss for R3/R4 (reported). The GN-metric σ is logged beside it.
- Looks: a look boundary is a change of the frame's believed camera position (constant within a look, the robot stands still); the count
  must equal the scene's detected looks (a check that does not look at any error). Webots: solved twice, on the good looks and on all
  looks (good + bad), for R4.
- Logged: ms per energy evaluation and per solve (run-time for the port).

## Rules (fixed now; Fable's, all already in use)
- **Synthetic:** |error| ≤ 2 cm on cx, cy, H, w, h and ≤ 2° on yaw (front counted: yaw mod 2π) in ≥ 19 of 20, for wall and for free.
- **Webots, TRUE masks** (scored as `tools/webots_masks/score.py`: w, d along the true axes, centre distance, its sd along the error):
  R2 mean (error / prior sd)² over w, d < 1 for sofa AND armchair; R3 truth within 2 sd in ≥ 14 of 16 for each of w, d, centre;
  R4 w, d, cx, cy move ≤ 1 sd (good-look σ) when the bad look is added, in ≥ 14 of 16.
- **Gate passes** = synthetic AND Webots-TRUE pass. YOLOE is scored the same way and read as: TRUE passes, YOLOE fails ⇒ the smoother is
  right and the live masks are the next limit (retina top-3, mask quality); both pass ⇒ go.
- What would change the reading (Fable): fails on R3 only (box right, σ wrong) ⇒ the per-ray LiDAR count over-states information and
  Boxer's measured covariance becomes the better buy; fails from birth but the same solve passes from the truth (F1) ⇒ the model needs an
  initialiser (a per-look box as the starting point).

## Diagnostic arms (which per-frame fault the smoother removes; replay-only switch, default off)
The per-frame engine replayed from the truth (`--rebirth`, as in the truth-stationary test), on the 40 synthetic and 32 Webots live dumps:
- (c) as is (the existing start-at-truth replays);
- (a) the camera channel's w, h rows and columns removed from its information and gradient (`--diag-cam 1`): width error < 2 cm
  confirms cause 1 (the camera's inward size goes into θ), still ≈ 6 cm kills it;
- (b) the camera channel's gradient replaced by the central-difference gradient of its own energy (`--diag-cam 2`): the box stays at the
  truth ⇒ cause 2 (the GN stop point) confirmed.
Switch: `SolverConfig::diag_cam` / `CountableBeliefParams::diag_cam`, set only by the replay tool; 0 changes nothing (bit-exact).
Arms are reported, they do not enter the gate.

## Limits
Every 12th frame and final-belief parameters (as F1). Wall terms removed: wall scenes are solved without the wall prior that the live
engine has (it can only help). Exact part proportions in Webots: an upper bound; the port must be shown on an unused object with the card's.
One run, one scoring. Coding errors may be fixed only if found by a check that does not look at errors against the truth.

## Amendment 2026-12-22 (owner, before any scored solve) — the single frontal look, report-only
Owner: precision is needed on demand (when the robot will interact); an attended object gets an orient-and-approach look that gives
optimal evidence, while other views count mostly for existence. Added: the same solve on look 0 alone (Webots: frontal, 2.4 m or the
first free distance; synthetic: the first of the 5 looks), tagged `front`, scored with the same errors and σ beside the all-looks solve.
Report-only: it does not enter the gate. Reading: front-only errors near the all-looks ones ⇒ one good approach look carries the
geometry, and "approach and look" is the strategy for precision on demand.

## Amendment 2026-12-22 — how the Laplace Hessian is computed (numerical, found on the development scene, no error against the truth read)
On `sofa_dev1` (development, never scored) the Hessian built by differencing the central-difference GRADIENT was indefinite in all 6
solves (eigenvalues to −7·10³ in directions where θ moves and the latents move back, whose true curvature is only the prior's ~10³):
the gradient's rounding noise, differenced again. A step scan along θ showed J's curvature positive and flat (10⁵–10⁶) from h = 1e-4 to
1e-2 and the exit gradient (≈ 20) equal to a displacement of micrometres: the solve had converged. Changed (no model change): each frame's
energy is a sum of the camera term at its state, the LiDAR term at its state and the θ-only term at θ (persistent_data_energy), so its
Hessian in (c, l, θ) is three 6×6 blocks with zero cross blocks (checked numerically: max |cross| 0 against max |diag| 6·10⁵); each block
by second differences of the energy at h = 3 mm / 3 mrad, inside the flat range. Result on the development scene: positive definite, θ's
σ equal to the old reference's where that one was defined (3.36/3.35 cm, 8.40/8.40 cm, ...). The non-PD rule stays as written.
Run time measured there: ≈ 40 min per Webots dump (2.4–3.4 ms per energy evaluation).
