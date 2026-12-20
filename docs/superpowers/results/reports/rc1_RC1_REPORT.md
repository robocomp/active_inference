# RC1 — "chairs calibrated cold, over-confident warm": diagnosis

Branch fix/rc1-recall-sigma (worktree rc1), based on 8d129e03. Nothing was run live.

## Verdict

**This is a grading artefact, not a model defect.** tour9w_p2's chair NEES of 4.60 contains **no pass-2 belief**. Every one
of its 8 chair samples is a keyframe cut in PASS 1 (t = 655 to 1135 s; pass 2 runs from 1225 s). The grader paired each one
with the wrong sigma and mapped it through the pass-2 room fits. When each keyframe is graded with its own stored variances,
the same 16 axes give **1.78** ([0.43, 1.80]), which is pass 1's number again. No chair keyframe was cut in pass 2 at all, so
**the warm-pass position calibration is unmeasured** rather than over-confident. No model change was made, and no
red-first test was written, because the model has no recall-prior path to test (see H1).

## How the 4.60 arises (reproduced exactly: 4.598 over 16 axes)

`calib_report.py` took sigma from "the ltom_agent.log `RT-cov` line nearest in time to the keyframe". Those lines are ltom's,
not the agent's. They print a keyframe's own variances when ltom publishes a memory node or a recall. In pass 1 each line is
printed when its keyframe is cut (gap 0 s). In pass 2 ltom reloads at 1225 s and prints one line per uid, with the newest
keyframe's sigma. Every inherited keyframe was then paired with that line (median gap 487 s):

- chair_320, keyframe at 655 s (err 37 cm): its own sigma is 11 cm (NEES 11.2). Paired with the newest keyframe's 7.5/4.5 cm,
  the NEES is **43.1**.
- chair_320, keyframe at 1135 s: this is chair_326's birth keyframe (sigma 30 cm, NEES 0.56). ltom's identity link merged it into
  chair_320's entry, and it was graded at 7.5/4.5 cm, giving **13.7**.
- chair_325 (room_3): the same pass-1 keyframe goes 2.68 to 5.04, because the pass-2 room_3 own-frame fit differs from pass 1's by
  16 mrad of yaw and (1.3, 3.2) cm. This is the grader re-projecting a pass-1 frame position through a pass-2 frame fit.

Without the two chair_320 re-pairings the other 12 axes average 1.39.

tour8mw_p2 (6.75) has the same structure: 4 of its 7 chair samples are inherited. It has three genuine pass-2 keyframes
(6 axes, n < 10). One is chair_323, 1 s after its RESURRECT birth: sigma 3.7 cm, error 31 cm. That run has no own-frame
columns, and its room_1 est-frame fit residual is 16 cm median (max 60 cm), so that sample cannot separate belief error from
grading-frame error. tour5w_p2 (104) is older code with the same grader and the same pairing.

## Hypotheses

**H1. Recalled covariance entered as a prior without diffusion: FALSE. It never enters the belief.** At a birth,
`decide_births` → `rc::choose_recall` (common/recall_match/recall_match.h) uses the candidate's cov only in the identity MAP:
N(x; mu, cov + R) with R = DetectionNoiseM² = 0.20², mixed with pi_move = 0.5 uniform. The decision returns
`Resurrect{n, uid}`, which carries no state and no covariance. `create_instance_from_detection` writes the DETECTION centroid,
and the fitter seeds the belief from that RT pose with the birth covariance. `birth_from_posterior` /
`set_first_update_done(true)` exist only for tests and have no production caller.

The logs agree: pass-2 resurrections start where cold births start. chair_321 goes 33 → 30 → 11.7 → 8.1 → 6.2 cm (its stored
sigma was 30). chair_325 starts at 14.6 cm (stored 3.3/6.4). Pass 1 births start at 7 to 38 cm. Settled sigma (more than 5 s after
birth) has a median over lives of about 3.6 cm in pass 1 and about 2.6 cm in pass 2. Pass 2 has more frames per life, and there
is no recall signature in it.

Side fact: the stored "belief" is not the posterior at death either. It is ltom's newest keyframe, a snapshot cut when a sighting
leaves the previous keyframe's chi2 ball. That is often seconds after birth (chair_321's only keyframe has sigma 30 cm).

**H2. Pass-2 frame reused as pass-1 frame: TRUE IN THE GRADER, NEGLIGIBLE IN THE MODEL.** The own-frame fits differ between
passes as follows:
- room_1: 3.1 mrad, about 1 cm
- room_2: 2.6 mrad, about 1 cm
- room_3: 16 mrad plus (1.3, 3.2) cm, about 5 cm at the chair

The model uses a stored room-frame mean in a new frame only in the identity decision. There a registration variance of at most
0.05² is 6% of R = 0.20², and every tour9w chair resurrection won with p of 0.90 or more (except chair_321, which has a
sigma-30 candidate, at 0.55). Adding a registration term would need a source for its covariance (the room frame's own
uncertainty is not published per room), and the logs show no failure it would fix. I did not add it.

**H3. Recall prior entered more than once: FALSE.** It is entered zero times. A resurrected newborn has
`first_update_done == false`, so it takes the class prior exactly once (CF1 `enters_class_prior`), like a cold birth.

## What changed (committed)

`room_concept/estimation_scripts/scripts/calib_report.py` (grader only):
- sigma is now the keyframe's own `vx, vy`, which the repertory stores on every keyframe;
- only keyframes cut in this pass are graded (t ≥ the run's first ltom log line); the inherited ones are counted and listed as not graded;
- `CALIB_GT` and `CALIB_OUT` env overrides were added (from main's untracked copy), so it can be checked without overwriting run dirs.

Regraded into the scratchpad (the run dirs were not touched):
- tour9_p1: chair 1.81, inside [0.40, 1.87].
- tour9w_p2: "2 keyframes cut in this pass, 14 inherited NOT graded", no chair sample.
- tour8mw_p2: 3 pass-2 chair keyframes, n < 10.

No C++ changed, so the countable and ltom suites were not rerun. The base is unchanged for them.

## Recommendation (not done)

Warm-pass calibration needs samples from the live belief, not from ltom keyframes. The chair agent already prints the live sigma
(`[chair_N] RT-cov σ` in chair_concept.log) but not the position. Log (t, name, x, y, sx, sy) per publish, or add position and
covariance columns to fe_census.csv, and grade the settled belief per life. That would also test something these logs cannot.
Settled live sigma is about 2 to 4 cm, while the keyframe errors run 5 to 23 cm (that error includes 1.5 to 3 cm of fit residual).
If that gap is real, it exists in cold passes too, and it is a separate question from warm start.
