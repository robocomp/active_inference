# Several viewpoints, good and bad masks — result (2026-12-21)

Spec and rules: `docs/superpowers/specs/2026-12-21-multiview-mask-experiment-design.md`. One full run, 2460 of 2460 jobs, no failures, no engine change.
Raw output and full table: `/home/pbustos/replay_tapes/multiview_run1/` (`score.txt`). Cells below: nearer than the prior /20, truth inside 2 sd /20, mean error in cm;
good = ≥ 16 and ≥ 17 (`*`).

## Verdicts by the fixed rules
1. **Perfect masks do not make the engine good → H-lik.** V5, perfect masks: good only for the sofa against a wall.

| engine, V5, perfect masks | w | d | centre |
|---|---|---|---|
| sofa, wall | 17,18, 6.4* | 18,20, 2.5* | 17,19, 2.4* |
| sofa, free | 19,20, 6.0* | 7,11, 18.0 | 19,7, 14.0 |
| solid box, wall | 15,3, 15.3 | 13,5, 4.0 | 13,16, 8.3 |
| solid box, free | 13,3, 22.3 | 20,20, 0.8* | 10,11, 12.9 |

2. **Masks matter too, when the fault is large.** Sofa against a wall: still good with boundary errors of 4 and 8 px and a constant +8 px; no longer good (all of w, d, centre)
   with 16 px, one part missing, or a 25 % or 50 % cut.
3. **More views do not help the engine's width.** V5 beats V1 in 7, 1, 0, 0 of 20 (perfect masks; sofa free, sofa wall, solid free, solid wall). The width error grows, e.g. solid wall 0.4 → 15.3 cm.
   Depth and centre do improve in some set-ups (solid free d 19/20, sofa wall c 18/20).
4. **A bad last look:** live engine, all moves ≤ 1 sd in 12/20 (sofa free, largest move 0.76 m), 20/20 (sofa wall), 10/20 and 11/20 (solid; largest 0.56 m).
5. **Per-look box: FAIL by the rule** (it had to be good on V3, V5 and V8). V5: every cell good, perfect masks and 8 px, both shapes, both places. V3: depth not good anywhere (2.5–5.4 cm error);
   V3 centre fails in most set-ups; V8: depth of the sofa with perfect masks too confident (14/20 inside, 1.5 cm error).
   Consequence written beforehand: hand-made measurements stop, a pretrained 3D model is the next option.

| V5, 8 px boundary error, mean error cm (w / d / centre) | engine | per-look box |
|---|---|---|
| sofa free | 6.5 / 19.9 / 12.1 | 1.1 / 1.0 / 0.9 |
| sofa wall | 5.7 / 2.6 / 2.0 | 1.4 / 0.9 / 0.9 |
| solid free | 14.3 / 1.9 / 9.0 | 1.1 / 1.3 / 0.9 |
| solid wall | 25.4 / 4.5 / 14.0 | 1.5 / 1.0 / 0.7 |

## Reading
- Same frames, same masks: one box per look, combined with the prior, is several times more accurate than the raw-point likelihood, and on a bad last look it never moves more than 9 cm.
- The box was GIVEN the back side and the room axis; the engine had to find them. Standing free, the engine has 11–14 of 20 sofas facing backwards (exactly 180°) in every view set,
  and those are the ones 23–29 cm too shallow. Against a wall none is turned. So part of the free-standing gap is orientation. The wall set-ups do not have this difference, and the solid-box gap is there too.
- The side table was measured with this same generator and 8 px errors, so the box is at home here. With one part missing it breaks on the full circle (w 10.5 cm, 8/20 inside).
- The reference fit fails as soon as the mask bleeds (floor and wall points get in), so "the information is not in the mask" cannot be read from it for those faults. It is clean for cuts and missing parts.
- Seen only after the run: from ±45° the far side is hardly visible, so demanding good depth on V3 asked for something the view does not contain, as the spec itself says for V1. The verdict stays FAIL; the rule was fixed.

## Not covered
Real YOLOE errors, real images, association, moving views, other classes.
