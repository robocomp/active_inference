# Several viewpoints, good and bad masks: which one limits the posterior? (design, approved by the owner 2026-12-21)

**Owner's hypothesis (H-mask):** the masks are the limiting cause. **Rival (H-lik):** the engine's likelihood gives a bad posterior even with perfect masks.
**Owner's second question:** does walking round the object fix it? Synthetic first, then Webots. 

## 1. What we know
- For H-mask: `sofa_11` and `sofa_17` are masks cut by the image border; they are wrong by 0.6-1.4 m in every engine variant and carry most of the mean error.
- Against H-mask as the only cause: `sofa_12`, parked in front, true depth 1.00 m: the mask's points reach 0.92, the engine returned 0.64 (corrected 12-21, see the sofa-truth erratum).
- Six tours of six other classes, many viewpoints (Fable, 12-21): size from data beats the prior in 25 of 122 numbers, mean width too small in all six classes. Eroded masks and a trimmed statistic would both do that.
- Never measured: the engine with PERFECT masks; the same object from several sides with the number of frames held equal; YOLOE's sofa mask against a true mask.

## 2. Idea
A synthetic world gives the true mask. Run the real engine on the same sofas, changing one thing at a time: the number of viewpoints, and the mask's quality.
Beside it, a simple reference fit reads the same masks, so that "the mask does not hold the answer" and "the engine does not extract it" are told apart.

## 3. Setup
**Truth.** 20 sofas, w, d, H drawn from the class prior (w 1.95 ± 0.35, d 0.92 ± 0.08, H 0.85 ± 0.07; draws below 0.5 m redrawn), random yaw on a room axis. The same 20 in every condition (paired).
The prior is then a fair opponent: its typical error is its own sd. Shapes: solid box; sofa (seat, back, arms from `2026-12-20-sofa-part-dims.md`).
**Placement.** Against a wall (5 cm; only the front half circle can be reached) and free-standing.
**Viewpoints,** all with 240 frames in total, robot stopped at each, 2.4 m from the centre:

| name | looks |
|---|---|
| V1 | front only, 240 frames: the control. More frames are not more views |
| V3 | front, 45° left, 45° right, 80 each |
| V5 | adds both ends (80° off the front), 48 each |
| V8 | full circle, 30 each; free-standing only |

**Sensors.** ZED model of `tests/test_scene.h` with the live focal length, stride and range noise; Helios rings and noise from the sensor file, labelled by the same mask as live.
Robot pose error 1 cm / 0.5°, constant within a look, new at each look (assumed, stated). No ego-motion, no neighbours, association given: these are other problems.

**Mask quality.** Each fault is swept, not assumed, because YOLOE's sofa error has not been measured. A fault is constant within a look (measured frame correlation is 0.6-0.9).

| name | fault | levels |
|---|---|---|
| M0 | none: exactly the object's pixels, whole object in the image | - |
| MC | cut by the image border, side random per look | 75 %, 50 % of the width visible |
| MB | boundary shifted in or out, one draw per look | sd 4, 8, 16 px (nightstand measured 8.6) |
| MO | always bleeds outward, the SAME in every look | +8, +16 px |
| MP | a part missing (one arm, or the back), random per look | one part |

MB against MO is the point of several views: independent errors average out, a repeated bias does not.

## 4. What is compared
1. **Prior alone.** For the centre: the birth estimate from the first look.
2. **Engine as it runs live** (camera + LiDAR), with the corrected sofa card. Frames go through the agent's own staging, birth and `CountableBelief::update`, not a copy.
3. **Engine, camera only** (the LiDAR rays are labelled by the mask too; this shows which channel carries the fault).
4. **Reference:** the mask's depth points of all looks put together, floor and wall points left in, smallest rectangle on the room axes. It says what the masks contain. No tuning.

5. **Per-look box** (added after Fable's 12-21 report, which proposes it to REPLACE the raw-data likelihood). From one look's labelled points: the position of each of the four sides
   on the room axes. A side where the mask touches the image border, or where a nearer surface hides the edge, gives nothing. Each side's bias and variance come from a table by viewing angle
   (facing, lateral, far), measured beforehand on 40 OTHER synthetic sofas with boundary error MB 8 px, then frozen. The four sides are linear in (cx, cy, w, d), so the looks are combined with
   the class prior by an ordinary Kalman filter, one measurement per look. No threshold, no fitted bound, no training.
   Row 4 asks whether the answer is in the mask; row 5 whether this simple replacement gets it out with an honest uncertainty.

## 5. Rules, fixed now
**Good posterior**, per condition over the 20 sofas, for each of w, d and centre: (a) nearer the truth than the prior in ≥ 16 of 20 (chance: p < 0.01);
(b) truth within 2 sd in ≥ 17 of 20 (an honest estimator misses this 2 % of the time). Both needed: today's gate had only (b), and a useless estimate passed it.
**More views help:** the V5 error is below V1's in ≥ 16 of 20.
**Not destroyed by a bad look:** four whole looks, then one 50 % cut look: no size or centre moves more than 1 sd (the sofa failure seen live).

| perfect masks, V5 / V8 | degraded masks | reference on degraded masks | conclusion |
|---|---|---|---|
| engine bad | - | - | H-lik: the masks are not the (only) limit; the likelihood fails on ideal data |
| good | good | - | neither, at that level: look at real mask errors (Webots) and association |
| good | bad | bad | H-mask: the information is not in the mask; better masks or a learned measurement |
| good | bad | good | the engine misreads masks that hold the answer |

**For the per-look box** the same good-posterior rule, on V3, V5 and V8, with M0 and with MB 8 px. Pass: it becomes the candidate for Webots. Fail: hand-made measurements stop, and a
pretrained 3D model is the next option (Fable's fallback). One attempt, no variants. The other mask faults are reported, to show where it breaks.

Per axis: from the front only, the depth of a sofa is barely seen; V1 failing on depth is expected and is not a failure of the engine.

## 6. Checks before the run (no look at the results)
- The reference on M0 / V8 / solid box returns the truth to within the range noise. If not, the generator is wrong.
- The rendered mask at the truth agrees pixel by pixel with the agent's own projection.
- The harness fed one recorded tape's frames gives the replay tool's answer bit for bit: it is the real engine.
- Coding errors may be fixed only if one of these checks exposes them. One full run. No engine change, no parameter change, whatever it shows.

## 7. Stage 2, Webots (its own approval, after stage 1)
The robot drives the V5 arc round the real sofa model. The SAME frames are processed twice: YOLOE's mask, and the true mask (from the simulator, or from the known geometry and the depth image).
That is the direct test of H-mask, and it places YOLOE on the curves of stage 1.

## 8. Approaches considered
- **Synthetic, real engine, perfect against degraded masks (chosen).** The only one that separates the two hypotheses.
- Webots straight away: more realistic, but every fault is present at once.
- Extend today's Python test to several looks: quick, but it tests a likelihood the robot does not run.

## 9. What it cannot tell
Real YOLOE errors (stage 2), soft or rounded shapes, moving views, association between objects, the real robot.

## 10. Expected (mine, before any run)
The per-look box passes on M0 and MB 8 px (about two in three). Engine, perfect masks, V5: width good, centre good, depth wrong or overconfident because of the trimmed edge (`sofa_12`), so H-lik in part. MB averages out over views; MO and MC do not. The bad last look moves the engine by more than 1 sd.

## 11. Details fixed while building, before the run (2026-12-21; no result of the 20 sofas seen)
- **"It is the real engine" check, reworded:** the harness's own tape, replayed by the `replay` tool, gives the same states (`dth_live` 0). A recorded tape cannot be fed in: it holds staged frames, not camera images. One check scene (sofa 2000, not one of the 20).
- ZED depth is noise-free, as in Webots. LiDAR 2 cm. Room 8 x 8 m. The camera steps back from 2.4 m when the object would not fit in the image with 18 px to spare.
- The solid-box truth is fitted with the same card WITHOUT its parts, so each shape has a matching model.
- Between looks the robot drives round the object at 0.5 m/s without masks. Look order for V5: 0, +45, +80, -45, -80 degrees.
- "Birth estimate" for the centre = the engine's state after its first frame. Centre "within 2 sd" = the 95.45 % ellipse. w and d are taken as the engine reports them; a sofa turned by a quarter counts as wrong.
- **Per-look box:** points a known floor or wall explains (3 sd of the pose noise) are left out; a side is the extreme of the rest. Kinds by the angle between the side's outward normal and the camera: facing < 60, lateral 60-120, far > 120 degrees.
  A side is dropped when its extreme point lies on the image border, or when the card's mean solid, seen from there, hides that side. **Which side is the back, and the room axis, are GIVEN to the box** (the engine has to find them): an advantage to remember.
- The side table (40 other sofas, MB 8 px) is `countable_concept/tools/multiview/side_table.csv`, frozen with this commit.
- The reference has no uncertainty: only the first half of the rule applies to it.
