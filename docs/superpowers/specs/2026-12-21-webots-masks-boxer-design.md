# Webots, several viewpoints: true masks against YOLOE, engine against Boxer (design)

Owner, 2026-12-21: "yes, write the design for the Webots test and run it". Stage 2 of the multi-view mask experiment, with Boxer in
place of the hand-made per-look box (which failed its rule). Rules fixed here, before any scored view is recorded. No engine or parameter change.

## Questions
1. How much do YOLOE's real mask errors cost, compared with true masks on the SAME frames?
2. Fed by YOLOE, does Boxer (one box per look, fused with the class prior) beat the engine that runs live?

## Scenes
Webots threerooms-piso-living, living/dining room. Objects: sofa 1.80×1.00, armchair 1.10×1.00, dining chair 0.50×0.534 (truth = mesh).
8 placements each, **24 scenes**: 4 against a wall (gap 5 cm from the wall or the heater before it), 4 on open floor with random yaw. Drawn by a fixed seed
from the free floor measured with the LiDAR; none repeats a pose used in earlier tests. The other sofa/armchair/chairs are taken out of the room;
all remaining furniture stays. Looks per scene: bearings 0, +35, +70, −35, −70° off the front (in that order), camera on the object, distance 2.4 m
(chair 2.0), replaced by 2.1, 1.8, 2.7, 1.5 (chair 1.7, 1.4, 2.3, 1.2) if the robot does not fit. A bearing with no free distance is a missing look; a scene needs
at least 4 looks, among them the front, or another placement is drawn. Then **look 6, the bad one**: same place as the last look, robot turned so that the
image border cuts half the object's width. The robot is teleported and stands still; 3 extra scenes (one per object) are for development and never scored.
Recorded per look: ZED colour and depth, 10 helios sweeps, simulator poses.

## Inputs
- TRUE mask: the mesh drawn at the true pose, kept where the ZED depth agrees within 8 cm.
  **AMENDED 12-21, before any scored scene was recorded:** the extracted proto meshes lack the outer side/arm faces, so the
  mesh mask covered only 51–89 % of the visible object (found on the dev scenes, by looking at the masks, not at any estimate).
  TRUE mask now = every look is recorded twice, with and without the object (robot not moved); pixels whose depth gets nearer
  by > 5 mm with the object, kept in the connected parts that touch the mesh render (drops far-range depth flicker).
  k_q and S_q are taken from the old views rerun with masks made the same way (`boxer_bgmask.json`), see the erratum in
  `results/2026-12-21-box-detector-test.md`.
- YOLOE mask: the live model (`yoloe-26x-seg-household-v5`), threshold 0.25 and decoding as in retina, on the CPU. Association is given: the accepted-label mask
  of a matching class (sofa/armchair count for both; chair) that overlaps the true mask most. No overlap = no detection, the look gives nothing.
- Believed robot pose = true pose + 1 cm / 0.5° error, constant in a look, new at each look, the same for all methods.

## Methods, each with both masks
- **Engine, live** (camera + LiDAR) and **camera only**: the unmodified fitter in the multi-view harness, 48 frames per look, 10 Hz, real recorded sweeps. Cards: sofa, chair; the armchair has
  no card, so it gets the sofa's with size prior 0.85±0.12 × 0.88±0.08 (a guess already written in the box-detector spec). Not run: RGB contour, existence, association, neighbours.
- **Boxer**: one box per look, 2D prompt = tight box of the mask, whole frame, default checkpoint. Fused by an ordinary Kalman filter on (cx, cy, w, d) with the same class prior.
  Measurement variance = (k_q · Boxer's sigma)² + pose error; plus one shared bias per object and quantity, variance S_q, because Boxer's error repeats between looks.
  k_q and S_q come from the 18 OLD views only, frozen before recording. The bias is not corrected, only admitted. Which side is w: both assignments are filtered, the likelier one is reported.
  NOTE the old views show the same three objects, so S_q is measured on them: this favours honesty of Boxer's sd, not its accuracy.
- **Prior** alone, and the smallest rectangle of the mask's depth points per look, for reference.

## Scoring
After the 4–5 good looks. w, d along the true axes (the state's axis nearest the true one, same for all), centre distance, |error|. Orientation (front found, yaw) reported apart.
- **R1 better than the engine** (YOLOE masks): Boxer's error is smaller than the live engine's in ≥ 17 of 24 scenes (p < 0.05), for each of w, d, centre.
- **R2 better than knowing nothing:** per object, mean of (error / prior sd)² over w and d < 1. All three objects.
- **R3 honest:** truth within 2 sd in ≥ 21 of 24 for each of w, d, centre (an honest estimate misses this 2 % of the time).
- **R4 survives the bad look:** w, d, cx, cy all move by ≤ 1 sd in ≥ 21 of 24.
R2–R4 are computed for the engine too, with both masks.

| result | conclusion |
|---|---|
| Boxer passes R1–R4 | write the integration design: Boxer measures geometry, masks keep identity and existence |
| R1 passes, R2 fails only for some object | the same, but that class keeps its size from the prior; Boxer gives centre and yaw |
| R1, R2 pass, R3 or R4 fails | usable, but its uncertainty must be modelled by us first |
| R1 fails | Boxer does not replace the engine; back to the owner |

**Masks (H-mask):** the engine passes R2 and R3 with TRUE masks and fails with YOLOE → masks are the live limit. Fails with both → the likelihood is, as in the synthetic test.
Also reported: paired error difference YOLOE − TRUE for each method, YOLOE's overlap and boundary error, detections and labels per class.

One recording, one scoring. Coding errors may be fixed only if found on the development scenes or by a check that does not look at errors against the truth.

## Limits known beforehand
Noise-free depth, rendered images, one room, one size per class, standing robot, no neighbours of the same kind. A pass is not yet a pass on the real robot.
