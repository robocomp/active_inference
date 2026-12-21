# Is the true configuration a stationary point of the likelihood? (design)

Owner, 2026-12-21: "Is the true object configuration a stationary point of our likelihood?" — "Yes" (design and run).
The engine's estimates land away from the truth even with an exact shape model and perfect masks. Three causes are possible and
nobody has separated them: (L) the data term's minimum is not at the truth; (P) a prior/θ-only term pulls away; (I) the inference
(steps, ageing, latents, local minimum) does not reach the minimum. No engine change.

## Cases
1. **Synthetic, exact model** (multiview harness): sofa shape drawn from the card's own parts, perfect masks (M0), 5 looks (V5),
   20 objects × wall/free = 40 cases, ray-cast LiDAR. The truth is IN the model family.
2. **Webots, true proportions**: the 16 sofa/armchair scenes of the oracle run, live engine (camera + LiDAR), TRUE and YOLOE masks
   = 32 cases. Truth = mesh box: centre, H 0.805, w, d, yaw of the object + 90° (the engine's convention).
3. Same as 1 and 2, camera only (64 more): which sensor carries a bias.

## Measurements (per case; replay tool `--energy-probe`, reading the dump the harness writes with `Model.ReplayDump`)
Frames: every 12th recorded update frame (4 per look; changed from 6th after the dev check took 4 min per case), the final belief's model and parameters.
- **E_sens**: the belief's own data energy (`persistent_data_energy`, the same state for camera, LiDAR and θ-only) on frames with
  the wall, room axis and room polygon REMOVED: camera points (+ top) and LiDAR beams only. **E_full**: the frames as recorded.
- At the TRUTH and at the engine's final estimate: E_sens, E_full; the gradient of E_sens at the truth (central differences:
  1 mm, 0.1°), per DOF.
- **θ\*_sens**: minimum of E_sens by Nelder–Mead started AT the truth (steps 2 cm, 2 cm, 2 cm, 5 cm, 5 cm, 2°; to convergence),
  and its displacement from the truth per DOF; the same for E_full.
- **Start at truth**: replay with the seed replaced by the truth (`--rebirth`), everything else as recorded; where the full engine ends.

## Reading (fixed before running)
Tolerance: 2 cm on cx, cy, w, h, H and 2° on yaw (the Webots pose error is 1 cm / 0.5°; the synthetic one too).
Per case, the displacement of θ\*_sens from the truth decides:
- **(L) likelihood**: θ\*_sens leaves the tolerance in some DOF → the truth is not a stationary point of the data term.
- **(P) prior / θ-only**: θ\*_sens within tolerance, θ\*_full outside.
- **(I) inference**: both minima within tolerance, but the engine (and the start-at-truth replay) ends outside it.
- none: everything within tolerance.
Summary: count per class, per case set; the DOF and the direction of the displacement (toward/away from the camera, along w/d).
Conclusion: the majority class in the exact-model synthetic set is the answer to the owner's question for our likelihood; the
Webots set says whether the real data adds to it.

## Limits
Final-belief parameters (e.g. the wall posterior, mixture weights frozen as at the end) are used for every frame; the shared latents
(b_cam, b_L, u) are held at zero, so E is the likelihood of θ alone. Nelder–Mead can stop in a local minimum: started at the truth,
it finds the nearest one, which is the question asked.
