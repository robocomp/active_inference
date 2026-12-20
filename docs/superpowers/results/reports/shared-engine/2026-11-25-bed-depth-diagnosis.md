# Bed depth / cy regression at 60c72c4e — diagnosis

Scratch root: `/tmp/claude-1000/-home-pbustos-robocomp-components-active-inference-chair-concept/4f658c0f-b2ab-436b-8611-7d4e8ef6597a/scratchpad/beddepth/`.
The worktree was not touched (it is still clean). Each commit was exported with `git archive` into `src/<commit>` and its
`countable_concept/tools/replay` was built there with `-O3` (`src/<commit>/b/replay`). `run.sh COMMIT OUT` replays the bed dump with
every flag that commit's tool has (`--allow-defaults`, plus `--sig2-cam-measured`, `--neighbour-size-std`, `--standoff` where they exist).
`src/<commit>_sh` are the same trees with a single change in `countable_replay.h`: the env var `SEED_H` overrides the recorded seed's H.
Probes are in `probe/`: `probe.cpp` (camera points against the true box), `lat2.cpp` (latents per update), `beam.cpp`/`beamH.cpp`
(beam energy scans), `ev.cpp` (event list). Scripts: `traj.py`, `gap.py`, `steps.py`. Outputs: `runs/*.csv|err`, `probe/*.csv`.

## 0. What the right answer is in the model's own terms (read this first)

- In this model **h is not the mattress.** The bed's box holds the headboard panel inside its depth: `countable_belief.h:144-150`
  ("a fixed-template panel on the BACK face … local y ∈ [h/2 − t, h/2]"). The class prior is the frame:
  `bed.concept.toml:32-33` gives `mean_m = 1.75`, `depth_mean_m = 2.10`.
- Bed.proto bounding objects: a main box 2.1 long, a headboard box at −1.01 and a footboard box at +1.01, each 0.10 thick. So the
  frame envelope is ±1.06 about the mattress centre, which makes it **2.12 deep**, centred on the mattress centre (3.074). The mattress
  itself is 1.971.
- The camera points say the same thing (`probe/cam.csv`, `probe/pts.csv`: the points in the true local frame, centre (−0.305, 3.074),
  local +y toward the wall):

  | upd | n | share at local y ∈ [−1.03, −1.00) (footboard face) | share at [+0.96, +1.06) (headboard, z ≈ 1.0–1.15) | share < −1.06 | camera argmin h, back at 4.134 | front fixed at 2.044 |
  |---|---|---|---|---|---|---|
  | 4 | 48717 | 0.676 | 0.077 | 0.003 | 2.070 | 2.075 |
  | 49 | 34511 | 0.798 | 0.074 | 0.000 | 2.075 | 2.075 |
  | 178 | 15569 | 0.283 | 0.183 | 0.000 | 2.070 | 2.080 |
  | 210 | 23286 | 0.246 | 0.142 | 0.000 | 2.075 | 2.075 |

  The extent the points support is about 2.09 (footboard face at −1.03 to headboard at +1.06). Nothing lies in front of the foot, and
  less than 0.7 % of points fall beyond −1.06. The camera's ∂E/∂h with the back fixed is about −1.7e6 to −2.3e6 at h = 1.971 (it pulls
  h up hard) and about +2e5 to +5e5 at h = 2.12 (it pulls slightly down).
- **The wall** (staged in the dump) is p = (−0.20, 4.157), n = (−0.012, −1.000). So the true back (4.134) stands 2.3 cm off it, which
  matches the manifest stand-off of 0.02 ± 0.02.

So **h ≈ 2.09–2.12 is correct for this model**, and grading h against the mattress's 1.971 measures a different quantity. The real
error at HEAD is a **rigid shift in +y**: front 2.135 (the points say 2.04) and back 4.245, which is **8.7 cm through the wall**.
The h number did not grow wrongly; the whole box moved.

## 1. Per-commit replay (seed as recorded)

`python3 traj.py …` gives h at a set of updates, the summed Δh over camera and over LiDAR-only updates, and the final cy.
`python3 gap.py …` gives the back's gap to the staged wall (negative = through the wall).

| commit | h@0 | h@20 | h@50 | h@100 | h@200 | h@394 | Σdh cam | Σdh lidar | cy end | gap@100 | gap@394 | front / back @394 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 666bf2a3 (base tool) | 1.610 | 1.533 | 1.978 | 2.137 | 2.158 | 1.968 | +0.417 | −0.058 | 2.863 | −0.000 | **+0.311** | 1.879 / 3.847 |
| 4807c4b1 EM volatility | 1.610 | 1.533 | 1.978 | 2.045 | 2.151 | 2.162 | +0.535 | +0.017 | 3.018 | +0.063 | +0.059 | 1.937 / 4.099 |
| d6904665 | 1.610 | 1.533 | 1.976 | 2.039 | 2.150 | 2.192 | +0.545 | +0.037 | 3.041 | +0.063 | +0.021 | 1.945 / 4.137 |
| dbd4e902 sig2_cam | 1.610 | 1.533 | 1.944 | 2.040 | 2.145 | 2.161 | +0.490 | +0.061 | 3.018 | +0.060 | +0.060 | 1.938 / 4.098 |
| 7ac50967 / ec9e2290 | 1.610 | 1.533 | 1.944 | 2.040 | 2.152 | 2.162 | +0.495 | +0.057 | 3.018 | +0.060 | +0.059 | 1.938 / 4.099 |
| 80bcb3c2 wall latent | **1.355** | 1.424 | 2.011 | 2.064 | 2.188 | 2.196 | +1.029 | −0.187 | 3.046 | **−0.117** | +0.014 | 1.948 / 4.144 |
| 5a704104 no probit | 1.361 | 1.414 | 2.069 | 2.110 | 2.193 | 2.215 | +0.967 | −0.113 | 3.060 | **−0.190** | −0.010 | 1.953 / 4.168 |
| 60c72c4e Q = 0 | 1.361 | 1.403 | 1.952 | 2.019 | 2.100 | 2.110 | +1.111 | −0.361 | **3.190** | −0.133 | **−0.087** | 2.135 / 4.245 |

(6a75c35e = 666bf2a3 and ad3e85ba = 4807c4b1, bit-identical; the finals match the F1 report.)

What this table says:
- **Every commit, the base included, grows h during camera updates.** The camera is undoing a collapse that happened earlier. At
  base, h reaches 2.158 by update 200, and its final 1.968 comes from LiDAR-only updates 281–347 (`steps.py 666bf2a3`). Those updates
  shrank h while σ_h sat at the 0.2 cap, pulling the back 31 cm off the wall (cy 2.863). The base number looks right for the wrong
  reason.
- **The seed is not the trouble before 80bcb3c2.** The very first update is LiDAR-only, and on 666bf2a3 it flips yaw to 1.29 rad
  (w ↔ h, row 0). From 80bcb3c2 on it keeps the yaw instead, holds the back on the wall, and **collapses h from 2.10 to 1.355**: the
  front moves 73 cm into the bed.
- **80bcb3c2 and 5a704104 put the back through the wall from update 49 onward**, by up to −0.19. Constant Q₀ still lets them relax
  back to the wall by the end.
- **60c72c4e (Q = 0) freezes the penetration**: −0.13 at update 100 and still −0.087 at 394, with σ_cy 1.8 cm. This is the reported
  symptom.

## 2. The mechanism, one hypothesis at a time

### H1 (confirmed): the birth seed H = 1.02 is the headboard, and the first LiDAR update collapses h on it
- The event list (`probe/ev`) shows the seed as **h 2.100, cy 3.108, H 1.020**, yaw −0.012. So the depth was born right: front 2.058,
  back 4.158. The first event after it is update 0, which is LiDAR-only (292 rays, origin (0.17, 1.35, 1.11)).
- The seed's H comes from `countable_fitter.cpp:1146-1148`: `s0.H = zs[k]` at the **95th percentile of z of the whole cloud**. The
  cloud includes the headboard. p95 z of the camera clouds is 1.012–1.125. Leaving out the 10 cm headboard slab gives 0.734–0.750 on
  the front views (0.639–0.720 on the side views). The class prior on H is 0.65 ± 0.10, so the seed is 3.7σ high.
- Beam energy at update 0, with the back fixed at 4.134, scanned over h (`probe/beamH`):

  | box H | E(1.30) | E(1.50) | E(2.10) | argmin h |
  |---|---|---|---|---|
  | 1.02 (seed) | 164 | 541 | 1629 | **1.30** (a 1465-nat slope toward a short box) |
  | 0.85 | 164 | 541 | 1368 | 1.30 |
  | 0.72 | 14 | 18 | 316 | 1.45 |
  | 0.65 | −599 | −681 | −649 | 1.50 (only a 32-nat local well; flat for h ≥ 1.6) |

  The cause: a box 1.02 tall puts the blanket and footboard returns (y 2.2–2.8, z ≈ 0.67) about 35 cm inside the box, and pulling the
  front back is the cheapest way to explain them. Update 0's GN runs into the 25-iteration cap without converging (`gn_conv 0`). It ends
  at H 0.649 and **h 1.361**, and P is then taken at that point.
- **The check: the same HEAD code, with only the seed H changed** (`SEED_H`, `runs/60c72c4e_sh*.err`):

  | seed H | final cy (truth 3.074) | final h | gap@394 | front / back |
  |---|---|---|---|---|
  | 0.65 | **3.076** | 2.098 | +0.033 | 2.027 / 4.125 |
  | 0.75 | 3.073 | 2.099 | +0.034 | 2.024 / 4.123 |
  | 0.85 | 3.076 | 2.097 | +0.033 | 2.027 / 4.125 |
  | 0.95 | 3.076 | 2.065 | +0.049 | 2.044 / 4.109 |
  | 0.98 | 3.203 | 2.107 | (fails) | update 0 → h 1.365, GN at the cap |
  | 1.02 (recorded) | 3.190 | 2.110 | −0.087 | 2.135 / 4.245 |

  With any seed H ≤ 0.95 the gap stays between +0.006 and +0.049 for the whole run, the camera's net Δh is +0.03, and the error in cy
  is ≤ 0.3 cm. **The whole HEAD symptom follows from the seed H.**

### H2 (confirmed as the propagation): the camera's correction is shared out to the latents, and they drag θ's back through the wall
`lat2_60c72c4e.csv`. Before update 49 (the first camera frame that is not later restored), θ has front 2.691 and back 4.149, with
σ_front 0.0385 and σ_back 0.026. That is over-confident: the front is 65 cm wrong, which is 17σ. The 34k points want the front at 2.04
and the back at the headboard. After the update:

| upd | cy | h | gap | e_y | b_cam,cy | b_cam,h | u_cam,h | s_cam,h | δ_wall | camera-view cy / h |
|---|---|---|---|---|---|---|---|---|---|---|
| 48 | 3.420 | 1.458 | +0.009 | −0.036 | 0 | 0 | 0 | 0 | −0.006 | — |
| 49 | 3.310 | 1.843 | **−0.073** | −0.120 | −0.093 | +0.145 | +0.030 | +0.013 | −0.044 | 3.090 / 2.031 |
| 50 | 3.280 | 1.952 | −0.098 | −0.158 | −0.025 | +0.072 | 0.000 | +0.007 | −0.056 | 3.096 / 2.031 |
| 100 | 3.281 | 2.019 | −0.133 | +0.009 | −0.026 | +0.013 | 0 | +0.001 | −0.071 | — |
| 394 | 3.190 | 2.110 | −0.087 | −0.060 | −0.016 | +0.018 | 0 | −0.004 | −0.050 | — |

What the camera sees (cy + e + b + u + s) is right: front 2.074, back 4.105. θ differs from that view by the pose-error latent e_y
(σ_pose,yy = 0.055 m, so a 12–16 cm move costs only about 2–3σ) and by b_cam (σ 0.029 m, born fresh with ρ_cam = 0.067 at update 49).
Part of the front's misfit goes into **position** latents, which shift the whole view, so θ's back has to go +y to keep the view's
back on the headboard. The wall prior was entered once (stand-off 0.02 ± 0.02, δ σ 0.0199) and gives way: δ goes to −0.05/−0.07
(3.5σ) and the stand-off residual reaches about 3σ. With Q = 0 (60c72c4e, `countable_belief.cpp:906`) nothing ever loosens the stale
over-confident θ, so the shift stays. Under Q₀ (5a704104) the same −0.19 penetration relaxed to −0.01 by the end.

### Rejected or minor (each measured)
- **Shape latent on h (Δ_h 0.03):** s_cam,h stays ≤ 0.013 m (`lat2`). Minor.
- **The mask takes in the floor in front, or clutter at the foot:** < 0.7 % of points lie beyond −1.06 and none beyond −1.10. The
  mask does include the frame (footboard and headboard), but the model's h is meant to be the frame (section 0).
- **sig2_cam constant at 0.0289 (dbd4e902):** final h 2.192 → 2.161, a change smaller than the neighbouring commits' and in the
  opposite direction.
- **EM q stays 0, so bad steps are never undone:** confirmed as the **amplifier** at 60c72c4e only. With the seed fixed, Q = 0 gives
  the best result of every commit (next paragraph).
- **Wall latent lets the back sit while the front moves:** it is half of it. It is why update 0 collapses the front instead of flipping
  yaw (80bcb3c2). It does **not** hold the back: the back crosses the wall at update 49.
- **Footprint share (item 5):** not isolated (it needs a code change, and F1 found that dropping it degenerates P). Unchanged across
  the commits that matter.

### A separate, older effect (pre-HEAD only)
With seed H = 0.65, 4807c4b1 … 5a704104 still end with h 2.18–2.20 and the front at about 1.94, which is 10 cm in front of the
footboard points. That growth comes from **LiDAR-only** updates (Σdh lidar +0.10 … +0.24, camera −0.01 … −0.14; for example
4807c4b1_sh065 updates 45–48 take h from 2.12 to 2.37). That is the beam's level-shift slope along the unobserved direction noted in
round 5 (beam_ray.h), accumulated under constant Q₀. 60c72c4e removes it (with seed 0.65, Σdh lidar −0.03).

### Replay fidelity caveat
Updates 4–10 (camera, 48k points) are each followed by a recorded `RestoreEv`: the live step bound on the base engine rejected them.
Every commit replays those restores. On HEAD, update 4 alone already took h from 1.385 to 1.860, and the step bound HEAD would apply
live is unknown. So in a live HEAD run the camera might have repaired the collapse at update 4 rather than at 49.

## 3. Proposed fix (model terms, no threshold) and the tests to pin it

**Fix A, the root: the birth's H seed comes from the model that the update uses.** Today `countable_fitter.cpp:1146-1148` takes p95 z
of the whole cloud, while the update explains points with box ∪ headboard (`min(sdf_box, sdf_headboard)`). Seed H as the
MAP of the class prior N(0.65, 0.10²) together with the robust top of the points **weighted by their box responsibility** under the
compound SDF at the born pose. That means running `birth_on_priors` (back on the wall, room-axis yaw) first, then computing H, so the
panel's slab is known. Points on the headboard panel are then explained by the panel and drop out of the top. No geometric cut-off is
needed: it is the same E-step as the update's mixture. Expected seed on these clouds: about 0.73–0.75 without the slab, pulled toward
0.65 by the prior. The replay shows that any seed ≤ 0.95 gives cy 3.073–3.076 and gap +0.03 at HEAD.

**Fix B (robustness, same principle): do not linearise the first update at a seed the class prior calls 3.7σ away.** The engine
already enters the class prior at the class mean (`class_prior_mean`). Start GN at the prior-weighted seed, i.e. fuse the seed as a
measurement with its own top-of-cloud noise instead of using it as the state. A cheaper version of the same thing is to report and
re-run an update that ends at the GN iteration cap (update 0: 25 iterations, `gn_conv 0`) instead of taking P at a non-converged
point. This one is flagged as a solver rule rather than a model term.

**Not proposed:** a "no-cross" clamp on the back. The back crossing the wall is a symptom; with the seed fixed the gap never goes
below +0.006.

**Tests to pin it**
1. `birth_seed_headboard_test` (unit, synthetic): a bed cloud with a mattress top at 0.61 plus 8–30 % of points on a 0.10 m panel up to
   1.25 at the back. Assert seed H is within 1σ of the class prior (|H − 0.65| ≤ 0.10), and that it equals the p95 of the
   box-explained points for a bed **without** a panel (no regression for nightstand/toilet).
2. Replay pin on `objects_replay1/bed_1` (gated on the dump being present). The seed must come from the new rule, so either re-derive
   it from a recorded birth cloud or, until a dump records the birth cloud, use `--seed-H <rule's value>`. Assert at every update that
   the back gap ≥ −2σ_gap (where σ_gap² = σ_standoff² + σ_δ²; no fitted bound); at the end, |cy − 3.074| ≤ 2σ_cy and h ∈ [2.04, 2.13]
   (the camera points' front at −1.03 to the frame envelope 2.12, both measured above). Today's HEAD fails all three (gap −0.087,
   cy error 0.116 = 6.3σ).
3. A replay column for the back gap and the GN cap flag, so this failure shows up in the per-commit tables without a probe.
4. The grading reference for h should be the frame envelope (2.12, or 2.09 from the points), not the mattress (1.971), because the
   model's h holds the headboard (`countable_belief.h:144-150`, `bed.concept.toml:33`). Otherwise a correct h will keep reading as a
   10–14 cm error.
