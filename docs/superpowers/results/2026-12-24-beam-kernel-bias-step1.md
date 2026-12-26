# LiDAR beam kernel bias, step 1 (diagnosis), 2026-12-24

Spec: `docs/superpowers/specs/2026-12-24-beam-kernel-bias-design.md`. Plan: `docs/superpowers/plans/2026-12-24-beam-kernel-bias.md`.
Test: `common/ai_belief/tests/beam_bias_test.cpp` (834068d8, acf5b808; task review clean). Runner: `tools/beam_bias/run.sh`.
Rows: `2026-12-24-beam-kernel-bias-step1.tsv`. All 69 cases exited 0. Nothing was re-run after the rows were seen.

d* is the minimum along the front-fixed valley:
- cylinder: (cy + d, r + d);
- box: (cy + d, hy + d).

The data are noise-free, with the LiDAR at the body's mid-height, looking along +y. Negative d means a thinner body whose centre moves
closer.

## The finding that changes the reading: the box valley is flat

Energy along the valley at σ_s = 0.010, from each row's 1 mm coarse scan (E(±30 mm) − E(0), nats):

| body | 1.2 m | 2.4 m | 4.0 m |
|---|---|---|---|
| bottle (r 3 cm) | +107 / +151 | +77 / +58 | +45 / +33 |
| floor cylinder (r 25 cm) | +122 / +109 | +83 / +70 | +51 / +52 |
| box, convex kernel | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| box, production kernel (`beam_ray.h`) | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

The LiDAR rays do not observe a box's depth from the front at all: the energy is constant in d to the printed precision. The box "d*"
values (−13 to −30 mm in both kernels, varying with node count and σ_s, and agreeing with the reference only to a few mm) are where a
search stops on a flat function. **They are not a bias.** The +1.5 cm "box through the same kernel" in the cylinder T5 ruling was very
probably the same artefact.

On curved bodies the valley is well curved, and d* is meaningful.

## D1, numerical (H1): ruled out

Kernel d* against the converged reference (1e-10, all rows converged), at σ_s = 0.010:
- bottle: −0.19 / −3.67 / −3.85 mm (kernel) against −0.19 / −3.67 / −3.85 mm (reference);
- floor: −0.61 / −0.88 / +0.44 mm against the same to 0.002 mm.

The 12- and 24-node kernels are identical on both cylinders. The quadrature is not the cause.

## D2, self-consistency (H3): the kernel's p is not a normalised density in ρ

- D2a, floor at 2.4 m: ΣZ over the 325 rays is 208.3 / 215.6 / 222.8 at d = −10 / 0 / +10 mm, so dΣZ/dd = 725 per metre (about 2.2 per
  ray per metre).
- The task review derived the same by hand from the header formula:
  - a ray that misses the model has total mass 1 − m = 0.05;
  - a crossing ray has about m + (1 − m)·t/ρ_max ≈ 0.95;
  - so widening the body moves mass into the likelihood, and its maximum is not a maximum-likelihood estimate.
- D2b (self-consistency under sampling) is skipped by its own gate, because the density is not normalised.

H3's prediction holds. Whether this sub-density is what moves the bottle's d* is NOT shown by step 1.

## D3, the σ_s sweep (H2): not supported

Kernel d* in mm, by σ_s = 2.5 / 5 / 10 / 20 mm:

| body, range | 2.5 mm | 5 mm | 10 mm | 20 mm |
|---|---|---|---|---|
| bottle 1.2 m | −0.48 | −0.49 | −0.19 | +2.47 |
| bottle 2.4 m | −3.39 | −3.55 | −3.67 | −2.64 |
| bottle 4.0 m | −2.53 | −3.62 | −3.85 | −2.53 |
| floor 1.2 m | −0.84 | −0.74 | −0.61 | −0.29 |
| floor 2.4 m | −0.46 | −0.84 | −0.88 | −0.98 |
| floor 4.0 m | +0.66 | +0.75 | +0.44 | +0.44 |

The offset does not shrink as σ_s → 0, so the per-ray surface wobble (H2) is not its cause. Approach B of the spec (a per-view shared
offset) would not remove it.

## D4, the production box kernel

The valley is flat (table above), so `beam_ray.h` has no measurable LiDAR depth bias on a box seen from the front: it has no LiDAR depth
information there at all. The furniture's front-view depth comes from the prior and the camera, not from these rays.

## Spec §6 pass rule 1 against today's kernel

The rule: within 1.3 mm at every body and range.

- Floor cylinder: passes at all three ranges, with offsets of 0.4–0.9 mm, carried by 0.03–0.06 nats.
- Bottle: passes at 1.2 m (−0.19 mm). It fails at 2.4 m (−3.7 mm, 0.94 nats) and at 4.0 m (−3.8 mm, 0.60 nats).
- Box: undefined (flat).

## Which step-2 branch the data select (spec §5)

- D1 shows no gap.
- D2 fails, so the branch is "H3: find the wrong term".
- The size of what that branch could gain is small: the only measurable offset is about 4 mm on a 3 cm bottle at 2.4–4 m. Against the
  valley's own curvature that is about one standard deviation of LiDAR-only information. At 1.2 m, the interaction range, it is 0.2 mm.

## Bottle height check (spec §7)

The truth file (`multiview.cpp:792`, "stem cx cy H r z0") writes H = the bottle's top above the floor: z0 = 0.75 (the table) + its own
height. The model's H is also the top (`cylinder_belief.h:3`: "H is the top"; the test compares H with z1). The base is the same 0.75 m
table top in both. They define the same quantity, so the +16–19 mm is a model finding, not a definition mismatch. It is reported, not
fixed.

## Consequence

- The kernel-bias premise of the spec is mostly withdrawn:
  - boxes: no bias, the depth is unobserved;
  - floor cylinders: under 1 mm;
  - bottles: about 4 mm at range, 0.2 mm at interaction range.
- The bottle R1 failures in T9 (cx/cy errors of 1–2 cm) are 3–5× larger than this, so the kernel does not explain them.
- The sub-density (H3) is real and is now documented. Fixing it is a model change with a small measured payoff. The owner decides
  whether to do it now or park it.
