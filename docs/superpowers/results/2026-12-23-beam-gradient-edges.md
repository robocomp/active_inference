# Beam gradient at edges — check (12-23)

Owner 12-23 ("run the beam gradient check at the edges"), from the external study (`~/Documents/CORTEX-likelihood-2026-12-23/
CORTEX-likelihood-study.md` §1: at the truth, analytic translation gradient 40.81 vs central differences 90.14, agreeing after a
7 mm grid shift).

**Setup** (`tools/beamgrad/beamgrad.cpp`, standalone against the committed headers at 62e325e6; output `…edges.out.csv`):
- the study's geometry: box 1.80 × 1.00 × 0.80 m, front at y = 0, sensor at (0, −2.4, 0.4); Helios-like lattice, 32 rings over
  ±15°, 0.4° azimuth within ±30°, 16 azimuth phase offsets; first hits on box / floor / back wall; membership 0.9 box, 0.02
  else; exact ranges and one 20 mm Gaussian draw;
- σ_s 0.01, ρ_max 6, StudentT(p0 2500, c 0.05) — the sofa tour's LidarPrecision and LidarRobustCM;
- analytic gradient from `accumulate_beam_rays<6>` (the engine's box path), per ray and summed; central differences of
  `beam_rays_energy`, h = 1e-6; the convex kernel (Task 3, FD-verified) as an independent control.
- rays classed by the silhouette margin m: inside (> 3σ_s), edge (|m| ≤ 3σ_s), outside (< −3σ_s).

**Result.** No gradient error anywhere, edges included:

| noise | inside | edge (|m| ≤ 3σ_s) | outside | worst relative error |
|---|---|---|---|---|
| exact | 0 / 28 094 | 0 / 5 941 | 0 / 42 797 | 1.2e-6 |
| 20 mm | 0 / 28 087 | 0 / 5 947 | 0 / 42 798 | 6.7e-6 |

(counts = rays with any DOF off by more than 1e-3·max(1, |g_FD|), over 16 phases.) Summed over the phases, analytic and FD agree
to 5–6 digits on every DOF, and the convex kernel agrees with both to ~1e-4 relative. The study's 40.8 vs 90.1 is not
reproduced on the engine's path; its own harness (a different evaluation of the same model) is the likelier source.

**By-product (report-only).** The Newton step −W⁻¹g at the truth, exact ranges, phase 0: front face 0.25 mm, width +4.3 mm,
height +2.7 mm (20 mm noise: width +5.6, height +2.7). The beam alone prefers a box a few mm larger than the truth on a
frontal lattice — the marginalised surface offset effect the study reports in §6–7 (+0.7 mm full lattice there). Millimetres,
not the centimetres the sofa failures are about.
