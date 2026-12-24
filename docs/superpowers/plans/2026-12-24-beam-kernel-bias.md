# LiDAR beam kernel bias: step 1 (diagnosis) implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans
> to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** measure where the LiDAR beam kernel's noise-free minimum sits relative to the truth, and which of H1/H2/H3 causes the offset,
for a bottle, a floor cylinder and a box, through both the convex kernel and the production box kernel.

**Architecture:** one standalone diagnostic executable, `beam_bias_test`, in `common/ai_belief/tests`. It builds noise-free ray fans from
exact ray–primitive hits, scans the energy along the front-fixed valley, and prints one TSV row per (check, body, range, σ_s). It asserts
nothing: step 1 measures, and step 2 is planned from the measurements (spec §5). The independent reference energy moves from
`beam_convex_test.cpp` into a shared test header, so both tests use one copy.

**Tech Stack:** C++23, Eigen, header-only kernels `beam_convex.h`, `beam_ray.h` and `primitive.h`. CMake as in the existing tests.

**Spec:** `docs/superpowers/specs/2026-12-24-beam-kernel-bias-design.md` (approved by the owner 12-24, including approach B for H2).

## Global Constraints

- C++23; use `and`/`or`/`not`; no `-march=native`, no `-DEIGEN_MAX_ALIGN_BYTES=0`.
- Builds: check `pgrep -a cc1plus` first; then
  `flock /tmp/cc_build.lock systemd-run --user --scope --quiet --collect -p MemoryHigh=40G -p MemoryMax=44G make -j8 …`.
  Don't edit headers while a build runs.
- Run ctest as `/usr/bin/ctest -j16`.
- Data files are written through `imbue(std::locale::classic())`; any number parsing uses `std::from_chars`.
- The production kernels' numerical behaviour must not change. The only header edit allowed is the `BEAM_CONVEX_NODES` guard (Task 1),
  whose default reproduces today's value of 12 exactly.
- No thresholds, fitted bounds or tolerances change. Step 1 asserts nothing about bias.
- The commit uses a pathspec: `git commit … -- <paths>`. The message ends with
  "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>".
- Bodies:
  - bottle: `Cyl{cx=0, cy=Y, z0=0.75, z1=1.00, r=0.03}`, a 25 cm bottle on a 0.75 m table;
  - floor cylinder: `Cyl{0, Y, 0, 0.8, 0.25}`;
  - box: `Box{0, Y, 0, 0.7, yaw=0, hx=0.4, hy=0.25}`.
- Range is measured from the LiDAR origin to the body's FRONT surface: 1.2, 2.4 and 4.0 m.
- σ_s sweep: {0.0025, 0.005, 0.010, 0.020} m. 0.010 is today's `Model.ModelSigmaM`.
- Student-t: `StudentT::make(2500.0, 0.05)`, as in `beam_convex_test.cpp` `make_cfg()`.
- `rho_max` = 6.0; m_i = 0.95 for every ray; `p_f` is empty.

## Review Focus

1. **A miss.** A ray that misses the true body must have endpoint at `rho_max`, exactly as staging clamps it, not be dropped: the misses
   near the rim carry the bias.
2. **The valley's direction.** The LiDAR looks along +y, so the valley is (cy + d, r + d) for a cylinder and (cy + d, hy + d) for the box.
   A sign error there gives a meaningless d*.
3. **Reference convergence.** D1's reference must show N vs 2N agreement at 1e-10 relative, or the row is flagged `unconverged`.
4. **A unimodal scan.** The coarse 1 mm scan is printed so a second minimum inside ±3 cm is visible, not hidden by the golden-section
   search.
5. **The normaliser.** D2a's Z(θ) must include every mass the kernel assigns: the pass term, the hit term and the t = 0 atom, so a
   θ-dependent normaliser is not an artefact of a missing piece.

---

### Task 1: shared reference and node-count guard

**Files:**
- Create: `common/ai_belief/tests/beam_reference.h`
- Modify: `common/ai_belief/tests/beam_convex_test.cpp`, which loses its `reference_energy` and includes the header instead
- Modify: `common/ai_belief/beam_convex.h:62`:
  `#ifndef BEAM_CONVEX_NODES` / `#define BEAM_CONVEX_NODES 12` / `#endif`, and `kConvexNodes = BEAM_CONVEX_NODES`

**Interfaces:**
- Produces:
  - `template <class Pr> double reference_energy(const Pr& s, const rc::ai::beam::BeamRays& rays, std::size_t i, const rc::ai::beam::BeamConfig& cfg, int N)`.
    The same algorithm as today's, with N explicit. It returns E for one ray.
  - `template <class Pr> double reference_energy_converged(const Pr&, const BeamRays&, std::size_t, const BeamConfig&, bool* converged)`.
    It doubles N from 20000 until |E(N) − E(2N)| ≤ 1e-10·max(1, |E|), up to N = 1.28e6. `*converged` = whether that was met.

- [ ] **Step 1:** Move the function into the header, give it the N parameter, and update its one call site with `N_ref`. No behaviour
  change.
- [ ] **Step 2:** Add the guard in `beam_convex.h`.
- [ ] **Step 3:** Build and run `beam_convex_test`. Expected: `beam_convex_test: all passed`, with the same printed numbers as before the
  change (diff the stdout of a run at HEAD against the run after the change; they must be identical).
- [ ] **Step 4:** Commit: `test: shared beam reference energy; BEAM_CONVEX_NODES guard (default 12, unchanged)`.

### Task 2: `beam_bias_test` (checks D1, D2, D3 and D4)

**Files:**
- Create: `common/ai_belief/tests/beam_bias_test.cpp`
- Create: `common/ai_belief/tests/beam_bias_test_n24.cpp`, a one-line TU: `#define BEAM_CONVEX_NODES 24` then
  `#include "beam_bias_test.cpp"`
- Modify: `common/ai_belief/tests/CMakeLists.txt`: two executables, `beam_bias_test` and `beam_bias_test_n24`, at -O2, linked like
  `beam_convex_test`. They are NOT added to ctest, because they assert nothing.

**Interfaces:**
- Consumes: `reference_energy_converged` (Task 1); `prim::ray_entry` and `prim::sdf` (`primitive.h`);
  `accumulate_beam_rays_convex` (`beam_convex.h`); `beam_rays_energy` with one `BeamPart` (`beam_ray.h:1346`).
- Usage: `beam_bias_test <check> <body> <range> <sigma_s> <out.tsv>`
  - `check` ∈ {D1, D2, D3, D4}; `body` ∈ {bottle, floor, box}; `range` ∈ {1.2, 2.4, 4.0}; `sigma_s` in metres.
  - Arguments are parsed with `std::from_chars`.
  - One process per case, so the cases run in parallel through `xargs -P`.

**The ray fan:**
- The LiDAR origin is at (0, front − range, zc), with front = cy − r (cylinder) or cy − hy (box), and zc = the body's mid-height.
- Each ray is aimed at a point (x, cy, z) on the body's centre plane:
  - 5 rows: z = z0 + (0.1, 0.3, 0.5, 0.7, 0.9)·(z1 − z0);
  - columns: x from −1.5·W to +1.5·W, where W = r or hx, at an azimuth step of 0.25°.
- Endpoint = origin + t_hit·u from `prim::ray_entry` on the TRUE body, or origin + rho_max·u when it misses. Noise-free.
- Each (body, range) prints its ray count and its miss count.

**The valley and its minimum:**
- E(d) = the energy of the shifted body: cylinder (cy + d, r + d); box (cy + d, hy + d).
- Coarse scan: d ∈ [−0.03, 0.03] at 1 mm, printed as one comma-joined column.
- d* by golden section on the bracket around the coarse minimum, to 1e-5 m.

**The checks:** each writes one TSV row.

- **D1** (convex kernel vs reference), σ_s = 0.010:
  - d* of the kernel (this binary's node count);
  - d* of the reference (`reference_energy_converged`, summed over rays);
  - the `converged` flag (all rays converged at every evaluated d).
  - Run with both binaries for the 12- and 24-node kernel.
- **D2a** (normaliser):
  - For each ray at d = −0.01, 0 and +0.01, compute Z = ∫₀^{ρmax} p(ρ | θ) dρ + every point mass the kernel's p carries. Use the
    beam_ray.h header formula (lines 6–10): the pass term, the hit term with the t = 0 atom, and the member and foreign parts.
  - Compute it by the same converged quadrature as the reference, in ρ.
  - Report ΣZ and dΣZ/dd by central difference.
  - A θ-dependent normaliser is itself an H3 finding: the kernel's p is then not a density in ρ, so its maximum is biased.
- **D2b** (self-consistency): only when D2a reports |dΣZ/dd| ≤ 1e-6 per ray.
  - 2000 ray sets drawn from p/Z at d = 0: δ ~ N(0, σ_s) per ray, crossing or pass, member or foreign, the St range.
  - Report the mean and standard error of dE/dd at d = 0 (a central difference of the kernel energy, h = 1e-5).
  - Otherwise write the row as `skipped_nonnormalised`.
- **D3:** the kernel d* for each σ_s in the sweep (one row per σ_s).
- **D4:** the box only, through `beam_rays_energy` (one `BeamPart`: c = (cx, cy + d, zc), half = (hx, hy + d, (z1 − z0)/2), yaw 0).
  - d* for each σ_s in the sweep;
  - at σ_s = 0.010, also the reference d* (D1's method on the box).

**TSV columns:** `check body range_m sigma_s nodes n_rays n_miss d_star_kernel_m d_star_ref_m ref_converged sumZ dsumZ_dd score_mean score_se coarse_scan`.
Use NA where a column does not apply. Write through `imbue(std::locale::classic())`.

- [ ] **Step 1: Self-check before any case.**
  - Add `selftest`: for the floor cylinder at 2.4 m, every ray that hits has endpoint within 1e-12 m of the surface, i.e.
    |sdf(endpoint)| ≤ 1e-12.
  - Every miss is at rho_max, and both counts are > 0.
  - It returns nonzero on failure.
  - Run `./beam_bias_test selftest`. Expected: `selftest: PASS`.
- [ ] **Step 2: Implement the four checks as specified.**
- [ ] **Step 3: Smoke run.** Run `./beam_bias_test D3 floor 2.4 0.010 /tmp/bb_smoke.tsv`. Expected: one row, n_miss > 0, a finite
  d*, and the coarse scan has 61 values.
- [ ] **Step 4: Commit.** `test: beam_bias_test — noise-free valley minimum, reference, normaliser, sigma sweep (spec 2026-12-24 step 1)`.

### Task 3: run step 1 and report

**Files:**
- Create: `tools/beam_bias/run.sh`, which builds the case list and runs it through `xargs -P 16` into
  `/tmp/beam_bias/<case>.tsv`, then concatenates them into one file.
- Create: `docs/superpowers/results/2026-12-24-beam-kernel-bias-step1.md`, plus `.tsv` (the concatenated rows).

**The cases:**
- D1 for 3 bodies × 3 ranges, with both binaries;
- D2 (a, then b where allowed) for 3 bodies at 2.4 m;
- D3 for 3 bodies × 3 ranges × 4 σ_s;
- D4 for the box × 3 ranges × 4 σ_s.

- [ ] **Step 1:** Run `bash tools/beam_bias/run.sh`. Expected: every case exits 0, and the row count equals the case count.
- [ ] **Step 2: Separately, the bottle height check (spec §7).**
  - Read how `tools/cylinder/run.py` and the generator set B's truth H, against `prim::Cyl`'s z0/z1 and the bottle card's support.
  - State whether they define the same quantity, quoting the lines.
  - Read only: no change.
- [ ] **Step 3: Write the results document.**
  - A verdict table per check.
  - For each hypothesis (H1/H2/H3), whether its prediction (spec §3) holds, citing rows.
  - Which branch of spec §5 the data selects, or that none applies (then stop: spec §6, last paragraph).
  - The D4 answer: is the production box kernel biased at σ_s = 0.010, and by how much at each range.
  - The height-check result.
  - Nothing is re-run after the results are seen.
- [ ] **Step 4: Commit** the results, `run.sh` and the TSV.

**After Task 3:** the step-2 tasks are written as an addendum to this plan, from the branch the results select (spec §5). They are not
written in advance.
