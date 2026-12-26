# Gate 0 rerun, sampler only (written 2026-12-21, owner approved, committed before any gate scan is sampled again)

Why: the first run (15/14/11/15, 20/19/19/18) used an unconverged sampler (`docs/superpowers/results/2026-12-21-edge-gate0.md`).
**Unchanged, imported from `gate0.py`:** scenes, scans (same seeds, same random streams), likelihood, priors, pass rule of `PREREG.md` (both sizes within 2 sd in ≥ 19 of 20 seeds, all 8 cases).
**Replaced:** the sampler only. The likelihood is compiled (`gate0_ll.cpp`), equal to `gate0.loglik` to 1e-6 nats (`--check`).

**Two starts per scan**, because two runs from the prior could agree by both missing a 1 cm spike: one annealed from the prior, one with every particle on the TRUTH.
Each 1000 particles; statistics over the last half of the sweeps. Converged = for w and for d the two means differ < 0.2 sd and the two sds < 10 %.
Start at 2000 sweeps; if ANY of the 160 scans disagrees, ALL scans double, up to 16000. `--run` prints only the agreement, never a distance to the truth.
**Verdict** (`--score`, once): from the two starts pooled. A scan still unconverged at the cap counts as a miss. Pass = 8 of 8. FAIL closes the candidate for good: no variant, no further rerun.
Reported, not scored: each start's own count, sd of w against the prior's 0.35, centre error.

**Sampler test before the run** (`--check`): a target with a known answer and the same shape (wall, 1 cm spike of 9 nats, plateau, on both sides).
History: the first version of the sampler failed it (too slow), fixed by the move that borrows a side from the other half of the population. The test's own limit was first
"every chain's sd within 10 %"; 1 of 20 chains missed (11 %) while the averages were within ~1 %, so it now tests bias (3 standard errors over 10 chains) and scatter. Changed before any gate scan.
Development scans (seeds 100-102, not in the gate): 24 of 24 agree at 4000 sweeps; not scored.

**Expected (mine).** Solid passes this time in most cases; w stays near the prior (sd ~0.25). All 8 passing: about one in four.
