# Gate 0 pre-registration, edge transitions (written 2026-12-21 before any run)

Spec: `docs/superpowers/specs/2026-12-21-edge-transition-design.md` (owner approved). One attempt. After the first full run nothing below changes. Coding errors
may be fixed only if a check that does not look at the pass table exposes them (rendered geometry, prior recovered with no data).

**Scene.** Sofa 1.80 × 0.92 × 0.81, two shapes: SOLID box; L = seat (full width, front 0.645 of the depth, 0.571 H) + back (full width, 0.355, H).
LiDAR at 1.11 m, the Helios file's rings and azimuth step, range noise 0.02 m. Floor, room walls. One look per case:
whole (2.0 m in front, wall 1 m behind the back), wall (the same, wall 0.05 m behind), oblique (45° off the front, 2.4 m from the centre, wall 0.5 m
behind), cut (whole, but the sweep ends 0.35 m to one side of the centre: no next ray there). 20 seeds each, 160 runs.

**State** cx, cy, w, d, yaw, H + the look's shared errors e_L, e_R, e_F (metres). Priors: w 1.95 ± 0.35, d 0.92 ± 0.08, H 0.85 ± 0.07 (card); yaw 0 ± 3°, the label
"front toward the sensor side" given; centre flat within ±2 m of the labelled centroid. e_L, e_R sd = ½·0.304/√12 (layer spread, one side) ⊕ 0.01 pose;
e_F sd = ½·0.325/√12 ⊕ 0.01. Everything sourced from the sofa card, the sensor file; 0.01 m pose as in Fable's synthetic tests.

**Likelihood.** Per ring with labelled rays, per side, starting at the middle labelled ray: P(same) from Voigt(ρΔφ, σ_r√2) against 1/ρ_max (6 m), even odds;
L_s = Σ_j P(run ends after ray j)·1[ray j hits the 3-D box moved by e_s]·(1 − t_j·1[ray j+1 also hits it]) + P(no end)·1[last ray hits],
t_j = Φ((r_out − r_exit)/(σ_r√2)). Ring ends are 3-D: a ring that lands on the top ends where the top ends.
Range along the view (my call, the spec only says "position terms kept"): per ring, the mean residual of the labelled rays against the box's entry:
½·N(0, σ_r²/n) + ½·U(0, chord) after the shift e_F: a ring either lands on the box's face or, on a hollow part, behind it.

**Pass.** For each of the 8 cases: |mean − truth| ≤ 2 sd for BOTH w and d in ≥ 19 of 20 seeds. All 8 or the attempt ends.
Reported, not scored: centre error, sd of w (a case that merely returns the prior, sd ≈ 0.35, passes but is said to be uninformative).

**Expected (mine, before the run).** Solid passes. L is the risk: over the seat the upper rings cross the envelope and land on the wall, which this likelihood reads as
"the box has ended" nearer than it does; w may come out short.
