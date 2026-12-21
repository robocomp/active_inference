# Edge transitions: the one offline candidate (approved by the owner 2026-12-21)

> **CLOSED by the owner, 2026-12-21.** Gate 0 passed by its rule but the width was worse than the prior in 160/160 scans. No Webots recording, no variants.

Implements `results/2026-12-21-fable-likelihood-rethink.md` §3.2–3.3. One attempt, offline Python, no engine code. Nothing has been run.

**Idea.** A partial view says "the object reaches at least here". It says "the object ends here" only where the next ray is seen landing behind it.

## 1. Two defects in the candidate as written, found on paper before any run
- **D1, the edge weight.** t = Φ((r_out − r_in − d)/(σ_r√2)) with d = the box's diagonal (2.02 m). At a sofa's side the next ray lands on the wall
  behind, 1.0–1.8 m farther (sensor at 1.2–3 m, wall 5–50 cm behind the back). t ≤ 2·10⁻¹⁶ in all nine cases (`tools/step3/edge_weight_arith.py`): no sofa near a wall
  ever has an edge, the answer is the prior, and rule 2 (strictly better than the prior) fails by construction.
  **Proposed:** d = how far the hypothesised box itself reaches along THAT ray, i.e. t = Φ((r_out − r_exit(φ_out; θ))/(σ_r√2)). It is the
  generative statement (a return past the box's exit means the ray missed the object), uses no constant, and gives t ≥ 0.97 in the same cases.
- **D2, σ_φ.** "One ray's bearing noise, from the sensor file": the file has none, only the azimuth step. The step is already in the likelihood
  as the interval (φ_in, φ_out). **Proposed:** no white σ_φ; the softness of Φ comes only from the look's shared errors (pose, layer spread), both sourced.

## 2. The run S, without a constant
Two neighbouring rays (step Δφ, range ρ) on one surface at a uniformly random orientation differ in range by Δr = ρΔφ·cot β, β ~ U(0, π): a
Cauchy density of scale ρΔφ, blurred by the range noise σ_r√2. Rays on different surfaces: uniform, 1/ρ_max (the beam model's own density).
P(same) is their ratio at even odds (the one convention, flagged). S ends after ray j with probability ∏P(same)·(1 − P(same_j)); L_s is the sum
over j. A nearer next ray (occluder), or no next ray (window or image end), gives no edge: only "reaches at least here".

## 3. Position belongs to the test
Step 3.1 showed the centre is wrong for the same reason as the size (centre at the fragment's centre). **Proposed rule 4:** all 6 centres inside
their 95 % region. Rules 1–3 and Gate 0 unchanged: 12/12 sizes within 2σ; mean size error < 0.205 m; sofa_17 moves < 1σ after its first update;
synthetic box and L-shape, whole / cut / against a wall / oblique, ≥ 19 of 20 seeds within 2σ. Any failure ends it. No variant.

## 4. Order
1. Gate 0, synthetic (no tape, no simulator). A failure ends the attempt here.
2. Only then: record the six scenes again in Webots with the full LiDAR sweep. The tapes keep only the rays that cross the select box, and in
   sofa_11 the surface runs out of both ends of that window.
3. The rules, once.

## 5. Known limits
Depth along the view gets no evidence from a frontal look: it stays at the prior. Six tapes of two objects are in-sample; a pass permits a port, and
acceptance needs a held-out object.
