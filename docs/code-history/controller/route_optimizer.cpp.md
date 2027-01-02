# Code History: `controller/src/route_optimizer.cpp`

Historical comments removed from `controller/src/route_optimizer.cpp`, preserved verbatim under their enclosing function or member.

### `curvature_bound`

```cpp
// ── CLAMPED-B-SPLINE CURVATURE UPPER BOUND ───────────────────────────────────────────────────────
// K_i = sin(alpha) / (6 l) * ((1 - cos alpha)/8)^(-3/2), with alpha the angle at control point i and
// l = min(|Q_i - Q_{i-1}|, |Q_{i+1} - Q_i|)   [Elbanhawi et al. 2015; used by Choi et al. arXiv:2311.02957]
//
// WHY THIS RATHER THAN |d2 Q| / h^2 OR THE EXACT |c' x c''| / |c'|^3:
//  • it is an UPPER BOUND over the whole span, not a value at a sample — so "no corner tighter than R"
//    becomes something the objective can state, instead of something measured afterwards and hoped for;
//  • l is the MEASURED shorter segment, not an assumed uniform spacing h, so it does not silently stop
//    meaning curvature when the control points bunch up. That assumption is what made w_gauge behave
//    like a behavioural knob and sent a whole afternoon into the exact-curvature dead end;
//  • it costs no quadrature at all.
// Conservative by construction: on a 90-degree corner at h = 0.40 it reports 9.43 1/m where the curve's
// true peak is 7.07 — a bound, and about 33% loose. That is the price of it being a guarantee.
```

### `Problem`

```cpp
// Residual rows and the sparse-by-construction Jacobian. ASSEMBLED dense — that part is O(rows*cols)
// and stays honest — but the NORMAL EQUATIONS are formed and solved SPARSELY (see the solve).
//
// ★THIS COMMENT USED TO SAY the dense normal equations were "~180^3/3 flops, i.e. microseconds", and
// that was true at the size it was written for: ONE lap, ~180 columns. The premise is the number of
// control points, and a multi-lap tour multiplies it — a 6-lap route has 795. J^T J is O(rows*cols^2)
// and a dense LDLT is O(cols^3), so (795/180)^3 = 86x per inner solve, up to 8 inner solves per
// iteration, 30 iterations. MEASURED end to end on the real 6-lap tour: 0.16 s at 1 lap and 7.94 s at
// 6 — 50x the work for 6x the route, O(n^2.2) — and it runs ON THE CONTROL THREAD, so the loop was
// dead for seconds, the lidar was never drained, and the media plane's reliable readers backed up
// until the producer stopped publishing to the whole fleet.
// ★The Jacobian was ALWAYS sparse by construction: a cubic B-spline residual touches at most four
// consecutive control points, so every row has at most 8 non-zeros whatever the route length. Only
// the storage claimed otherwise.
```

### `assemble`

```cpp
// HUBER, in the same IRLS form the anchor term uses, and for the same reason. The bound is
// UNBOUNDED where the control polygon doubles back (alpha -> 0 gives K -> infinity), and our
// tour does exactly that at its authored hairpins. Unsaturated, one impossible corner is worth
// more than the whole rest of the route: measured, the curvature term reached 2.92 of a total
// 3.62 and the trust region collapsed on the first step — 0 iterations, nothing optimised.
// Beyond the knee the residual grows as sqrt(v), so an infeasible corner BENDS the route
// instead of monopolising it, and a corner that no route can fix stops pretending it can.
```

```cpp
// ── p = 4, NOT a mean of squares ─────────────────────────────────────────────────────────
// A mean over ~270 quadrature samples cannot express "do not pass close to ANYTHING": a sharp
// corner is one sample, so improving many mildly-tight points while ruining the worst one LOWERS
// the objective. Measured on the real tour: cost fell while min clearance went 0.454 -> 0.396.
// The requirement is a MINIMUM; the residual therefore carries the SQUARE of the normalised
// deficit, so the objective is its fourth power and the worst sample dominates — an L4 norm,
// which approaches the max while staying smooth and still a sum of squares (Gauss-Newton applies).
// The elastic band gets this right by accident: it pushes each point individually.
```

```cpp
// ── THE BARRIER FORM: everywhere active, no zero region ───────────────────────────────
// The one-sided deficit pulled nothing beyond body+margin, so curvature + anchors took the
// short smooth line and CUT CORNERS (live: clearance 0.497 -> 0.392 m). The generative model
// of the tracker says the body will be off the curve by ~N(0, sigma_c^2) — pose sigma plus
// cross-track error — so the expected cost of a route sample is the chance that error eats the
// free gap: (sigma_c / gap)^2, gap = d - r_body(heading). Strongest at contact, still pulling
// at range, ridge of d = medial axis. No cutoff: r = sc * sigma_c / gap_s with gap_s a SMOOTH
// positive map of (d - r_body) (softplus-like, e = the EDT cell) so a sample inside the body
// is finite and differentiable instead of a singularity.
// L4 emphasis (clear_peak) is NOT applied: 1/gap^2 is already heavy-tailed, the worst sample
// dominates by itself, and adding the quartic would square the singularity.
```

```cpp
// HUBER. An anchor the route cannot honour — orphaned by a repair, or boxed in — must bend
// the route, not tear it apart. Quadratic, a 2.5 m orphan at sigma_a = 0.30 is worth 69 and
// dominates every other term; the observed result was control points relocated 24.8 m.
// IRLS form: weight w = 1 inside the knee, knee*sigma/|e| outside, so the residual grows as
// sqrt(|e|) and the pull saturates instead of exploding.
```

```cpp
// ── PREFERENCE (motion preferences): one row per quadrature sample, r² = w_pref·density·ds, so E_pref = w_pref·∫ density ds.
//    Last, so the normaliser's slice offsets above stay valid. ds = |dc/dt|/kQuadPerSpan, metres; the density's gradient by
//    central differences (the density is a callable, not a formula); the tangent is held constant within an iteration like
//    the clearance target's heading.
//    ★ THE EXCHANGE RATE (final review I1, 2026-12-12), derived, not chosen. ∫ density ds is NATS along the curve. The
//    clearance rows are nats too: in the risk form a row² is the surprisal −log Φ(gap/σ) of "no contact" at that sample, and
//    the barrier's (σ/gap)² is the Chebyshev bound on P(contact) there, which is the same surprisal −log(1−P) ≈ P while it is
//    small. But the clearance term is the MEAN over the n_quad samples weighted by its precision w_clear·bias_g, i.e. it pays
//    (w_clear·bias_g / n_quad) per nat. Added at weight 1, a person's nat was worth n_quad / (w_clear·bias_g) nats of contact
//    risk — ~30x on a 6 m route, growing with route length — and a `never` clearance beside a door pushed the route into the
//    jamb (the UVD guard reverted it; test_route_pref_density's passage case). One nat is one nat: the preference pays the
//    clearance term's own rate, so the speed<->safety dial (bias_g) moves both together and neither outvotes the other by
//    a factor of the sample count.
```

### `optimize_route`

```cpp
// SPATIAL FALLBACK — usable only on a route that does not repeat. On a multi-lap route the same
// waypoint occupies the same point in space once per lap, control points are h apart with a
// different phase each lap, and so the nearest one can belong to ANY lap; the forward-only hint
// then carries every later anchor to the end of the route. That is not a corner case, it is what
// happened (3 laps: anchor cost 11.87 of 12.09, 15 m of tour deleted). A caller that knows its
// route must supply anchor_s.
```

```cpp
// ── ONE-TIME TERM NORMALISATION ───────────────────────────────────────────────────────────────
// Measure each term on the INITIAL route with unit weights, then scale so they start comparable.
// Without it the weights are not preferences: measured on the real tour, kappa 0.163 against clear
// 0.031, so bending outvoted clearance 5:1 and the solve traded away the thing it was asked to
// protect. Computed ONCE and held fixed — see the header for why that is not the MPPI's mistake.
```

```cpp
// ── THE NORMAL EQUATIONS, SPARSELY ───────────────────────────────────────────────────────
// Same maths as the dense form it replaces, same LM damping, same acceptance test — only the
// storage and the factorisation change. sparseView() with the default reference of 0 drops
// EXACTLY the structural zeros and keeps every other value, so this is lossless rather than a
// thresholded approximation.
// A = H + mu * max(diag(H), 1e-9) on the diagonal — the dense line was
// `A.diagonal() += mu * H.diagonal().cwiseMax(1e-9f)`, and this is that, spelled out
// because a sparse matrix's diagonal is not assignable in place.
// ★SimplicialLDLT, not a hand-rolled banded Cholesky. The previous comment was right that
// banded storage is "considerably easier to get wrong"; a sparse Cholesky gets the same
// asymptotics from a tested implementation, and its fill-reducing ordering handles the
// anchor and gauge rows that are NOT banded without any special case.
```

```cpp
// ── UNIFORM VISIBILITY DEFORMATION ────────────────────────────────────────────────────────────
// Is the optimised route still THE SAME ROUTE? Every other guard here measures a QUANTITY — how far a
// control point moved, how much clearance was lost — and a route can pass all of them while having
// been deformed onto the other side of an obstacle, or (measured live, on a 3-lap tour) onto a
// different pass of a route that repeats. That failure cost 15 m of deleted tour with max_move inside
// its limit and clearance IMPROVING.
// The test is Zhou et al.'s UVD (ICRA 2020): two curves belong to the same deformation class if the
// straight segment joining them AT EQUAL PARAMETER is collision-free for every parameter. It is a
// topological statement — "nothing was crossed" — which is exactly the property the other guards
// cannot express, and it costs one sweep of the curve.
```

```cpp
// WHERE THE CURVE DID NOT MOVE THERE IS NOTHING TO TEST. UVD is a statement ABOUT THE
// DEFORMATION — "did the curve sweep across an obstacle getting from a to b" — so at a
// parameter where a == b it is vacuously satisfied. Without this, the degenerate branch
// of segment_hits_obstacle (len < 1e-6) instead asks "is this UNCHANGED point inside an
// obstacle?", which is a different question and belongs to the feasibility pass.
// ★It never fired for a build-time solve, where the whole route moves and the field is
// GridPlanner's static EDT on which an A*-derived route is feasible by construction. It
// fires for the LOCAL BAND, which freezes everything outside a ~10-point window and
// measures against the LIVE ESDF: any pre-existing route point lying in the live field's
// zero set then rejected EVERY solve, no matter how good, for a violation in a stretch
// the solve never touched.
```

```cpp
// ── ACCEPTANCE TEST ───────────────────────────────────────────────────────────────────────────
// An optimiser is trusted to improve its objective, never to be SAFE. These two checks ask whether
// the result is worth having at all, and revert the whole solve if it is not.
//   • A control point that moved further than a few times the control spacing has not been refined,
//     it has been relocated — the route is no longer the route that was planned.
//   • Clearance getting WORSE means the term meant to protect it was outvoted, which is exactly the
//     dilution failure that makes a bounded term inert next to an unbounded one.
// Both were observed live at once (24.8 m of movement, clearance 0.020 -> 0.000 m), which is why
// this is an explicit guard rather than a comment. It is loud: silently returning the input would
// look like "the route was already optimal" and hide the failure completely.
// Not "clearance got worse" — that is a legitimate trade (see clearance_floor). This asks whether the
// solve pushed the route BELOW what the body needs, and did so by making things worse than it found them.
//
// ★"WHAT THE BODY NEEDS" IS NOT A NUMBER, IT IS A SHAPE AT A HEADING. Comparing one scalar minimum
// against one scalar floor cannot express that, and the disc that made the comparison possible was
// the worst case over every heading at once — so in a real apartment the floor sat above every
// achievable route and this guard degenerated into "reject any solve that lowered the minimum",
// discarding 96% of them (see clearance_floor). When the caller can answer the exact question, ask
// it instead: at each control point, with the route's own tangent as the heading and the field
// gradient pointing away from the nearest obstacle, the body fits iff distance >= support_radius.
// A solve is rejected only if it turned a point that FIT into one that does not — a physical event,
// not a scalar dipping under a proxy.
```

### `route_optimizer_self_test`

```cpp
// (6a-ter) THE ACCEPTANCE TEST ASKS WHETHER THE BODY STILL FITS, NOT WHETHER A SCALAR DIPPED.
// The disc floor it replaces was the CIRCUMSCRIBED radius — the worst case over every heading at
// once — which in a real apartment sits above the clearance any route can achieve, so its second
// clause was permanently true and the guard collapsed into "reject any solve that lowered the
// minimum at all": 197 rejections in one live run, 96% of every solve, mean clearance 0.254 ->
// 0.237 m against a floor of ~0.45 m. All three cases below run the SAME solve and differ only in
// how big the body is, which is the whole point — feasibility is a property of the body, not of the
// number.
```

```cpp
// (8) E_gauge MUST NOT BE A BEHAVIOURAL KNOB. It is declared gauge-fixing — it removes a
//     reparameterisation freedom the objective is blind to — so a 10x sweep of it must leave the
//     GEOMETRY where it was. This is the check that would have caught the mis-specification the
//     exact-curvature experiment chased (see route_optimizer.h): here in open space the bending
//     form holds it to a few percent. ★It holds LESS WELL with obstacles present, where the
//     clearance term is also pushing (measured on a synthetic hairpin: tightest radius 0.118 ->
//     0.164 m across the same sweep). That residual coupling is a known limit of kappa ~ |d2 p|/h^2,
//     kept deliberately: the parameterisation-free alternative was measured on the real tour and
//     was worse on every axis.
```
