# Objects do not interpenetrate — a joint geometry prior in the shared engine (NI1)

Status: v1 (in-recursion profile term, R8–R11) built 12-11; v2 (ruling R12, estimate projection; R13) built 12-12; **v3 (owner
rulings R14–R16 of 12-12) Phase 1 built 12-12** on feat/ni1-non-interpenetration: the yaw out of the projection (R14), the atomic
solid write (R15), the cascade escapes, reach, memo. Phase 2 (R16, the data-only solid attribute) waits for a cortex reinstall. The
model section below is v3; v1 is summarised under "History".

## Intent

Two solid objects never share space. The shared countable engine does not use that fact when it fits geometry, so a
chair can be fitted INTO a table. Live evidence (tourN on main 6e941982, 12-11, graded with the live1212 GT): in pass 2,
chair_321, the node of CHAIR_0 (world −6.70, 1.67), has stored keyframes that jump between CHAIR_0 (0.13–0.18 m) and
the centre of TABLE_ROUND (−6.38, 2.27), one of them 0.02 m from the table's centre, and it ends 0.22 m from it. CHAIR_2's
node is fine (0.11–0.16 m). (An earlier reading that "every CHAIR_2 node sits on the table" came from grading against the
stale pre-12-09 GT; corrected 12-11.)

Owner, 12-11: "the chair cannot be onto the table. Can't we set that as a hard general prior 'objects do not
intersect'". This document states that prior in the model.

## What exists today (and why it is not enough)

- `common/exclusion/` (claims.h, exclusion.h): a neighbour's standing CLAIM on a volume. It weights EXISTENCE only:
  `p_unclaimed` scales a newcomer's birth evidence and a junior's occupancy evidence, and `explained_by_other` removes
  points inside another's claim from a fit (countable_fitter.cpp:1158). Claims are whole boxes, with seniority (the
  first claimant keeps the space). It never moves a pose.
- `common/ai_belief/foreign_box.h` (G3): a neighbour's published belief (pose, size, std) as a known surface of the
  FOREIGN DENSITY, so camera points and LiDAR returns on the neighbour have somewhere to go. It explains data, not state:
  nothing stops this object's box from overlapping the neighbour's.
- `common/ai_belief/parts_geometry.h` (K2a): one table gives each class its SOLID. Chair: seat, backrest, four legs.
  Table: the TOP slab only; the base under it is a support REGION, not a solid (TB1). Box-solid classes (bed,
  nightstand, fridge, hood): the whole fitted box over its body band.

## The model (v3: rulings R12–R16)

This is the same support as the engine's room containment, CW1 (countable_concept/src/countable_containment.h), with a
neighbour's solid in place of a wall: the REAL solids do not intersect. What changed in v2 is WHERE it acts.

**The recursive belief stays data-only.** Nothing of NI1 enters the GN recursion, P̄, P or the move statistic. CW1's walls
stay in the recursion as before. The **published** pose (the RT edge, width/depth/height, the mesh) is the estimate
projection (Simon & Chia) of the data-only state onto the support, recomputed from the data-only state on every publish and
never fed back into the prior. P is published unchanged (R3 holds by construction).

**The yaw is not projected (R14, owner 12-12).** The projection moves TRANSLATION AND SIZE only, x = (cx, cy, H, w, h). Every
object's yaw stays at its data-only value ŷ_o, an input of the problem, and the published yaw IS the data-only yaw, bit for bit.
The neighbour's yaw is a fixed input too. The prior on x_o is the Gaussian of the five given the yaw at its mean: precision
(P_o⁻¹)₅ₓ₅, mean x̂_o. Why: with the yaw free, F's only convex kinks sat in the relative yaw, and the agents' alternation stalled
on them (review A-C1): order-dependent fixed points (0.5 σ_yaw apart), a 3-agent stall, a period-2 limit cycle under simultaneous
updates, and 30–66 published-yaw flips per 10 s under an asynchronous schedule. With every yaw fixed, F is convex piece by piece
(below) and none of that exists. **The cost, accepted:** a pair that overlaps only because one of them is mis-turned stays
overlapping in yaw; it is separated by translation and size alone.

The joint problem over the objects of a room, each with its data-only mean (x̂_o, ŷ_o) and within-mode covariance P_o:

  F = Σ_o ½|x_o − x̂_o|²_{(P_o⁻¹)₅ₓ₅} + Σ_{o<o′} Σ_pairs ½ p(x_o, ŷ_o; x_o′, ŷ_o′)² / σ_s²

p is the SAT penetration depth of a pair of parts (below); σ_s = Model.ModelSigmaM, the surface error the data carry (0.010 m in
every countable class). Each agent owns one block and solves it against its neighbours' PUBLISHED solids, held fixed (R13):

  x_pub = argmin_x ½|x − x̂|²_{(P⁻¹)₅ₓ₅} + Σ_nb Σ_pairs ½ p(x, ŷ; θ_nb,pub)² / σ_s²        (F_o)

That is one block of a block-coordinate descent on F. Its stationarity is the o-th row of F's KKT system,
(P_o⁻¹)₅ₓ₅(x_o − x̂_o) = −Σ (p/σ_s²) ∇_o p, with the same multiplier p/σ_s² seen from both sides of a pair. So the joint minimiser
of F is a fixed point of the agents' solves, in any order (Gauss–Seidel) or simultaneously (Jacobi), and asynchronously. Linearised on one active pair (gradients n_o, n_o′; g = nᵀPn), one solve
moves agent o by a = s_o(p̂ − b) with s_o = g_o/(g_o + σ_s²). The fixed point is

  a = g_o · p̂ / (g_o + g_o′ + σ_s²),   with residual depth σ_s² · p̂ / (g_o + g_o′ + σ_s²).

**The separation splits in proportion to the covariances** (equal σ ⇒ equal shares; σ_s → 0 ⇒ nᵀP_o n / nᵀ(P_o + P_o′)n),
whatever the per-update strength of either agent's data. A Gauss–Seidel round contracts the error by s_o·s_o′ < 1 (a Jacobi step
by √(s_o·s_o′)), so the alternation converges geometrically (ρ ≈ 0.86–0.92 for chair/table σ of 3 cm against σ_s = 1 cm; a published change of a few cm settles in a
few tens of publish cycles).

Why the neighbour is held FIXED, not profiled. R12's first draft profiled the neighbour's six DOF, δ ∈ R⁶, around its
published pose with its published Σ_nb. But the neighbour's published pose is already its own projection: it has yielded its
share. Profiling it again lets it yield a second time. The alternation's fixed point is then a = s′(p̂ − b) with
s′ = g/(g + g′ + σ_s²): p̂/3 each at equal σ, with p̂/3 still penetrating. The published poses never become legal, and the split
is not the covariance share. Profiling the neighbour is right only about its DATA-ONLY mean, which is not on the graph. Held
fixed, the neighbour's published covariance, and its front-mode marginal yaw std, does not enter this agent's solve at all. The
neighbour's share is decided by its OWN agent, with its own within-mode P. That removes v1's three defects by construction:
- no ratchet: θ̂ is data-only, and the projection is recomputed from it;
- no jump at SAT axis switches: there is no first-order v term, and F_o and its minimum are continuous in θ̂ and θ_nb;
- no softening by an undecided front: the marginal yaw std is never read.

A neighbour whose agent does not project (a legacy agent, or NonInterpenetration off) never yields. This object then takes the
whole separation, which is what that neighbour's fixed published pose demands.

**The wrong-mode neighbour (review A-I2), accepted under R13.** A neighbour that publishes the wrong quarter-turn of its front with
a sharp within-mode σ is held at THAT pose, and this object is pushed out of a solid that is not there. In the reviewers' p_front
scene (a nightstand 2.5 cm beside a table's long side, the table published a quarter-turn off at within-mode σ 1 cm) the
nightstand is pushed **12 cm** (4σ) at the BCD fixed point, F 11.8 nats, where the mode flip explains the overlap for 0.69 nats.
The projection reads the neighbour's published pose, never its mode posterior, so it cannot take the flip. Accepted: the
alternative (the neighbour's modes as candidates) would make this agent's projection decide another agent's front.

**The global minimum of F_o.** p² = max(0, min_k o_k)² = min_k (o_k)₊² over the SAT axes, and −|n·d| = min(±n·d) inside each o_k.
With both yaws fixed each o_k is AFFINE in x (the radii linear in w, h; the centre offset in cx, cy and the parts' offsets x_f·w,
y_f·h; the z depth in H). So F_o is the minimum of finitely many smooth CONVEX pieces, each the quadratic prior plus Σ(affine)₊²,
and every kink is concave (a min), where no minimiser sits. (v2's convex own-yaw kinks, and the yaw bracket that enumerated them,
are gone with the yaw.) A global minimiser is the minimiser of one convex piece, reached by Levenberg–Marquardt from any start in
its basin. The starts are:
- x̂;
- for every pair penetrating at x̂, the ten single-axis escapes (each footprint normal and z, to either side);
- **the cascade** (review A-I1): at the best point so far, the ten escapes of every pair that penetrates THERE, repeated while the
  best point moves. An escape out of one neighbour can land in another that x̂ did not touch (the reviewers' p_global2 scenes: with
  the yaw held, iteration 112 missed by 0.43 nats without it).

This covers every basin a chain of single-axis escapes opens. It is not a proof for many interacting pairs; it is checked against
a brute-force multistart (interpenetration_test: projection_global, cascade_escape, the steepest point of the continuity sweep;
the scratchpad sweep of 120 random 2–4-neighbour scenes: 0 misses, worst gap 1e-14).

**The published pose is discontinuous at escape ties (review A-I3).** E = min F_o is continuous in (x̂, θ_nb): every piece is. Its
argmin is not: where two escapes tie it jumps between the tied basins. A 0.5 m box centred over a 0.6 m neighbour publishes
cx = −0.549 for θ̂ cx = −0.0001 and +0.549 for 0.0000: 1.1 m for a 0.1 mm move. That is a projection onto a non-convex set; nothing
smooths it, and nothing should. Consumers see a jump of the published pose only when the data sit on the tie.

**Reach.** A candidate for the minimum has F_o(x) ≤ F_o(x̂) =: F₀, so ½|x − x̂|²_{P⁻¹} ≤ F₀: each coordinate within √(2F₀P_kk) and
the centre within √(2F₀λ_max(P_xy)) of x̂ (a marginal's Mahalanobis length never exceeds the joint's). The own solid at any such x
lies in the disc about ĉ of radius √(2F₀λ_max(P_xy)) + r_max (r_max the farthest part corner at w_max = ŵ + √(2F₀P_ww), h_max likewise;
the yaw is fixed, so every corner is linear in w, h). A neighbour none of whose boxes' circumscribed discs meet that disc cannot
penetrate any candidate and is left out of the solve: a derived bound, the minimum unchanged. The LM path has fewer residuals,
so θ_pub may differ in its last bits (rounding level; test (f) found them equal on its scene, and the reviewer's 1500 random
scenes found the same minimum with rounding-level differences). An infinite F₀ (θ̂ outside the model's support) bounds nothing:
every neighbour is kept.

**Memo.** x_pub is a deterministic function of (θ̂, P, the own solid table and base, σ_s, the neighbours' published solids). The
agent keeps the last inputs bit for bit (rc::interp::ProjectionMemo on the instance) and returns the stored answer when they recur:
exact, no threshold. A parked object among parked neighbours solves once (reviews B-I3, C-I3: the bed recomputed 28.7 ms per cycle
on identical inputs).
- Hard in the world, soft in the estimate. The published depth that remains is what the surface error explains: at the minimiser,
  Σ½p²/σ_s² ≤ F_o(θ_pub) ≤ F_o(θ_L) = ½|θ_L − θ̂|²_{P⁻¹} for every legal θ_L, so max p(θ_pub) ≤ σ_s·|θ_L − θ̂|_{P⁻¹} (the published
  pose's legality bound; exactly σ_s²p̂/(σ_s² + g) on one linear pair). Nothing is clamped; no threshold or fitted constant enters.
- **The profile, not the marginal** (unchanged from v1). The fixed-point set is exactly "no penetration": apart, touching and
  tucked objects publish their mean, bit for bit.
- Hanging classes (hood) translate with their top: the own underside is re-evaluated at every evaluated H (ZBase), and a
  hanging neighbour's solid sits on [H − e, H].
- **Who yields: the covariances decide.** v1 said "the less certain object yields". That was wrong for v1 (in the
  recursion, yield followed per-update data strength). Under v2 it is right in the precise sense above: the published
  separation splits as g_o : g_o′, the covariance each object has along the direction that separates them.
- Cost (measured): 0.15–1.2 ms per projection with one penetrating pair (v2 scratchpad bench); the p_cpu chair against a table and
  a bed (+ a nightstand), four penetrating pairs: 3.4–4.3 ms, 81 LM runs in 3 escape rounds (v2 with the yaw kinks: 15–19 ms, 209
  runs). 0 when apart (early exit); a memo hit costs the key comparison (< 1 µs). Logged live once every 10 s per agent
  ([NI cost], with memo hits).
- Hook: CountableFitter::project_published, called by the worker every cycle just before the publish (not only on an
  update: a parked object keeps answering its neighbours' moves). The scene graph publishes rc::published_state(inst).
  Mask/support point selection, association, the ROI projection and every internal decision keep the DATA-ONLY state. The
  projected pose is NOT used as a linearisation point for point selection. Selecting points with the constrained pose would
  make the data-only belief's evidence a function of the neighbours' published poses. The constraint would then leak back into
  the recursion through data association, which is the coupling R12 removes; and the share test (the data-only state
  bit-identical with NI on and off) would no longer hold.

### History (v1, rulings R8–R11)
v1 put the profile term E = min_δ [Σ½p(yaw_nb + δ)²/(σ_s² + v₋ᵧ) + ½δ²/σ_y²] inside the GN recursion. It was in the energy and the
move statistic, not in P, with the neighbour's yaw profiled and its other five DOF pushed through to first order (v₋ᵧ). The
final review and the owner (12-12) found three structural defects:
- the prior re-centres on the last pushed mean, so a misplaced chair dragged a correct table 0.8σ (a ratchet);
- the published yaw std is the front-mode marginal (≈1.9 rad), which softened the term ~1000×;
- v₋ᵧ changes branch at SAT axis switches, so E jumped 0.16–0.20 nats.

R12 replaced v1 with the projection above.

### History (v2 → v3, rulings R13–R16)
v2 projected all six DOF. The 12-12 maths review (A) found the relative-yaw kinks made the agents' solve order-dependent, a
3-agent stall and a Jacobi limit cycle; the integration review (B) and the live/CPU review (C) found the 5 cm RT band left the
graph with stale centres and fresh extents, and the projection recomputed every cycle on identical inputs. The owner ruled R14
(yaw out), R15 (atomic solid write) and R16 (publish the data-only solid for the neighbours' recursion); the controller ruled
the memo, the reach restriction, the rate-limited non-PD log and the two documented costs above.

## Follow-ups (owner 12-13)

Live tours (tourNA, 1edba38c) published table moves of 0.7–1.5 m, 2.6–5.5 σ. That is the MAP under the model: TABLE_ROUND was
modelled as a square top whose corners sit (√2 − 1)·r ≈ 0.25 m outside its true edge, over the tucked-in chairs. Four follow-ups.

**F1. Round outlines.** A [[shape.part]] row may say `outline = "variant"` (the table top does): its footprint is a box for some
objects of the class and a disc for others. The size mixture states the share per type: `round_frac` on a [[prior.size_mixture]] row
(table: `dining_square_round` 0.5, an uncited convention like the row's own rect : square/round split; every other row 0).
P(disc | w, h, H) = Σ_k r_k·round_frac_k, r_k the components' responsibilities at the object's size (rc::manifest::round_share): the
size mixture is what selects the variant, continuously. The own agent evaluates it at its DATA-ONLY size (an input of the solve, like
the yaw); a neighbour evaluates it from the class manifest at the published size, so both sides of a pair apply one rule and no new
attribute is needed. Size cannot tell a round table from a square one of the same size, so P(disc) is at most the pooled row's share
(0.48 for a 1.2 m square top).
- **The choice: an exact rounded box, not an octagon of boxes.** The solid is the outline mixture's MEAN: a box whose corners are
  rounded with radius ρ = P(disc)·½·min(w, h) — on the diagonal exactly the mean of the box corner and the disc's arc; P(disc) = 1 is
  the disc (a stadium when w ≠ h), 0 the box bit for bit. A rounded box is its inner box ⊕ a disc of radius ρ, so two of them
  penetrate by p_SAT(inner) + ρ_a + ρ_b when the inner boxes overlap and by ρ_a + ρ_b − dist(inner_a, inner_b) when they do not: exact,
  continuous (both branches give ρ_a + ρ_b at contact), one rectangle–rectangle distance. An octagon is not a union of boxes at one
  yaw (every part here shares the object's axes); a stepped union over-claims at its notches' outer corners, under-claims at the inner
  ones, and multiplies the pairs. The global-minimum argument holds: −dist is a min over directions of affine functions, so p stays a
  min of affine pieces; the projection adds one escape per rounded pair along the centre line (a vertex–arc contact has no face
  normal), and is checked against a brute-force multistart (ni_followup_test).
- Scope: the non-interpenetration solid only. The camera SDF, the beam parts, the carve and the size prior keep the box (the size
  prior never reads `round_frac`: its moments are bit-identical).
- Both sides of a pair evaluate P(disc) at the object's DATA-ONLY size: the own agent at θ̂, a neighbour from the `data_solid` the
  object publishes (ForeignBox::belief_size; the published size only for a legacy agent without one), so the outline and the pair
  variance below are one number from either side and the KKT multiplier p/σ² is shared.

**F2. Per-part shape error σ_s.** σ in ½p²/σ² is the error with which the parts' model surfaces stand for the real ones: the data's
surface error σ_s = Model.ModelSigmaM (1 cm, every part) plus each part's own SHAPE-MODEL error. An outline-variant part is the mean of
two outlines, so a pair's depth is the mean of the two variants' depths and carries their Bernoulli spread,
Var = P(1 − P)·(p_box − p_disc)², evaluated at θ̂ and the neighbour's published pose (an input of the solve, like the yaw): the pair's
variance is σ_s² + Var_a + Var_b (rc::interp::outline_var). Derived from the part geometry and the mixture, no fitted number. At a
corner the variants differ by up to (√2 − 1)·ρ_max, so a corner overlap only the box has buys a small move: a chair pressed 6 cm into
the corner of a 1.2 m near-square top (P(disc) 0.47) moves the table 0.21 σ, against 1.74 σ with σ_s alone (ni_followup_test). Along a
face the outlines coincide, Var = 0, and the contact keeps σ_s (the same scene on the long edge: 1.73 σ, unchanged). Every other part
adds 0. The legality bound becomes max p_i ≤ σ_i·|θ_L − θ̂|_{P⁻¹} with each pair's own σ_i, and the share/contraction bound (R18)
whitens each pair's row by its σ_i.
- **Deviation from the ruling's wording, flagged.** The owner asked for σ_s "per part". A part-wide constant (the corner's spread,
  P(1 − P)·((√2 − 1)·ρ_max)²) was built first and measured: it softens every FACE contact of that part too. A 1.2 × 0.8 table
  (P(disc) 0.23, part σ ≈ 7 cm) then held a straddling chair's published backrest 19.5 mm into its long edge instead of 1.9 mm
  (interpenetration_test (2)), and the alternating chair/table pair left about 4 cm of overlap instead of 0.4 cm ((6)). The error is
  still the part's own (its outline's), located where the contact is.

**F3. LTOM stores the raw pose.** ltom_agent's graph reader (graph_sightings.cpp) takes a keyframe's x, y, yaw and extents from the
node's `data_solid` when present and well formed, carried from the RT parent's frame into the room; the RT otherwise. The variances
stay the RT's (P is published unchanged). A remembered object is where its data put it, not where a neighbour pushed its published
solid.

**F4. The move's uncertainty in the log.** The [NI] line adds |Δ|, √(nᵀCn) along the move (n = Δ/|Δ|, C the five-DOF covariance
given the held yaw: the projection's prior), the move's length in that σ, and the per-axis z-scores Δ_k/√C_kk
(Projection::move_*).

## Publishing the solid (R15)

What a neighbour reads of an object — the room→object RT translation + yaw and width_m / depth_m / height_m — must be ONE solid.
v2 wrote the extents and the mesh on a 3 mm / 5 mrad gate but the RT pose on a 5 cm corner-motion band. **The band did not just
stop the alternation short of the split:** a projected share below 5 cm (typically 1–3 cm) never reached the RT while the extents
did, so neighbours read a stale centre with fresh extents, a solid that was never any state of the object; the agents' block solve
ran on poses that were not its iterates, and written poses kept penetrating 2.9–4.7 cm (review A-C2; live, tourS: a 1–1.3 cm chair
share never written, about 1.5 cm overlap left on the graph). v3 (R15) writes the RT translation, the yaw, w/h/H and the mesh
**together, from the same published state, whenever a footprint point or an extent moved more than the gate's resolution**
(countable_solid_write.h). The pose part is the corner-motion metric |Δc| + ½·diag·|Δyaw| (review I1; rc::rtcov::rt_pose_moved's
statement), not a separate yaw step. The resolution e is that of what is published (R18, owner 12-12, replacing R17):

- **Normal motion** (no projection active): e = 3 mm, the gate that already froze the mesh against viewer jitter, no new constant.
- **Adjusting** (a pair penetrates at θ̂, so θ_pub ≠ θ̂): e = (1 − ρ)·3 mm, ρ = √s_o (Projection::rho_bound). s_o = μ/(μ + σ_s²),
  μ = λmax(J C Jᵀ) with J the depth Jacobian of the pairs penetrating at θ_pub over the five non-yaw DOF and C their covariance
  given the held yaw: the fraction of a neighbour's move along the contact this block follows (one pair: g_o/(g_o + σ_s²)). The
  agents' map contracts by ρ ≤ √(s_o s_o′) ≤ √s_o per round, a bound each agent states alone. Why (1 − ρ): the neighbours project
  against this solid as written, so the agents iterate through the gate, and a gate holding back up to e leaves the written fixed
  point within e/(1 − ρ) of the true one — 3 mm, the normal-motion resolution. A plain 3 mm gate froze the descent up to
  3 mm/(1 − ρ) away: 0.5 σ, order- and schedule-dependent (review v3-P1 C1: table share 0.77 vs 4.39 cm, MAP 2.57 cm). R17's
  solver-resolution gate sat below the float ulp at room coordinates; with θ̂ changing every update (live: no memo hits) it
  rewrote RT + mesh at 10–20 Hz for ever (final review v3.1 I1), and on an asynchronous schedule the floats held a period-2
  cycle. At (1 − ρ)·3 mm the writes stop within ⌈log(e_σ/((1 + ρ)e₀))/log ρ⌉ + 1 write rounds (test (d)).
- The first write after an adjusting one (the release) is compared at the finer of the two resolutions.

The 5 cm RT band is retired for countable objects only (hood,
table, cabinet agents keep theirs). The write waits for the room node: without it nothing of the solid is written that cycle. DSR
has no multi-element transaction: the node update (extents, mesh) and the RT edge are two operations in the same cycle, so a
neighbour reading between them for a few µs can still see one of each; the next read is consistent.

## The data-only solid for the neighbours' recursion (R16, Phase 2 — needs a cortex reinstall)

The neighbours' RECURSION reads this object today through its published (projected) solid: the G3 foreign density
(refresh_neighbours), the exclusion claims (explained_by_other), existence/birth p_unclaimed and the rests_on support base (review
B-I1). That feeds NI back into their data-only beliefs. R16: publish the data-only solid as a node attribute and let those four read
it; the NI projection itself keeps reading the published solid (R13), and consumers (controller, LTOM, viewer) keep the RT.

**Every agent's claims (final review v3.1 I3).** The exclusion claims are read by every concept agent, not only the countable ones:
cabinet, bottle, door, hood, table and refrigerator weigh their own birth, existence and fit by them. The swap from the projected
solid to `data_solid` therefore lives in the one claims reader, rc::exclusion::foreign_claims (common/exclusion/exclusion.h, the
pure half in common/exclusion/data_solid.h), not in the countable agent. Planners and NBV read collect_graph_obstacles (the RT) and
keep the projected solid: they plan around what is published. The data solid is stated in the frame of the node's RT parent
(final review M1): used as is when that parent is the current room (the claims' frame), carried through room ← parent otherwise,
and left at the published solid when that transform does not resolve. Test: door_concept/tests/test_foreign_claims_data_solid.cpp (a
standalone DSRGraph: a node with a data_solid claims it exactly, a node without keeps its RT, the obstacle walk keeps the RT, and a
node hung from another room claims its data solid carried through room_1 ← room_2).

## Merge note: what changes with NonInterpenetration = false (final review v3.1 I2)

R15 and R16 are not gated by the flag (owner: R15 stays unconditional). A countable agent built from this branch with
`NonInterpenetration = false` therefore does NOT behave as main does:

- **The RT pose is written on the 3 mm corner-motion gate**, together with width/depth/height and the mesh (countable_solid_write.h),
  instead of main's 5 cm RT corner band (rc::rtcov::rt_pose_moved) plus a separate 3 mm / 5 mrad dims gate. So the RT edge is
  rewritten for any footprint-point move above 3 mm (more RT writes than main; the extents and the RT never disagree).
- **Nothing of the solid is written before the room node exists**: main wrote width/depth/height (and the mesh) even when the RT
  edge could not be written for lack of a room; this branch writes the whole solid or none of it in that cycle.
- **`data_solid` is written** (on its own 3 mm gate) on every countable node. With the flag off it equals the published solid, so
  every reader (the claims of every agent, G3, the support base, the M4 seed) gets what it got from the RT.

With the flag on (every class's config ships `true`), the adjusting regime adds the (1 − ρ)·3 mm gate (R18) while a projection
is active.

## Why parts, not boxes

A chair pushed under a table overlaps the table's BOX (its seat is under the top) and its footprint (the plan view)
overlaps the table's. A box-level rule would push every tucked-in chair out, which is wrong. The solids are what cannot
meet: the table's top slab against the chair's seat, backrest and legs. A tucked chair's seat (about 0.45 m) passes
under the top's underside (about 0.70 m), so p = 0 and it costs nothing. A chair fitted at the table's centre puts its
backrest (top about 0.85 m) through the slab, so p > 0 and it is penalised. The same rule leaves a hood over a worktop
(z-disjoint) and a bottle standing on a table (touching, p = 0) alone.

## Scope

- Shared engine only (countable_concept and everything that runs it: chair, table, nightstand, bed, toilet,
  refrigerator, hood), through the fitter's existing neighbour read (`neighbours_of`, countable_fitter.cpp:543).
  ForeignBox gains the neighbour's class so its solid comes from that class's manifest table (parts_geometry.h). The projection
  reads only the neighbour's published pose; R16 adds one attribute, the data-only solid, for the neighbours' RECURSION (Phase 2).
- Doors, walls and room: out. Walls already enter through the room's known surfaces.
- Existence: unchanged in v1. `p_unclaimed` keeps weighting birth and occupancy. Making the existence weight the same
  integrated P(no overlap) would unify the two. That is v2, after checking it does not double-count.

## Non-goals and anti-goals

- No identity change: merging two nodes of ONE object is the association's job. The term must not push apart two nodes
  that are the same chair (see Open 1).
- No room-context class prior and no detector top-3 (that is NS1, a separate decision).
- Anti-goal: the term must not move a correctly fitted object that is merely touching or tucked under a neighbour.
  Test 1 below guards it.

## Step 0, before building

Confirm the CHAIR_2 mechanism from the tourN/tourNw logs. Either the chair's mask took in the table top, so its cloud's
centre sits on the table, or the association put a table-top detection into the chair track. The term fixes the
geometry in both cases (the chair cannot sit in the slab), but if the second is true, the association also needs a
look. The answer decides whether NI1 alone is enough for the live case.

## Tests (synthetic, red first) — v2, then v3

interpenetration_test. "Red" is the same file compiled with -DNI_RED_OLD against the v1 code (418486b5). That build publishes the
recursive mean, with v1's term in the recursion.
1. **Tucked chair stays.** Clean data. The published pose == the mean, bit for bit, and the belief with NI on == off.
2. **Straddle (R7) on the published pose.** Dirty data from the straddling start. The data-only fit still crosses the slab
   (p̂ > 0: R12's stated cost). The published pose moves out (+y) and is legal: p ≤ σ_s|θ_L − θ̂|_{P⁻¹} at the nearest legal pose.
   The same holds at function level, with the centred chair (the global projection takes the cheaper sideways escape; v1's "H
   only" was its local gradient).
3. **Not in the recursion (R12, R3).** The belief (mean, Σ, joint P) with NI on == off, bit for bit. (v1's test 3 on the
   per-update push vs the table std, and its conflict equilibrium, tested the in-recursion term and are deleted.)
4. **Projection basics.**
   - Apart objects: θ_pub == θ̂ bit for bit, E = 0.
   - Closed form on one linear pair with a correlated P: Δθ = −Pn·p̂/(σ_s² + g) and p_pub = σ_s²p̂/(σ_s² + g), within the solver's
     derived resolution.
   - Global minimum against a brute force: 400 random LM starts plus a 2-D grid, at 15 penetrating sweep points.
5. **Unrelated pairs untouched.** A nightstand beside a bed and a hood over a worktop: published == mean, and on == off, bit for
   bit.
6. **Two beliefs, alternating (replaces v1's mirror push).** A chair with dirty data and a table with clean data, each projected
   against the other's last published pose, one block per cycle as the agents run.
   - (a) The table's data-only belief with NI on == off, bit for bit.
   - (b) The data-only states converged (one cycle moves each by < tol_sigma·σ).
   - (c) The table's published displacement equals its covariance share g_t·p̂/(σ_s² + g_t + g_c), taken from the data-only mean
     with the covariance of the five conditional on the yaw (every yaw is held, R14). The tolerance is the contraction's a-posteriori
     bound ρ/(1−ρ)·|last change| plus the solver resolution, summed over the scene's residuals (its part pairs).
   - (d) The deviation does not grow from N = 40 to 120.
7. **Continuity across SAT axis switches (issue 3).** The reviewer's c/d scene, with the neighbour's five other std non-zero. Every
   step is within the derived bound h·Σp/σ_s² + m·h²/(2σ_s²). The largest |ΔE| per step shrinks with the step (1e-3 → 1e-4 → 1e-5),
   and the steepest point agrees with brute force.
8. **Front mode (issue 2).**
   - (a) A neighbour publishing a 1.9 rad marginal yaw std gives a projection bit-identical to the same neighbour at 0.01 (v1: E 1.86 vs
     0.0035).
   - (b) Two boxes alternating: the fixed point is the closed-form covariance split with the undecided neighbour's WITHIN-mode P.
9. **Hanging H column.** The hood's underside is 2 cm into a box. The projection raises H by P_HH·p̂/(σ_s² + P_HH) (closed form),
   and a hanging neighbour's solid sits on [H − e, H].

10. **v3 (red = the same file compiled with -DNI_RED_V2 against a05c8473, scratchpad red_run.txt: 39 FAILs).**
   - (a) Jacobi (simultaneous) updates, p_jac2 (chair over a table, yaw 0.02/0.05/0.1 off) and p_jac3 (+ a nightstand): the iteration
     reaches a fixed point (one round moves nothing beyond the block solver's resolution), the yaws are the data's bit for bit, and
     the fixed point is the joint MAP of the translation/size problem (an independent joint LM over the 5n DOF), within the
     contraction's a-posteriori bound ρ/(1−ρ)·|last step| + resolution. v2: no fixed point in 5000 rounds.
   - (b) Order independence, p_kink2 (6 scenes): chair-first and table-first Gauss–Seidel reach the joint MAP within their bounds.
   - (c) Asynchronous, p_async (100/130 and 100/333 ms, ±10 ms jitter): over the last 10 s the published poses do not move beyond
     the resolution, the yaws are the data's, the pose is the joint MAP. v2: yaw flips, a 0.043 σ spread.
   - (d) Atomic write and the adjusting gate (R15, R18), the reviewer's p_gate2 / p_gate_async scenes (σ_xy 1–10 cm) at LIVE room
     coordinates (cx, cy ≈ 2.7, 3.4 m, where the float ulp is 0.24–0.48 µm): two agents project against each other's solid AS
     WRITTEN (floats) and write through the agent's gate, Gauss–Seidel in both orders and the asynchronous schedule of (c) at three
     phase offsets. Each run lasts until the graph is quiet. Asserted: never mixed; the graph goes quiet (every schedule), within
     the gate's held-back bound of the published states, and for Gauss–Seidel within K = ⌈log(e_σ/((1 + ρ)e₀))/log ρ⌉ + 1 write
     rounds; the written fixed point is the joint MAP within (held + q + res)/(1 − ρ) (held: the gate's e in σ; q: the float's
     ½ ulp; res: the block solver's resolution; ρ the scene's measured contraction). (d4) θ̂ redrawn every update — a few float
     ulps, and N(θ̂, P) — with the writes bounded by the data's motion: W ≤ κ·Σ|Δθ̂|/((1 − ρ)e) + 2 (the block solve is
     nonexpansive in θ̂ in the P-metric on a piece; κ = max √cond(C)). Red against a1057c62 (3 mm gate: 0.5 σ off the MAP) and
     4232d623 (R17: never quiet at room coordinates). Also I1: a yaw change writes iff ½·diag·|Δyaw| > 3 mm.
   - (e) Cascade escape, p_global2 iterations 131 and 112: E ≤ a yaw-held brute force (300 Gaussian LM starts + a 41 × 41 grid), the
     yaw ŷaw. Without the cascade (scratchpad build), 112 is red: E 2.499 vs 2.073.
   - (f) Cost and memo, p_cpu (4 penetrating pairs): ms reported; a memo hit on bit-identical inputs (identical answer, no solve), a
     re-solve on a 1-ulp change, a 10 m neighbour out of reach and the same answer without it (equal on this scene; in general the
     same minimum up to rounding, see Reach).

No pass bound is set from a measurement. Bounds are exact equalities, derived inequalities, or the solver's stated resolution
(kLmTol, the central-difference rounding ε/kStep).

## Open questions for the owner

1. **Same-class pairs.** Apply the term between two chairs? Physically yes, but two nodes on ONE chair (pass 2 had two
   at the table) are an identity error that merge should fix, and the term would instead hold them apart side by side.
   Proposal: v1 applies it across classes only. Same-class pairs get it only once the association has judged them
   distinct.
2. **Contact.** Resolved by the profile form: touching costs exactly 0, so there is no push at contact. (The first
   draft's smooth −log Φ, approved 12-11, is replaced: it is the marginal that CW1 and the 11-24 ruling rejected for walls.)
   NI1 still skips a pair that OF1 holds as support (a supported object's support is OF1's model).
   ⚠ **One-sided (M1, latent).** The exemption is the SUPPORTED object's: a rests_on object skips its supporter (its
   support_ids), but the supporter does not know it carries anything and still tests the resting object, pushing its own
   top DOWN out of the cup's base. Latent: no live class is rests_on. Fix when one is: publish the support edge and let
   the supporter skip what rests on it (rc::interp::ni_pair).
3. **v2 existence.** Replace `p_unclaimed` with the integrated P(no overlap)? Later, if v1 works.
4. **Front-mode ambiguity.** Resolved by v2 (R12): the neighbour is held at its published pose, so its marginal yaw std (the
   quarter-turn spread) is never read; each agent yields with its own within-mode P. No new attribute is needed. A further step,
   not taken: the own agent could treat its own front modes as candidates in its projection (−log π_m each). That would make
   penetration evidence about the own front. It would publish a quarter turn the front resolver has not adopted, so it stays out
   (resolve_front owns the mode).
5. **R12 residual cost (flag).** The recursive belief can still drift into a neighbour; only the published pose is legal. The
   chair_321 mask-swallow loop (Task 0) is not damped inside the filter.
6. **Publish dead-band.** Resolved by R15 (above). The v2 sentence here ("the alternation can stop up to that band short of the
   split") understated it: the written poses kept penetrating 2.9–4.7 cm, and the written solid mixed a stale centre with fresh
   extents. The countable RT band is retired; the whole solid shares one gate: 3 mm (corner motion and extents) in normal motion,
   (1 − ρ)·3 mm while the projection is active (R18).
