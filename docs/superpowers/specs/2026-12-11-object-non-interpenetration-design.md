# Objects do not interpenetrate — a joint geometry prior in the shared engine (NI1)

Status: v1 (in-recursion profile term, R8–R11) built 12-11; **v2 (ruling R12, estimate projection) built 12-12** on
feat/ni1-non-interpenetration. The model section below is v2; v1 is summarised under "History".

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

## The model (v2, ruling R12)

This is the same support as the engine's room containment, CW1 (countable_concept/src/countable_containment.h), with a
neighbour's solid in place of a wall: the REAL solids do not intersect. What changed in v2 is WHERE it acts.

**The recursive belief stays data-only.** Nothing of NI1 enters the GN recursion, P̄, P or the move statistic. CW1's walls
stay in the recursion as before. The **published** pose (the RT edge, width/depth/height, the mesh) is the estimate
projection (Simon & Chia) of the data-only state onto the support, recomputed from the data-only state on every publish and
never fed back into the prior. P is published unchanged (R3 holds by construction).

The joint problem over the objects of a room, each with its data-only mean θ̂_o and within-mode covariance P_o:

  F = Σ_o ½|θ_o − θ̂_o|²_{P_o⁻¹} + Σ_{o<o′} Σ_pairs ½ p(θ_o, θ_o′)² / σ_s²

p is the SAT penetration depth of a pair of parts (below); σ_s = Model.ModelSigmaM, the surface error the data carry (0.010 m in
every countable class). Each agent owns one block and solves it against its neighbours' PUBLISHED solids, held fixed:

  θ_pub = argmin_θ ½|θ − θ̂|²_{P⁻¹} + Σ_nb Σ_pairs ½ p(θ, θ_nb,pub)² / σ_s²        (F_o)

That is one block of a block-coordinate descent on F. Its stationarity is the o-th row of F's KKT system,
P_o⁻¹(θ_o − θ̂_o) = −Σ (p/σ_s²) ∇_o p, with the same multiplier p/σ_s² seen from both sides of a pair. So the joint minimiser of
F is a fixed point of the agents' alternating solves. Linearised on one active pair (gradients n_o, n_o′; g = nᵀPn), one solve
moves agent o by a = s_o(p̂ − b) with s_o = g_o/(g_o + σ_s²). The fixed point is

  a = g_o · p̂ / (g_o + g_o′ + σ_s²),   with residual depth σ_s² · p̂ / (g_o + g_o′ + σ_s²).

**The separation splits in proportion to the covariances** (equal σ ⇒ equal shares; σ_s → 0 ⇒ nᵀP_o n / nᵀ(P_o + P_o′)n),
whatever the per-update strength of either agent's data. A round contracts the error by s_o·s_o′ < 1, so the alternation
converges geometrically (ρ ≈ 0.86–0.92 for chair/table σ of 3 cm against σ_s = 1 cm; a published change of a few cm settles in a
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

**The global minimum of F_o.** p² = max(0, min_k o_k)² = min_k (o_k)₊² over the SAT axes, and −|n·d| = min(±n·d) inside each o_k.
So F_o is the minimum of smooth pieces, each a quadratic plus Σ(affine)₊² in (cx, cy, H, w, h) at a fixed yaw. Its only CONVEX
kinks are in the own yaw, at Δ ≡ 0 (mod π/2) relative to a neighbour. Every other kink is concave (a min), where no minimiser
sits. So a global minimiser is either:
- a stationary point of one smooth piece, reached by Levenberg–Marquardt from a start in its basin; or
- on a convex own-yaw kink, reached by LM with the yaw pinned there.

The starts are:
- θ̂;
- for every penetrating pair, the ten single-axis escapes (each footprint normal and z, to either side);
- every convex kink inside the derived bracket |yaw − ŷaw| ≤ √(2F_o(θ̂)P_yy), pinned and then polished free.

This covers every basin that one pair's escape opens. It is not a proof for many interacting pairs; it is checked against a
brute-force multistart (interpenetration_test: projection_global, and at the steepest point of the continuity sweep).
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
- Cost (measured, scratchpad bench on the chair/table scenes): 0.15–1.2 ms per projection with one penetrating pair (11–23
  LM runs); 0 when apart (early exit). Logged live once every 10 s per agent ([NI cost]).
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
  ForeignBox gains the neighbour's class so its solid comes from that class's manifest table (parts_geometry.h). There is
  no new graph attribute (v2 needs none: the neighbour's published pose is all it reads).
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

## Tests (synthetic, red first) — v2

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
   - (c) The table's published displacement equals its covariance share g_t·p̂/(σ_s² + g_t + g_c), taken from the kink-conditional
     anchor when a yaw sits on its convex kink. The tolerance is the contraction's a-posteriori bound ρ/(1−ρ)·|last change| plus the
     solver resolution.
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
6. **Publish dead-band (flag).** write_rt_pose suppresses RT updates below 5 cm of corner motion. A neighbour reads the last
   WRITTEN pose, so the alternation runs on dead-banded poses and can stop up to that band short of the split. That is existing
   behaviour, not changed here.
