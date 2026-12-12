# Objects do not interpenetrate — a joint geometry prior in the shared engine (NI1)

Status: DRAFT for owner review, 2026-12-11. Nothing built.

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

## The model

This is the same model as the engine's room containment, CW1 (countable_concept/src/countable_containment.h), with a
neighbour's solid in place of a wall. The REAL solids do not intersect: a hard support. Two errors separate this object's
fitted solid from that support: its own surface error N(0, σ_s²) (σ_s = Model.ModelSigmaM, the σ the camera points and
LiDAR already carry), and the neighbour's published belief N(θ̂_j, Σ_j). Its error on the other five DOF (cx, cy, H, w, h)
is pushed through the geometry to first order, v_j = Σ_{k<5} (∂p/∂θ_j,k · σ_j,k)² (as foreign_box.h pushes std through its
SDF); its YAW error δ (σ_y its published yaw std) is PROFILED, as CW1 profiles the wall's error (task-3 ruling R9: the
penetration's |·| geometry has a V-kink at aligned yaws, which a first-order push cannot see and a marginal would turn into
a push on the legal side). With p ≥ 0 the penetration depth of the two solids, the PROFILE (MAP) likelihood under the
support, jointly over the real surfaces, is

  E = min_δ [ ½ · p(yaw_j + δ)² / (σ_s² + v_j) + ½ δ²/σ_y² ]   (E = 0 while the solids are apart or touching at δ = 0)

  The inner minimum makes E C¹ across the kink. The Gauss–Newton form is by variable projection: E = ½|r(θ)|² with the
  profiled residuals r = [p_i(yaw_j + δ*(θ))₊/√(σ_s²+v_j,i) …, δ*(θ)/σ_y], grad = Jᵀr, hess = JᵀJ over all six DOF (PSD,
  coupled, bounded at contact onset). J on (cx, cy, H, w, h) is the envelope theorem's at δ*; on the own yaw δ* often sits
  ON the kink, where the envelope theorem fails, so that column is the central difference of r with δ* re-solved at each
  side. The term's own GN step predicts a drop of ½rᵀJ(JᵀJ)⁺Jᵀr ≤ ½|r|² = E: the projection of r onto J's range. It is
  EXACTLY E only when J has full row rank, which needs m ≤ 6 residuals (one penetrating pair plus δ: m = 2); with more rows
  (a chair against a table has up to 7 pairs + δ) r need not lie in J's range and the predicted drop is smaller.
  The inner minimum is GLOBAL (final-review I1): the published yaw std is the marginal over the quarter-turn front modes (up
  to ~1.9 rad live), J(δ) then has a local minimum in every quarter turn, so [−B, B] is cut at every kink of p in δ
  (relative yaw ≡ 0 mod π/2; n·d = 0 on an axis; an axis switch; the onset p = 0 — all closed form), each kink is a
  candidate and each smooth piece is golden-sectioned (countable_interpenetration.h, detail::yaw_breaks).
  A hanging class (hood) translates with its top: its underside is re-evaluated at every perturbed H, its own and a hanging
  neighbour's (final-review I2).

- Hard in the world, soft in the estimate: the price of cutting in grows with the depth and with how well the neighbour
  is known, and nothing is clamped. No threshold or fitted constant enters.
- **The profile, not the marginal.** The marginal −log Φ(d/σ) (this document's first draft) has a nonzero gradient on the
  legal side and, re-applied on every update, pushes a touching object away until d ≈ 3σ. CW1 derived this and the
  coordinator's 11-24 ruling deleted that probit for walls (it pushed flush boxes 2 cm into the room). The profile's
  fixed-point set is exactly "no penetration", so touching and tucked objects are untouched, bit for bit.
- As in CW1, a support restriction is idempotent: the term enters the energy the GN minimises and the move statistic,
  and stays OUT of the posterior covariance (its information must not accumulate across updates; persistent_engine.h
  update() step 4). It is a prior on this object's θ only: the neighbour is never moved by it. Its own agent moves it, by
  the same term seen from its side.
- At equilibrium the constraint wins, as for walls; a misplaced neighbour therefore holds an object out while it stays
  misplaced (the neighbour is never moved).
- The less certain object yields: each agent minimises its own data energy plus E, so an object with strong data barely
  moves and one with weak data moves out.
- Penetration of two unions of upright boxes: for each pair of parts (an own part, a neighbour part), the separating-axis
  test on upright boxes reduces exactly to the z-interval overlap and the 2-D test on the two footprints' four face
  normals; p for the pair is the smallest overlap over those five axes, and E sums over pairs (as CW1 sums corners).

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
  no new graph attribute.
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

## Tests (synthetic, red first)

1. **Tucked chair stays.** A chair seated under a table top, with clean clouds. Its fitted pose with the term equals its
   pose without it (to the fit's own σ). Guards the anti-goal; passes today and must keep passing.
2. **Chair pulled onto the table.** A chair cloud contaminated with table-top points, so today's fit lands with its
   backrest through the slab (red). With the term, it ends with d ≥ 0 within σ_d, at the true chair pose within its σ.
3. **Soft, not a clamp** (rulings R10, R11). Softness is a property of conflict, and it governs the per-update
   compromise, not the end state. (i) From the straddling start, the push of ONE update strictly decreases as the table's
   std grows, ×{0.5, 1, 2, 4}. (ii) The chair's data are generated from a truth that straddles the edge, so the data say
   "inside". The run is converged: every GN step converged, and 60 updates give the same result as 20. For every table std
   the residual penetration is within the engine's own GN stop tolerance in metres, tol_sigma·σ_cy. At equilibrium the
   constraint wins, as for walls (R11).
4. **Not in the covariance.** Two updates with the same violation leave the posterior covariance equal to the run
   without the term (the support's information does not accumulate).
5. **Unrelated pairs untouched.** A hood over a worktop and a nightstand beside a bed: the fits are bit-identical with
   and without the term.

No pass bound is set from a measurement. Bounds are the fit's own σ or exact equalities.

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
4. **Front-mode ambiguity profiled as a continuous yaw (flag, no code).** The neighbour's published yaw std is the
   MARGINAL over its quarter-turn front modes (up to ~1.9 rad), and the profile treats it as one Gaussian on a continuous
   yaw: turning the neighbour by a large δ then looks cheap (½δ²/σ_y²) when the real alternatives are a few discrete
   orientations, each known well. That over-softens the term exactly for a neighbour whose front is ambiguous. The model
   fix is a mixture over the modes, each profiled with its WITHIN-mode yaw variance Σ₅₅ — a second published quantity
   (the mode spread and the within-mode σ separately). Owner: publish it, or accept the softer term?
