# Code comment history: `room_concept/src/wall_map.cpp`

Historical comments removed verbatim from `room_concept/src/wall_map.cpp` (base commit `b56383ace917`).

## `WallMap::to_map`

Original line 121:

```cpp
    // ─────────────────────────────────────────────────────────────────────────────────────────────
    //  The room's reference direction θ0 — a mixture, searched globally.
    // ─────────────────────────────────────────────────────────────────────────────────────────────
    // A Manhattan wall lies at θ0 + kπ/2. QUADRUPLING the angle folds the four classes onto one
    // circle, so the label k leaves the estimator instead of having to be guessed. What is left is
    // a two-component mixture on that circle, and BOTH components are needed:
    //   • a Manhattan component — von Mises about 4θ0, concentration κ = 1/(16 σ_M²), the same
    //     slack the room↔wall factor allows a real wall;
    //   • a UNIFORM component with the prior mass classify() already carries as manhattan_off_prior.
    // A real room is full of directions that are not walls: chamfers, furniture edges, the oblique
    // chord the segmenter fits across a corner. Without the uniform component they all vote, and on
    // the real apartamento they drag θ0 from 0.87° to 1.73° and cost 0.075 IoU (measured). With it
    // they land where they belong and stop voting.
    //
    // θ0 is then found by SEARCHING the whole quarter turn, not by descending from wherever the
    // estimate happens to sit. That is the difference that matters. The old estimator — the first
    // scan's oriented bounding box, refined by the mean residual INSIDE the current class
    // assignment — is a local method twice over: the mean cannot cross a half-class (the residuals
    // cancel there), and the Manhattan gate meanwhile refuses every wall that disagrees, so the
    // evidence that would correct it never becomes a wall. One of the fifty rooms finished 36.5°
    // out with 99% of itself observed. A global search over an outlier-tolerant likelihood has no
    // such trap: the wrong angle is simply not the maximum.
```

## `WallMap::theta0_sigma`

Original line 259:

```cpp
        // Trust in θ0 comes from CONFIRMED walls agreeing with it: until a wall has real support,
        // θ0 is only as good as the OBB prior (a non-convex first scan tilts it 15-20°), and gating
        // structure against an unconfirmed θ0 re-creates the tilted-prior lock-out (measured:
        // births=0 from frame 0, the rectangle culled to 2 walls).
        // MEDIAN, not max: one confirmed off-axis wall must not hold the trust hostage — an
        // oblique 22k-point junk wall admitted while the gate was annealing-wide kept the gate at
        // 41° for ever through its own 15.6° error, re-admitting exactly its own kind (measured).
        // With the posterior in force none of that is needed: its curvature already IS the trust,
        // and it already shrinks when the directions disagree, over ALL of them and not just the
        // ones this very gate let through.
        // NOT the direction posterior's own width. The two answer different questions and only one
        // of them is the gate's. update_theta0 measures how much the OBSERVED directions disagree
        // with each other, which on an axis-aligned room is near zero from the first frame; the
        // gate needs to know how far the WALLS still sit from their classes, which during the
        // tilted-box transient is 15–20° and must stay tolerated until they anneal on. Substituting
        // the first for the second evicted the box before a single real wall could be born
        // (measured: the L room culled to 2 walls, no cycle at all).
```

## `WallMap::reclassify_all`

Original line 312:

```cpp
            // Strict mode has no class-less escape; the honesty moves into the VARIANCE — a wall
            // far from its class gets a factor only as strong as its current agreement
            // (max(σ², ε²)), so a tilted prior side ANNEALS onto its class as data rotates it
            // instead of being yanked (the yank collapsed the spur-room map when strictness
            // first landed: 15-20° OBB sides x a tight σ was a huge false residual).
```

## `WallMap::enforce_manhattan`

Original line 324:

```cpp
        // Projection EM at the MAP layer (the solver stays soft): four solver-level hard-pin
        // variants were measured worse — yank at birth, wholesale bin invalidation, a bistable
        // anneal gate. The projection is continuous (walls sit within the annealed factor's 1-2
        // degrees of their class), touches no solver state, and tilt is structurally impossible
        // in anything built from the walls afterwards.
```

Original line 330:

```cpp
        // The M-step below is the mean residual INSIDE the current class assignment; update_theta0
        // supersedes it (and is not conditioned on that assignment), so only one of the two runs.
```

Original line 344:

```cpp
        // A wall is projected onto its class only if it credibly BELONGS to that class — the same
        // two-component question update_theta0 asks of every segment, asked here of the wall. It
        // matters only during the transient, and only because θ0 now gets there first: the four
        // sides of the first scan's bounding box are 38° from their classes by construction, and
        // projecting them the moment θ0 becomes right swings each one 38° about its own centre.
        // The polygon that comes out crosses its own free space and the cull retires it — the spur
        // room lost every wall it had on frame 1 (measured). Once the walls converge the
        // responsibility is 1 to within float precision and the published polygon is exactly
        // Manhattan again, which is what level 2 relies on.
```

## `WallMap::decorate`

Original line 451:

```cpp
        // FRESHNESS (the stub discriminator's rule): free space outside the polygon is evidence
        // only if it was seen free AFTER the edge it decorates came into existence — the grid never
        // forgets, so a room change leaves stale free cells where matter now stands (measured: the
        // notched L-room was extruded back into its old notch, 0.94 m off).
```

Original line 549:

```cpp
            // The reach test must be looser than the clearance that produced the footprint: a cell
            // may not come closer than `level2_clear_cells` to the perpendicular wall, so a genuine
            // corner column's cells stop that far short of the corner and a tighter test can never
            // fire (measured: one corner step in a whole run). Twice the clearance. A mid-edge
            // feature that happens to sit near a corner is not mis-read as one for free — the step
            // would claim the free gap between them as exterior, and the grid term charges for it.
```

Original line 610:

```cpp
                    // ONE-SIDED VISIBILITY. A thin protrusion is normally seen from one side only —
                    // measured on the generated rooms, 13 of 16 fits found returns on a single side.
                    // The unseen face then keeps the padded cell box, and the step claims the air
                    // beside the wall as if it were wall: the disagreement region came out half
                    // matter and half free and the move was refused at −7.6 nats. When exactly one
                    // side is seen and the box is wider than a wall, the unseen face is placed by
                    // the thin-wall prior instead of by the cell grid. Evidence still decides: the
                    // strip is then mostly matter and pays, or it is not and the move is refused.
                    // The discriminator is ASPECT, not width. An 8 cm grid cannot measure a 13 cm
                    // wall: its latched cluster comes out 0.32 m wide, so a width test either
                    // rejects every spur or also accepts the real flat's 0.33 m pillars and shrinks
                    // them (measured, −0.008 IoU). What separates them is that a spur is far deeper
                    // than it is broad. A protrusion more than twice as deep as it is wide is a
                    // piece of WALL, and the far face of a wall is one thickness away.
```

## `WallMap::update_existence`

Original line 855:

```cpp
        // A TIP CAP is not judged by beams on its own line: it closes a wrapped thin wall at the
        // opening where traffic passes, so beams cross its short window and fly on — refuting it
        // 600 times per run while its 12 cm face collects no supports (measured: every flap death
        // was a cap at lodds −6.9, frames=0). A beam beside the tip is CONSISTENT with the wrap;
        // only a beam through the 8 cm body would refute it, which is below beam discrimination.
        // A cap's evidence lives in its FACES: it dies when they do (heal), or when they stop
        // being its twins (it then loses this exemption and every cull applies again).
```

Original line 924:

```cpp
            // ── A SPAN RULE MUST NOT OVERRULE THE EVIDENCE ──────────────────────────────────────
            // `testable < 2*bw` means "there is not enough of this wall left to test". For a LONG
            // wall whose bins have all been refuted that is true and the kill is right. For a SHORT
            // one it fires while the surviving bins are at the CONFIDENCE CLAMP. Measured 2026-09-19
            // on the column the user added: a 1.29 m wall with bins [9.2, 9.2, -6.9, -6.9, -4.8] —
            // two bins saturated at +9.2, 12947 points over 775 frames — was killed because the
            // trimmed span came to 0.451 m against a 0.500 m floor. It died 49 mm short with its
            // best evidence intact, which is why a column appears early in a run and then vanishes.
            // The bias is structural: for a short wall seen obliquely, beams that graze its
            // silhouette and return from the far wall are a large fraction of everything crossing
            // its extent (that frame: sup 1.8 vs ref 13.3), so the shorter the wall the harder the
            // geometry votes against it. Birth is priced in nats; this death was not priced at all.
            // So: let the ledger decide. Kill on span only when nothing that survives is positive —
            // then `exist_lodds` is negative anyway and the wall dies through the normal, priced
            // path instead of being struck out by a geometric cutoff.
```

Original line 968:

```cpp
        // Deaths: refuted through, and spliced OUT so the cycle heals immediately. Two passes:
        // splice_out() runs heal_order(), which erases ANY wall the healed order no longer
        // references — at any index, not only the one that died — so indexing `walls` while
        // splicing walks off the end. Collect the ids first; a wall heal already removed is a
        // no-op for splice_out. Spliced LAST-BORN FIRST (descending index), the order the old
        // loop used: each heal depends on the neighbourhood the previous splice left, and the
        // bench is bit-exact under this order and shifts (0.942 -> 0.821 on seed 424242) under
        // the ascending one — the sweep is order-dependent, which is its own open item.
```

Original line 988:

```cpp
        // ── THE SAME FLOOR THE PRICED PATH ALREADY ASSERTS ──────────────────────────────────────
        // try_down_jumps refuses to shorten the cycle below a rectangle ("never below the
        // rectangle", :1880) and pays an MDL price for every -2 jump it does make. The existence
        // channel bypassed both: it collected every wall at the log-odds clamp and spliced it out
        // unconditionally, so a structure change that the economy would have refused went through
        // for free. That is how a 6.00 x 4.00 m room was published as a TRIANGLE with the robot
        // outside it (2026-09-18): two walls starved while the pose was wrong, existence killed
        // them here, heal_order closed the cycle, and build_from accepts a 3-cycle because its only
        // cardinality test is `n < 3`.
        // Absence may retire a wall as an OBSERVER; it may not redefine what a room is. A wall held
        // back here keeps its refuted log-odds, so if the cycle later grows past four the deletion
        // happens then — nothing is forgotten, only the structural edit is deferred to the path that
        // prices it.
```

## `WallMap::try_splice`

Original line 1129:

```cpp
                // No face, no question: a fresh connected-FREE cell ON the candidate line means no
                // wall exists at this stretch at all — a candidate's extent can spill past the real
                // wall's end into open room (measured: the notch candidate spilled 2 m, and the
                // spill's genuinely-free far side mis-classed the whole face as a stub). Such
                // columns are silent either way.
```

Original line 1162:

```cpp
        // If the mirror face ALREADY EXISTS as a mapped wall overlapping C, fabricating another can
        // only duplicate and wreck (measured: a 7 m fabricated twin of the space divider committed
        // beside the real far face). The wrap-completion family — which uses the existing wall as
        // the mirror — is then the only lawful stub-class move.
```

Original line 1272:

```cpp
            // RUN REPLACEMENT: C substitutes a consecutive RUN of edges starting at E. The single-host
            // moves cannot express "this 8-metre wall replaces the four junk edges currently standing
            // in for it" — every local variant still crosses the rest of the run and fails validation
            // (measured: a 25k-point real wall homeless through 792 rejections). Evidence-gated: the
            // run's combined support must be LESS than the candidate's own, so a supported stretch of
            // boundary can never be amputated by one loud line.
```

Original line 1422:

```cpp
            // WRAP COMPLETION: C is the OTHER FACE of the host itself — an anti-parallel twin
            // within thin-wall separation, with connected free space observed behind C while it
            // existed. The fabricated-mirror stub above cannot serve here: the mirror ALREADY
            // EXISTS as E, and splicing a copy beside it can only self-cross (measured: ~10k stub
            // offers, ~10 survivors, every thin-wall far face homeless). Complete the wrap instead:
            // a tip cap T between the two faces — [.., E, T, C, ..] or [.., C, T, E, ..] — with the
            // neighbour wall optionally RESUMED after the return face (the spur springs from its
            // line and the boundary continues along it). Tip end, tip normal, insertion side and
            // resume are enumerated; validation + the corner-evidence gate + extent score choose,
            // as for every other jump.
```

Original line 1601:

```cpp
                // Minimal overlap only — the old MAJORITY-of-extent bar froze a whole map: a
                // collinear-MERGED candidate spanning two spaces can never place a majority on one
                // edge (measured: 8261 valid variants refused, births 5). Wrong placements are now
                // refused by the ORDER-QUANTIZED global acceptance below, on evidence, not extent
                // fractions; the local score remains the RANKING among valid variants.
```

Original line 1616:

```cpp
        // ── ORDER-QUANTIZED GLOBAL ACCEPTANCE (user design 2026-09-01) ──────────────────────────
        // The winner must PAY for its order jump with evidence it newly explains where the two
        // polygons disagree. Constant cost per +2 edges (geometric prior on polygon order), a
        // parity surcharge for the odd (chamfer) jump — accumulated unmodelled evidence, not a
        // local extent fraction, decides.
```

Original line 1624:

```cpp
            // CURRENCY: a spur is a NARROW, ELONGATED NOTCH of three walls (face, cap, face), and
            // its disagreement region is the thin wall body itself — which the grid cannot testify
            // about (grazing traffic carves it fresh-free, so the grid delta goes NEGATIVE on
            // exactly the real spurs). Matter claims pay in matter currency: the face candidate's
            // own accumulated point evidence, already in nats. Area claims (every boundary splice)
            // keep paying in grid nats. The discriminator and the geometry gates remain the guards.
// ONE CURRENCY: bins, not per-point gain
```

Original line 1632:

```cpp
            // A replacement (dorder == 0) changes no order, yet it still pays one pair: the free
            // version was TRIED and measured — with zero toll a noise-level replacement committed
            // against a transient baseline and amputated half a flat (IoU 0.865 → 0.460, seed
            // 1001). The toll is not only an order prior; it is the noise floor of the evidence
            // comparison itself.
            // Code length of the lines this move names (Params doc): |dorder| new edges, at least
            // the replacement's count; an odd jump's extra edge is off-class and names its angle.
```

Original line 1663:

```cpp
                        // FIX-S: a near-parallel twin HOLDS the host's support only as far as the host's own
                        // observations agree with the twin's line. The host's information matrix is the
                        // precision of its line given everything it absorbed, so the Gaussian evidence of
                        // those observations under the twin's (phi, d) instead of the host's MAP line is
                        // 1/2 r' I r nats — zero for an identical line, decisive for a 25k-point wall moved
                        // 17 cm (measured live 2026-10-09: wall 2 replaced by a 3k-point twin at dd=0.17,
                        // which then slid 1.4 m with the pose). A blanket waiver below 0.3 m was that hole.
```

## `WallMap::try_spur_wraps`

Original line 1739:

```cpp
                // SOLID = observed support ABOVE the seed. Bins grown by extent are filled with the
                // wall's seed (birth_nats on a confirmed wall) and an untested bin keeps it exactly,
                // so `>= birth_nats` was true of 6.5 unobserved bins spilling into a doorway — enough
                // to pay the toll with zero returns. Strictly above ⇒ an untested bin ends the run
                // and pays nothing. The purse keeps each tested bin's FULL value on purpose: the
                // 30-nat toll was calibrated in that currency (a confirmed bin holds 2·birth_nats),
                // and netting the seed out (as surrender does at its own scale) left seed 1001's real
                // spur with ≤3.1 nats — refused, IoU 0.967 → 0.932. Re-deriving toll and purse in
                // one currency is review item #10, not this line.
```

Original line 1780:

```cpp
                // If the far face ALREADY EXISTS as a mapped wall overlapping this overshoot, the
                // wrap is not ours to fabricate — a twin mirror beside it can only duplicate and
                // churn (measured: 6 re-wraps of one wall in a run, each dying against the existing
                // face, each death leaving a near-parallel spike). That rearrangement belongs to
                // the global re-derivation.
```

Original line 1803:

```cpp
                // RESUME first: without it the mirror connects to whatever followed the host, and
                // the wrap commits as an amputation — measured: the mirror ran 4.9 m to the bottom
                // wall and cut off the west half of the flat (IoU 0.503). The spur is a narrow
                // notch INTO the neighbouring boundary: that boundary resumes after the mirror.
```

Original line 1885:

```cpp
                    // The wrap pays the same order-jump toll as every splice: +4 edges = 2 pairs.
                    // A marginal wrap (carved grid, few matter cells) no longer enters free, drifts
                    // and dies — the flap's entry fee.
```

Original line 1889:

```cpp
                        // The wrap pays its +4 order toll in EXISTENCE-BIN nats — the very evidence
                        // that triggered it. The grid delta is the WRONG currency here: grazing
                        // aliasing carves a thin wall's own cells fresh-free, so releasing the body
                        // from the interior went NEGATIVE on exactly the seeds whose spur was real
                        // (measured: dnats −22..0 while 8 solid bins held ~72 nats). Bins are beam-
                        // endpoint evidence, immune to cell carving, and stable — no flap re-entry.
                        // ONE ENERGY: the overshoot's observed support (net of the seed) plus the
                        // grid's area term — which excludes the cells on the wrap's own lines, so the
                        // carved thin body no longer votes against a real spur.
```

## `WallMap::mirror_backed`

Original line 1935:

```cpp
            // SIGNED thin separation: a genuine mirror's twin lies BEHIND it (w2.d + w.d = +thickness,
            // by the mirror construction d_M = t0 − d_C); a phantom riding 0.2 m IN FRONT of a
            // boundary wall has the twin on its far-space side (sum negative) — and its "far space"
            // sample would be the toured room itself (measured: it shielded a frames=0 phantom).
```

## `WallMap::try_down_jumps`

Original line 1976:

```cpp
            // Wrap members are RENT-EXEMPT: a cap or mirror carries no points BY NATURE and its
            // justification lives in the faces' existence bins — which a removal of cap or mirror
            // would not surrender (measured: the bench evicted every spur on the carved seeds
            // through exactly this hole, the carved body cells even PAYING for the eviction).
```

## `WallMap::observe`

Original line 2138:

```cpp
        // FIX-G2: THE BOUNDED POSE TERM of the per-segment gate (the consensus prior below stays flat). It is the product of
        // the pose prior (what the estimator believes, pose_cov_eff) and the weak flat prior that keeps the
        // consensus invertible along directions a scan cannot see: Lambda_p = Lambda_flat + Sigma_pose^-1.
        // Precisions add, so no gate is ever wider than the pose posterior NOR wider than the flat prior —
        // a ballooning posterior along an unobserved direction (measured 0.8 m, run_walhit) can no longer
        // open the segment gate beyond what the consensus and the prior resolve. The old per-segment term
        // H*pose_cov*H' was the unbounded version of this; the flat constants already existed (cmode_prior_*).
```

Original line 2150:

```cpp
        // Combine in COVARIANCE form, (L1+L2)^-1 = S1 - S1 (S1+S2)^-1 S1: exact for a SINGULAR pose covariance
        // (theta-theta reads 0 in the live recording), where inverting the pose covariance is impossible and a
        // guard that skips it silently turns this term into the flat prior alone (measured: that made the
        // per-segment gate 1 m wide and lost the pose on both recordings).
```

Original line 2203:

```cpp
        // ── CORNER EXPLANATION: the model predicts its own segmenter artifact ─────────────────────
        // Sequential RANSAC at a corner of the CURRENT polygon can fit one oblique chord through the
        // tails of the two meeting walls. Such a segment is not evidence of an unmodelled wall — it
        // is the predictable image of two MODELLED walls under the segmenter. It must neither
        // associate (it would drag both walls) nor feed candidates (it would accumulate the homeless
        // oblique mass whose housing was the inclined-wall failure). Signature: the modelled corner
        // lies within its span, its direction is OBLIQUE to both walls (a mixture direction — a
        // segment parallel to either wall is real evidence, e.g. a notch face), and the pair of
        // walls explains one endpoint each while neither explains both. A real CHAMFER shares this
        // signature and 3-30 points cannot separate them (measured: three likelihood-ratio variants
        // inert or leaky) — so every silenced chord is preserved in the CORNER RESIDUE ledger, where
        // a chamfer accumulates persistently for the postprocessing stage; artifacts stay weak.
```

Original line 2279:

```cpp
        // ── COMMON-MODE MARGINALISATION ─────────────────────────────────────────────────────────
        // Every segment in one scan shares ONE pose, so their innovations share a rank-3 component:
        //     r_s = H_s*delta + eps_s ,  Sigma_joint = blkdiag(Sigma_s^loc) + H*Sigma_p*H'
        // The gate used only the DIAGONAL 2x2 blocks of that, i.e. it tested S segments against S
        // copies of one number. There is then no graded failure: when the shared error crosses the
        // gate width EVERY segment fails in the SAME frame, nothing is left to correct the pose, and
        // the failure is permanent. Measured 2026-09-18 at the collapse frame: dphi = -5.85, -5.76,
        // -5.79, -5.77 deg on four walls — a spread of 0.09 deg about a common -5.8. After removing
        // one SE(2) transform those four residuals are 0.8-1.5 cm and +-0.04 deg, i.e. the segments
        // were never the problem.
        // So: estimate the shared delta from the OTHER segments and test each segment against the
        // residual after it. Leave-one-out is essential — a consensus that includes s would let a
        // wrong segment explain itself away.
```

Original line 2299:

```cpp
            // The pose prior keeps Lambda invertible along directions this scan cannot see (one
            // wall, or two parallel walls, leaves a null direction — the prior is the honest answer
            // there, not a degeneracy to guard against).
            // ⚠ THE PRIOR ON delta MUST NOT BE THE POSE COVARIANCE. delta IS the pose error; using
            // Sigma_p as its prior asserts "the pose is already right to within Sigma_p", which is
            // exactly the claim that failed — the covariance is measured ~3x optimistic and the real
            // error was 5.8 deg. A tight prior pins delta_hat at 0 and the whole construction
            // collapses to today's gate. The prior here is deliberately WEAK: its only job is to keep
            // Lambda invertible along directions this scan cannot see (one wall, or two parallel
            // walls), where the honest answer is "unknown", not "zero".
            // FIX-G2: the CONSENSUS prior stays FLAT. Combining it with the pose posterior (G1) was measured
            // to collapse association on both live recordings: the agent's covariance reads 1-3 mm while
            // parked, which pins delta at 0 and turns the leave-one-out test into the old gate (:2259 comment).
```

Original line 2557:

```cpp
                // ── TWIN FUSION UPDATES THE GEOMETRY, NOT THE CONFIDENCE ────────────────────────
                // A candidate that turns out to BE this wall is not new evidence about it — it is
                // the same wall seen again, and its returns will be absorbed through the normal
                // path as soon as they associate. Adding its information block ALSO MIXES TWO
                // CURRENCIES: a candidate's information is the line fit's own (physical, ~1/sigma^2
                // per point) while a wall's is accumulated through WallPointFactor's
                // 0.5*inv_var*pda/N_slot, deflated by the slot's point count. Measured 2026-09-19:
                // a 232-point candidate carried 3220 units against the wall's whole accumulated
                // 740 — 13.9 per point versus 0.3, a ~46x ratio — so ONE fusion injected several
                // times the wall's entire confidence and the carried sigma_d dropped from an honest
                // 0.028 m to 0.012 m. The corner sigma reads that number, so the layout was being
                // published on confidence it had not earned.
                // ⚠ SUPPRESSING THE INFORMATION ENTIRELY IS WRONG, AND MEASURED SO. On a NOTCHED
                // room a twin candidate covers a DIFFERENT STRETCH of the same wall, so its evidence
                // is genuinely new and the wall starves without it: the selftest's "polygon re-closed
                // on the notched room" check went 39 PASS/1 FAIL -> 38/2, worst corner sigma 0.635 m,
                // Hausdorff 1.012, and the pre-existing Hausdorff failure worsened 0.408 -> 1.681 m.
                // So the defect is the CURRENCY, not the contribution, and the honest fix is to
                // convert the candidate's line-fit information into the wall's deflated units
                // (divide by the publish path's k = 2*sigma_obs^2*N_slot/sigma_sensor^2) rather than
                // to drop it. WallMap does not know sigma_obs or N_slot, so that conversion needs
                // plumbing this flag deliberately does not invent.
                // `twin_fuse_information = false` keeps the mean-only behaviour for experiments.
```

Original line 2642:

```cpp
        // Zero-evidence micro-edges: a polygon edge shorter than ~2 grid cells whose wall carries
        // essentially no observations asserts nothing — contour debris (a dilated stair-step)
        // kinking the boundary. Its neighbours re-intersect when it goes. Validated with the bias
        // compensation above (paired A/B).
```

Original line 2657:

```cpp
                    // A TIP CAP is not debris: a short edge whose two neighbours are anti-parallel
                    // twins at thin-wall separation is the structural cap of a spur wrap — the
                    // model's only assertion of where the wall ENDS. It is short BY NATURE and
                    // rarely collects returns (beams graze the tip edge-on); deleting it un-wraps
                    // the spur (measured: the wrap died 14 frames after commit, eaten here).
```

Original line 2671:

```cpp
        // A ZERO-EVIDENCE wall whose edge runs through observed free space is refuted structure:
        // it was never observed (points_seen == 0 ⇒ it has no existence bins for the step-back to
        // kill — immortal by omission), yet beams provably cross its claimed line. The trial-time
        // edge-free gate refuses NEW walls on this evidence; this is the same rule applied to
        // STANDING structure (measured: an oblique frames=0 leftover cut a room corner diagonally
        // for ever). One per frame; heal_order re-closes the cycle.
```

Original line 2694:

```cpp
                    // TIP-CAP exemption (as in the micro-edge cleanup): a cap between anti-parallel
                    // twins has 0 points BY NATURE — culling it un-wrapped the spur every frame
                    // (measured: 986 wrap/death flaps in one bench run).
```

Original line 2769:

```cpp
        // GHOST SWEEP — the one order invariant that phi drift can break with no discrete event
        // following (measured: a 45 m spike corner from a 49-pt ghost 1 m behind the true wall,
        // whose absence evidence the boundary itself occludes for ever). Scan ONLY for that
        // signature — adjacent, same-facing, near-parallel, claiming the same span — and retire
        // the weaker from the cycle. Full heal_order() stays event-driven: running ALL its rules
        // per frame collapses the wrap/jog machinery's staged insertions (measured: 0.956→0.820).
```

## `WallMap::weak_matter`

Original line 2935:

```cpp
                // The THIN-WALL signature, and only that: free space on two OPPOSITE sides of the
                // cell. True for every unconfirmed gap along an interior wall (including the deep
                // tip), false for the fringe of a boundary wall (unknown behind it). The previous
                // filter — "no confirmed matter nearby" — self-limited: once a stretch confirmed,
                // its neighbourhood suppressed the remaining gaps of the SAME wall (31/42 held with
                // periodic holes, and the traced inlet stopped at the first leak).
```

## `WallMap::free_component`

Original line 2954:

```cpp
        // Free-for-flood: free AND not touching matter (one cell of dilation). An 8 cm wall on an
        // 8 cm grid ALIASES across two cell columns — hits split, neither column confirms, and a
        // 4-connected flood zigzags through the alternating gaps, truncating the traced inlet at the
        // first leak. A genuinely traversable corridor is wider than one cell; a free cell whose
        // 8-neighbourhood holds matter is wall surface, not passage.
        //
        // NOTE (bin-informed blocking, TRIED AND REVERTED 2026-09-01): letting walls' solid
        // existence bins block the flood was measured twice — masking at >= birth_nats let every
        // young wall's SEEDED bins wall off space wholesale (min IoU 0.931 -> 0.860); masking at
        // 1.5x birth flapped inside the adoption feedback loop (bins mature -> block -> contour
        // changes -> re-adoption resets them; 561 deaths in one run) and regressed the short spur
        // on every seed. A viable version needs a LATCH that survives bin remapping, plus the
        // downstream adoption trace — see the memory's short-spur campaign note.
```

## `WallMap::jump_delta_nats`

Original line 3044:

```cpp
                // FIX-B (Fable, 2026-10-09): free passage is priced in the SAME currency and at the SAME latency as
                // matter — graded by its log-odds from the first pass — instead of only once is_free (3 passes at
                // -0.4) is reached, while matter already counts after 2 hits (+1.0 each > 1.5). With that asymmetry,
                // at frame 2 amputating the unswept half of the seed box always GAINED nats (live run_walhit:
                // "[down] removing 1 order entries, margin=1.4 nats" ⇒ a half-room locked in for 20 min). Replay,
                // 21 RNG seeds, live flags: failures 10/21 -> 2/21, the live seed IoU 0.31 -> 0.76.
```

## `WallMap::resolve_trial`

Original line 3094:

```cpp
        // RE-SCORE THE ORIGINAL QUESTION on the newer grid. Not "is the evolved map better than the
        // frozen one" — that comparison hands the challenger every splice, birth and death it
        // happened to earn during the window and the incumbent none, and it showed: the
        // apartamento's best seed fell 0.975 to 0.898 with deaths going 5 to 217, because a
        // challenger only has to out-evolve a corpse. The two outlines that were actually in
        // dispute are re-scored against the grid as it is now. Only the evidence has changed.
```

## `WallMap::re_derive`

Original line 3231:

```cpp
                // The traced contour runs through DILATED free space, ~1.5 cells inside the true
                // wall; a wall created from it starts with that known bias removed (outward along
                // its inward normal), and the point factors refine from there. Validated 3-seed
                // paired A/B (2026-09-01): with this + micro-prune, IoU median 0.917 vs 0.774.
                // Strict Manhattan: a contour run is stair-stepped by the grid; snap its line to
                // the nearest Manhattan direction through the run's midpoint before creating the
                // wall, so re-derivation cannot introduce oblique edges either.
```

Original line 3293:

```cpp
            // Single forward pass with true MERGING: two DISTINCT near-collinear walls adjacent in
            // the sequence previously survived (only identical ids were collapsed) and closure
            // failed on "edges parallel, no corner". Under 2.5 cells of separation — below any
            // main-line feature — they are one line at grid resolution: the better-supported wall
            // stands for both.
```

Original line 3367:

```cpp
        // RECTILINEARIZE (strict Manhattan): snapping stair-stepped contour runs to the four
        // directions leaves ADJACENT PARALLEL runs — build_from finds no corner between parallel
        // lines and the cycle never closes (measured: closed=0 on 100% of re-derivations,
        // iou_new=-1 — the primary estimator silently dead since strictness landed). Same-line
        // neighbours merge; offset parallel neighbours get the implied perpendicular JOG through
        // their junction; ANTI-parallel neighbours get the implied CAP — the contour thereby
        // expresses notches and spurs natively, with no splice enumeration. Runs after candidate
        // promotion so every entry resolves to a real wall.
```

Original line 3383:

```cpp
        // ── WRAP PRESERVATION: a bin-backed wrapped thin wall (an anti-parallel pair at thin
        // separation) must SURVIVE adoption. The trace caught a 2904-point, 26-bin face being
        // discarded by an adoption that improved grid IoU 0.757→0.843 — the area criterion is
        // blind to thin MATTER. Each lost evidence-backed pair is re-spliced into the contour
        // cycle as the narrow notch [host, face, cap, face, host] before the comparison: the
        // contour contributes topology, beam-confirmed walls are not erased for free.
```

Original line 3402:

```cpp
                    // Lost as a PAIR: the new cycle must hold an anti-parallel thin pair matching
                    // this one. Testing mere MEMBER presence was measured inert — the supported
                    // face survives as a plain boundary edge while the wrap is gone.
```

Original line 3421:

```cpp
                    // Anchor at the SURVIVING member's entry (the measured case); insert the cap
                    // and the missing face beside it — tip end, cap sign, side and host-resume
                    // enumerated, validation choosing.
```

Original line 3439:

```cpp
                    // TRANSPLANT the old wrap's own sub-path — the pair's cyclic arc (faces plus
                    // the real cap between them) from the old, VALIDATED cycle — instead of
                    // fabricating a cap at the missing face's raw extent end (measured: tip -5.83,
                    // a 6 m slice, 118/128 variants self-crossing). Geometry is inherited;
                    // orientation and neighbour-resume are enumerated; validation chooses.
```

Original line 3545:

```cpp
        // A re-derived cycle can self-cross (a stair-step run snapped onto two lines that meet the
        // wrong way round). Until 2026-09-03 that failed closure and the cycle was refused unjudged
        // — the referee found 118 of them on three seeds, some 0.5 IoU better than the incumbent.
        // Repair it the way the published copy repairs itself: splice out the weakest crossing edge
        // on a COPY, immediately, until it closes or nothing crosses.
```

Original line 3574:

```cpp
        // SURRENDER: observed existence support the new cycle would erase. Counted once per wall
        // (duplicate rides skipped), only ABOVE the birth seed, and only for walls whose LINE the
        // new cycle does not hold anywhere. Until 2026-09-03 this was a VETO beside a grid-IoU
        // margin of 0.02; the forward-model referee caught that judge refusing 127 re-derived
        // cycles the truth preferred by 0.03-0.09 IoU. It is now a PRICE inside the one energy.
        // A LINE CAN BE HELD AND STILL BE THROWN AWAY. Until now this asked only whether the new
        // cycle keeps a wall's LINE anywhere, which a cycle that keeps one metre of a four-metre
        // partition passes cleanly — and that is precisely how the flat lost three metres of its
        // dividing wall while the price came out at zero. What is surrendered is support on the
        // EXTENT that is dropped, so the bins are the unit: a bin whose position falls outside the
        // span the new cycle holds is erased, and pays what it earned above its birth seed.
```

Original line 3625:

```cpp
        // The incumbent judge: a +0.02 grid-IoU margin protects a healthy incumbent from noise
        // flapping; an incumbent whose own corner uncertainty fails the publish bar gets no such
        // protection against a strictly healthier challenger no worse on IoU; and observed support
        // above the surrender bar may not be erased. MEASURED 2026-09-03: the one energy agrees
        // with the single-step truth far better (seed 7: 123/125 vs 42/150) and produces a WORSE
        // map (0.940/0.793/0.919 vs 0.951/0.969/0.943) — a cycle +0.01 better now that creates 28
        // thinly supported walls is adopted, they die, the cycle flaps. The margin and the veto are
        // hysteresis that a single-step criterion cannot see.
        // THE WAIVER, PRICED. What it buys is corner sharpness, and sharpness is a precision, so
        // the gain has a natural size in nats: a 2-D corner carries two degrees of freedom, and
        // tightening it from sigma_old to sigma_new is worth 2*ln(sigma_old/sigma_new). The edges
        // the challenger adds already cost `code` in the same currency. Adopt when the first beats
        // the second.
        //
        // Unpriced — "any improvement at all, however small" — this was the churn. On the
        // apartamento the waiver fired 30 times on a challenger that moved the IoU by less than a
        // thousandth and added four edges each time (29.3 nats of code for nothing); the new walls
        // then died of no support, the down-jump removed the leftovers, and the re-derivation
        // proposed the very same cycle again. 36 of 38 adoptions had NEGATIVE energy. A strict
        // inequality on a continuous quantity is not a criterion: two re-derivations always differ
        // in the fourth decimal, so one of them is always "healthier".
```

Original line 3655:

```cpp
        // THE MARGIN, IN NATS (judge 3). dE is a difference of grid evidence, and the grid is not
        // the truth — a beam grazing a wall carves it fresh-free — so dE carries an error of its
        // own, and jump_delta_nats now reports it. Adopt only when the improvement is larger than
        // that error can explain. Judge 0 asks for a fixed slice of an overlap that cannot see a
        // 0.13 m partition; judge 1 asks for nothing at all over a grid that lies. This asks the
        // question both were reaching for, and its threshold is measured rather than chosen.
```

Original line 3682:

```cpp
        // ── ADOPTION-LOSS TRACE: does the adopted cycle LOSE a wrapped thin wall — an
        // anti-parallel pair at thin separation — that the current cycle holds? Three fence
        // variants proved the short-spur loss lives HERE, downstream of a solid fence (41/42
        // latched cells, full frames, spur still gone): catch the discarding adoption in the act.
```

Original line 3721:

```cpp
        // ── THE SEQUENCE JUDGE ───────────────────────────────────────────────────────────────────
        // Every judge above asks one question of one step, and the measurement says no such judge
        // can work here: room 32 escapes a 36° error through a step worth 2.5 nats against a 33-nat
        // standard deviation — indistinguishable from noise, and right. The incumbent judge refuses
        // it, the energy judge takes it only because it refuses almost nothing, and a significance
        // margin refuses it precisely because it is calibrated. So stop asking the step to justify
        // itself and ask the SEQUENCE: adopt on trial, run the map on it, and keep it only if it
        // still explains the grid better once the robot has looked again. The verdict is then
        // passed on evidence that did not exist when the proposal was made, which is the one thing
        // a per-step test can never have.
```

## `WallMap::reanchor`

Original line 3958:

```cpp
        // The free-space grid moves with the frame too — until 2026-09-03 it did not, and every
        // grid read after the agent's one-shot re-anchor (the stub discriminator, jump_delta_nats,
        // frontiers, the re-derivation, level 2) was off by (c, rot). The bench never re-anchors,
        // so it never showed. Resampled nearest-cell into a grid of the same size centred on the
        // new origin: old point of a new cell centre p' is R(rot) p' + c.
```


## `WallMap::resolve_trial` (comment corrected 2027-01-02: it no longer described the code)

```cpp
    // The comparison is not perfectly fair and it is worth being explicit about how. The challenger
    // has had the window to evolve — splices, births, deaths — while the snapshot is frozen at the
    // moment of the proposal, so a challenger is judged in its improved form against an incumbent
    // in its original one. Running both maps forward would fix that and cost twice the compute for
    // a difference that is second order over tens of frames: wall refinement in that window is
    // sub-centimetre against an 8 cm cell, and structural moves the challenger earned are mostly
    // ones the incumbent would have earned too.
```

## `WallMap::re_derive` (comment corrected 2027-01-02: it no longer described the code)

```cpp
        // Snap each contour edge to the best evidence line (walls first, then candidates; the
        // Manhattan prior enters through classify()). Unmatched long runs create new walls from the
        // contour itself, with weak info — the contour sits half a cell inside the true wall, which
        // the point factors then pull out.
```
