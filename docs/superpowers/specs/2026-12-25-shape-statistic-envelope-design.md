# The shape gate tests a mask against the object's envelope, not its parts (design, 2026-12-25)

Status: requested by the owner 12-25 ("write the shape statistic fix design"). Worktree view-information.

Evidence:
- `docs/superpowers/results/2026-12-25-removal-census.md`, follow-up 2 (548ecab9);
- `LIKELIHOOD.md` §3.4 GAP 4.

## 1. Why

The association gate's shape statistic (`common/instance_tracker/shape_gate.h`, on for every countable agent) rejects the object's own
masks once the node has a covariance:
- On four live tours, every unassigned chair, table, toilet and hood detection within 0.5 m of its node passes the centre test (m²
  0.1–0.6, limit 9) and fails on shape (t 150–530, joint gate 12.5).
- The node's belief then cannot be corrected, existence counts misses, and the node is removed and re-born. This is most of the census's
  chair/table/toilet churn, which is the largest stability term (owner goal 12-24: stability first).

## 2. What the statistic does today, and where it breaks

**The model**, as written in the header, is right:
- "A detection of this object puts its points on the object's solid... a partial view shows less of the object, never more — so the
  test is one-sided: only points beyond the believed solid cost."
- Three robust (97th-percentile) excesses, horizontal / top / bottom, are each scored e²/(var_belief + var_edge). The self-body term
  is added on top.
- The joint gate keeps the centre gate's tail probability.

**The implementation** takes "the solid" to be the belief's PARTS (seat, back, 2 cm legs; tabletop and legs). It scores each point
against the part nearest in plan, with that part's own top and bottom. A mask is a silhouette, and its points fill the object's outline
including the gaps between parts. In the census example (a tourEQ chair, 1321 points, t = 175):
- The backrest points fall over the seat's footprint, 10 cm forward of the believed thin back. They are scored against the seat top:
  about 50 cm "above".
- 18 % of the points lie below the seat, across the whole side: the legs, the rails, the floor seen between the legs. The believed
  solid is empty there except for four 2 cm legs, so they are scored against the seat's bottom: 16–37 cm "below".
- The allowance is the detector edge σ, 2.9 cm, because the bottom variance of a floor body is 0.

The parts are the right model for what the LiDAR beam and the camera faces see: surfaces with free space between them. They are the wrong
model for a mask's point set, which carries no free space.

## 3. Approaches

- **A. Envelope (recommended).** Test the mask against the belief's oriented bounding box of the whole object:
  - plan: centre, yaw, w, d;
  - vertical: floor or hanging bottom, up to H. These are the belief's own size latents, the same box the census and the stability
    score use.
  - Points inside cost nothing. Outside: the horizontal distance beyond the footprint, the height above H, the depth below the bottom.
  - The variances are today's: var_side (centre + half-extent), var_top (H), var_bot (0 for a floor body, H's for a hanging one).
  - It keeps every term of today's model, and changes only which solid "beyond" is measured from.
- **B. 3D distance outside the union of the parts, with part-placement uncertainty.** This was my first proposal. It fixes the backrest
  case, but still charges the under-seat silhouette points about 20 cm each against a few cm, because the believed solid is empty under
  a chair seat. It doesn't fit what a mask is.
- **C. A per-point mixture along each pixel's ray** (on the object, or the background seen through the silhouette, with a measured
  rate). This is the most complete model, but it replaces the gate's statistic and its null distribution and needs a new measured
  rate. It's a larger project. Keep it as the follow-up if A leaves see-through background (points beyond the envelope behind the
  object) as a cause.

A is recommended. It is the smallest change that matches the observation model of a mask. It needs no new constant: kRobustQ, var_edge
and the joint gate are unchanged, and kRobustQ is already flagged as inherited.

## 4. The cases the gate exists for (spec 2026-12-14 rev 1, bed fault c) must still be caught

- **The robot's tray** (z ≈ 0.8, inside the body silhouette): caught by the self-body term (−2 ln f), which A does not touch. Above a
  bed it is also above H.
- **A floor-spanning mask centred on a settled object:** caught by the horizontal term. Its points extend about 1 m beyond the footprint.
- Both are pinned by `instability_precision_test` cases (2) and (3). They must stay red/green as now.

## 5. Interface

In `common/instance_tracker/shape_gate.h`:
- `ShapeEnvelope` gains an optional `bbox` (a `ShapePart`: centre, yaw, hx, hy, z_lo, z_hi).
- When it is set, `shape_statistic` scores every point against the bbox alone. The out, top and bottom terms are as today, with the
  bbox as the single part.
- The parts stay in the envelope for anything else that reads them. Nothing else reads them today.
- An envelope without a bbox (other users, old tapes) behaves exactly as now.

In `countable_concept/src/countable_tracker_cycle.h`, `shape_envelope(b, cov)` fills `bbox` from the belief state:
- cx, cy, yaw;
- w/2, d/2 as hx, hy, in the belief's own axis convention, checked against `beam_parts`;
- z from the span: floor to H, or the hanging band.

Whether the envelope is used is a new `CoreParams` field recorded on the tape, `shape_envelope_bbox`. It defaults to on in the agent's
config. Old tapes replay with it off, which is the decision they recorded. That makes it a counterfactual switch for the replay, not a
tuning knob.

## 6. Pass rules (fixed before any run)

**Unit** (`instability_precision_test`, plus one new case):
1. Cases (2) the tray and (3) the floor-spanning mask still reject under A.
2. New case: the census's example chair mask (`chair_example_1.csv`, committed as a fixture under `countable_concept/tests/data/`)
   against its recorded six-part envelope. Under the parts it rejects (t ≈ 175). Under the envelope built from the same belief, with
   the bbox spanning the parts, it is accepted, i.e. under the joint gate.

**Replay** (the four tours' tapes, tracker replay with `shape_envelope_bbox` on against off):
3. Chair, table, toilet, hood: the share of detections within 0.5 m of a node with a covariance that get assigned. Report it per class
   and tour. The rule is that the median per-detection shape t of those pairs falls under the joint gate.
4. No class loses associations: bed, sofa, nightstand and fridge assignments with a covariance do not fall.
5. Cross-object mis-association: the count of assignments with a centre distance above 0.5 m, against off. It must not rise for any
   class. If it rises, that is a reported regression, and the design returns to the owner.
6. Births: the replay's births per class. Report them against off; fewer re-births are expected.

On the replay's limits: existence is not re-decided by a changed association. Its hit/miss is recorded on the tape (pass 1), so the
removal effect can't be measured offline.

**Live,** once, after 1–6 pass: one tour on the same route, with the class-rule fix (186d25c7) and this change. Score it with
`tour_stability_score.py` and the census. Report the births per real object, the false removals, the phantoms and the median node life
against EO/EQ. The result is reported, not gated. The simulator and fleet start is announced first.

## 7. Not in scope

- The P_D tables and the miss memory (LIKELIHOOD §4 gaps): re-measure after this, since unassigned masks inflated the misses.
- The armchair born as sofa.
- The parts model used by the camera faces and the beam (unchanged).

## 8. Left to the builder

- The exact mapping of the belief's (w, d, yaw) to the bbox half extents. It must match `beam_parts`' convention; test it on a
  non-square box with a yaw of 90°.
- Whether `bbox` comes from the union of the parts' extents or from the state's (w, d, H). They should agree. If they don't, use the
  state, and report the difference.
