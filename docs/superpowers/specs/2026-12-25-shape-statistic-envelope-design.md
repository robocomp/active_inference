# The shape gate tests a mask against the object's envelope, not its parts (design, 2026-12-25)

Status: requested by the owner 12-25 ("write the shape statistic fix design"), approved 12-25. Amended 12-25 (owner: "amend the
envelope spec") after the external review `CORTEX-synthesis-2026-12-25`: B is the fallback arm (§3); the envelope is the box ∪ the
back panel, so box classes are unchanged (§5); the pass rules add false merges, phantoms and numeric-id audits (§6); the replay
is centre-only (§6). Worktree view-information.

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

**Amendment 12-25.** The external review recommends B, from the census note (548ecab9), which predates this spec. B stays the
FALLBACK ARM: it is built and run only if A fails R5 (cross-object assignment) or R7 (false merges, phantoms).

**Checked on the census example (12-25, `chair_example_1.csv`, the gate CSV's own variances).** Under A the mask scores T = 10.6
against the joint gate 12.53 (today 174.9). It is accepted, with a thin margin. The rest is the horizontal term: x_out = 0.236 m
beyond the footprint, unchanged by A. That is background seen through the chair, or a footprint estimated too small. It is
reported, not tuned away; it is the case C exists for.

A is recommended. It is the smallest change that matches the observation model of a mask. It needs no new constant: kRobustQ, var_edge
and the joint gate are unchanged, and kRobustQ is already flagged as inherited.

## 4. The cases the gate exists for (spec 2026-12-14 rev 1, bed fault c) must still be caught

- **The robot's tray** (z ≈ 0.8, inside the body silhouette): caught by the self-body term (−2 ln f), which A does not touch. Above a
  bed it is also above H.
- **A floor-spanning mask centred on a settled object:** caught by the horizontal term. Its points extend about 1 m beyond the footprint.
- Both are pinned by `instability_precision_test` cases (2) and (3). They must stay red/green as now.

## 5. Interface

**Amended 12-25: the envelope is the box ∪ the back panel, carried in the existing `parts` field.** A single bbox would drop the
bed's headboard panel, which stands above H at the back. A headboard mask would then pay the top term, which is a regression the
first form did not intend. `common/ai_belief/parts_geometry.h` already builds the right solid for the "box" classes: `beam_parts`
returns `envelope_beam_part` (the whole box over the body band) ∪ `panel_beam_part` when the class has one.
- So the envelope = that same pair, for every class.
- For the "box" classes (bed, nightstand, refrigerator, hood) it is exactly today's solid: their shape t is bit-identical.
- Only the "parts" classes change: chair, table (its solid is the top only) and toilet.
- The hood is therefore not expected to change. Its rejections (census: mixed, t 14–50) have another cause, reported separately.

In `common/ai_belief/parts_geometry.h`: a new `envelope_parts(cx, cy, H, w, h, yaw, T, span)`, the "box" branch of `beam_parts`
(the envelope part, then the panel if `T.has_panel()`). It uses the same functions, so the axis convention is `beam_parts`' by
construction: x across w, +y toward the back face, local = R(−yaw)(p − c).

In `countable_concept/src/countable_belief.h`: `CountableBelief::envelope_parts()`, the belief's state through it, next to
`solid_parts()`.

In `countable_concept/src/countable_tracker_cycle.h`: `shape_envelope(b, cov, bool envelope)` takes the switch, with no default.
It fills `parts` from `envelope_parts()` when the switch is on and from `solid_parts()` when it is off. The variances are unchanged.
`track_view` takes the switch too, and its callers pass the cycle's `CoreParams`. `common/instance_tracker/shape_gate.h` is
unchanged: `shape_statistic` with one part is the scoring of §3 A.

The switch is a new `CoreParams` field recorded on the tape, `shape_envelope_bbox`. It is set on in the agent
(`fill_core_params`), next to `shape_gate`. A tape without the field replays with it off, which is the decision it recorded. The
tracker replay gains `--shape-envelope-bbox on|off` to override the recorded value. That makes it a counterfactual switch for the
replay, not a tuning knob.

## 6. Pass rules (fixed before any run)

**Unit** (`instability_precision_test`, plus a new `shape_envelope_test`):
U1. Cases (2) the tray and (3) the floor-spanning mask still reject with the switch on.
U2. The census's example chair mask (`chair_example_1.csv`, committed as a fixture under `countable_concept/tests/data/`),
   with the gate CSV's variances for that pair:
   - under its recorded six parts it rejects (t = 174.9 ± 0.5);
   - under the box spanning those parts it is accepted, i.e. under the joint gate 12.53 (expected 10.6).
U3. Convention: a non-square box at yaw 90°: a point is inside or outside exactly where `beam_parts`' box puts it.
U4. Box classes: for a bed belief (box + panel), the envelope equals today's solid, part for part.
U5. For a chair belief, every solid part lies inside the envelope (1 mm tolerance). If one does not, report it (§8).

**Replay** (the four tours' tapes EN/EO/EP/EQ, tracker replay with `--shape-envelope-bbox on` against `off`):

R3. Chair, table, toilet: the share of detections within 0.5 m of a node with a covariance that get assigned. Report it per class
   and tour. The rule is that the median per-detection shape t of those pairs falls under the joint gate. Hood: reported; no change
   is expected (§5).
R4. No class loses associations: bed, sofa, nightstand and fridge assignments with a covariance do not fall.
R5. Cross-object mis-association: the count of assignments with a centre distance above 0.5 m, against off. It must not rise for any
   class. If it rises, that is a reported regression, the B arm is run, and the design returns to the owner.
R6. Births: the replay's births per class. Report them against off; fewer re-births are expected.
R7. **(Added 12-25, from the external review.)**
   - **False merges:** a merge whose two nodes match different true objects.
   - **Phantoms:** a birth matched to no true object of its class.
   - Both are matched by position, with the census's matching. Neither may rise against off. If one does, it is treated as R5.
   - **Audit:** every count is audited by NUMERIC node id, not by name, because names are reused. The class and the id are
     reported separately.

**On the replay's limits:**
- Existence is not re-decided by a changed association. Its hit/miss is recorded on the tape (pass 1), so the removal effect
  can't be measured offline.
- (Added 12-25.) The replay has no prediction hook, so it gates every pair on the track's centre. The live agent may use the
  predicted visible centroid ẑ (LIKELIHOOD §3.4). On the census tapes the replay reproduced every live assignment, so ẑ changed
  none there. The live tour is where both act together.
- A birth that differs from the recording has no engine dump, so the replay gates it on its centre alone. These are counted
  (`ReplayReport::shape_centre_only`) and reported.

**Live,** once, after U1–U5 and R3–R7 pass: one tour on the same route, with the class-rule fix (186d25c7) and this change. Score it with
`tour_stability_score.py` and the census. Report the births per real object, the false removals, the phantoms, the false merges
and the median node life against EO/EQ, all by numeric id. The result is reported, not gated. The simulator and fleet start is
announced first.

## 7. Not in scope

- The P_D tables and the miss memory (LIKELIHOOD §4 gaps): re-measure after this, since unassigned masks inflated the misses.
- The armchair born as sofa.
- The parts model used by the camera faces and the beam (unchanged).
- The focus idea (owner 12-24) and the review's committed_state() / estimate_for_action(). The gate answers "is this mask this
  object's?" for every object, which is a stability question. Precision for a focused object is a later design, outside the
  gate. Option C is the candidate gate for a focused object.

## 8. Left to the builder

- If a chair or toilet solid part pokes outside the envelope (rule U5), keep the envelope (the state's box) and report the
  part and the overhang. Do not grow the box to cover it.
