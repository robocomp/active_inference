# One question for "same object": explain before birth, and a belief that admits it was too sure

Date 2026-12-26 · branch feat/view-information · status: DRAFT for owner approval
Evidence: docs/superpowers/results/2026-12-26-births-bursts.md (commit c481cc66)
Owner choice 12-26: approach **A + B**.

## 1. Intent

The robot is not a cartographer (owner 12-24). A node that is born and deleted within a second is the instability
the goal forbids, and a node that sits 0.5 m from its object while claiming σ = 3 cm is the inaccuracy that matters
when the robot comes to interact with it. Both come from one loop (c481cc66):

1. an existing node's belief is 0.5–0.7 m off, with σ of a few cm (fitted from 5–6 m away);
2. a correct detection passes the centre test (m² ≈ 2.9 < 9) but the shape term (points outside the believed solid)
   puts the joint statistic far above its gate (tourET fridge: T ≈ 132 vs 12.5) → the pair is rejected;
3. the detection is unassigned → after BirthFrames it is born as a new node;
4. the merge sweep (`rc::one_or_two`) says P(one) = 0.6–0.94 and drops the newborn — "no memory of its own";
5. the survivor never saw the data (Δstate = 0); repeat every ~0.4 s.

Two parts of the engine answer "are these the same object?" — the association gate and the merge — and they
disagree. The merge's own comment names the missing piece: "the visibility-aware association … is what keeps a
displaced instance from staying displaced". No step today lets a displaced, overconfident node learn it is displaced.

## 2. Goals, non-goals, anti-goals

Goals
- G1: a detection that the merge model would call "the same object" as an existing node never births.
- G2: that detection's data reaches the existing node, and the node can move to it within a few looks.
- G3: one model decides "same object" for association-of-last-resort and for merge (no second rule).

Non-goals
- Re-deriving the shape statistic or the joint gate (spec 2026-12-25 envelope stays as is).
- The far-range overconfidence itself (why a 6 m fit reaches σ 3 cm) — approach C, parked; B makes the belief
  recover from it instead of preventing it.
- The PMB birth model (not live; `BirthModel = "base"` on every agent) — A sits before both birth paths, so pmb
  inherits it, but pmb is not tested here.
- The volatility / "moved" model. It models real relocations (fridge: 2.1·10⁻⁴ moves/day, 0.10 m); the fridge never
  moved. It is left untouched.

Anti-goals (the change fails even if the fridge is fixed)
- AG1: neighbour theft returns — a dining chair's detection given to the next chair's node (the reason the shape
  gate exists, spec 2026-12-14).
- AG2: a settled, correct node is pulled about by detections that are not its own.
- AG3: a fixed number appears anywhere (an inflation cap, a distance radius, a ν picked to make a tour pass).

## 3. Approaches considered (owner picked A + B)

- **A. Explain before birth.** After the gate's assignment, each detection left unassigned is asked the merge's
  question against nearby nodes, with the detection as a point belief. If "one object" wins, the detection is
  explained by that node: it is assigned to it, and accrues no birth evidence. Same information the merge already
  uses, one cycle earlier, no flicker. Alone it leaves the node's own σ-3 cm prior holding it in place — slow.
- **B. Belief misspecification from surprise.** When a node is given a detection, the node's predicted covariance
  is scaled by the evidence that the belief is wrong, read from the same joint statistic the gate computes. A
  Student-t belief instead of a Gaussian one. Not the rejected λ̂ (12-14): λ̂ scaled the SENSOR noise from
  frame-to-frame scatter, which cannot see a persistent bias; B scales the BELIEF from the one signal that does.
- **C. Merge absorbs the newborn.** Keep the birth, fold its look into the survivor at merge time. Same
  information as A, one cycle late, with the node flicker the goal is against. Dropped.

## 4. Design

### 4.1 A — explain before birth (common/instance_tracker + countable)

Where. `InstanceTracker::update`, between step 2 (greedy assignment) and step 3 (death), so a node that explains
a detection is not charged a miss and the detection never reaches the birth step (step 4). It runs on the
`assignment` both birth paths read (base streak and `pmb_births`).

Hook, not hard-wired. `TrackerParams` gains an optional callback

```cpp
// P(det d and track t are ONE object), the merge model's answer; empty ⇒ no step, bit for bit (every non-countable agent).
std::function<double(int det, const TrackView&, std::span<const DetectionView> dets)> one_object;
```

The tracker stays free of countable types. countable assigns it in `run_cycle` (countable_tracker_cycle.h), after
`st.tracker.set_params(tracker_params(...))` and before `update`, as a closure over the hooks `h` — the same way
`run_cycle` already sets `DetectionView::predict` per detection — through a new hook `h.p_one(det, track_id, dets)`
that reads the instance from the cycle's snapshot (it needs the belief's size/yaw variances, which `TrackView`
does not carry). Every other agent leaves it empty.

The question. countable's callback builds two `MergeTrack`s and calls the existing `rc::one_or_two`
(countable_merge_explain.h:259) with the `MergeModel` the merge sweep uses (`trk::merge_model(core_params_, area)`):
- the node: `merge_track(instance, p)` exactly as the sweep builds it;
- the detection: a seed — exactly the uninitialised-instance branch of `merge_track` (P = R² I with
  R = detection_noise_m, or det.xy_var when ≥ 0; size variance from the class prior; yaw variance ∞). Precedent:
  RecallCand round 1 and the merge's own seed branch;
- the look: the current cycle's detection centres EXCEPT d. The seed is built from d, so scoring d again in the
  look would count it twice. (The merge sweep passes `last_dets_xy`, the previous cycle's centres, because it runs
  before the new detections are built; A runs after, on this cycle's set.)

Decision. For each unassigned detection d, among the tracks the z-gate does not reject, take the track with the
largest P(one). If P(one) > ½ the detection is EXPLAINED by it:
- the track is not yet used this cycle, or `multi_det_per_track` is on (it is, in countable) → `assignment[d] = t`,
  and `det_used[d]`, `trk_used[t]` are set exactly as step 2 sets them (so the node is not charged a miss);
- otherwise → d is marked explained: no assignment, and it is excluded from step 4 (no candidate match, no new
  candidate, no birth evidence).
½ is the MAP boundary of a two-hypothesis posterior, the same boundary the merge sweep and the delete rule (owner
12-19) already use; it is not a tuned level.

Record. `TrackerResult` gains `std::vector<char> explained` (per detection: 1 when assigned or marked by this step)
and the P(one) of the chosen track, written to the tape and the gate CSV (new columns `explained`, `p_one`) so the
replay and the logs can count it.

Why this guards AG1. The merge model already prices neighbours: two chairs 0.6 m apart with σ of centimetres have
P(one) ≪ ½ under `one_or_two` (otherwise the sweep would already be merging them). A only ever acts where the
merge would have deleted the newborn anyway — it moves that decision before the birth instead of after it. The
replay check (§5) verifies this against ground truth, not by argument.

### 4.2 B — the belief admits it was too sure (common/ai_belief + countable)

Model. The node's predicted θ is Student-t rather than Gaussian: θ | τ ~ N(θ̄, τ P̄), τ ~ InvGamma(ν/2, ν/2).
Given one assigned detection whose joint statistic against the belief is T with k degrees of freedom (centre m²
plus the shape term, k = 2 + shape k — the numbers `pair_gate` already computes), the posterior scale is the
Student-t filter's closed form (Roth, Özkan, Gustafsson 2013):

  s = (ν + T) / (ν + k),    P̄ ← s · P̄  (θ block, cross terms included), applied after the predict, before the update.

Consistent data (E[T] = k) gives s ≈ 1 and the Gaussian filter bit for bit in expectation; the fridge
(T ≈ 132, k ≈ 3–4) gives a large s and the update moves the node in one or two looks. No cap: s is what the
model says (AG3). s < 1 is allowed by the formula and is applied too — a detection that agrees better than
expected tightens the prior (the t posterior, not a one-sided patch).

Which detections. Every detection assigned to the node this cycle (by the gate or by A). `pair_gate` computes
m²_centre and the shape term before its accept test, so T and k exist for a rejected pair too (A's case). The t
scale is about the PRIOR, which enters once per cycle: with several detections on one node (multi_det_per_track
fuses them as sequential updates, specificworker_lifecycle.cpp:449), the scale is computed once from the stacked
innovation, s = (ν + ΣT) / (ν + Σk), and applied on that cycle's first update; the later sequential updates of
the same cycle use 1.

ν. ν is the belief's tail weight: how often a belief this confident is wrong by this much. It is a model
parameter, not a pass level, and it must not be chosen to make a tour pass (AG3, "no fitted bounds"). Design
choice (open for the owner, §7 Q1): ν is inferred per class online by the t-filter's EM update of ν from the
stream of (T, k) on the node's assigned detections, under a log-uniform prior on its support ν > 2 (the
mathematical bound for a finite mean scale, not a tuned value); its running value is logged (`nu_hat`).
Selection: before A, gate-assigned detections were cut at T ≤ gate, so their stream had no tail and would drive
ν to ∞ (the Gaussian). With A, same-object detections above the gate are assigned by P(one), which depends on the
centre and the class size spread, not on the shape term — so the union stream is not cut in T. The ν update uses
that union; the synthetic test in 5.2 checks it recovers a known ν from a stream selected this way.

Engine entry. A per-update frame field, by analogy with `q_scale` (persistent_engine.h:105):

```cpp
float prior_scale = 1.0f;   // B: the Student-t posterior scale on P̄'s θ block for this update; 1 ⇒ bit for bit
```

applied to the θ block (rows and columns, cross terms included) of `P_bar` right after it is copied from the
predicted `P_` (persistent_engine.h:1172) and before `m.set_covariance(...)` (:1183), so every later user of P̄ in
the update — the model's terms, the GN step, the jump statistic, the free-energy and information-gain accounting —
sees the scaled prior. Not applied on a belief's first update (the branch at :1178 that rebuilds P̄ from the class
prior: there is no belief yet to be wrong). The information gain an update reports will be larger after a large
s; under the t model that is correct (the prior really was that broad) and is intended. The countable fitter sets
it from the tracker's T and k for that detection (TrackerResult carries them per assigned detection: new vectors
`assign_T`, `assign_k`). The jump/volatility statistic (`jump_evidence`) reads the SCALED P̄: under the t model
that is the belief's prior, so a misspecified belief explains its own correction and does not read it as a move.

Why this guards AG2. Only assigned detections scale P̄, and assignment requires either the gate (T ≤ gate, so s
is modest) or A (P(one) > ½ under the merge model). A neighbour's detection reaches neither. Whatever B does to a
node, it does with that node's own detections.

Logging. The track log gains `prior_scale` and `nu_hat` per measured row.

## 5. Test plan

Offline first; no live run until 5.0, 5.1 and 5.2 pass. One recording, one scoring; any second look is disclosed.

5.0 Does A fire? — a go/no-go before building anything. The merge's P(one) = 0.6–0.94 in c481cc66 was node vs.
newborn NODE, not node vs. detection seed. A small offline tool computes `one_or_two(node, seed(d), look \ d)` for
every rejected pair in the four burst gate CSVs (tourET fridge, sofa; tourES chair, sofa), with the node's belief
from the replay, and for every detection pair between distinct ground-truth chairs (the AG1 side). Go: the burst
detections score P(one) > ½ and no different-object pair does. No-go: stop and return to the owner with the
numbers — A + B as designed would not close the loop, and that is a finding, not a tuning job.

5.1 A on the recorded tapes (tracker_replay counterfactual; tourET fridge + armchair-as-sofa, tourES chair + sofa,
tourER all agents). The replay steps each node's belief as RECORDED, so it tests assignment, births and merges,
not relocation (the replay's stated limit).
- Pass: born-and-merged-within-1 s count drops to 0 on the four bursts; no birth whose detection had P(one) > ½.
- AG1: for every detection A assigns, the ground-truth object nearest the detection equals the ground-truth object
  of the node it was given to (gt_error.csv / score_stability GT). Any mismatch = fail, reported per case.
- The other agents' replay decisions unchanged except where A acted (agreement report as in c481cc66).

5.2 B on the engine (unit tests, common/ai_belief/tests and countable_concept/tests):
- synthetic far-fit: a belief at 0.55 m from truth with σ 3 cm, fed correct detections → converges to truth
  within a stated number of looks, and with `prior_scale = 1` does not (the control);
- consistent stream: detections drawn from the belief's own model → mean log s ≈ 0, posterior covariance within
  sampling error of the Gaussian filter's;
- `prior_scale = 1` ⇒ engine output bit for bit equal to today's (existing replay_test passes unchanged);
- ν update: synthetic streams with known tail weight recover it (consistency, not a tuned target).

5.3 Live, after 5.1 + 5.2 and owner OK: one tourET-route tour with A + B, scored by the stability score (S) and
the focus accuracy (A) side by side, against tourET_p1. Expected: births near 31–35 (the non-burst count), fridge
within its σ of GT after it is seen up close, no rise in chair mis-association.

## 6. Constraints

C++23, and/or/not; no `runtime_checked_*`; `std::from_chars` for parsing, `imbue(classic)` for written data;
builds `-j8` under the memory-capped scope; empty `one_object` and `prior_scale = 1` reproduce today exactly for
every agent that does not opt in; tape/CSV schema changes append columns (old tapes still replay).

## 7. Left to the builder / open for the owner

Owner
- Q1: ν — inferred online per class (this design) vs. derived from a stated model of how fits go wrong
  (e.g. from the range-dependent common-mode term). The design runs with the first; the second would need its own
  derivation.

Builder's calls (state them in the plan)
- The exact place in `update()` where the hook runs relative to the z-gate and the multi-detection rule, within §4.1.
- Whether `assign_T`/`assign_k` travel in `TrackerResult` or in a side struct the fitter reads.
- The non-countable case where a track is used and `multi_det_per_track` is off: §4.1 fixes the behaviour
  (explained, not assigned); how it is recorded is the builder's.
- The tape version bump and the replay comparison of the new fields.
