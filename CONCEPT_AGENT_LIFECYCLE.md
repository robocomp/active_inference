# Concept-Agent Lifecycle Contract

The **normative** contract every `<obj>_concept` agent must satisfy. `CONCEPT_AGENT_RECIPE.md` describes the
module *structure* (files, classes, DSR wiring); this file describes the *behaviour* — what an agent is
allowed to do to the shared scene graph and on what evidence.

Why it exists: the same defect class has been found and fixed three separate times in three agents
(silhouette existence "seeing through walls": refrigerator → door → table+cabinet), and a threshold that
deleted objects the sensor provably could not see (`ZedClearLosFloor`) survived in a hand-rolled copy of a
stage that already had a shared, correct implementation. Both were possible because the lifecycle was
structure without a contract. **A stage stated here is a stage a new agent — or a generator — cannot forget.**

Five stages: **CREATE · UPDATE · REMOVE · HISTORY · OWNERSHIP**.

---

## 1. CREATE — birth is tracker-only

**Required module:** `common/instance_tracker`. No agent may birth an instance from its own logic.

- Birth is **evidence-accumulating, not a counter**: a detection matures a *pending candidate* over
  `birth_frames`, and each frame contributes `Detection::birth_evidence` (default `1.0`).
- `birth_evidence` is the **only sanctioned hook for a birth prior**. It is continuous: a corroborated
  detection matures faster, a suspect one slower. `Tracker.BirthFusion` already uses it in the *raise*
  direction (residual-field corroboration); §4.2 uses it in the *lower* direction.
- `Detection::birthable = false` marks a detection that may **refine** an existing track but never birth one
  (e.g. a peripheral/360 sensor). Multi-sensor policy: **one sensor births, peripheral sensors only cue
  attention.**
- **Names and uids come from `common/instance_identity`** (2026-11-01): the next `<prefix>_<N>` is max(persisted counter in
  `etc/instance_identity.csv`, highest live N) + 1, written before use — never from a live-graph scan alone, which
  re-issued a dead instance's name after a restart. `object_uid = (agent_id << 40) | N`.
- `birth_min_sep_m` from every existing track *and* every other pending candidate — anti-duplicate.

**Invariant:** an agent must never create a graph node for an instance the tracker has not birthed.

*(2026-11-15, door_concept only, behind `Existence.OneModel`, default false.)* Door birth is the one sanctioned exception to
"tracker-only": under `Existence.OneModel = true` a door is born BY COMPARISON inside door_concept (see "door_concept CREATE
(one-model amendment)" in §1's door note below). The shared tracker (`common/instance_tracker`, not edited) only holds
candidates and keeps one track per detection; it no longer decides that a door exists. Every other agent keeps this section as
written. Until the owner accepts the live series the flag stays false and the older door birth below is what runs.

**Every node this fleet inserts carries its birth time.** `common/graph_provenance/creation_stamp.h`
(`rc::provenance::stamp_creation(*G, node)`), called immediately before `insert_node`, writes one instant in
two forms: `timestamp_creation` (uint64 ms since the Unix epoch — code subtracts) and `creation_datetime`
(local civil ISO-8601 with offset, `"2026-08-06T14:32:07.512+0200"` — the DSR graph viewer's attribute table
shows this one). This is not optional decoration: without it the graph answers "what exists" but never "since
when", and the CRDT's own per-attribute timestamps move on every write, so they date the last update, not the
birth. `rc::provenance::age_s(G, node)` reads the age back.

Written **once, before the node exists**, and never refreshed. A re-acquired object gets a NEW stamp — it is a
new node with a new id, and only its *name* carried over (§1's re-acquisition rule); "when did this object
first appear, across deaths" is an existence-belief question, not a node-provenance one.

Scope is every node, not just instances: affordance children, `room`/`wall`/`floor`, the controller's
temporary obstacles and the retina's channel nodes are stamped too, so a stale node in the shared graph
can always be dated against the run that leaked it.

---

## 2. UPDATE — a frame must earn the right to move geometry

**Required module:** `rc::ai::update` (`common/ai_belief/recursive_laplace.h`) with the agent's own
generative model. The Bayesian math lives in the engine exactly once.

**Admissibility contract.** A frame may touch the geometric mean only when it is

1. **resolvable** — enough un-cluttered surface to constrain the state (point mass, clutter fraction,
   truncation). *Not distance*: a dense far view beats a starved near one.
2. **centred** — the object is in the sensor's reliable region, not clipping the periphery.
3. **still** — ego-motion smear below the level at which the mask is a shared blur.

Otherwise the cycle is **`predict()`-only**: mean HELD, Σ inflates. Association and existence do **not** read
this gate, so an inadmissible frame still *confirms* and still *tracks* — only geometry is frozen.

This is the attention/fixation analogue: intake is suppressed outside a fixation, not merely down-weighted.
It is a deliberate, flagged threshold, justified because the graded alternative provably cannot do the job —
the engine saturates a frame's information at `Σc⁻¹`, a **nonzero** asymptote, so a bad frame is attenuated
but still moves the mean, and accumulation over hundreds of frames beats attenuation.

**Per-frame quality is expressed as covariance, never as a gate.** Range, obliquity, coverage and ego-motion
enter through the per-frame common-mode `Σc` (Woodbury-marginalised in the engine) so N correlated points
cannot collapse σ. Add new quality signals there, not as `if` statements.

**A LiDAR ray set attributed by an assigned mask is a frame of its own** *(countable_concept, behind
`Model.LidarMeasuresOnGated`; spec `docs/superpowers/specs/2026-11-15-lidar-measures-design.md` G1–G6, §7c)*. On a cycle
whose camera frame is gated, the rays selected around the assigned mask's cloud still update the belief, with the camera
points left out (the camera gate keeps its meaning for camera points); a cycle with no assigned mask stays predict-only.
Its "resolvable" is the existing ray-count/coverage precision; its "centred" is attribution by the mask (each return's
precision × its membership m = π_mask·Φ(s/σ_px) in the mask, σ_px the projection's own uncertainty, no new constant); its
"still" is the shared error it carries — no longer a per-frame common mode but a persistent latent. The class prior is
counted once (birth + the first admissible camera frame's relational terms); a shared sensor error persists across frames
and decorrelates with the viewpoint, so a parked look is one look.

**Observability covariates must not be circular.** A covariate that decides whether a DOF is observable must
not be derived from the point estimate of that same DOF — a wrong estimate then declares its own error
unobservable and protects it. Evaluate under the posterior (or from data) instead. *Live precedent:* the
chair's backrest-normal obliquity, computed from the belief's own yaw, reported `oblq_cos = 0.001` and froze
a yaw that was ~45° wrong.

### 2.1 GF1 amendment (2026-12-10, countable_concept): the update has no gates

The admissibility contract above is superseded for `countable_concept` (the bed / nightstand / toilet / chair / refrigerator / hood /
table classes that run as its manifests). The Fable engine review (`docs/superpowers/reviews/2026-12-10-fable-engine-review.md`,
§2 items 1-3, 12, §1.8, §4.3) found each of the three gates to be a model term in disguise, and CLAUDE.md forbids the gate:

| was | now |
| --- | --- |
| **be-still** (moving AND off-centre ⇒ predict-only; `AI2Still*`, `AI2MovingUpdateCenterRadius`) | no gate. The ego-motion smear is the interaction-matrix variance staged as the fresh latents `u_cam` / `u_L` (`CountableFitter::ego_motion_variances`): a moving frame updates and its σ is inflated by what the motion costs. The gate counted the same smear twice (959 of 1034 bed rows gated). |
| **truncation** (`AI2TruncGateFrac`; also a zero in `frame_weight`) | no gate. A mask cut by the image border bounds the visible top from below, it does not measure it: `CountableFrame::top_censor` makes the observed-top anchor a censored observation (the pull from above is dropped, the lower bound stays). The point-to-surface likelihood needs nothing (fewer points, not biased ones). Birth no longer zeroes either (the persistent birth already enters a clipped extent as a lower bound, F1.3). |
| **step guard** (`MaxStepM`, restore if the state moved > 1 m) | the per-frame innovation likelihood (`rc::fe::weigh_frame`, `countable_frame_fe.h`): d² = sᵀ(P̄ − P)⁻¹s, the chi-square of the update's step under P̄ + R, feeds an inlier/outlier mixture (no keys: π_o = clutter/(clutter + P_D) of the class detection table, the outlier spread σ_o = the association gate `Tracker.GateFallbackM`, added on the metre DOFs); the posterior inlier weight tempers the frame (`look_weight`, `lidar_look_weight`) and the update is run again. Only a non-finite state is still restored. The first measured update is not weighed (its move is the class prior correcting the seed). |

The six keys are retired (a config that sets one is refused). **"STABLE"** (`model_stable`) additionally requires information:
½log|Σ₀| − ½log|P| ≥ `the sign of the information gained` (1 nat) — hood_30 had been "STABLE (F=0.0000)" with zero measured updates.

Which agents this reaches: the countable binary (`countable_concept`, with `bed`, `nightstand`, `toilet`, and the `chair`, `refrigerator`,
`hood`, `table` classes of their `etc/countable.toml`). NOT reached: the legacy per-agent binaries `chair_concept`, `table_concept`,
`hood_concept`, `refrigerator_concept`, `cabinet_concept` (their own `*_fitter.cpp`, `etc/config.toml`) still carry the old gates, the
`MaxStepM` guard and the per-point `free_energy`; so do `door_concept` and `bottle_concept`. Porting them is a separate change.

### 2.2 The published `free_energy` (GF1)

The attribute `free_energy` on every countable node is, from GF1 on, **one object's variational free energy in nats**, extensive over
objects (the sum over nodes, `fe_total.csv`, is the global monitor). It was the mean per-point camera energy of the last accepted frame
(held when gated, 0 before the first update), which no code read. Per object and cycle:

* **cycle with a measured update:** `F_fit = data + prior + complexity` of the engine's Laplace step
  (`rc::ai::engine::FreeEnergy`, `persistent_engine.h`):
  `data` = the channels' energy at the reached mode (camera points, LiDAR rays, every once-entered anchor / prior factor of the
  model; the point terms are unit-peak kernels, so nats relative to a perfect surface fit), `prior` = ½(x\* − x̄)ᵀP̄⁻¹(x\* − x̄),
  `complexity` = ½log|P̄θθ| − ½log|Pθθ| (the information the update absorbed). `data + prior` is the engine's J at the mode.
  A birth is the first update: its prior term is the class prior's entry and its complexity the gain over Σ₀, so the birth's
  model-change cost is inside it.
* **cycle without one:** the information lost since the last measured update, ½log|Pθθ| − ½log|Pθθ,ref| (≥ 0 while the predict
  only inflates), instead of a held value or 0: an unobserved belief whose σ grows becomes visible. ⚠ before the first measurement
  there is no reference and the term is 0; such an object shows only through its existence term and a refused "STABLE".
* **plus the existence evidence** of the last existence step as a Bayes factor against "nothing there":
  `−log(1 − p + p·e^Δ)` with p = P(exists) before the step's pre-clamp increment Δ (negative when a probable object is seen,
  positive when it is not). It enters on the NEXT tick's publish (the existence step runs after the fits).

A NaN anywhere (a covariance without a positive pivot) is "no number": the cycle is treated as unmeasured, never as 0. The per-point
mean (the old value) is kept as the diagnostic `fit_nll_per_point` (`inst.dbg_energy`): it feeds the attention baseline /
surprise (`fe_baseline`, `fe_surprise`) and the dashboard's FE plot, not the attribute. Attribute name unchanged
(`room_concept/estimation_scripts/scripts/fe_census.py` keeps working; its values change scale: nats, signed).

---

## 3. REMOVE — evidence, never a miss-counter

**Required module:** `common/existence_belief` (`rc::exist`). One scalar log-odds `L` per instance, clamped
to `±L_max` so it stays **finite and recoverable**.

**The discipline, in order of precedence:**

| observation | verdict |
|---|---|
| occupancy (a return / a lit mask inside the volume) | **confirms** — holds `L` up |
| predicted-visible but absent | **removes** — the only removal evidence |
| occluded, out of FoV, or not probed (`n_reached == 0`) | **HOLDS** — never absence |

**Mandatory clauses:**

- **Absence is always weighted by P(detect | present).** A miss only argues for removal to the degree the
  sensor could have resolved a present object from here. The weight must scale the **saturated per-cycle
  log-odds**, not the raw pixel/point count — scaling the count is a no-op, because the count is large enough
  that even a 2%-resolvable view still lands at the full `±llr_occ` ceiling.
- **Line of sight must include walls.** A wall is not a YOLO class, so mask-based occluders alone let an
  object in the next room project into the frustum, land on unmasked wall pixels, and vote its own removal at
  full strength. Use `rc::occlusion::walls_block()` against the room polygon. *This is the clause whose
  absence caused the same bug three times.*
- **No pd floor.** Any constant added under P(detect) re-creates removal-without-evidence. If an unresolvable
  instance must eventually be reaped, route it to a **verification pull** (go look), not to a silent decay.
- **Debounce on evidence cycles**, not wall-clock, so mixed sensor rates do not bias it.

An agent may substitute the tracker's negative-information death (`death_frames`) *only* if it has no
existence channel at all; this must be recorded as a deviation in §6.

**Amendment EX1 (2026-12-10, countable_concept only; `countable_concept/src/countable_existence_model.h`).** The ±`L_max`
clamp and the removal debounce are replaced by model terms, the clauses above are kept: (i) **no clamp** — `L` is predicted by
an existence **hazard** from the class manifest's `[prior.permanence]` (move rate × P(a move leaves the footprint)), which bounds
it by itself (odds after a predict ≤ p_S/(1 − p_S)), finite and recoverable; (ii) absence is weighted by the **measured**
P(detect) (the P_D-by-visibility × range table, averaged over the pose belief, line of sight through walls and furniture —
since LS1 (2026-12-11) a continuous visible share of the silhouette, walls certain, furniture weighted by its existence, so a
half-hidden object has half the P_D instead of none; `pmb::visible_share`);
(iii) **no removal boundary and no debounce** — `p` is published and consumers price it; a node is deleted only when the
published `p` × its in-room mass is 0 (the float has underflowed, or the whole pose belief lies outside the room). The LiDAR
carve and the contour no longer move existence (class-agnostic / superseded by the table's range axis; EX1_REPORT).
Other agents keep `rc::exist` and the clauses as written.

---

## 4. HISTORY — no constant may stand in for experience

The stage that makes a model *settle*. Two clauses, both instances of one move: **a constant becomes an
inferred, covariate-dependent latent with a hyperprior pull-back.** See `MODEL_HISTORY.md` for the theory.

### 4.1 No agent may use a constant process noise

**Why.** For a static model (`F = I`) the predict step is `Σ ← Σ + Q`, applied every frame regardless of
whether anything was observed. Two consequences follow, and neither depends on how long the object has been
tracked.

**(a) Unobserved, precision decays linearly in frames.** `Σ(n) = Σ₀ + Q·n`, so the time to double the
variance is `τ = Σ₀/Q`. With `AI2ProcessStdM = 0.005` (`Q = 2.5e-5 m²/frame`):

| | Σ | τ = Σ/Q |
|---|---|---|
| converged (σ_w ≈ 0.03 m) | 9.0e-4 m² | 36 frames ≈ **3.6 s** |
| prior (σ_w = 0.30 m) | 9.0e-2 m² | 3600 frames ≈ 6 min |

A converged belief returns to its prior after **≈ 5.9 minutes** of not being looked at — and that ceiling is
the same whether the object was tracked for thirty seconds or three hours, because nothing shrinks `Q`.

*Measured, not asserted* (`table_concept/etc/ai2_log.csv`, table_9 cycles 970→2290, 1320 predict-only cycles
with `npts = 0` throughout): predicted `σ_w = √(9.0e-4 + 2.5e-5·1320) = 0.184 m`, observed **0.170 m**. The
next sparse mask — 178 points at 2.39 m — then landed on that 5×-loosened belief and re-cut the table.

**(b) Observed, precision does not accumulate at all — it sits at a floor.** In information form the update is
`Σ⁻¹ ← Σ⁻¹ + i` (with `i` capped at `Σc⁻¹` by the engine's common-mode marginalisation). The fixed point of
one predict + one update, `1/y = 1/(y+i) + q`, is `q·y² + q·i·y − i = 0`, giving for `q·i ≪ 1`:

```
y ≈ √(i/q)        ⇒        σ_steady ≈ (q / i)^¼
```

**A ratio of two rates — elapsed time does not appear.** Evidence is discarded by `Q` at exactly the rate it
is acquired, so three hours of observation leaves the belief in the same state as thirty seconds.

⚠️ Note what is *not* claimed: `τ = Σ/Q` is **not** identical across instances — a converged belief has the
*shorter* τ (36 frames vs 3600), since a small variance doubles sooner. What is identical is `Q` itself, the
absolute forgetting rate, and hence the retention ceiling `Σ_prior/Q`. **Resistance to disturbance is a
function of *current* Σ; current Σ is pinned to a floor by (b) while observed, and decays to the prior by (a)
when not, at a rate independent of history.** Nothing an agent learns extends how long it stays resistant.

**The requirement.** Each instance carries a per-DOF log-volatility `ω` with `Q = exp(ω)`, inferred online
(`MODEL_HISTORY.md` §3). Both quantities above then improve without bound as evidence accrues — the floor
`(q/i)^¼` *and* the decay time `Σ/Q` — which is exactly what a constant `Q` holds fixed.

This is also why a Σ-clamp is not a substitute: `clamp_to_prior` caps the worst case of (a) and does nothing
about (b). Hysteresis must be **earned by evidence** rather than imposed by a bound, and recoverability then
comes from the hyperprior's own pull-back rather than from a threshold.

### 4.2 Every agent must record phantom events; it may consume a false-alarm prior

Classifiers make *confident* mistakes under partial occlusion, so score cannot filter them — but the
recurrence is learnable: the same place, seen from the same bearing, lies the same way every tour.

- **Record**, always: every birth and every death, with world cell, robot pose, view bearing, age at death,
  and the existence state at death (`p_detect`, in-FoV, central, fixated).
- **Consume**, optionally: a per-class false-alarm field `p_FA` indexed on **(world cell × view bearing)** —
  never place alone, because the failure is viewpoint-dependent and a place-only index would suppress a
  *genuine* object placed there from every direction. It lowers `Detection::birth_evidence` (§1); it must
  never set `birthable = false`. Raising the evidence bar keeps the memory falsifiable.
- **Attribution rule:** a birth→death event is evidence of *either* a detector false positive *or* a removal
  false positive. Only count it as a phantom event when the disconfirmation was **confident** (high
  `p_detect`, fixated, close). Learning from unconfident deaths teaches the agent its own removal bugs.

---

## 5. OWNERSHIP — one mechanism, one policy

**Required module:** `[Owns]` in `etc/config.toml` + the presence coordinator. No agent may hand-roll node
cleanup.

- `Owns.nodes` matches **exact names, or a prefix when the entry ends in `*`**. The agent's own node is named
  `"<agent name> <agent id>"` — an entry whose id does not match `[Agent].id` silently matches **nothing**.
- List **both** the agent node and the object glob (e.g. `["table_concept 7", "table*"]`). Omitting the glob
  leaks every object node on shutdown, or forces a bespoke sweep that duplicates the shared one.
- ★**AND THE BESPOKE SWEEP IS NOT MERELY REDUNDANT — IT RACES** (measured 2026-08-16, fixed in all seven).
  Six agents also walked `fitter_->instances()` deleting each node by id. The glob already covers that set
  (checked against the names each agent actually creates), and the loop ran its deletes while the presence
  MONITOR was still live. `cleanup_owned_nodes()` is now: `remove_stale_affordance_nodes()` first —
  affordances are the orphan-safe case `[Owns]` does not name — then
  `presence_coordinator_.cleanup_owned_nodes()`, which stops the monitor before deleting. Nothing in
  between. bottle_concept reached this form on 2026-07-31 and chair's config comment recorded the same
  conclusion; neither propagated, which is the argument for keeping it in this file rather than in a
  comment.
- **A SECOND AFFORDANCE PER OBJECT: `approach`** (2026-10-18, `common/pragmatic_affordance/object_approach.h`).
  An agent that adds `ObjectApproach` must call `approach.remove()` at **every** site it calls
  `affordance.remove()` (retire, death, merge), and `approach.on_node_deleted(id)` in `del_node_slot`. When the
  OBJECT node is deleted from outside, hand the approach to the next compute cycle to remove — never write from
  the slot. Its name `aff_<object>_approach` keeps the `aff_<prefix>` shape, so `remove_stale_affordances` sweeps
  it with no config change. Wired: chair.
- Stop with **SIGTERM/SIGINT only**. `kill -9` cannot be caught, so cleanup never runs and every owned node
  leaks into the persistent graph.
- A **startup stale-sweep** is the safety net for a previous crash. Because nodes may still be syncing from
  the persistent server at `initialize()`, sweep again once on first entry to Operating.

---

## 6. Conformance audit (2026-07-31; Phase 0 columns 2026-11-13)

Derived by reading each agent, not inferred from includes. `—` = not applicable to that agent's sensing.

| agent | CREATE | UPDATE | admissibility | REMOVE | P(detect) | wall LoS | HISTORY record | OWNERSHIP | room follows robot | outline containment |
|---|---|---|---|---|---|---|---|---|---|---|
| table | ✅ resurrects from ltom recall | ✅ | ✅ trunc + fixation | ✅ `rc::exist` | ✅ | ✅ shared helper | ✅ | ✅ | ✅ | ✅ birth + existence |
| chair | ✅ resurrects from ltom recall | ✅ | ✅ trunc + confirm_only + fixation | ✅ `rc::exist` *(Phase 0 re-read, below)* | ✅ shared envelope (`chair_detect.h`: `term_envelope` axes 1 × in_fov × central) | ✅ `walls_block` *(2026-10-31, below)* | ✅ | ✅ *(fixed)* | ✅ | ✅ birth + existence |
| bottle | ✅ resurrects from ltom recall | ✅ | ✅ confirm_only | ⚠️ tracker death only | — | — | ⚠️ unattributable | ✅ | ✅ | ⚠️ birth only (no existence channel) |
| cabinet | ✅ resurrects from ltom recall (classic path; kitchen runs carry no uid) | ✅ | ✅ trunc | ✅ `rc::exist` + left-behind release in BOTH pipelines *(fixed 2026-11-21, below)* | ✅ | ✅ shared helper | ✅ | ✅ | ✅ *(kitchen model re-bound per room 2026-11-21; was classic-only)* | ✅ birth (both paths) + existence |
| door | ✅ birth by comparison (L > 0 on the door model; tracker enforces separation + association) + 2 justified non-tracker creations *(2026-11-07, below)*; *2026-11-15: behind `Existence.OneModel` (default false) the tracker only holds candidates and the birth is decided inside door_concept, every mask shared among four causes (one-model amendment below); live acceptance failed on rate and candidate churn, so the flag stays off (spec 2026-11-14 §13.6)* | ✅ | ✅ one trial per VIEW (view ledger), κ-weighted | ⚠️ costed deletion on the door's own belief, **not** `rc::exist` *(2026-11-07, below)*; *2026-12-14: + passage occupancy, a claimed immovable solid in the passage speaks against the door (below)* | ✅ | ✅ shared helper | ✅ restores from ltsm `remembered_door` notes; refuted places in a private phantom file *(2026-11-14, Task 6)* | ✅ *(fixed; + `aff_door_look_*` 2026-10-21, below)* | — not audited (Phase 0: countable only) | — |
| refrigerator | ✅ resurrects from ltom recall | ✅ | ✅ trunc + confirm_only | ✅ `rc::exist` | ✅ | ✅ *(now shared)* | ✅ | ✅ | ✅ | ✅ birth + existence |
| hood *(2026-11-13, Phase 0)* | ✅ resurrects from ltom recall | ✅ | ✅ trunc + confirm_only + fixation | ✅ `rc::exist` | ✅ | ✅ shared helper | ✅ | ⚠️ `[Owns]` says `hood_concept 21`, `[Agent].id` is 17 (on main HEAD; an uncommitted fix to 17 sits in the main checkout) | ✅ | ✅ birth (wall-mounted: tolerance = depth/2) + existence |
| countable_concept *(2026-11-14; classes nightstand 29, bed 30, toilet 31)* | ✅ resurrects from ltom recall | ✅ (`rc::ai::update`; under `Model.LidarMeasuresOnGated` the shared `common/ai_belief/persistent_update.h`) | ✅ trunc + confirm_only for camera points; mask-attributed LiDAR-only updates on gated cycles; persistent shared errors (2026-11-16) | ⚠️ *(EX1 2026-12-10)* one model, `countable_existence_model.h`, **not** `rc::exist`'s policy: hazard instead of the clamp, measured P_D, deletion only at p = 0 (§3 amendment); existence = occupancy × class, the class factor sets L_cls but no longer deletes on its own debounce | ✅ (fleet-prior envelope, uncalibrated) | ✅ shared helper | ✅ | ✅ `[Owns]` = `<class>_concept <id>` per class | ✅ | ✅ birth (tolerance = ½·max(width, depth)) + existence |
| residual | ✅ | ✅ | — field model, no per-frame gate | ✅ `rc::exist` | — | — | ⚠️ unattributable | ✅ | — | — |
| human | ❌ | ❌ `belief_stabilizer` | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ | — | — |
| language_agent *(2026-10-12)* | — no instances | — no belief | — | — | — | — | — | ✅ | — | — |
| self_calibration *(2026-10-23, skeleton)* | — no instances | — no belief | — | — | — | — | — | ✅ | — | — |
| ltsm `recognition` / `recall_late` / `staged` *(2026-10-24)* | — no instances (decides which KNOWN room this is; births nothing) | — no belief | — | ❌ metric evidence only, no occupancy/absence channel | — | — | ❌ no phantom record | ✅ | — | — |
| retina `place_evidence` *(2026-10-24, PLANNED, not producing)* | — | — | — | — | — | — | ❌ not built | ❌ not yet owned | — | — |
| ltom_agent *(2026-11-01, observer + recall offers)* | — never writes an instance | — no belief | — | — | — | — | — | ✅ | — | — |
| countable_concept, `rests_on` path *(2026-12-09, OF1; test class of1_cup only, no real class yet)* | ✅ tracker-only; the birth plausibility is marginalised over the support mixture (the cloud's top scored against every candidate's top at the PRIOR-ONLY readout, `candidate_plausibility(pts, p, cands, r)`), the claims test is the expectation over the responsibilities (a support's own claim excluded under "rests on it") | ✅ the base is STAGED from the cumulative beliefs before every update (`support::stage_support`: readout → moment match, never `step()`); H prior N(b̄ + h̄, σ_h² + σ_b²), bottom face R += σ_b² + σ_c² · ⚠️ the first update runs at the prior-only base and the short-height hinge latches H there (cup under a table: H +25σ, `of1_end_to_end_test_known_failing`) | ✅ unchanged | ✅ `rc::exist` unchanged; occupancy weight and seniority are expectations over the responsibilities; the class factor scores against the prior-only readout | ✅ unchanged | ✅ unchanged | ✅ no new process noise: the support posterior is a readout (the HMM hazard is not wired); a move between supports is followed by the existing permanence spike + inferred volatility (switch in 1 update, predicted 1) · ⚠️ after a 0.35 m move the xy mean is not re-acquired (σ grows to 0.25 m instead) | ✅ unchanged: no new node, edge or attribute (the support stays internal); `[Owns]` as countable | ✅ unchanged | ✅ unchanged |

*2026-12-09 (OF1, on-furniture support, branch `feat/of1-on-furniture`):* the countable engine's new `rests_on` support (row above)
was audited end to end, graph-free, by `countable_concept/tests/of1_end_to_end_test.cpp` (rendered clouds through the agent's
tracker cycle and the fitter's staging + update). CREATE stays tracker-only. UPDATE reads a per-instance base b̄ ± σ_b staged from a
READOUT of the cumulative xy and data-only H beliefs, so no hazard, decay or process noise was added for the support. Two ⚠️ are
known failures with one cause, the short-height hinge (`accumulate_short_height`) re-entered on every persistent update against
own_height(H) = H − b̄: a body born under a support (prior-only base = the support's top) keeps H near that top, and a body whose
observed own height reaches `HeightPlausibleMin` collapses σ_H as 1/√(gain·n). Result note:
`docs/superpowers/results/2026-12-09-of1-on-furniture.md`.

*2026-10-31 (perception cards, Task 9):* chair's wall LoS cell went from `—` to ✅. `ChairFitter::zed_detectability` now delegates to `chair_p_detect` (`chair_concept/src/chair_detect.h`): `term_envelope(roi_fill) × in_fov × central × walls_block(camera, chair, room polygon)`; a chair in another room gets P(detect) 0 and its absence is no longer charged. Retired `Existence.ZedEdgeOffset/ZedRangeFull/ZedRangeRef/ZedClearLosFloor`. Live check pending.

*2026-11-01 (ltom recall, step 3):* chair's CREATE gained **resurrection**: at a tracker birth, `chair_concept/src/recall_candidates.h` reads the `ltom_recall_<uid>` metaconcept nodes ltom offers under the current room (own agent's uid, `chair_<N>` not live) and `rc::recall::decide` (common/recall_match) picks the MAP hypothesis over {recalled candidates, new} on the room-frame centroid alone (measurement cov `DetectionNoiseM^2 I`, `Tracker.RecallPiMove` / `RecallLogPriorNew`). The newborn then takes that candidate's `chair_<N>` and `object_uid` instead of issuing new ones; a candidate is taken once per cycle. Birth stays tracker-only: resurrection only chooses the identity, never creates, delays or suppresses a birth. Logged as `RESURRECT chair_N uid=.. p=..`. Live check pending.

*2026-11-08 (working room follows the robot, chair only so far):* chair_concept no longer latches its room. `rc::room::follow_current_room` re-resolves it every cycle, so a birth is parented to the room the robot is in. REMOVE gained a channel: a chair whose `parent` is not that room is `left_behind` and is deleted, because its pose is not in this frame and fitting it would corrupt what ltom remembers; ltom offers it back on return. table, bottle, cabinet, refrigerator and hood still latch.

*2026-11-13 (Phase 0, branch `feat/countable-phase0`):* all six countable agents (chair, table, bottle, hood,
refrigerator, cabinet) now share the room code: the working room follows the robot (`rc::room::follow_current_room`),
left-behind instances are dropped (`rc::room::drop_left_behind`, which walks `parent` up to the room so a bottle on a
table is judged by the table's room), births are judged by `rc::room::birth_verdict` against the WORKING room's outline
with a physical tolerance (half-depth / half short side), and births WAIT (tracker `hold_births`, candidates keep their
evidence) while that room has no usable outline. An out-of-room existence term (`out_of_room_logodds`, gain 1.5) is in
chair, table, hood, refrigerator and cabinet; bottle has none (containment at birth only). chair's REMOVE cell was
stale: re-read 2026-11-13, `chair_existence.cpp` integrates into `rc::exist` and decides with
`rc::exist::decide_removal`, so it is ✅. Ledger: `docs/superpowers/plans/2026-11-11-countable-agents-phase0-ledger.md`.

*2026-11-21 (cabinet left-behind release, branch `fix/cabinet-exit-release`):* the cabinet row's "room follows robot ✅"
held only for the CLASSIC pipeline. Phase 0 put `rc::room::drop_left_behind` inside the classic `else`, so the mode
cabinet runs in (`KitchenModel = true`) never released, and its kitchen cell table, built once over the first room's
walls, kept publishing with the FOLLOWED room as parent: `insert_or_assign_edge_RT` on the existing nodes moved
room_1's runs under room_2 and room_3 (live crossing/c3a_1), room_concept could not reap the archived rooms, ltsm gave
no recall, the tour stopped at 2/4. Now: the shared release runs at the top of `compute()` for both pipelines, and the
kitchen model is bound to the room it was built over (`cabinet_kitchen_room.h`, same `rc::room::left_behind` rule):
when that room is left its runs are deleted and the table reset, to be rebuilt over the new room's walls once it has a
usable outline; a run is published only under the room the model was built over. Kitchen runs have no `aff_*`
children and no uid, so on return they are re-learnt from the masks rather than recalled. Test:
`cabinet_concept/tests/kitchen_room_test.cpp`. Diagnosis: `docs/cabinet-exit-release-diagnosis.md`. Live check pending.

*2026-12-14 (door passage occupancy + claim memory, branch `feat/door-passage-occupancy`; owner ruling 2026-12-14, tourDY door_25).*
The door row's REMOVE cell gained a place-level term. A door implies a passage (its width along the wall, the leaf's reach w on both
faces, floor to lintel); a foreign claim standing in it is evidence against the door:
`l_occ = Σ_k ln[(1 − p_k) + p_k ε_k]` in the place prior (`PlacePrior::passage`), recomputed every cycle from the current claims in
`observe_place` and so applied before the delete line. `p_k` = the claim's P(exists) × P(its box meets the passage), integrated over
the claim's position posterior (the RT edge's `rt_covariance`) and the place's along-wall sd. `ε` = P(a real door is blocked by
it): 0.02 for immovable panel fronts (refrigerator, wardrobe, cabinet, shelving), 1 for movable things (chairs, people, boxes),
generic and owner-approved, not fitted (`Existence.PassageEpsImmovable` / `PassageEpsMovable`). This keeps the occlusion invariant:
a hidden door is still held by its views, and the term speaks only of a solid *in* the passage, never of a view blocked by one.
The object cover (hidden share o, confusion rate c) is now the same expectation over both pose posteriors, not a per-cycle step.
A claim whose node is still in the snapshot but whose pose did not resolve this cycle keeps its last pose
(`door_concept/src/core/claim_memory.h`): a missing reading is not absence. `door_existence_log.csv` logs the claim count, the
held count, o, c, the re-pricing's own dl, the passage term and its largest p. Tests: `door_concept/tests/test_door_passage_occupancy.cpp`.

*2026-11-04 (ltom recall, step 4a):* the CREATE cell of table, chair, bottle, cabinet and refrigerator now reads "resurrects from ltom recall", and hood (no row of its own in this audit) does the same: a tracker birth may take the remembered instance's number and uid (`rc::choose_recall`, MAP over {recalled candidates, new}; birth itself stays tracker-only). Cabinet does it on both tracker birth paths (detection and residual-arm seed); `run_kitchen_model()` nodes carry no uid and are left out.

**language_agent** is not a concept agent: it births no instance and holds no belief, so CREATE…HISTORY do not apply
(`—`, not `❌`). It owns exactly one node, `chat_intention` (type `intention`, has_intention edge from `Shadow`), the
command channel to the controller: listed in `[Owns]` (`["language_agent 25", "chat_intention"]`, id matches `[Agent].id`),
stamped with `rc::provenance::stamp_creation`, swept at `initialize()` and again on first Operating, deleted by the
shared coordinator on SIGTERM/SIGINT (verified 2026-10-12: `[Graph] node 'chat_intention' deleted`). It connects no
DSR signal; the digest and the command status are polled on the main thread.

**self_calibration** (skeleton, 2026-10-23) is not a concept agent either: no instance, no belief, so CREATE…HISTORY are
`—`. It owns only its own agent node `self_calibration 27` (`[Owns] nodes = ["self_calibration 27"]`, id matches
`[Agent].id = 27`), deleted by the shared coordinator on SIGTERM (verified 5/5 on an isolated domain: `[Graph] node
'self_calibration 27' deleted`, exit 0). Presence is the shared `rc::presence::ConceptProtocol` (debounced Degraded,
grace 3000 ms; required `robot_concept`, `room_concept`); it connects no DSR signal. No ❌. When it later writes
proposal attributes on its own node, that node stays its only owned state (robot_concept remains the sole writer of
body→sensor RT edges).

**Room recognition (2026-10-24; spec `docs/superpowers/specs/2026-10-22-room-recognition-design.md`).** Built METRIC-FIRST by
decision: the appearance expert (retina `place_evidence` / PlaceMemory, plan Tasks 2 and 4) is DEFERRED and does not exist;
the recognizer READS a `place_evidence` node if one is published (`room_recognizer.cpp` sets the per-room `available` flag when the node is present), but nothing publishes it, so appearance is absent live. Nothing below depends on it.
- **ltsm `recognition`** (metaconcept, `recog_room_ids`, `recog_posterior`; `ltsm_agent/src/room_recognizer.{h,cpp}`,
  trace `recognition_trace.csv`) is ltsm-owned, removed on exit (`remove_owned()`) and swept at startup (`sweep_stale()`). It
  births no room: it only REQUESTS a swap or undo. **`recall_late`** (`recall_<room>`, subtype `room_recall`,
  `recall_pose_prior`) and the twin flag **`object_subtype "staged"`** are ltsm-owned too (`ltsm_agent/src/room_swap.{h,cpp}`).
  The only cross-agent write is `valid = false` by room_concept on a recall it rejected (it never deletes it). That is the
  late-adoption contract (`room_swap.h`; room_concept side `room_concept/src/room_scene_graph_late_recall.cpp`).
- **The undo window is the eviction fence.** The swap is reversible until the robot leaves the recalled room; then
  `on_room_left()` deletes the staged twin and the late recall and releases the hold. While staged, K's memory twin is
  read-only to eviction (`RoomEviction::hold`). Details in `ltsm_agent/EVICTION.md`.
- door_concept reads a late recall as a recalled branch and records `IdentityDrop` for the provisional room's doors
  (`door_concept/src/specificworker.cpp`); the controller's cross leg survives the rename (pinned by the anchored case in `controller/tests/test_door_passage.cpp`).
- **❌ justifications.** ltsm REMOVE: the recogniser has no occupancy/absence channel because it judges a hypothesis over rooms
  (a posterior from the pose seam), not an object's existence; the swap's own reversal is the undo above. ltsm HISTORY: no
  phantom record is kept; `recognition_trace.csv` records each decision's evidence but a false recognition is undone, not
  clustered, and there is no place×bearing hypothesis to test on it. retina `place_evidence`: PLANNED, not producing;
  every cell is ❌ because there is nothing to conform yet. Revisit the row when Tasks 2 and 4 are built (its node will need
  an `[Owns]` entry matching `[Agent].id`; if retina ever publishes it; ltsm sweeps a leftover at start). The retina PLANNED row is excluded from conformance counts.

**ltom_agent** (2026-11-01) is an OBSERVER that also OFFERS recalls: CREATE/UPDATE/REMOVE of instances are `—` (it never writes an object node and never decides
identity). It owns its agent node `ltom_agent 28` plus the `ltom_recall_<uid>` metaconcept nodes it publishes (RT children of the current room, never a proto-room) for remembered, absent objects (`[Owns] nodes = ["ltom_agent 28", "ltom_recall_*"]`, id matches `[Agent].id = 28`; crash recovery: `RecallPublisher::sync` reconciles to the wanted set every poll, plus a stale sweep at `initialize()` and first Operating), deleted by the
shared coordinator on SIGTERM (verified on isolated domain 64: `[Graph] node 'ltom_agent 28' deleted`). It connects no DSR signal (polls on the
main thread while Operating) and keeps its repertory in a file; a node disappearing while its owner is gone or Degraded is "owner exit", never death, and an instance still on the graph but not resolvable this poll (room deleted, no covariance, ...) is HELD, never counted as gone.

**door_concept CREATE (amended 2026-11-07, docs/superpowers/specs/2026-11-07-door-existence-model-design.md).** Birth is BY
COMPARISON, not by a streak: a door place has ONE belief `L = structural prior + carried evidence + crossing evidence + Σ views`
(`core/place_belief.h`), a pending candidate (a detection no live door explains) receives every frame through the same
likelihoods a live door does (`core/existence_update.h`), and the place is born when `L > 0` — one good hit view can do it,
a 3 m "door" or a candidate off any wall cannot (the place prior, `core/place_prior.h`: wall band, size 0.85 ± 0.12 x
2.05 ± 0.06, first door on a wall 0.4, each further one 0.01). The TRACKER still enforces what it always did: separation
(`Tracker.BirthMinSepM`), association, the claims of other concepts, the swept-arc explanation; `Tracker.BirthFrames` and the
birth bank's ripening are gone (the config loader REFUSES the retired keys: `door_config_retired.h`). **Deletion is costed:**
`L < −ln(C_delete / C_keep)` (`core/door_decision.h`; the costs are the robot's own experience in seconds, learned online and
kept in `etc/door_costs.csv`), never for a door being crossed, with no debounce, streak, timer or clamp. A removed place keeps
its row ("no door here", `removed_ms`) and is the prior of any candidate there — rows are never forgotten; the RAM ghost
registry and `forget_identity` are gone. Two creations do not go through the tracker, and neither is a birth in §1's sense:
both RESTORE a door that some earlier evidence already birthed, as a belief the model then judges like any other door:
1. **The carried door** (`release_room` / `recreate_lost_door` / `install_carried_door`, and the late carry in
   `step_room_following`): the doorway the robot has just crossed, recreated (or its proto-room entry mirror adopted)
   in the room entered **through the carried path**: `carried_belief(source face's row, crossing_logodds)` — the face's
   evidence, plus `ln(CrossPassablePrior / CrossLeak)` for the body having passed through the aperture, an EMPTY ledger (views
   are per room), the new room's prior entered by the first update; role `BeingCrossed`, so no view can delete it. The robot's
   body went through the aperture, so the door's existence was established by the crossing itself; from the new side an open
   door is the one thing the tracker cannot re-detect.
2. **Restored remembered doors** *(2026-11-14: from ltsm's `remembered_door` notes via `step_restore_from_notes`; `etc/door_identities.csv` is identity only and no longer restores anything — the file-based description below is historical)* (`restore_rows`, `door_concept/src/door_identity_table.h`): on entering a
   room that is a RECALL — ltsm_agent announced it with a `recall_<room>` node (object_subtype `room_recall`) since
   the previous room switch — every door of that room in `etc/door_identities.csv` that has a remembered pose and is not a
   REMOVED row is recreated at its remembered room-frame pose, size and leaf memory, unless a door on that hole is already
   live (the carried door is never duplicated). Its belief IS the row's (`PlaceTable::restored_belief`): the stored view
   ledger and the evidence aged by the change hazard the place table LEARNS from revisits (`note_revisit`: a remembered door
   found again is "unchanged", one removed on a revisit is a change; Gamma prior, mean 1/600 s^-1) — not a fresh birth's prior
   and not certainty. Seen ⇒ confirmed, absent where it should be visible (detect_prob, wall line of sight) ⇒ deleted by the
   costed line, its row kept as REMOVED. *(2026-10-22, D-C round 2)* Its PLACEMENT prior is the memory's too: σ_s² = the
   row's `place_sd` ⊕ `Existence.BoundarySigmaM`, not the birth seed's 0.6 m. A fresh room never restores anything, whatever
   its name. Justification: the doors were birthed by evidence on an earlier visit and memory holds them; re-requiring a
   sighting made `cross door_1` fail in tourP2 because the 60 s exploration did not look at that wall. Rows of the older
   4-column table carry no pose and are skipped with a log line; rows without the ledger / visit / removed columns load with an
   empty ledger and the row's L kept.

**door_concept CREATE (one-model amendment, 2026-11-15; built behind `Existence.OneModel`, default false, until the owner accepts the live series;
spec `docs/superpowers/specs/2026-11-14-door-agent-one-model-design.md`, §13 "As built").** With the flag on, a door is born by
comparison inside door_concept, and the shared tracker only holds candidates (it keeps one track per detection; its separation is
its own noise scale and the merge is off). The rules:
1. **Every mask is shared among four causes**: an existing door's aperture, an existing door's leaf (over all four hinge x swing
   branches, at its leaf angle), a new door, and clutter. The share each cause gets is its responsibility for that mask. No cause
   vetoes another and nothing assigns a mask to one door greedily; the old swept-arc veto, claimed-slice veto and the hard
   "is this mask an existing door" gates are gone from the flag path.
2. **Clutter enters only through the fitted false-alarm rate** inside each place's evidence, never as a second competitor for
   the mask (counting it in both places charged it twice and made a wall phantom flicker).
3. **The prior of a new door comes from memory**: the per-wall rate is a Beta belief learned from ltsm's remembered rooms (the
   current room excluded; seeds Beta(2,3) for the first door on a wall and Beta(0.05,4.95) for another), the room's door-count
   prior is learned from the same rooms, and the new-door density along a wall is uniform over the wall's length. Size uses
   its own typical prior (0.85 +- 0.12 m wide, 2.05 +- 0.06 m high), separate from the fit's prior.
4. **Detection probability depends on the leaf state**: what a camera reports for a door is a mixture of its shut rate and its
   open rate, weighted by how open the leaf is (p_open = E[1 - cos phi]). A miss is scored with that probability, so an open
   door the camera cannot see is not counted against it. Detector rates are fitted from recorded tapes with Webots labels
   (`etc/door_detectors_fitted.csv`, read only under the flag).
5. **The LiDAR opening is an existence channel** of its own, for existing doors and for new-door hypotheses: per range bin the
   LiDAR either goes through the aperture or meets wall. A shut leaf reads as wall, so a shut door scores about zero; bins
   inside another live door's span contribute nothing.
6. **Truncation is lost information, not a cliff**: a truncated view widens the size likelihood. Two parts of the old gate stay,
   each with a `// kept:` reason in the code: the fit's own truncation gate (a frame must be resolvable, centred and still to
   MOVE geometry, §2) and the motion part of the admissibility test.
7. **Duplicates are decided by competition**: two labels at one hole compete for the same masks, and the second-door cost is
   weighted by how distinct the two places are, the same rule in every place it appears.
8. **Birth and removal still follow `decide()` and `etc/door_costs.csv`** (L > 0 and L < -ln(C_delete/C_keep)); they were not
   changed. Restore from ltsm notes (item 2 above) is a responsibility test: a note is restored unless a live (or held) door
   of the restore's room already explains it, or a door of the same name is live or held.
Open: the hypothesis look (one look per open question, at the pose that settles it most) and the per-door detectability question
are in the spec's §13; none of this is validated live yet (Task 13).

**door_concept NAMES (DN1, 2026-12-09; `door_concept/src/door_face_names.h`, test `tests/test_door_face_names.cpp`).** A door face that
memory already names keeps that name across visits and tours. Before DN1 a crossing's entry mirror asked for its SOURCE's name, which
is always live, so every crossing minted a fresh `door_N` (tour1: door_22..25 in pass 1, door_26..29 for the same doors in pass 2),
while ltsm archived each mirror by place onto the face it already knew and kept the old name in memory. Now:
1. **The entry mirror (and the door recreated after a crossing) asks for memory's name of its face**: the face, in the entered room,
   of ltsm's passage whose other face is the crossed one (`remembered_far_face`: by the crossed face's name, else by the passage's
   `live_door`, which ltsm sets by place). A face memory has never seen keeps the old request (its source's name), so only a new face
   takes a fresh counter name.
2. **A remembered name a live node still wears is taken by RENAME ON ARCHIVE** (owner note 10-30): the face is born with a fresh name
   and `step_face_names` renames it in place once the name is free (its holder reaped with its archived room, or deleted), no claim
   executes on the door and no passage anchor names it. The same applies to a restored note whose plain name was taken. Cortex keeps
   the id on a rename, so ltsm's passage and `match` edges follow the id; door_concept moves what it keys by name (instance name,
   affordances re-offered under the new name, memo, identity row).
3. **Uniqueness is unchanged**: `allocate_door_name` still refuses a live name, so no two live nodes share a name at any step.
Contract change: the "mirror keeps the name it was born with" rule (2026-10-29) is replaced by (1)+(2); names stay opaque to every
consumer (`cross new` / `cross room_X` select by relation), and ltsm's identity stays by place.

**door leaf SWING: one latent per passage (DS1, 2026-12-09; `door_leaf_memory.h`, `door_leaf_channel.h`, ltsm `room_eviction.cpp`
`sync_passage_leaf`, test `tests/test_door_swing_memory.cpp`).** tour1w_p2 DOOR_0: 42 correlated views of an ajar/near-shut leaf
pooled the room_1 face's swing from +26.9 to −0.2 nats; memory then held two contradicting faces, the recall read the near one, and
door_concept added the recalled 2.1 nats to the restored row's 2.1. Now:
1. **HISTORY — the passage's faces state ONE swing/hinge.** When memory writes a face (eviction, the in-room refresh), the passage's
   other face takes the same latent signed for its side. The recall pools the near face and the complemented far face (equal-weight
   log-linear pool: exact when they are one statement, never double-counts when they overlap), so either face recalls the same swing.
2. **A memory statement enters a face once.** A recall arriving after the belief was built REPLACES the carried memory term (restored
   row / inherited mirror value); the live views of this visit are kept. Never added.
3. **UPDATE — the views of one door share one geometry.** The swing's per-viewpoint evidence is pooled with the common across-wall
   offset (leaf-plane depth + wall registration, σ_c² = the field's leaf_depth_sd² + wall_depth_sd²) marginalised (Woodbury): views
   can say at most ~Δ²/(2σ_c²) nats, Δ = the two swings' leaf separation at the view's φ. Near-shut leaves give nothing; a wide-open
   one is decisive. A frame whose walls hide the hypothesised leaf under BOTH swings carries no swing evidence.
Per-view trace: `etc/leaf_swing_views.csv` (`kSwingViewsCsvHeader`; `door_replay --csv`).

**door_concept OWNERSHIP addition (2026-10-21): the look-at-a-remembered-door affordance.** For each identity row of
the current room whose door is NOT instantiated (identity-only or full), door_concept owns one epistemic affordance
`aff_door_look_<name>` (type `affordance`, `has_intention` from the ROOM node, `parent` = the room; contract = the
`door` servo contract, whose completion clauses the room cannot satisfy, so it ends by the producer's withdrawal or by
the contract timeout). It is placed by the shared NBV model (`common/nbv/viewpoint_score.h`, `door_look.h`) at the
standpoint that sees the remembered aperture and valued by the expected information gain about the door's existence
(p_detect · MI of a Bernoulli existence with the detector's hit/clutter rates). It is not a birth: no door node is
created. It is withdrawn when the door is re-born (identity match by name or hole), or when absence evidence from the
views the robot actually had — `rc::exist` accumulation weighted by P(detect) incl. wall line of sight, shared
`decide_removal` — rules it out (then not offered again this visit). Dropped on every room switch; swept by the
`aff_door` prefix (`rc::owned::remove_stale_affordances`) at startup and shutdown.

⚠️ **unattributable** = the agent records births and deaths, but retires on *divergence* (clutter), not on
sensor absence, so it has no `p_detect` to report. Those deaths carry an explicit
`"retire-diverged (no existence channel)"` note and **must be excluded** when testing the (place × bearing)
clustering hypothesis — they cannot distinguish a classifier phantom from a model mismatch.

*HISTORY §4.1 (inferred Q) is unimplemented in **all** agents by design — it ships after the baseline run.
The HISTORY column above tracks §4.2 recording only, which is the part that must be live during the baseline.*

**Fixed 2026-07-31 (this pass):**

- `door_concept` `[Owns]` read `"door_concept 20"` while `[Agent].id` is **15** — a stale copy from chair.
  Matching is by exact name, and the node is `"door_concept 15"`, so the entry matched **nothing** and the
  agent's own node leaked into the persistent graph on every graceful shutdown. Now `["door_concept 15",
  "door_*"]`.
- `chair_concept` `[Owns]` gained `"chair_*"`, so instance cleanup runs through the shared coordinator
  instead of only the bespoke `remove_owned_chair_nodes()` (kept as the crash safety net).
- `refrigerator_concept` now calls `rc::occlusion::walls_block()` instead of its hand-rolled crossing test.
  Note the self-occlusion guard changed form (ray-parameter slack → metric `own_wall_skip_m = 0.70`); the
  validated 7 m-through-a-wall case is unaffected.
- `door_config`'s `AI2ObliquityYawGain` documented as a **dead key** (loaded, read by nothing — a door has no
  free yaw DOF). Kept rather than deleted because the open-door leaf angle would land there.

**Open deviations, in priority order:**

1. **`human_concept` is on a different lineage entirely** — no `instance_tracker`, no `ai_belief`, no
   existence channel. Sole user of `common/belief_stabilizer`. Either migrate it or declare it out of contract
   explicitly; today it is neither.
2. **`chair_concept` hand-rolls REMOVE** (`exist_logodds` + private gains). This is where `ZedClearLosFloor`
   lived. Port to `rc::exist` — first item after the baseline.
3. **`bottle_concept` has no existence channel**, relying on tracker `death_frames`. Acceptable under §3 but
   should be a conscious declaration; it is why its phantom deaths are unattributable.
4. **Chair and door still write the legacy 5-column `<obj>_events.csv`** alongside the new
   `<obj>_phantom_events.csv`. Harmless (different files) but redundant — fold `log_tracker_event` into the
   shared writer once the baseline confirms the new schema captures everything wanted.
5. **door_concept's existence is its own model, not `rc::exist`** *(2026-11-07)*. The ⚠️ in the conformance row: the shared
   `rc::exist` channel (a HOLD-on-undetectable removal debounce over one silhouette) was replaced for the door by a generative
   model — one belief per place, one Bernoulli trial per VIEW per camera (hit/miss from `detect_prob`, which is 0 for a view
   that could not have reported the door, so unseen is never evidence), geometry and actuation as further channels in the same
   view record, and a costed decision. It keeps every §3 invariant (occupancy confirms, absence removes, occlusion/out-of-view
   HOLD, absence weighted by P(detect) with walls in the line of sight, no constant process noise) as properties of the model
   instead of a module, so a phantom the detector fires on in every frame is removed by distinct views at good fill (spec §5
   test 3) rather than reported "stalled". Justification for not using the shared module: its debounce is a streak (a timer in
   disguise) and its single silhouette cannot express the two cameras' different detectors; table/cabinet/refrigerator/residual
   still use it. `core/door_visibility.*` and `core/detector_llr.h` are the pieces another concept could take if it gets a
   second camera.

### 6.1 Object-kind axes (2026-10-18, DRAFT — classification only, nothing refactored yet)

Three **independent** questions about how a concept is individuated and how it changes. Each agent combines
its own answers; they are not four exclusive classes. The vocabulary is borrowed from linguistics (count vs
mass nouns, the animacy hierarchy). Computer vision draws the same line as *things* vs *stuff* (panoptic
segmentation). **Each agent declares its kind. The kind describes how we individuate the concept, not what it
intrinsically is**: shelving along a wall is mass, a freestanding shelf unit is count, and "a glass of water"
turns a mass into a count by packaging.

- **Individuation: count | mass.** A *count* concept has a natural unit, and its boundary is part of its
  identity (half a chair is not a chair). A *mass* concept is cumulative and divisive: any part of a counter is
  counter, and two abutting runs are one counter. Its identity comes from its **support** (the wall it runs
  along), not from its extent. Mass can be **per dimension**: a counter has a count-like cross-section (a tight
  prior on height and depth) and a mass-like length (a broad, support-bounded prior). A mass concept is
  rarely detectable without context, because detectors are trained on things, so its evidence is geometry,
  support and co-occurrence.
- **Kinematics: rigid | articulated.** An *articulated* concept carries latent joint states (door φ, drawer
  extension, fridge-door angle) and a parent/child part tree. Its affordances attach to joints. Visibility
  and absence must be computed **given the joint state**: an open leaf predicts the wall behind it is
  visible, and a shut one predicts it is not.
- **Agency: passive | animate.** An *animate* concept moves under its own policy. It is the one principled
  source of **intrinsic** process noise (§4.1 forbids constant Q for passive objects, whose state changes
  only when something acts on them). Occlusion should HOLD it more weakly, since it keeps moving while unseen.
  Eventually it needs an inferred intention, i.e. a model of another agent.

What each answer implies for the stages:

| | CREATE | UPDATE | REMOVE | HISTORY |
|---|---|---|---|---|
| **count** | tracker births one unit | bounded extent prior; pose + appearance identity | one `rc::exist` belief per unit | phantom = whole unit |
| **mass** | birth of an extent *cell* keyed to its support; growth/split/merge are UPDATES, not births/deaths | broad prior along mass dims, tight along count dims | per cell; absence trims, never deletes the whole | phantom = a cell; "re-key" churn is the mass-as-count symptom |
| **articulated** | parts are born under the parent | joint posterior; geometry predicted *through* the joint | absence evaluated under the joint posterior | joint changes recorded as events, not noise |
| **animate** | — | intrinsic, inferred process noise | occlusion HOLD decays with time unseen | trajectory history |

Current agents (read from code 2026-10-18; ⚠ = mismatch between the kind and how the agent treats it):

| agent | individuation | kinematics | agency | note |
|---|---|---|---|---|
| bottle | count | rigid | passive | |
| chair | count | rigid | passive | |
| table | count | rigid | passive | shape subtype is a count-like attribute |
| hood | count | rigid | passive | wall-mounted: count with a support parent |
| refrigerator | count | ⚠ rigid | passive | the door is only a *facing mode* (`resolve_front`); no door angle. Becomes articulated when the door is a joint |
| nightstand | count | ⚠ rigid | passive | drawers are only a *facing mode* (the inherited door-seam cue); no drawer joint |
| bed | count | rigid | passive | headboard against the wall; facing from the clearance prior only |
| toilet | count | rigid | passive | tank against the wall; lid/seat not modelled |
| door | count | articulated (φ) | passive | the only agent with a joint posterior (`door_phi_posterior.h`); the phantom-door / "open door = missing wall" issue is the §6.1 visibility-given-joint rule |
| cabinet | **mass** (along the wall) | ⚠ rigid | passive | `cabinet_kitchen.h` already models runs as cells (`cell_mass`), and churn went to 0 after the kitchen-of-runs fix: the agent *discovered* it is mass. Drawers/doors are absent |
| residual | ⚠ count | rigid | passive | unexplained occupancy is closer to *stuff*, but it is born as box units |
| room | **mass** (walls, floor) | rigid | passive | no `instance_tracker`; the box cover of free space is a mass representation |
| human | count | articulated (skeleton) | **animate** | off-lineage (§6 deviation 1); its velocity/accel limits live in an output controller, not in an inferred Q |
| kitchen / ring metaconcepts | count (of an arrangement) | — | — | group members; a kitchen unit is a count wrapper over mass runs (packaging) |

Observations that motivated the draft. These are hypotheses, not decisions:

1. Every shared module in `common/` today (`instance_tracker`, `existence_belief`, `track/merge_instances`) is
   **count-shaped**. Cabinet and room implement mass behaviour privately. A shared mass/extent module (cells
   keyed to a support, with per-cell existence) is the main gap.
2. No shared joint module exists. Door φ is door-private. A drawer or fridge door would duplicate it.
3. Animate needs a different §4.1: inferred intrinsic Q is required, not forbidden. That should be stated, not
   left implicit in `human_concept`.

---

## 7. Checklist for a new agent

1. `common/instance_tracker` for CREATE; nothing else may birth.
2. `rc::ai::update`; per-frame quality into `Σc`; a stated admissibility gate; no circular observability covariates.
3. `common/existence_belief` for REMOVE; occupancy confirms / absence removes / occlusion HOLDS; absence
   weighted by P(detect) on the **saturated** delta; wall LoS via `rc::occlusion::walls_block`; no pd floor.
4. HISTORY: no constant `Q`; record phantom events from day one.
5. `[Owns]` lists the agent node **with the correct id** and the object glob; SIGTERM-only; startup stale-sweep.
6. Add a row to §6 and justify every `❌`.
7. Declare the concept's kind on the three §6.1 axes (count|mass per dimension, rigid|articulated, passive|animate)
   and add it to the §6.1 table.
