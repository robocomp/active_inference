# Class-factor removal on its own evidence, plus the chair detection-fate counter (short design, 2026-12-25)

Status: requested by the owner 12-25 ("add the chair counter, then fix the class removal rule"). Evidence: the removal census,
`docs/superpowers/results/2026-12-25-removal-census.md` (ca0dc1a2).

## 1. Chair counter (diagnosis)

Question: for chairs (and tables and the toilet), are the masks there but not assigned to the existing node, or does the detector not
return them?

The tape records, per tracker cycle:
- every detection (`CycleIn.slices`: label, centroid);
- its fate: `CycleOut.assignment` (a track or −1) and `cand_of_det` (the birth candidate it fed);
- the tracks (`track_ids`, the instances' footprints in `insts`).

`tracker_replay --dets-csv OUT` writes one row per detection on a new mask frame. A small Python summary pools the rows per class and tour:
- detections per mask frame;
- assigned / fed a birth candidate / neither;
- for the unassigned, the distance to the nearest existing node.

Answer:
- **association failure** if the unassigned detections sit next to a live node of the class;
- **silent detector** if mask frames mostly carry no detection of the class.

Read-only; nothing changes in the engine.

## 2. Class removal rule

**Today:** `apply_class_factor` (`specificworker_lifecycle.cpp`) deletes when p_occ × p_cls × in-room < ½. It discards the class
step's own verdict (`static_cast<void>(apply_class_step(...))`). A newborn sits at 0.5 × 0.8 = 0.4 and is deleted. This is 90 of the
163 false removals in the four tours.

**Documented intent, three places:**
- `LIKELIHOOD.md`: "the class factor L_cls removes on its own evidence";
- `countable_existence.h`;
- the `ex::step` comment, which says the product must not decide.

The owner's 12-20 keep rule is "occupancy only" for the occupancy decision.

**Rule (my call between the two forms below):** the class factor removes a node when its OWN posterior favours "not this class":
σ(L_cls) < ½, i.e. L_cls < 0. This is the same decision as occupancy (owner 12-19 option 2: delete when the data favour the model
without the object), applied to the class factor's own log-odds.
- The class factor needs Λ + cardinality + exclusion < −logit π (−1.39 at π = 0.8) before it removes anything.
- in-room is not counted twice: it belongs to the occupancy decision.
- Consumers still read the product p (unchanged).

**The other form considered:** the class step's debounced verdict (`RemovalPolicy` + `RemovalDebounce`, warm-up and remove-frames). I
rejected it because EX1 removed the debounce from occupancy as a constant without a model ("no clamp, no tanh, no debounce"). Reviving
it on the class path would bring back the constants the 12-19/12-20 rulings replaced.

**Not changed:**
- L_cls's computation (Λ, singleton/cardinality, exclusion);
- the occupancy decision;
- what is published.

**Risk:** a wrong-class node (e.g. an armchair born as "sofa") is now kept until its shape evidence drives L_cls below 0, instead of
being swept by a low occupancy × class product. That is the class question, explicitly out of scope (armchair card / retina top-3).

**Pass rules:**
1. A pure function `class_keep(L_cls)` is unit-tested:
   - a newborn (L_cls = logit 0.8, occupancy L = 0) is kept;
   - L_cls = −0.1 is removed;
   - occupancy plays no part.
2. ctest: the same failures as before.
3. Then one live tour on the same route, scored with `tour_stability_score.py` and the census. Report the class-path removals and the
   false removals against EO/EQ. Reported, not gated. The fleet and simulator start is announced first.
