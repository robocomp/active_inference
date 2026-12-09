# Glimpses become an unexplained thing the robot can go and look at — design

Status: design agreed in conversation 2026-11-22; NOT scheduled for implementation (owner: "we will not
implement it now").

## Why

Creation of an object is strict, and must stay strict: a concept agent births an instance only from the
front RGB-D camera (ZED), from an unbroken run of admissible observations worth `birth_frames` ideal ones
(`common/instance_tracker/birth_evidence.h`). That is what keeps wall panels from becoming furniture.

The cost is that an object seen only in glances is never created. Measured 2026-11-22 (run `ltom_perm2`):
chair_1 was detected 28 times at its spot, confidence 0.29–0.66, range 1.3–2.4 m, and no chair was ever
born, because the tracker drops a pending candidate on the first frame without a matching detection. The
360° ricoh camera sees such things all the time and its detections are only allowed to CONFIRM live
instances (`common/peripheral_channel/peripheral_channel.h`); the "attention targets" it already computes
are counted and thrown away.

The owner's rule: **a glimpse must not be loosened into a birth. It should raise an attentional
affordance, so that the robot, if it can, turns its attention there and the creation is completed by a
proper look.** This was the original intent ("raise a candidate, go and look, THEN birth with real range",
peripheral_channel.h) and was never built.

## What it is

A new small agent, **`unexplained_agent`**, owns one kind of node: an **unexplained thing**. It is a
place in the current room where the cameras keep glimpsing *something* that no live object explains.

- It is fed by **medium-strength glimpses** (owner): detections too weak or too brief to birth an object,
  and the ricoh detections no live object explains. A single glimpse is enough to raise one; the ricoh
  camera provides **repeated glimpses as the robot moves** (owner), which accumulate on the same node.
- It is **one shared node, not one per concept agent** (owner), because the glimpse's label cannot be
  trusted and may change from glimpse to glimpse. The node carries a belief over *which* class it is, not a
  label.
- It offers a **go-look affordance** whose value is the expected information gain of a proper look, in
  **nats** (owner), so it competes with every other affordance in the controller's existing ranking
  (gain − λ·distance) with no priority rule.
- It ends when it is **explained**: a concept agent births (or resurrects) an object there — any class —
  or a good look finds nothing. The node is then removed.
- **The retina does not own it** (owner). The retina keeps producing masks; it does not decide what is
  unexplained.

## Goals

1. A chair (any listed class) glimpsed repeatedly but never born becomes an unexplained thing within a few
   glimpses, and — when the robot is free to act — the robot goes and looks, and the right concept agent
   births it through its normal strict path.
2. The go-look competes in nats with the other affordances: a long-explained room's go-look outranks idle
   exploration; it does not outrank a mission step or a door crossing worth more.
3. Every concept agent stays unchanged in how it births. The new agent only *creates the opportunity* for a
   good ZED look.

## Non-goals

- No change to `InstanceTracker`, `birth_evidence.h`, or any agent's birth rule (owner rejected that).
- No memory of unexplained things across room visits or runs (no LTOM entry). A thing left unexplained when
  the robot leaves the room is dropped; the next visit's glimpses raise it again.
- No naming, no language_agent questions about unexplained things (later, maybe).
- Not a generic "novelty" or anomaly detector: only detections labelled with a class some concept agent
  owns (the concept manifest) feed it.

## Anti-goals (a failure even if it works)

- A glimpse creating a graph object (`object` node) by any route.
- A threshold or gate deciding "unexplained": explanation is a posterior (CLAUDE.md, no thresholds).
- The robot dithering between go-looks and its mission because the gains are not in the same units.
- Unexplained nodes piling up (one per glimpse) instead of accumulating.

## How it behaves

### Inputs (all from the graph and the media plane; agents talk only through memories)

- Mask packets from the retina via `rc::media::make_image_subscriber_from_graph` / `MaskIngestor`, both
  cameras: each slice has `label`, `confidence`, `mask_source` (ZED or ricoh), room-frame `centroid` when it
  has depth, else a room-frame bearing `azimuth_room_rad`, and `range`.
- Live objects of every concept (type `object`, their RT pose and covariance under the room) and ltom recall
  nodes (`ltom_recall_*`): these explain glimpses.
- The current room and its polygon (`rc::room::current_room`).

### Explanation is a posterior

For each glimpse g, the agent forms P(g is explained by live object k) for every live object, and P(g is an
unexplained thing u) for every existing node u, and P(new unexplained thing), with the same location
likelihoods the recall code uses (`rc::atlas::location_log_lik`, `common/view_atlas/view_atlas.h`, for points; for a bearing, the angular
likelihood `peripheral_channel` already uses). The glimpse's class evidence enters as a likelihood over
classes (below), so a "chair" glimpse on a live table is still explained by the table if position says so.
The glimpse's mass goes to the MAP; nothing is gated.

### The node's belief

- **Position**: a 2-D Gaussian in the room frame. Point glimpses update it like a Kalman measurement with the
  slice's range-grown covariance; bearing glimpses update it as a bearing-only measurement (Σ elongated along
  the ray, as the removed chair "hypothesis" did), so repeated ricoh glimpses from different robot positions
  triangulate it.
- **Existence**: a log-odds belief from `common/existence_belief/existence_belief.h` (the shared REMOVE-side
  module): a glimpse adds evidence weighted by its reliability (confidence × range term from
  `birth_evidence.h`'s `observation_weight`, which is the CREATE-side unit); a frame that could have seen it
  and did not subtracts evidence weighted by P(detect) (perception-card evaluator, as LTOM's looks);
  out of view holds.
- **Class**: a categorical posterior over the manifest's classes. A glimpse labelled c with confidence s is
  the likelihood s on c and (1 − s)/(K − 1) on each other class. "The label may change" is then just
  evidence accumulating.

### The go-look affordance

- One affordance per node, through the shared `rc::ObjectAffordance` (hangs from the node by `has_intention`).
- **Target**: the standpoint that maximises P(detect) of the class-mixture under the perception-card
  evaluator (each class's card weighted by the class posterior), reachable on the controller's grid.
- **Gain (nats)**: expected reduction of the node's entropy from one proper look from that standpoint:
  existence (binary) entropy × P(detect | there) plus the class entropy that a confident ZED detection
  removes. Published in `epistemic_gain_att` like every other affordance.
- **Contract**: a new `"unexplained"` case in `rc::affordance::default_contract_for`
  (`common/affordance_protocol/affordance_protocol.h`) — Reach to the standpoint, face the node, then
  hold until the node reports itself settled (`unexplained_settled ≥ 0.5`, an attribute the agent writes
  when a birth has explained it or its existence has fallen). OnFail = Abandon (retry later). The missing
  case must not fall through to the generic reach() (invariant 11).

### Ending

- **Explained by a birth**: a new live object of any class appears whose position explains the node (the
  same posterior as above, now with the new object); the node is removed and its affordance withdrawn.
- **Looked at, nothing there**: existence log-odds falls through absence evidence; the node is removed by
  the shared existence belief's own removal rule (as every concept agent removes instances).
- **Robot leaves the room**: nodes hang under the room (RT edge); they are dropped with the room as every
  room-scoped node is (`affordance_room_scope.h`, the S2 room cleanup owner).

### Graph form

- Node type `metaconcept`, name `unexplained_<n>`, RT edge from the current room with `rt_covariance`
  (as `ltom_recall_*`), so it is never mistaken for an object (concept agents iterate type `object`).
- Attributes: `obj_exist_prob` (existing), the class posterior (NEW: a pair of attributes, class names and
  probabilities — needs `REGISTER_TYPE` in cortex and an owner reinstall; `semantic_class_probs` is the retina's per-PIXEL field and is not reused), `unexplained_settled` (NEW,
  float), `object_subtype = "unexplained"` (the contract key).
- Agent id **32** (unused; 31 is toilet_concept). Owns `unexplained_*` and its affordances; cleanup and
  startup stale-sweep as CLAUDE.md requires.

## Constraints (house rules)

C++23, `and`/`or`/`not`, type-attributed DSR attributes only, QUEUED signal connections (prefer none:
poll, as bottle_concept), `std::from_chars` for any file parsing, SIGTERM only, builds at `-j8`, no
`-march=native`, presence protocol copied from bottle_concept with the degraded debounce, unique agent id,
a row in CONCEPT_AGENT_LIFECYCLE.md's conformance audit (it births no object, so most rows are N/A — say so).

## Left to the builder

- The exact bearing-only update form (information filter vs. a sigma-point update), provided a bearing
  glimpse cannot collapse the range variance.
- How many nodes can coexist (a natural bound falls out of merging: two nodes whose positions explain each
  other merge, as instance merges do).
- The dashboard/viewer line for the node.

## Open questions for later

- Should an unexplained thing ever be remembered by LTOM (e.g. "something I couldn't identify by the
  sofa")?
- Should the human be asked ("what is that by the window?") when looking cannot settle the class?

## Builder-check answers (2026-11-22)

Answered from the code:
- **Ricoh input is already on the media plane.** The retina publishes both cameras' masks; every concept agent
  reads them through `MaskIngestor` (`common/mask_ingestor/mask_ingestor.h`), whose slices carry
  `mask_source`, `label`, `confidence`, room-frame `centroid` (with depth) or `azimuth_room_rad` (bearing
  only), and `range`. No retina change. The concept agents' `ricoh_attention_targets_` are only counted
  (table/cabinet/fridge/hood/countable); chair computes none.
- **Standpoint → controller.** `rc::ObjectAffordance::update(AffordanceTarget)` publishes the standpoint as
  `epistemic_target_x_m/y_m/yaw_rad` and the gain as `epistemic_gain` (nats); the controller plans the path
  and ranks by gain − λ·distance. The agent proposes a standpoint inside the room polygon; reachability is
  the controller's (it abandons an unreachable one, as for every affordance).
- **Gain scale.** Live affordance gains run ≈0.1–5 nats (linkfix2 logs: room exploration ~0.1–0.3, object
  verify up to the 5-nat cap). The go-look gain is an entropy reduction in nats by construction, so it is
  comparable without calibration; goal 2 is checked live from the controller's selection log.
- **The hold cannot run for ever.** Every contract has `timeout_ms` and `on_fail`
  (`affordance_protocol.h`); the "unexplained" contract uses OnFail::Abandon with a timeout long enough for a
  low-confidence chair's birth at ZED rate (≈22 frames ≈ 2.5 s at 0.37 confidence; set ~15 s), after which the
  affordance is released and re-offered at its (lower) new gain.

Builder's calls (marked as such, the owner may override):
- **"Medium strength" without a threshold.** Every detection of a manifest class that no live object explains
  (the explanation posterior's MAP is "new") raises or feeds a node; its evidence is its reliability
  (confidence × range term). A weak glimpse therefore makes a node with low existence belief and low entropy
  reduction → a low gain that rarely wins; repeated glimpses raise it. "Medium" is where the gain starts to
  compete — it falls out, it is not set.
- **Cortex attributes first.** The plan's first task registers the two attributes and STOPS for the owner's
  reinstall; nothing graph-facing is built before it lands. The pure belief code (no DSR) comes first and is
  unit-tested meanwhile.
- **Tests.** Unit tests for the pure belief (association, position, existence, class, gain); a replay test on
  `ltom_perm2`'s recorded chair detections (`chair_concept/etc/chair_dets_log.csv`-style capture) showing a
  node is raised at chair_1's spot; live acceptance on the three-room world from the objects fixture
  `three_rooms_objects1`: the chair agent births chair_1 after a go-look.
