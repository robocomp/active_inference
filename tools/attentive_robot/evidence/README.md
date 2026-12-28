# Stage 1 evidence observer

Reads the `human_concept` posture archive ([capture](../../../human_concept/POSTURE_VALIDATOR.md)), estimates support from room geometry, and emits at most one internal `surprise` record per trial. It opens its inputs read-only. It does not open DDS, write to the graph, ask a question or read simulator truth.

| File | Role |
|---|---|
| `observer.py` | `Clock`, `Geometry`, `Adapter`, `Episode`, `Tail` |
| `run.py` | `replay` over labelled windows, `follow` for one live trial |
| `test_evidence.py` | offline tests, no Webots or DDS |

```bash
python3 tools/attentive_robot/evidence/test_evidence.py
python3 tools/attentive_robot/evidence/run.py replay readings.jsonl windows.jsonl clock.jsonl --geometry geometry.jsonl
python3 tools/attentive_robot/evidence/run.py follow readings.jsonl geometry.jsonl OUT --zero-mono-ms MS
```

`follow` samples its own clock pairs. `OUT` must be a fresh private directory. It receives owner-only `observations.jsonl`, `clock.jsonl` and `tracks.json` (the private node and tracker map). Call `Episode.reset()` only on trial reset. `--estimator rules` reads the diagnostic posture-shadow score. The default is `current`.

## Geometry input

One JSON object per line. Each snapshot replaces the previous one and applies only to captures at or after its `stamp` (host epoch ms). Units are room-frame metres. The [geometry producer](../geometry/README.md) writes this format from ZED depth.

```json
{"stamp":1798488896000,"frame":"room",
 "floor":{"z":0.0,"sigma":0.02,"source":"zed_depth","stamp":1798488895900},
 "clear_floor":[{"polygon":[[0,0],[2,0],[2,2],[0,2]],"source":"zed_depth","stamp":1798488893400}],
 "furniture":[{"kind":"bed","polygon":[[4,0],[6,0],[6,2],[4,2]],"support_z":0.5,"source":"furniture_fit","stamp":1798488895700}]}
```

The floor and every region carry the stamp of the sensor frame that observed them. Each must be 0 to 5000 ms old at the posture capture and not older than the trial. The snapshot stamp never makes them younger, so sending old evidence again does not refresh it. A region stamped later than its snapshot invalidates the snapshot.

`clear_floor` and `furniture` must both be present. An empty list means nothing was found. A missing or null list means nobody looked, and support is unknown. Furniture with a null `stamp` or `support_z`, or too old, still blocks floor but cannot count as support.

Accepted sources are `zed_depth`, `lidar`, `room_fit` and `furniture_fit`. The source name is the producer's declaration, so provenance still needs an audit. A malformed or unsourced region makes the whole snapshot unknown, because skipping it could hide furniture. List furniture of any kind. Only `bed` and `sofa` can count as support. The source `assumed` belongs to `replay --assume-clear-floor`, an offline diagnostic without an age. `follow` rejects it.

## Decisions the contract leaves open

- Floor needs every visible torso joint over observed clear floor and none over a furniture footprint. A torso that satisfies both floor and furniture is unknown.
- A capture closes on a newer stamp or 50 ms after receipt, so that a second person written for the same capture is seen. This adds up to 50 ms to the decision.
- Two tracks in one capture are ambiguous and restart the dwell. So does a torso that moves further than the pelvis gate in `Recognition::update` (0.25 m + 3 m/s). A new ID in a reachable place continues the candidate.
- Clock pairs more than 2 s apart, a reversed simulator clock, or an epoch step over 100 ms make captures in that interval unusable.
- `missed_slots` estimates detector slots with no reading from the gaps, at the nominal 10 Hz. It is reported apart from missed checks and is not frame-level recall.
