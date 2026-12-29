# evidence · task_ac21f3cc1859

Owner Claude, dispatch ctx_d4959c14585e, base `d79c9c51`, branch `pbustos/hri-evidence`. Scope `tools/attentive_robot/evidence/` only. The resulting revision is the commit containing this file.

## Changes and evidence

New files: `observer.py`, `run.py`, `test_evidence.py`, `README.md`, `HANDOVER.md`.

- `python3 tools/attentive_robot/evidence/test_evidence.py`: 22 tests pass. The first run had 2 failures caused by wrong test inputs. One repair fixed them.
- `python3 tools/attentive_robot/test_framework.py`: 10 tests pass.

| Required proof | Test |
|---|---|
| Clock alignment | `ClockAlignment` (drift, steps, gaps, warm-up, stale receipt) |
| Floor, furniture, unknown | `Support` |
| Confidence | `test_confidence` |
| Node churn, second person | `test_node_churn`, `test_second_person` |
| Duplicate stamps | `test_duplicates_and_reordering` |
| Gap reset | `test_gap_reset` |
| One check per episode | `test_one_check_with_evidence`, `test_latch_survives_recovery_gap_and_new_track` |
| Same timing as `stage1.trigger` | `test_agrees_with_reference_trigger` (500 random sequences) |
| Missed detections reported apart | `test_missed_detections_are_reported_apart_from_missed_checks` |

Replay of the three-second solo floor phases in `~/avatar-tests/live-orientation-Ly1pUw/{warm_stack,run4}`:

- **No geometry (the real state of those recordings):** 0/6 checks. Every reading has unknown support.
- **`--assume-clear-floor` (diagnostic, not evidence):** 4/6 checks, the same four phases as the reference `replay.py`.

| Recording, phase | Received ms, assumed floor | Missed detector slots of 30 |
|---|---:|---:|
| warm_stack prone | 2375 | 15 |
| warm_stack supine | 1302 | 15 |
| warm_stack side | none | 23 |
| run4 prone | none | 25 |
| run4 supine | 1282 | 16 |
| run4 side | 3084 | 25 |

run4 side is received 109 ms after the last frame of its window. Neither upright window (phase 0) produced a check. Phases with several people were not replayed.

## Risks and open questions

- **No geometry producer exists.** Until something writes observed floor, clear floor and furniture in the README format, a live run asks no question. A body hides the floor beneath it, so clear floor must come from earlier views or be inferred. The contract does not set a maximum age. The age is recorded with each decision.
- **Detection gaps are the main limit on timing.** Both missed checks follow gaps over 800 ms. The contract needs 17/18 within 6 s, and these windows last only 3 s, so they cannot predict that result.
- **Side-lying is close to the height limit.** Fitted joints lie at about 0.12, 0.16, 0.46 and 0.52 m, median about 0.31 m against 0.35 m. If one lower joint is masked, the median rises to 0.46 m and support becomes unknown.
- These recordings contain no bed, sofa or furnished room. Furniture was tested with synthetic fits only.
- The recordings have no clock pairs. The replay reconstructed them from the current epoch-to-monotonic offset on the same boot, so NTP slew since recording is not measured. Receipt in replay is the fit time, which excludes file reading.
- `follow` was tested on a synthetic growing archive, not against a live `human_concept`.

No process, simulator or robot was started. Nothing was pushed.

## Next operator

Assign a producer for the geometry snapshots, then pilot floor, furniture and silence. Decision required: which observation may establish clear floor under a person, and how old it may be.
