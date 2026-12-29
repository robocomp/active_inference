# geometry · task_146bc33137c6

Owner Claude, dispatch ctx_235df7507636, base `76c77cb5`, branch `pbustos/hri-evidence`. The resulting revision is the commit containing this file.

## Changes and evidence

- New `geometry/`: `producer.py`, `depth_tap.cpp`, `wire.h`, `CMakeLists.txt`, `test_geometry.py`, `check_recorded.py`, `README.md`, `HANDOVER.md`.
- `evidence/observer.py`: the floor and every region need their own observation stamp, aged 0 to 5000 ms at the capture and not before the trial. Missing lists are no longer read as empty. Unconfirmed furniture blocks floor. `Geometry.reset()` starts a trial.
- `evidence/run.py`: `follow` rejects geometry from before trial zero. `--assume-clear-floor` still works and exists only in `replay`.
- `evidence/test_evidence.py`, `evidence/README.md`: freshness tests and the new input format.

| Command from the repository root | Result |
|---|---|
| `DEPTH_TAP=<build>/depth_tap python3 tools/attentive_robot/geometry/test_geometry.py` | 22 pass (one is skipped without `DEPTH_TAP`) |
| `python3 tools/attentive_robot/evidence/test_evidence.py` | 25 pass (22 before) |
| `python3 tools/attentive_robot/test_framework.py` | 10 pass |
| CMake build of `depth_tap` | compiles and links. Only its refusal of bad arguments was executed |

| Required case | Test |
|---|---|
| Floor, occlusion | `test_question_after_fall_and_expiry_under_the_body` |
| Furniture | `Furniture` |
| Holes | `test_holes_are_preserved`, `test_rectangles_cover_exactly_the_cells` |
| 5000/5001 ms | `test_age_boundary_in_producer_and_consumer`, `test_age_is_measured_from_the_observation` |
| Republished, future | `test_republished_evidence_does_not_get_younger`, `test_future_stale_and_early_records` |
| Transform changes | `Transform` |
| Trial reset | `test_trial_reset` |
| Missing inputs | `test_unconfirmed_or_missing_bed_is_never_floor`, `test_missing_stale_or_invalid_pose_abstains` |

Eight deliberate faults were injected into the producer and observer (age limits, stamp refresh, skirt, transform reset, person mask, furniture conflict, furniture stamp). The tests caught all eight.

**Recorded depth.** `python3 tools/attentive_robot/geometry/check_recorded.py ~/avatar-tests/continuous-20261228 TRIAL` for trials 0, 2 and 5, 100 frames each, with three walking avatars. The floor was found in every frame, at 4 mm against a true 0. The closest freshly seen cell to a visible avatar's axis was 0.21 m. Processing took about 30 ms per 640×384 frame, 74 ms at worst. The furniture list was declared empty for this check, and there was no lying person.

**Posture recordings.** They contain no depth, so their results are unchanged: 0/6 without geometry, 4/6 with the assumed floor.

## Unavailable or untested live

- No live source was read. The tap has never joined a graph or received a frame.
- No recording has depth, robot pose, masks and furniture together. Furniture and lying bodies were tested with ray-cast scenes only.
- The private session must run a depth publisher on `zed`, a localiser writing the timed room←robot pose, `masks_zed`, and the bed and sofa agents. Any one missing means no question, or furniture reported as unknown.
- `cam_depth_width/height` must match the images. `shadow.json` says 1280×720. The earlier live harness sent 640×384, which would be rejected.

## Risks

- **The DSR library is not passive.** The tap makes no graph writes, but every connected participant deletes a departed peer's agent node (`cortex/api/dsr_api.cpp`, participant discovery callback) and may push its graph to new peers. Use the private graph only. The tap refuses graph and media domains 0 and 7.
- **Evidence under a body lasts 5 s.** The check needs at least 1 s of readings, and the posture recordings had gaps over 800 ms. A person who falls where they were already standing leaves unseen floor there, so the result may be unknown.
- **Sparse returns.** Beyond about 3 to 4 m, floor returns spread wider than a cell at 640×384 and holes appear.
- **Localisation jitter** over about 0.5° discards all evidence.
- Floor within 15 cm of walls or furniture is never clear.

## Next operator

In the isolated session, run the tap for one unscored empty scene. Check `transform_gap_ms`, the `reason` field and cell coverage where the person will lie. Then pilot floor and bed. The coordinator should confirm that the DSR library behaviour above is acceptable in the private graph.
