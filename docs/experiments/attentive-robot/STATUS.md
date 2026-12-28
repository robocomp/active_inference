# Baseline handover · 2026-12-28

The framework, Stage 1 protocol, worker assignments, reference timing oracle, frozen plan, fixture generator, scorer and offline tests are available. Current task ownership comes from `python3 tools/attentive_robot/flow.py status`.

The rig, observer, approved phrases, dialogue and [geometry producer](../../../tools/attentive_robot/geometry/HANDOVER.md) are integrated on main. The coordinator verified 105 offline tests across the five suites. The recorded floor check covered 300 walking-avatar frames. Lying bodies and furniture have only synthetic geometry coverage. No live Stage 1 run has occurred.

Next is offline session integration. Replace scripted question timing with the observer trigger and exercise all adapters together. Before a live pilot, verify the private supervisor fallback for seven unsupported poses, isolated DSR and media domains, Shadow bridge, matched ZED depth dimensions and intrinsics, timed pose, masks_zed and bed and sofa agents. Follow the [operating decision](DECISIONS.md) and wait for operator handoff.

The earlier [Retina comparison](../../../retina/ORIENTATION.md) tested lying detection with a fixed camera. It found fragmented IDs and no matched DINO descriptors. This motivates anonymous single-person interaction and a separate trial latch. The [timing pilot](results/timing-pilot.md) is a diagnostic only.
