# Baseline handover · 2026-12-29

The framework, Stage 1 protocol, worker assignments, reference timing oracle, frozen plan, fixture generator, scorer and offline tests are available. Current task ownership comes from `python3 tools/attentive_robot/flow.py status`.

The rig, evidence, geometry, dialogue and [session](../../../tools/attentive_robot/session/README.md) are integrated. All 108 offline tests passed. The [live pilot](results/2026-12-29-live-pilot.md) used an isolated fixed camera and one avatar. The full apartment matrix remains unscored.

Before the apartment pilot verify the private supervisor fallback for seven unsupported poses, isolated DSR and media domains, Shadow bridge, matched ZED depth dimensions and intrinsics, timed pose, masks_zed and bed and sofa agents. Follow the [operating decision](DECISIONS.md). No Stage 2 release.

The earlier [Retina comparison](../../../retina/ORIENTATION.md) tested lying detection with a fixed camera. It found fragmented IDs and no matched DINO descriptors. This motivates anonymous single-person interaction and a separate trial latch. The [timing pilot](results/timing-pilot.md) is a diagnostic only.
