# Baseline handover · 2026-12-28

The framework, Stage 1 protocol, worker assignments, reference timing oracle, frozen plan, fixture generator, scorer and offline tests are available. Current task ownership comes from `python3 tools/attentive_robot/flow.py status`.

No Stage 1 paid worker was dispatched, no Stage 1 live run was performed and no production agent was modified. Initial assignments are rig, evidence and phrases. The proposed adapters, conversational turn routing and Webots runner still need implementation. Work should start with the [runbook](TASKS.md).

The earlier [Retina comparison](../../../retina/ORIENTATION.md) tested lying detection with a fixed camera. It found fragmented IDs and no matched DINO descriptors. This motivates anonymous single-person interaction and a separate trial latch. The [timing pilot](results/timing-pilot.md) is a diagnostic only.
