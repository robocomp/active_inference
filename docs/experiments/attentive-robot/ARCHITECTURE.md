# Responsibilities and isolation

```mermaid
flowchart LR
  R[Avatar rig] --> W[Webots]
  W --> T[Private truth log]
  W --> P[Retina and human_concept]
  P --> E[Evidence adapter]
  F[Room and support estimates] --> E
  E --> S[Episode and check-in policy]
  S --> D[Private dialogue]
  D --> A[Scripted avatar or local Gemma]
  A --> D
  D --> S
  S --> L[Action log]
  L --> J[Offline scorer]
  T --> J
  J --> C[Coordinator review]
```

The rig controls the simulated scene. Only the scorer joins world truth to the observed conversation. Shadow receives no scenario name, condition timer, expected reply or ground-truth support label. The conversational adapter has no motion transport. A one-way diagnostic observer may read LTHM and identity shadow outputs for continuity analysis. Those outputs have no authority over dialogue.

The policy distinguishes observation, candidate, pending answer and latched outcome. The one-question latch survives local ID changes. A new sensor packet is evidence only once. The control loop and clock checks must continue when no poses arrive. All clocks, deadlines and disposition rules are in the [protocol](stages/01-surprise-dialogue.md).

The coordinator manages task ownership, handover quality and integration. Worker changes stay inside their assigned paths. Workers exchange artifacts through reviewed handovers. The ledger is shared between linked worktrees and protected by a file lock. It serializes ownership changes. It cannot stop unrelated applications from opening Webots. The operator checks resource ownership before each run.
