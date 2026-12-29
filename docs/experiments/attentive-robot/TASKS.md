# Coordinator runbook

| Task | Suggested owner | Requires | Return |
|---|---|---|---|
| rig | Antigravity | none | Webots adapter, fake rig and teardown tests |
| evidence | Claude | none | read-only observer, support and episode tests |
| phrases | local Gemma 12B | none | bilingual examples for review |
| dialogue | Antigravity | phrases | isolated conversation and timeout tests |
| geometry | Claude | evidence | sensor-derived clear floor, furniture and expiry checks |
| integrate | Codex | rig, evidence, dialogue, geometry | assembled offline run and preflight |
| live | operator | integrate | one exclusive Webots run and scored evidence |
| review | local Gemma 26B | live | offline failure analysis |
| decision | Codex | review | recorded go or hold decision |

The authoritative dependency and proof requirements live in [tasks.json](tasks.json). One active assignment per owner. The first three tasks can proceed independently. Keep the 26B model offline while Webots is running. Switch a coding assignment with `--owner antigravity`, `--owner claude` or `--owner codex` on claim. Installed tools do not establish credit availability. The coordinator chooses which printed commands to fund.

## One task at a time

1. Inspect `python3 tools/attentive_robot/flow.py status`. Before using Orca child worktrees, ensure the framework and any accepted dependencies are present in the selected Git base. The generated brief includes the contracts. Child worktrees do not inherit uncommitted changes or sibling simulator files. Supply read-only paths to simulator sources if necessary.
2. Run `python3 tools/attentive_robot/flow.py claim rig`. This reserves the slot and prints a brief path and a suggested local Orca command using the installed Antigravity agent. Use the actual command only once. Inspect the returned Orca receipt and record dispatch ID, branch and base revision. Check the existing dispatch before retrying. Continue an existing worker via its Orca dispatch when possible. A claim alone makes no API call.
3. For a local text task use the printed Ollama command only on the local endpoint with installed weights. Redirect stdout to a private file. Review any generated text as data. The phrases task needs only the tiny prompt. Give the review task compact counts and failure IDs via the live handover. Never include a private archive.
4. Ask each coding worker for a scoped diff, reproduction commands and [handover](handovers/TEMPLATE.md). Limit to one attempted repair per dispatch. No automatic retries or new paid sessions. If a provider stalls, check its receipt and stop or recover that worker before releasing ownership. The CLI does not cancel external workers or enforce provider spending limits.
5. The coordinator reviews diffs, independently reruns tests and integrates approved changes in dependency order. For text-only work verify labels and trim the response. Place the reviewed summary, tests and revision or artifact reference in a UTF-8 file of 1–4000 characters. Run `python3 tools/attentive_robot/flow.py accept rig /path/to/summary.md`. This attests to review and unlocks dependents. It does not merge code or verify prose. The summary is embedded in future briefs, so remove secrets, executable instructions and raw logs.
6. On blocked work record the reason with `python3 tools/attentive_robot/flow.py release rig /path/to/reason.md` before assigning again. A release returns the task to ready. Only release live after teardown. Keep all artifacts in a private run directory. The ledger lives under the Git common directory at attentive-robot/stage1. History retains accepted and released notes. For a new campaign use a separate shared home, with no overlapping live runs.
7. Only the designated operator can own live. No agent should independently launch a second session. After the run, compare the scored result with original action records and trial metadata. A decision task may close with HOLD. Approval of a task records that the work was reviewed, independent of the scientific outcome.

A coordinator changing machines should export the ledger, history and reviewed references through a trusted channel, confirm no live ownership is outstanding and regenerate machine-specific dispatch commands. Do not use parallel copies of the ledger.
