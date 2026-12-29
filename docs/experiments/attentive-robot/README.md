# The Attentive Robot

Stage 1 asks whether stationary Shadow can initiate a useful check-in with a single avatar. Start with the [experiment](stages/01-surprise-dialogue.md), [interface contract](INTERFACES.md) and [current status](STATUS.md). The [task graph](tasks.json) is executable. The [tools](../../../tools/attentive_robot) use standard-library Python 3 on Linux.

## Five-minute offline check

Run from the active_inference root. These commands spend no LLM credits, launch no agents and send no robot commands.

```bash
T=tools/attentive_robot
python3 "$T/flow.py" status
python3 -m unittest discover -s "$T" -v
run=$(mktemp -d)
python3 "$T/stage1.py" plan > "$run/plan.json"
python3 "$T/stage1.py" fixture > "$run/fixture.json"
python3 "$T/stage1.py" score "$run/fixture.json"
```

The ideal scripted fixture demonstrates file format and metric calculations. It must report checks_pass true and eligible_for_review false. For a live bundle substitute its path. Exit codes are 0 for passing checks, 1 for failed gates and 2 for invalid input. The [timing replay](results/timing-pilot.md) exercises the trigger with earlier observations.

## Coordinate workers

Read [operations](TASKS.md) before reserving work. The CLI writes short self-contained worker briefs and prints a suggested invocation. Only the coordinator runs that invocation and approves results. Use the same checkout and default ledger for real work. To practice a handoff without reserving any real task, use a temporary home.

```bash
demo=$(mktemp -d)
python3 tools/attentive_robot/flow.py --home "$demo" claim rig
python3 tools/attentive_robot/flow.py --home "$demo" status
```

For a new coordinator, inspect the ledger first. Read [architecture](ARCHITECTURE.md), [decisions](DECISIONS.md) and only the handovers of active dependencies. The ledger is local to this Git clone. Preserve it when switching machines. Do not copy private observations into another model's context.
