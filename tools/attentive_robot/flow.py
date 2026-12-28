"""Coordinator-owned task ledger. No command starts an agent or simulator."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/experiments/attentive-robot"
TASKS = json.loads((DOC / "tasks.json").read_text())


def validate(tasks):
    remaining = set(tasks)
    while remaining:
        ready = {k for k in remaining if set(tasks[k]["needs"]) <= tasks.keys() - remaining}
        if not ready:
            raise ValueError(f"Unknown prerequisites or cycle in {sorted(remaining)}")
        remaining -= ready


def status(key, ledger):
    if key in ledger:
        return ledger[key]["status"]
    if all(ledger.get(d, {}).get("status") == "accepted" for d in TASKS[key]["needs"]):
        return "ready"
    return "waiting"


def packet(key, ledger):
    task = TASKS[key]
    restrictions = ("Only operate the private Webots session after preflight. No real robot or external action."
                    if key == "live" else "No dispatch, push, external service, simulator launch or robot command.")
    parts = [f"Attentive Robot / Stage 1 / {key}", task["goal"], "Scope: " + task["scope"],
             "Acceptance: " + task["proof"],
             "Read only the assigned sources and these contracts. Keep existing estimators selectable. "
             f"{restrictions} "
             "Stop after one failed repair and return the blocker. Include revision, changed files, "
             "exact tests, results, limitations and next step. Return a handover to the coordinator.",
             *task["read"]]
    for dep in task["needs"]:
        parts.append(f"Approved {dep} handover\n" + ledger[dep]["note"])
    if key == "phrases":
        return "\n\n".join(parts[:4])
    for name in ("stages/01-surprise-dialogue.md", "INTERFACES.md"):
        parts.append((DOC / name).read_text())
    return "\n\n".join(parts)


def update(home, args):
    path = home / "ledger.json"
    ledger = json.loads(path.read_text()) if path.exists() else {}
    if args.action == "status":
        for key, task in TASKS.items():
            row = ledger.get(key, {})
            print(f"{key:12} {status(key, ledger):10} {row.get('owner',task['owner']):16}",
                  row.get("note", "")[:80].replace("\n", " "))
        return
    key = args.task
    state = status(key, ledger)
    if args.action == "claim":
        if state != "ready":
            raise ValueError(f"{key} is {state}")
        owner = args.owner or TASKS[key]["owner"]
        if (key == "live") != (owner == "operator"):
            raise ValueError("Only the operator can claim the live task")
        if owner.startswith("gemma") and key not in ("phrases", "review"):
            raise ValueError("Local text workers only handle phrases and review")
        if any(v["status"] == "active" and v["owner"] == owner for v in ledger.values()):
            raise ValueError("Owner already has an active task")
        spec = home / (key + ".txt")
        spec.write_text(packet(key, ledger))
        ledger[key] = dict(status="active", owner=owner, note="")
        print(spec)
        if owner in ("antigravity", "claude", "codex"):
            cli = os.getenv("ORCA_CLI_COMMAND") or ("orca-dev" if os.getenv("ORCA_DEV_REPO_ROOT")
                  else "orca" if os.getenv("ORCA_TERMINAL_HANDLE") else "orca-ide")
            print(shlex.join([cli, "orchestration", "worker-start", "--environment", "local",
                              "--spec-file", str(spec), "--worktree", "new-child",
                              "--name", "hri-" + key, "--agent", owner]))
        elif owner.startswith("gemma"):
            print(f"ollama run {owner} < {shlex.quote(str(spec))}")
    else:
        if state != "active":
            raise ValueError(f"{key} is {state}")
        note = args.file.read_text().strip()
        if not 1 <= len(note) <= 4000:
            raise ValueError("Supply 1–4000 characters of reviewed evidence or a release reason")
        with (home / "history.jsonl").open("a") as out:
            print(json.dumps(dict(task=key, owner=ledger[key]["owner"], action=args.action,
                                  note=note)), file=out)
        if args.action == "accept":
            ledger[key].update(status="accepted", note=note)
        else:
            del ledger[key]
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=2))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, help="Override the shared Git ledger for an isolated run")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("status")
    for action in ("claim", "accept", "release"):
        p = sub.add_parser(action)
        p.add_argument("task", choices=TASKS)
        if action == "claim":
            p.add_argument("--owner", choices=["antigravity", "claude", "codex", "gemma4:12b",
                                               "gemma4:26b", "operator"])
        else:
            p.add_argument("file", type=Path)
    args = parser.parse_args()
    validate(TASKS)
    home = args.home or Path(subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
        text=True).strip()) / "attentive-robot/stage1"
    os.umask(0o077)
    home = home.resolve()
    home.mkdir(parents=True, exist_ok=True)
    with (home / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            update(home, args)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
