"""End a concept's trial by the developer's answer (spec 2026-12-27): accept makes it permanent, reject undoes the install.

    conclude_concept.py accept|reject <run_dir> [--repo R]

accept: the agent joins the default list of concept_agents.sh and the class joins ltom_agent's classes (both read at the next start).
reject: every file the install created is MOVED to <run_dir>/rejected/; the registry keeps the id as retired, so it is never reused.
The agent must be stopped before a reject. Nothing is committed. Prints {"status","state","reason","missing"}; exit 0 iff ok.
"""
import argparse
import datetime
import json
import os
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AGENTS_SH = "room_concept/estimation_scripts/scripts/concept_agents.sh"
LTOM = "ltom_agent/etc/config.toml"
RECIPE = "CONCEPT_AGENT_RECIPE.md"


class Refused(Exception):
    pass


def running(agent: str) -> bool:
    want = agent[:15]   # the kernel's process name
    for p in Path("/proc").glob("[0-9]*/comm"):
        try:
            if p.read_text().strip() == want and (p.parent / "cmdline").read_bytes():   # an empty cmdline is a zombie
                return True
        except OSError:
            pass
    return False


def _sub1(pattern: str, repl, text: str, what: str) -> str:
    out, n = re.subn(pattern, repl, text, flags=re.M)
    if n != 1:
        raise Refused(f"{what}: expected one place to edit, found {n}")
    return out


def _write_all(texts: dict[Path, str]) -> None:
    """All the files or none. The new text and a copy of the old one are written beside each file first; from then on only renames, so
    neither the change nor its undoing needs disk space (2026-12-29: a full disk emptied a file while it was being put back)."""
    new = {p: p.with_name(p.name + ".new") for p in texts}
    old = {p: p.with_name(p.name + ".old") for p in texts}
    done: list[Path] = []
    try:
        for p, t in texts.items():
            shutil.copy2(p, old[p])
            new[p].write_text(t, encoding="utf-8")
            shutil.copymode(p, new[p])
        for p in texts:
            os.replace(new[p], p)
            done.append(p)
    except OSError:
        for p in done:
            os.replace(old[p], p)
        raise
    finally:
        for p in texts:
            new[p].unlink(missing_ok=True)
            old[p].unlink(missing_ok=True)


def accept(rec: dict, repo: Path) -> None:
    sh, ltom = repo / AGENTS_SH, repo / LTOM
    cls, agent = rec["class"], rec["agent"]
    if not (repo / agent).is_dir():
        raise Refused(f"{agent}/ is not installed")
    s = _sub1(r'^(CONCEPT_AGENTS=\$\{CONCEPT_AGENTS:-"[^"]*)"', rf'\1 {agent}"', sh.read_text(encoding="utf-8"), AGENTS_SH)
    t = ltom.read_text(encoding="utf-8")
    for key in ("classes", "recall_classes"):
        t = _sub1(rf'^({key}\s*=\s*\[[^\]]*")\]', rf'\1, "{cls}"]', t, f"{LTOM} {key}")
    _write_all({sh: s, ltom: t})


def reject(rec: dict, repo: Path, run: Path) -> list[str]:
    cls, agent, n = rec["class"], rec["agent"], rec["agent_id"]
    own = {f"{cls}_concept", f"common/concept_manifest/{cls}.concept.toml"}
    for f in rec["files"]:
        if f not in own:
            raise Refused(f"trial.json names a file the install did not create: {f}")
    if running(agent):
        raise Refused(f"{agent} is still running")
    today = datetime.date.today().isoformat()
    recipe = repo / RECIPE
    text = _sub1(rf"\| {n} \| {re.escape(agent)} \([^|]*\) \|", f"| {n} | retired ({cls}, rejected {today}) |",
                 recipe.read_text(encoding="utf-8"), RECIPE)
    missing = []
    for f in rec["files"]:
        src, dst = repo / f, run / "rejected" / f
        if not src.exists():
            missing.append(f)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(src, dst)   # a symlink inside the folder is moved as a link
    _write_all({recipe: text})
    return missing


def conclude(what: str, run_dir, repo=REPO) -> dict:
    run, repo = Path(run_dir), Path(repo)
    res = {"status": "failed", "state": "", "reason": "", "missing": []}
    try:
        path = run / "trial.json"
        rec = json.loads(path.read_text(encoding="utf-8"))
        res["state"] = rec["state"]
        if rec["state"] != "trial":
            raise Refused(f"this concept is already {rec['state']}")
        if what == "accept":
            accept(rec, repo)
        else:
            res["missing"] = reject(rec, repo, run)
        rec["state"] = "permanent" if what == "accept" else "rejected"
        rec["concluded"] = datetime.date.today().isoformat()
        path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        res.update(status="ok", state=rec["state"])
    except Refused as e:
        res["reason"] = str(e)
    except Exception as e:
        res["reason"] = f"{type(e).__name__}: {e}"
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=["accept", "reject"])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--repo", type=Path, default=REPO)
    a = ap.parse_args(argv)
    res = conclude(a.what, a.run_dir, a.repo)
    print(json.dumps(res))
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
