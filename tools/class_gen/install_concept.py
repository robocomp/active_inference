"""Install a staged concept card (create_concept.py output) as a new always-countable agent folder.

    install_concept.py <staged_dir> --live-ids 32,33 [--run-dir D] [--repo R]

Writes <cls>_concept/{bin,etc}, copies the manifest to common/concept_manifest, appends the registry row in
CONCEPT_AGENT_RECIPE.md. With --run-dir it records the trial in D/trial.json (conclude_concept.py ends it). Prints {"status","agent","agent_id","reason"}; exit 0 iff ok.
"""
import argparse
import datetime
import json
import math
import re
import shutil
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assemble_manifest import next_free_agent_id  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BIN_TARGET = "../../countable_concept/bin/countable_concept"


def choose_id(repo: Path, live_ids) -> int:
    """Above every id in the registry and configs, and above every id a RUNNING agent holds (a live peer may be unregistered)."""
    return max(next_free_agent_id(repo) - 1, max(live_ids, default=0)) + 1


def _register(repo: Path, cls: str, agent_id: int) -> None:
    path = repo / "CONCEPT_AGENT_RECIPE.md"
    text = path.read_text(encoding="utf-8")
    start = text.index("Agent-ID registry")
    end = text.index("Next free:", start)
    table = text[start:end].rstrip("\n").splitlines()
    cell = f"{agent_id} | {cls}_concept (countable_concept class)"
    last = len(table) - 1
    if re.search(r"\|\s*\|\s*\|\s*$", table[last]):     # the last row has an empty id/agent pair: fill it
        table[last] = re.sub(r"\|\s*\|\s*\|\s*$", f"| {cell} |", table[last])
    else:
        table.append(f"| {cell} | | | | |")
    # live 12-20: without text[:start] the install deleted the whole recipe above the registry (500 lines)
    new = text[:start] + "\n".join(table) + "\n\n" + text[end:]
    new = re.sub(r"Next free: \*\*\d+\*\*", f"Next free: **{agent_id + 1}**", new, count=1)
    path.write_text(new, encoding="utf-8")


def layer_spread_fault(card: str) -> str:
    """'' when the card declares a sourced [shape].layer_spread_m, else what is wrong. Without it the engine's shape latent is zero: it takes the
    box for the exact object and its size sigma falls to the sensor's floor (12-20 sofa: 1.65 cm against errors of 10-90 cm)."""
    shape = tomllib.loads(card).get("shape", {})
    d, src = shape.get("layer_spread_m"), shape.get("layer_spread_source")
    if d is None:
        return "the card has no [shape].layer_spread_m (the distance between the object's layers per DOF, from sourced part dimensions)"
    if not isinstance(src, str) or not src.strip():
        return "[shape].layer_spread_m needs its layer_spread_source"
    if not isinstance(d, list) or len(d) != 6:
        return "[shape].layer_spread_m needs 6 numbers (cx, cy, H, w, h, yaw)"
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in d):
        return "[shape].layer_spread_m must be finite non-negative numbers"
    if not any(d):
        return "[shape].layer_spread_m is all zero: no real object is exactly its box"
    return ""


def install(staged: Path, live_ids, repo: Path = REPO, run_dir=None) -> dict:
    staged, repo = Path(staged), Path(repo)
    res = {"status": "failed", "agent": "", "agent_id": 0, "reason": ""}
    cards = sorted(staged.glob("*.concept.toml"))
    if len(cards) != 1 or not (staged / "etc" / "config.toml").is_file():
        res["reason"] = "staged dir needs exactly one *.concept.toml and etc/config.toml"
        return res
    cls = cards[0].name.removesuffix(".concept.toml")
    agent = f"{cls}_concept"
    res["agent"] = agent
    folder, manifest = repo / agent, repo / "common" / "concept_manifest" / cards[0].name
    if folder.exists():
        res["reason"] = f"{agent}/ already exists"
        return res
    if manifest.exists():
        res["reason"] = f"manifest {manifest.name} already exists"
        return res
    agent_id = choose_id(repo, set(live_ids))
    cfg = (staged / "etc" / "config.toml").read_text(encoding="utf-8")
    cfg, n1 = re.subn(r'^(id\s*=\s*)\d+', rf"\g<1>{agent_id}", cfg, count=1, flags=re.M)
    cfg, n2 = re.subn(rf'"{re.escape(agent)} \d+"', f'"{agent} {agent_id}"', cfg, count=1)
    if n1 != 1 or n2 != 1:
        res["reason"] = "staged config.toml has no [Agent] id or [Owns] node line to rewrite"
        return res
    card = cards[0].read_text(encoding="utf-8")
    if fault := layer_spread_fault(card):
        res["reason"] = fault
        return res
    card, n3 = re.subn(r'^(agent_id\s*=\s*)\d+', rf"\g<1>{agent_id}", card, count=1, flags=re.M)
    report = staged / "fit_gate.json"
    ratio = json.loads(report.read_text(encoding="utf-8")).get("error_ratio", "") if report.is_file() else ""
    remark = staged / "review_note.json"
    note = json.loads(remark.read_text(encoding="utf-8")).get("size_note", "") if remark.is_file() else ""
    registry = repo / "CONCEPT_AGENT_RECIPE.md"
    saved = registry.read_bytes() if registry.is_file() else None
    try:
        (folder / "bin").mkdir(parents=True)
        (folder / "etc").mkdir()
        (folder / "bin" / agent).symlink_to(BIN_TARGET)
        (folder / "etc" / "config.toml").write_text(cfg, encoding="utf-8")
        manifest.write_text(card, encoding="utf-8")
        _register(repo, cls, agent_id)
        if run_dir is not None:
            trial = {"state": "trial", "class": cls, "label": tomllib.loads(cfg).get("Concept", {}).get("Label", cls), "agent": agent,
                     "agent_id": agent_id, "files": [agent, str(manifest.relative_to(repo))], "created": datetime.date.today().isoformat(),
                     "shape": "box" if len(tomllib.loads(card)["shape"].get("part", [])) <= 1 else "parts",
                     "error_ratio": ratio, "size_note": note}
            (Path(run_dir) / "trial.json").write_text(json.dumps(trial, indent=2) + "\n", encoding="utf-8")
    except Exception as e:   # roll back exactly what this run created (both paths were checked absent above)
        shutil.rmtree(folder, ignore_errors=True)
        manifest.unlink(missing_ok=True)
        if saved is not None:
            registry.write_bytes(saved)
        res["reason"] = f"install failed and was rolled back: {type(e).__name__}: {e}"
        return res
    res.update(status="ok", agent_id=agent_id)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("staged_dir", type=Path)
    ap.add_argument("--live-ids", default="", help="comma list of agent ids currently live on the graph")
    ap.add_argument("--run-dir", type=Path, default=None, help="the run folder that gets trial.json")
    ap.add_argument("--repo", type=Path, default=REPO)
    a = ap.parse_args(argv)
    live = {int(x) for x in a.live_ids.split(",") if x.strip()}
    res = install(a.staged_dir, live, a.repo, a.run_dir)
    print(json.dumps(res))
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
