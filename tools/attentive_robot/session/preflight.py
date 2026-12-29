"""Offline-only checks and fingerprints for a private fixed-camera pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from .. import stage1
from ..rig.adapter import check_world_prerequisites


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(folder):
    root = Path(__file__).resolve().parents[3]
    files = {f"pilot/{name}": folder / name for name in (
        "worlds/cross.wbt", "controllers/capture/capture.py", "warm_stack.py",
        "depth_tap", "send", "descriptor", "visible", "pilot20")}
    for agent in ("retina", "human_concept", "lthm_agent"):
        for rel in (f"bin/{agent}", "etc/config.toml"):
            files[f"{agent}/{rel}"] = root / agent / rel
    model = "retina/models/yolo26/yolo26l-pose.onnx"
    files[model] = root / model
    for source in (root / "tools/attentive_robot").rglob("*.py"):
        files[str(source.relative_to(root))] = source
    errors = [f"Missing {name}" for name, path in files.items() if not path.is_file()]
    if not shutil.which("webots"):
        errors.append("Webots executable missing")
    if files["pilot/descriptor"].is_file():
        descriptor = json.loads(files["pilot/descriptor"].read_text())
        if descriptor.get("domain_id") != 93 or not descriptor.get("shared_memory_only"):
            errors.append("Expected isolated shared-memory media domain 93")
    if shutil.disk_usage(folder).free < 2 * 1024**3:
        errors.append("Less than 2 GiB free")
    worlds = check_world_prerequisites(root.parent / "webots-shadow")
    return dict(plan_sha256=stage1.digest(), static_checks_pass=not errors, errors=errors,
                git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                sha256={name: fingerprint(p) for name, p in files.items() if p.is_file()},
                apartment_files=worlds.to_dict(), live_authorized=False,
                pending=["Verify domain and port ownership before launching",
                         "Verify timed poses, capture alignment and matching intrinsics",
                         "Apartment requires bed and sofa agents and supervisor support"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    result = inspect(parser.parse_args().folder)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["static_checks_pass"] else 1)
