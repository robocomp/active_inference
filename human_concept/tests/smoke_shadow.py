"""Run both compiled workers with synthetic WM on private DDS domains 85 and 88."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import tomllib

import numpy as np
import pydsr as dsr
from smoke_track import World, root

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["on", "off"])
enabled = parser.parse_args().mode == "on"
memory = root.parent / "lthm_agent"


def configure(agent, path, domain, target):
    text = (agent / "etc/config.toml").read_text().replace(domain, target)
    text = text.replace("domain     = 7", "domain     = 88")
    text = text.replace("etc/postures.json", str(root / "etc/postures.json"))
    text = text.replace("etc/object_priors.toml", str(root / "etc/object_priors.toml"))
    text = text.replace("Shadow = true", f"Shadow = {str(enabled).lower()}")
    for flag in ["tree", "graph", '"2d"', '"3d"']:
        text = text.replace(flag + " = true", flag + " = false")
    config = tomllib.loads(text)
    assert config["HumanConcept" if agent == root else "Memory"]["Shadow"] == enabled
    path.write_text(text)
    return config["Agent"]


with tempfile.TemporaryDirectory() as folder:
    tmp = Path(folder)
    (tmp / "etc").mkdir()
    human = configure(root, tmp / "etc/config.toml", "domain = 0", "domain = 85")
    mem = configure(memory, tmp / "memory.toml", "domain     = 0", "domain     = 85")
    assert human["domain"] == mem["dsr"]["domain"] == 85 and mem["lthm"]["domain"] == 88
    world = World(dsr.DSRGraph(0, "shadow_test", 41, str(memory / "lthm_root.json"), True, 85))
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", CORTEX_HUMAN_SHADOW_DIR=folder)
    cli = [memory / "run.sh", "--config", tmp / "memory.toml", "--db", tmp / "test.sqlite"]
    workers = []
    try:
        workers.append(subprocess.Popen([root / "bin/human_concept", "etc/config.toml"], cwd=tmp, env=env))
        workers.append(subprocess.Popen([*cli, "live"], env=env))
        for _ in range(90):
            assert all(p.poll() is None for p in workers)
            world.skeleton(True, capture_ms=np.uint64(time.time_ns() // 1000000))
            time.sleep(.1)
        assert world.g.get_node("person_0") is not None
        encounters = [json.loads(x) for x in subprocess.check_output([*cli, "encounters"]).splitlines()]
        assert len(encounters) == 1 and encounters[0]["samples"] > 0
        rows = [json.loads(x) for x in subprocess.check_output([*cli, "shadow", "1"]).splitlines()]
        assert bool(rows) == enabled
        assert all((tmp / name).exists() == enabled for name in ("fits.json", "priors.json", "posture_comparisons.json"))
        if enabled:
            assert any(r["valid"] and r["room_coordinates"] for r in rows)
            assert all("pose" not in r and not r["depth"] for r in rows)
        print(f"Shadow {enabled} passed, {len(rows)} matches / {encounters[0]['samples']} observations")
    finally:
        for proc in workers:
            proc.terminate()
        for proc in workers:
            proc.wait(timeout=10)
