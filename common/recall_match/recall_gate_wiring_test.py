#!/usr/bin/env python3
"""RO2 wiring guard: every agent that reads ltom recall offers ONLY in its birth cycle must feed rc::births_may_proceed into the
hold it gives its InstanceTracker, or an object born before ltom's statement takes a fresh uid (RO1). The gate itself is tested
against a real DSR graph in ltom_agent/tests/test_recall_publisher.cpp; countable_concept's cycle in recall_order_test.cpp.
Run: python3 -I common/recall_match/recall_gate_wiring_test.py"""
import pathlib, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
# agent -> the file holding its tracker update
AGENTS = {
    "chair_concept": "chair_concept/src/specificworker.cpp",
    "table_concept": "table_concept/src/specificworker_lifecycle.cpp",
    "cabinet_concept": "cabinet_concept/src/specificworker_lifecycle.cpp",
    "bottle_concept": "bottle_concept/src/specificworker.cpp",
    "countable_concept": "countable_concept/src/specificworker_lifecycle.cpp",
}
bad = 0
for agent, rel in AGENTS.items():
    src = (ROOT / rel).read_text()
    gate = src.find("births_may_proceed(")
    upd = src.find("tracker_.update(") if "tracker_.update(" in src else src.find("recall_known")
    ok = gate != -1 and "recall_resolved.h" in src and (upd == -1 or gate < upd or "recall_known" in src)
    if agent != "countable_concept":
        # the gate must sit BEFORE the update and its result must reach the hold argument
        m = re.search(r"births_may_proceed\([^;]*;", src)
        ok = ok and m is not None and re.search(r"tracker_\.update\(tracks, dets, hold\)", src[m.end():]) is not None
    print(("ok   " if ok else "FAIL ") + agent)
    bad += not ok
sys.exit(1 if bad else 0)
