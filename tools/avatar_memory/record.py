#!/usr/bin/env python3
"""Record what the robot believes about the people it sees: one JSON line per new skeleton frame.

    python3 record.py OUT.jsonl [SECONDS]      # Ctrl-C also ends it

Reads working memory (DDS domain 0) and writes nothing to it, apart from the agent node every graph
participant has. Each line: host_ms, the skeleton as retina wrote it (camera frame, which makes the
file a replay input as well), the camera's and the robot's pose in the room, and every person node.
"""
import json
import signal
import sys
import time

import numpy as np
import pydsr

AGENT_ID = 971      # not used by any agent
PERSON = ("person_id", "human_detection_alive", "human_detection_confidence", "human_posture",
          "human_posture_scores", "human_motion", "human_speed_mps", "human_bones_m",
          "model_generation", "model_uncertainty", "free_energy", "mesh_vertices")
SKELETON = ("frame_id", "timestamp_ms", "count", "ids", "kp_xyz", "kp_conf")


def plain(value):
    if isinstance(value, np.ndarray):
        return [None if not np.isfinite(v) else round(float(v), 4) for v in value.ravel()]
    if isinstance(value, float):
        return round(value, 5) if np.isfinite(value) else None
    return value


def attributes(node, names, prefix=""):
    return {name: plain(node.attrs[prefix + name].value)
            for name in names if prefix + name in node.attrs}


def main(path, seconds=1e9):
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # a background job ignores Ctrl-C
    graph = pydsr.DSRGraph(0, "avatar_record", AGENT_ID, "", True, 0)
    time.sleep(2)
    transforms, edges = pydsr.inner_api(graph), pydsr.rt_api(graph)
    last, end, lines = None, time.time() + float(seconds), 0
    with open(path, "w", encoding="utf-8") as out:
        try:
            while time.time() < end:
                time.sleep(0.01)
                skeleton = graph.get_node("skeleton")
                if skeleton is None or skeleton.attrs["skeleton_frame_id"].value == last:
                    continue
                last = skeleton.attrs["skeleton_frame_id"].value
                rooms = graph.get_nodes_by_type("room")
                line = {"host_ms": int(time.time() * 1000),
                        "skeleton": attributes(skeleton, SKELETON, "skeleton_"), "people": []}
                for room in rooms[:1]:
                    line["room"] = room.name
                    for key, frame in (("room_robot", "Shadow"), ("room_zed", "zed")):
                        # At the picture's own time: a call without a time answers from a cache that only a Qt
                        # event loop refreshes, and here there is none (the pose would stay as it was at the start).
                        found = transforms.get_transformation_matrix(
                            room.name, frame, int(line["skeleton"]["timestamp_ms"]))
                        line[key] = None if found is None else plain(np.asarray(found))
                for person in graph.get_nodes_by_type("person"):
                    entry = {"name": person.name, **attributes(person, PERSON)}
                    for room in rooms:
                        if graph.get_edge(room.id, person.id, "RT") is not None:
                            at = edges.get_translation(room.id, person.id)
                            entry["room"], entry["xyz"] = room.name, plain(np.asarray(at)) \
                                if at is not None else None
                    line["people"].append(entry)
                out.write(json.dumps(line) + "\n")
                out.flush()
                lines += 1
        except KeyboardInterrupt:
            pass
    print("%d frames in %s" % (lines, path))


if __name__ == "__main__":
    main(*sys.argv[1:])
