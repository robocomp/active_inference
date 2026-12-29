"""Run the producer on recorded Webots range-finder frames. Optional, needs the recording.

  python3 check_recorded.py ~/avatar-tests/continuous-20261228 [trial]

Fixed 640x384 camera 1 m above a flat floor, three walking avatars. Only the depth images and the
mount reach the producer. The avatar positions in truth.csv are read afterwards for scoring.
"""
import csv
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

import producer as g

folder, trial = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0
W, H, FOV, START = 640, 384, 1.26, 1_000_000
focal = W / 2 / math.tan(FOV / 2)
POSE = [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]
with (folder / "truth.csv").open() as source:
    truth = {int(r["frame"]): [(float(r[k + "x"]), float(r[k + "y"])) for k in "abc"]
             for r in csv.DictReader(source) if int(r["trial"]) == trial}
unit, spent, heights, sigmas, near, area, lines = g.Producer(START), [], [], [], [], [], []
for frame in range(0, 400, 4):
    image = cv2.imread(str(folder / "frames" / f"{trial:02}_{frame:02}d.png"), cv2.IMREAD_UNCHANGED)
    raw = (image * .001).astype("<f4")
    raw[image >= 10000] = np.nan                    # the recorder's clip, not a surface
    stamp = START + 100 * frame
    unit.push(dict(kind="objects", stamp=stamp, received_ms=stamp, room="r", items=[]))
    begin = time.perf_counter()
    out = unit.push(dict(kind="depth", stamp=stamp, received_ms=stamp, frame_id=frame, width=W, height=H, fx=focal,
                         fy=focal, cx=W / 2, cy=H / 2, room="r", room_T_camera=POSE, transform_gap_ms=0), raw.tobytes())
    spent.append(1000 * (time.perf_counter() - begin))
    lines.append(len(json.dumps(out)))
    if out["floor"] is None:
        continue
    heights.append(out["floor"]["z"])
    sigmas.append(out["floor"]["sigma"])
    index = np.argwhere(unit.seen == stamp)
    area.append(len(index) * g.CELL ** 2)
    xy = unit._centres(index)
    for person in truth[frame]:
        if len(xy) and math.hypot(*person) < g.RANGE and abs(person[1]) < person[0] * math.tan(FOV / 2):
            near.append(float(np.hypot(*(xy - person).T).min()))
print(json.dumps(dict(
    trial=trial, frames=len(spent), with_floor=len(heights), floor_z_m=[min(heights), max(heights)],
    sigma_max_m=max(sigmas), fresh_area_m2=[round(min(area), 2), round(max(area), 2)], visible_person_views=len(near),
    nearest_fresh_cell_to_avatar_axis_m=round(min(near), 3) if near else None,
    ms_per_frame_median_max=[round(float(np.median(spent)), 1), round(max(spent), 1)],
    snapshot_bytes_max=max(lines), tally=unit.tally), indent=2))
