#!/usr/bin/env python3
"""Offline check of the canvas stock scripts: each one runs through bootstrap.py (as language_agent runs it) against a
synthetic snapshot — an L-shaped room, two doors, three objects, a fake ZED frame — and must write out.png.
A model-style script that tries the network must fail. Pass --keep DIR to keep the PNGs for a look."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CANVAS = os.path.join(HERE, "..", "canvas")

SNAPSHOT = {
    "version": 1, "time": "12:00:00", "canvas": {"w": 640, "h": 480},
    "room": {"name": "room_1", "polygon": [[-3, -2], [3, -2], [3, 1], [0, 1], [0, 3], [-3, 3]]},
    "robot": {"x": -1.0, "y": 0.0, "yaw": 0.0, "heading": 1.5708, "radius": 0.35},
    "doors": [{"name": "door_1", "x": 1.5, "y": -2, "yaw": 0, "width": 0.9, "p_open": 0.9, "a": [1.05, -2], "b": [1.95, -2]},
              {"name": "door_2", "x": -3, "y": 2, "yaw": 1.57, "width": 0.8, "p_open": 0.1, "a": [-3, 1.6], "b": [-3, 2.4]}],
    "objects": [{"name": "table_1", "type": "table", "x": 1.5, "y": 0, "yaw": 0.3, "width": 1.2, "depth": 0.7,
                 "height": 0.75, "dist": 2.5, "bearing_deg": -90},
                {"name": "chair_1", "type": "chair", "x": 0.5, "y": 0.2, "yaw": 0, "width": 0.45, "depth": 0.5,
                 "height": 0.9, "dist": 1.51, "bearing_deg": -82},
                {"name": "bottle_1", "type": "bottle", "x": 1.4, "y": 0.1, "yaw": None, "width": None, "depth": None,
                 "height": 0.25, "dist": 2.4, "bearing_deg": -88}],
    "target": {"x": 1.5, "y": -1.5, "affordance": "aff_door_1_approach"},
    "mission": None,
}
# overlay (2026-12-09): the ZED looking along the room's +y from the robot (rotation identity: zed x-right, y-depth,
# z-up = the room's axes here), and a fridge straight ahead of it, 2.5 m away, standing on the floor
SNAPSHOT["cameras"] = {"zed": {"w": 1280, "h": 720, "fx": 700.0, "fy": 700.0,
                               "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [-1.0, -0.075, 0.9775]}}
SNAPSHOT["objects"].append({"name": "refrigerator_26", "type": "refrigerator", "x": -1.0, "y": 2.425, "z": 0.0,
                            "yaw": 0.0, "width": 0.66, "depth": 0.57, "height": 1.8, "dist": 2.4, "bearing_deg": 0})

PROJECT = """from rcanvas import *
w = world()
c = w.cameras.zed
uv = project([[-1.0, 2.425, 0.9775], [-1.0, 2.425, 1.9775], [-1.0, -2.0, 1.0]], "zed")
assert abs(uv[0][0] - 640) < 1e-3 and abs(uv[0][1] - 360) < 1e-3, uv[0]   # straight ahead: the image centre
assert abs(uv[1][0] - 640) < 1e-3 and abs(uv[1][1] - (360 - 700 / 2.5)) < 1e-3, uv[1]   # 1 m above it: up the image
assert uv[2] is None, uv[2]   # behind the camera: no pixel
save_image(image("zed"))
"""

# a small working-memory graph: the RT tree world -> room_1 -> {Shadow -> zed, table_1, door_1}, plus an affordance,
# an agent node and non-RT edges (ids as strings, as canvas_snapshot.cpp writes them)
GRAPH = {
    "nodes": [{"id": "1", "name": "world", "type": "world", "agent": "robot_concept"},
              {"id": "2", "name": "room_1", "type": "room", "agent": "room_concept"},
              {"id": "3", "name": "Shadow", "type": "robot", "agent": "robot_concept"},
              {"id": "4", "name": "zed", "type": "rgbd", "agent": "robot_concept"},
              {"id": "5", "name": "table_1", "type": "object", "agent": "table_concept"},
              {"id": "6", "name": "door_1", "type": "object", "agent": "door_concept"},
              {"id": "7", "name": "aff_door_1_cross", "type": "affordance", "agent": "door_concept"},
              {"id": "8", "name": "controller 7", "type": "agent", "agent": "controller"}],
    "edges": [{"from": "1", "to": "2", "type": "RT"}, {"from": "2", "to": "3", "type": "RT"},
              {"from": "3", "to": "4", "type": "RT"}, {"from": "2", "to": "5", "type": "RT"},
              {"from": "2", "to": "6", "type": "RT"}, {"from": "6", "to": "7", "type": "has"},
              {"from": "8", "to": "7", "type": "executing"}, {"from": "3", "to": "5", "type": "sees"}],
}

BAD_NET = "import urllib.request\nurllib.request.urlopen('http://example.com', timeout=2)\n"


def run(rundir, script, *args):
    if os.path.exists(os.path.join(rundir, "out.png")):
        os.remove(os.path.join(rundir, "out.png"))
    p = subprocess.run([sys.executable, "-I", os.path.join(CANVAS, "bootstrap.py"), script, *args],
                       cwd=rundir, capture_output=True, text=True, timeout=30)
    return p.returncode, p.stderr, os.path.exists(os.path.join(rundir, "out.png"))


def main():
    keep = sys.argv[sys.argv.index("--keep") + 1] if "--keep" in sys.argv else None
    rundir = tempfile.mkdtemp()
    fails = 0
    try:
        with open(os.path.join(rundir, "snapshot.json"), "w") as f:
            json.dump(SNAPSHOT, f)
        from PIL import Image
        Image.new("RGB", (1280, 720), (90, 120, 160)).save(os.path.join(rundir, "zed.jpg"))
        with open(os.path.join(rundir, "graph.json"), "w") as f:
            json.dump(GRAPH, f)
        cases = [("layout", [os.path.join(CANVAS, "stock", "layout.py")]),
                 ("camera_zed", [os.path.join(CANVAS, "stock", "camera.py"), "zed"]),
                 ("camera_ricoh_missing", [os.path.join(CANVAS, "stock", "camera.py"), "ricoh"]),
                 ("graph", [os.path.join(CANVAS, "stock", "graph.py")]),
                 ("graph_focus_door", [os.path.join(CANVAS, "stock", "graph.py"), "door_1"])]
        for name, argv in cases:
            rc, err, png = run(rundir, *argv)
            ok = rc == 0 and png
            print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"\n{err}"))
            fails += not ok
            if ok and keep:
                os.makedirs(keep, exist_ok=True)
                shutil.copy(os.path.join(rundir, "out.png"), os.path.join(keep, name + ".png"))
        # overlay: the projection itself, then the fridge's box outline drawn on the camera frame
        with open(os.path.join(rundir, "project.py"), "w") as f:
            f.write(PROJECT)
        rc, err, png = run(rundir, os.path.join(rundir, "project.py"))
        ok = rc == 0 and png
        print(f"{'PASS' if ok else 'FAIL'}  project() puts room points on the zed image" + ("" if ok else f"\n{err}"))
        fails += not ok
        overlay = os.path.join(CANVAS, "stock", "overlay.py")
        for arg in ("refrigerator_26", "refrigerator"):   # an object name, or its class
            rc, err, png = run(rundir, overlay, arg)
            cols = []
            if png:
                im = Image.open(os.path.join(rundir, "out.png")).convert("RGB")
                px = im.load()
                cols = [x for x in range(im.size[0]) for y in range(0, im.size[1], 4)
                        if px[x, y][0] > 200 and px[x, y][1] < 120 and px[x, y][2] < 120]
            # the front face spans x in [-1.33, -0.67], 2.215 m from the camera: 640 -/+ 700 * 0.33 / 2.215 = 104 px; the
            # back face is farther, so narrower
            ok = rc == 0 and png and cols and abs(min(cols) - 536) <= 4 and abs(max(cols) - 744) <= 4
            print(f"{'PASS' if ok else 'FAIL'}  overlay {arg}: outline columns "
                  f"{(min(cols), max(cols)) if cols else None}" + ("" if rc == 0 else f"\n{err}"))
            fails += not ok
            if ok and keep:
                shutil.copy(os.path.join(rundir, "out.png"), os.path.join(keep, f"overlay_{arg}.png"))
        rc, err, _ = run(rundir, overlay, "sofa_9")
        ok = rc != 0 and "no object named 'sofa_9'" in err
        print(f"{'PASS' if ok else 'FAIL'}  overlay of an unknown object says so" + ("" if ok else f"\n{err}"))
        fails += not ok
        rc, err, _ = run(rundir, overlay, "table_1")   # at y = 0, beside and behind the camera's view
        ok = rc != 0 and "not in front of the zed" in err
        print(f"{'PASS' if ok else 'FAIL'}  overlay of an object out of view says so" + ("" if ok else f"\n{err}"))
        fails += not ok
        with open(os.path.join(rundir, "snapshot.json"), "w") as f:
            json.dump(dict(SNAPSHOT, cameras=None), f)
        rc, err, _ = run(rundir, overlay, "refrigerator_26")
        ok = rc != 0 and "where the zed is" in err
        print(f"{'PASS' if ok else 'FAIL'}  overlay without the camera pose says so" + ("" if ok else f"\n{err}"))
        fails += not ok
        with open(os.path.join(rundir, "snapshot.json"), "w") as f:
            json.dump(SNAPSHOT, f)
        # a focus that is not in the graph fails with a clear message
        rc, err, _ = run(rundir, os.path.join(CANVAS, "stock", "graph.py"), "door_99")
        ok = rc != 0 and "no node named 'door_99'" in err
        print(f"{'PASS' if ok else 'FAIL'}  graph unknown focus")
        fails += not ok
        # edges to nodes no longer in the graph (seen live 2026-10-19: 907 of 918) are dropped, not drawn as hundreds
        # of nameless nodes that squash the picture to a few pixels high
        dangling = dict(GRAPH, edges=GRAPH["edges"] + [{"from": "3", "to": str(1000 + i), "type": "has"}
                                                        for i in range(300)])
        with open(os.path.join(rundir, "graph.json"), "w") as f:
            json.dump(dangling, f)
        rc, err, png = run(rundir, os.path.join(CANVAS, "stock", "graph.py"))
        h = Image.open(os.path.join(rundir, "out.png")).size[1] if png else 0
        ok = rc == 0 and h > 100
        print(f"{'PASS' if ok else 'FAIL'}  graph with dangling edges (height {h} px)" + ("" if rc == 0 else f"\n{err}"))
        fails += not ok
        # a table of words needs no world (live 2026-10-19, fleet down: "show what you can do in a table"): draw_table
        # on an empty snapshot draws every cell, long ones included
        with open(os.path.join(rundir, "snapshot.json"), "w") as f:
            json.dump(dict(SNAPSHOT, room=None, robot=None, doors=[], objects=[], target=None), f)
        with open(os.path.join(rundir, "table.py"), "w") as f:
            f.write("from rcanvas import *\n"
                    "save(draw_table([['cross a door of the current room', 'yes'], ['fetch things', 'no']] * 6,\n"
                    "                header=['what', 'can I'], title='What I can do'))\n")
        rc, err, png = run(rundir, os.path.join(rundir, "table.py"))
        dark = 0
        if png:
            im = Image.open(os.path.join(rundir, "out.png")).convert("L")
            dark = sum(1 for v in im.getdata() if v < 100)
        ok = rc == 0 and dark > 500
        print(f"{'PASS' if ok else 'FAIL'}  table of words, empty world ({dark} dark px)" + ("" if rc == 0 else f"\n{err}"))
        fails += not ok
        if ok and keep:
            shutil.copy(os.path.join(rundir, "out.png"), os.path.join(keep, "table.png"))
        # a narrow canvas (310x420, live 2026-10-19) and long cells: every wrapped line stays inside its own cell
        with open(os.path.join(rundir, "snapshot.json"), "w") as f:
            json.dump(dict(SNAPSHOT, canvas={"w": 310, "h": 420}), f)
        with open(os.path.join(rundir, "table.py"), "w") as f:
            f.write("from rcanvas import *\n"
                    "rows = [['Explore the current room to learn its shape, and know where I am in it', 'Slide sideways']] * 10\n"
                    "fig = draw_table(rows, header=['I can', 'I cannot'], title='What I can do')\n"
                    "fig.canvas.draw()\n"
                    "r = fig.canvas.get_renderer()\n"
                    "t = fig.axes[0].tables[0]\n"
                    "bad = [k for k, c in t.get_celld().items()\n"
                    "       if not c.get_window_extent(r).padded(1).contains(*c.get_text().get_window_extent(r).p0)\n"
                    "       or not c.get_window_extent(r).padded(1).contains(*c.get_text().get_window_extent(r).p1)]\n"
                    "ax = fig.axes[0].get_window_extent(r)\n"
                    "fw, fh = fig.canvas.get_width_height()\n"
                    "out = [k for k, c in t.get_celld().items() if c.get_window_extent(r).y0 < -1\n"
                    "       or c.get_window_extent(r).x1 > fw + 1]\n"
                    "broken = [k for k, c in t.get_celld().items() if 'Slide' in c.get_text().get_text()\n"
                    "          and 'sideways' not in c.get_text().get_text()]\n"
                    "assert not broken, f'a word split across lines: {broken}'\n"
                    "assert not bad and not out, f'text outside its cell: {bad}, cells off the canvas: {out}'\n"
                    "save(fig)\n")
        rc, err, png = run(rundir, os.path.join(rundir, "table.py"))
        ok = rc == 0 and png
        print(f"{'PASS' if ok else 'FAIL'}  table on a narrow canvas fits" + ("" if ok else f"\n{err.strip().splitlines()[-1]}"))
        fails += not ok
        if keep and png:
            shutil.copy(os.path.join(rundir, "out.png"), os.path.join(keep, "table_narrow.png"))
        # the table tool: language_agent passes the model's {title, header, rows} as one JSON argument to stock/table.py
        spec = {"title": "Active agents", "header": ["agent", "state"],
                "rows": [["retina", "running"], ["controller", 7], ["room_concept", None]]}
        rc, err, png = run(rundir, os.path.join(CANVAS, "stock", "table.py"), json.dumps(spec))
        ok = rc == 0 and png
        print(f"{'PASS' if ok else 'FAIL'}  stock table from JSON" + ("" if ok else f"\n{err}"))
        fails += not ok
        rc, err, png = run(rundir, os.path.join(CANVAS, "stock", "table.py"), json.dumps({"rows": []}))
        ok = rc != 0 and "no rows" in err
        print(f"{'PASS' if ok else 'FAIL'}  stock table without rows says so" + ("" if ok else f"\n{err}"))
        fails += not ok
        # header=True (the model wrote it, eval 2026-10-19): the first row is the header
        with open(os.path.join(rundir, "table.py"), "w") as f:
            f.write("from rcanvas import *\n"
                    "save(draw_table([['what', 'can I'], ['cross a door', 'yes']], header=True))\n")
        rc, err, png = run(rundir, os.path.join(rundir, "table.py"))
        ok = rc == 0 and png
        print(f"{'PASS' if ok else 'FAIL'}  table, header=True" + ("" if ok else f"\n{err}"))
        fails += not ok
        # stock/imagined.py: the imagine_view picture (ZED panel, LiDAR top view, one side panel per LiDAR)
        sys.path.insert(0, HERE)
        from test_imagined_canvas import IMAGINED
        import numpy as np
        script = os.path.join(CANVAS, "stock", "imagined.py")
        rc, err, png = run(rundir, script)
        ok = rc != 0 and "nothing imagined" in err
        print(f"{'PASS' if ok else 'FAIL'}  imagined: nothing imagined yet is said" + ("" if ok else f"\n{err}"))
        fails += not ok
        Image.fromarray(np.zeros((6, 8, 3), np.uint8)).save(os.path.join(rundir, "imagined_zed.png"))
        variants = {"imagined_both": IMAGINED,
                    "imagined_zed_only": dict(IMAGINED, lidar=[[], []]),
                    "imagined_lidar_only": dict(IMAGINED, image={"w": 0, "h": 0})}
        for name, doc in variants.items():
            with open(os.path.join(rundir, "imagined.json"), "w") as f:
                json.dump(doc, f)
            rc, err, png = run(rundir, script)
            ok = rc == 0 and png
            print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"\n{err}"))
            fails += not ok
        with open(os.path.join(rundir, "snapshot.json"), "w") as f:
            json.dump(SNAPSHOT, f)
        with open(os.path.join(rundir, "net.py"), "w") as f:
            f.write(BAD_NET)
        rc, err, _ = run(rundir, os.path.join(rundir, "net.py"))
        ok = rc != 0 and "no network" in err
        print(f"{'PASS' if ok else 'FAIL'}  network blocked")
        fails += not ok
    finally:
        shutil.rmtree(rundir)
    print("all canvas stock checks passed" if fails == 0 else f"{fails} canvas check(s) FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
