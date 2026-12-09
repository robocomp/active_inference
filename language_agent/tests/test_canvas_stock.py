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
# things: every node with a footprint and a room pose, the overlay's source (any concept agent's node, doors too).
# Local frame: x along width, y along depth, origin at the base (a bottle's at its centre); R, t = room <- node.
_I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
_Z90 = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]   # turned 90 deg about z: its width runs along the room's y
SNAPSHOT["things"] = [
    # mesh: the node's unit model (cortex mesh_path contract), resolved to an absolute path; None = drawn as its box.
    # The fridge's is a unit cube written by the test (main()), so its silhouette's extreme columns are the box's.
    {"name": "refrigerator_26", "type": "refrigerator", "w": 0.66, "d": 0.57, "h": 1.8, "R": _I, "t": [-1.0, 2.425, 0.0],
     "mesh": "UNIT_CUBE"},
    # a real shipped mesh, in front of the camera: it must load and fill a mask
    {"name": "chair_5", "type": "chair", "w": 0.45, "d": 0.5, "h": 0.9, "R": _I, "t": [-1.0, 2.0, 0.0],
     "mesh": os.path.join(HERE, "..", "..", "chair_concept", "meshes", "chair.obj")},
    {"name": "door_3", "type": "door", "w": 1.0, "d": 0.1, "h": 2.0, "R": _I, "t": [-1.0, 3.0, 0.0]},
    {"name": "cabinet_2", "type": "cabinet", "w": 1.2, "d": 0.4, "h": 0.9, "R": _Z90, "t": [-1.0, 2.425, 0.0]},
    {"name": "box_7", "type": "box", "w": 0.5, "d": 0.5, "h": None, "R": _I, "t": [-1.0, 2.0, 0.0]},
    {"name": "table_1", "type": "table", "w": 1.2, "d": 0.7, "h": 0.75, "R": _I, "t": [1.5, 0.0, 0.0]},
]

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
        cube = os.path.join(rundir, "unit_cube.obj")
        with open(cube, "w") as f:
            f.write("".join(f"v {x} {y} {z}\n" for z in (0, 1) for x, y in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))))
            f.write("f 1 2 3 4\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n")   # quads: fanned
        for t in SNAPSHOT["things"]:
            if t.get("mesh") == "UNIT_CUBE":
                t["mesh"] = cube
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
        # (name or class, expected outline columns): the front face of each, 700 px focal, camera at y = -0.075:
        #   refrigerator: x in -1 -/+ 0.33 at y 2.14 (2.215 m away)       -> 640 -/+ 104
        #   door_3:       x in -1 -/+ 0.50 at y 2.95 (3.025 m away)       -> 640 -/+ 116
        #   cabinet_2:    turned 90 deg, so its DEPTH spans x: -1 -/+ 0.20, its front at y 1.825 (1.9 m away) -> 640 -/+ 74
        for arg, lo, hi in (("refrigerator_26", 536, 744), ("refrigerator", 536, 744), ("door_3", 524, 756),
                            ("cabinet_2", 566, 714)):
            rc, err, png = run(rundir, overlay, arg)
            cols = []
            if png:
                im = Image.open(os.path.join(rundir, "out.png")).convert("RGB")
                px = im.load()
                cols = [x for x in range(im.size[0]) for y in range(0, im.size[1], 4)
                        if px[x, y][0] > 200 and px[x, y][1] < 120 and px[x, y][2] < 120]
            ok = rc == 0 and png and cols and abs(min(cols) - lo) <= 4 and abs(max(cols) - hi) <= 4
            print(f"{'PASS' if ok else 'FAIL'}  overlay {arg}: outline columns "
                  f"{(min(cols), max(cols)) if cols else None}" + ("" if rc == 0 else f"\n{err}"))
            fails += not ok
            if ok and keep:
                shutil.copy(os.path.join(rundir, "out.png"), os.path.join(keep, f"overlay_{arg}.png"))
        # the mask: the real chair mesh fills pixels (the tint), not just an outline; the note names the model used
        with open(os.path.join(rundir, "mask.py"), "w") as f:
            f.write("from rcanvas import *\n"
                    "img, note = draw_outline_on_image('chair_5', with_note=True)\n"
                    "m = object_mask('chair_5', size=img.size)\n"
                    "assert m is not None and m.getbbox() is not None, 'empty mask'\n"
                    "assert sum(1 for v in m.getdata() if v) > 2000, 'mask too small'\n"
                    "assert 'chair.obj' in note, note\n"
                    "img2, note2 = draw_outline_on_image('door_3', with_note=True)\n"
                    "assert 'box' in note2, note2\n"
                    "save_image(img)\n")
        rc, err, png = run(rundir, os.path.join(rundir, "mask.py"))
        ok = rc == 0 and png
        print(f"{'PASS' if ok else 'FAIL'}  overlay fills a mask from the 3-D model (box when there is none)"
              + ("" if ok else f"\n{err}"))
        fails += not ok
        if ok and keep:
            shutil.copy(os.path.join(rundir, "out.png"), os.path.join(keep, "overlay_chair_mask.png"))
        # a height nobody measured is not invented: the footprint is drawn on the floor and the picture says so
        with open(os.path.join(rundir, "noh.py"), "w") as f:
            f.write("from rcanvas import *\n"
                    "img, note = draw_outline_on_image('box_7', with_note=True)\n"
                    "assert 'height unknown' in note, note\n"
                    "save_image(img)\n")
        rc, err, png = run(rundir, os.path.join(rundir, "noh.py"))
        ok = rc == 0 and png
        print(f"{'PASS' if ok else 'FAIL'}  overlay of a thing with no height draws its footprint" + ("" if ok else f"\n{err}"))
        fails += not ok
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
