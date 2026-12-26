"""Erratum check for the offline box-detector test: re-records each of its views with and without the target and
writes gt_mask_bg.png (pixels whose depth the target's removal changes, kept where they touch the old mesh mask).
usage: remask_old.py ROOT   (ROOT = replay_tapes/box_detectors)"""
import json, sys, cv2, tempfile
from world import *
ROOT = sys.argv[1]; P = json.load(open(f"{ROOT}/original_poses.json")); rec = Recorder(); tmp = tempfile.mkdtemp()
def set_full(n, p, q):
    o = wb.prx.getObjectPose(n); o.position.x, o.position.y, o.position.z = [c*1000 for c in p]
    o.orientation.x, o.orientation.y, o.orientation.z, o.orientation.w = q; wb.prx.setObjectPose(n, o)
def place_all(): [wb.set_xy_yaw(n, p[0], p[1], yaw_of(q), p[2]) for n, (p, q) in P.items() if n != "shadow"]
for folder in ("sofa", "armchair", "chair", "chair_open"):
    m = json.load(open(f"{ROOT}/frames/{folder}/meta.json")); t = m["target"]
    for v in m["views"]:
        d = f"{ROOT}/frames/{folder}/{v['name']}"
        if not os.path.exists(f"{d}/gt_mask.png") or (os.environ.get("ONLY") and os.environ["ONLY"] != f"{folder}/{v['name']}"): continue
        place_all(); robot_to(20, -20, 0, .2)
        x, y, _ = v["robot_pos"]; robot_to(x, y, yaw_of(v["robot_quat"]))           # robot first, then the target: no contact pushes
        wb.set_xy_yaw(t, *m["target_pos"], m["target_yaw"], 0); time.sleep(.5)
        if abs(v["robot_quat"][0]) + abs(v["robot_quat"][1]) > .01: set_full("shadow", v["robot_pos"], v["robot_quat"]); time.sleep(.05)   # a recorded tilt
        p, q = wb.get("shadow"); e = math.dist(p, v["robot_pos"]) + math.dist(q, v["robot_quat"])
        ok, line = rec(f"{tmp}/{folder}_{v['name']}"); wb.set_xy_yaw(t, 20, 20, 0, 0); time.sleep(.25)
        if abs(v["robot_quat"][0]) + abs(v["robot_quat"][1]) > .01: set_full("shadow", v["robot_pos"], v["robot_quat"]); time.sleep(.05)
        ok2, _ = rec(f"BG {tmp}/{folder}_{v['name']}"); p2, q2 = wb.get("shadow")
        dep = cv2.imread(f"{tmp}/{folder}_{v['name']}/depth.tiff", -1); bg = cv2.imread(f"{tmp}/{folder}_{v['name']}/depth_bg.tiff", -1)
        old = cv2.imread(f"{d}/zed_depth_raw.tiff", -1); old = np.where(np.isfinite(old), old, 0); gt = cv2.imread(f"{d}/gt_mask.png", 0) > 0
        same = (dep > 0) & (old > 0); scene_diff = float(np.median(np.abs(dep[same] - old[same])))
        true = ((dep > 0) & ((bg == 0) | (bg - dep > .005))).astype(np.uint8)
        if abs(v["robot_quat"][0]) + abs(v["robot_quat"][1]) > .01:          # a held tilt drifts ~2 mm between the frames: drop the
            true = cv2.morphologyEx(true, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)   # 1-2 px edge lines it leaves
        n, lab = cv2.connectedComponents(true); keep = np.unique(lab[gt & (true > 0)]); new = np.isin(lab, keep[keep > 0])
        cv2.imwrite(f"{d}/gt_mask_bg.png", new.astype(np.uint8)*255)
        print(json.dumps(dict(view=f"{folder}/{v['name']}", pushed_m=round(e, 3), moved_bg=round(math.dist(p, p2) + math.dist(q, q2), 4), scene_depth_diff=round(scene_diff, 4),
                              old_px=int(gt.sum()), new_px=int(new.sum()), old_share=round(float((gt & new).sum()/max(1, new.sum())), 3),
                              old_outside=int((gt & ~new).sum()))), flush=True)
place_all()
