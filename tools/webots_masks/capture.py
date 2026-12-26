"""Records the scenes. usage: capture.py SCENES.json OUT dev|score"""
import json, sys
from world import *
S = json.load(open(sys.argv[1])); out = sys.argv[2]; dev = sys.argv[3] == "dev"
CZ = -0.075; SIZE = dict(sofa=(1.80, 1.00), armchair=(1.10, 1.00), chair=(0.50, 0.534)); F = 640/math.tan(1.9198/2)
STASH = {d: (20 + 3*i, 20) for i, d in enumerate(["SOFA_0", "ARMCHAIR_0", "CHAIR_0", "CHAIR_1", "CHAIR_2"])}
rec = Recorder()
def body_xy(cam, yaw): return cam[0] - CZ*-math.sin(yaw), cam[1] - CZ*math.cos(yaw)      # the camera sits CZ along the robot's +y
def background(od, s, d, p, q):
    """the same view without the object: the pixels whose depth changes are the object's visible pixels"""
    wb.set_xy_yaw(od, *STASH[od], 0, 0); time.sleep(.25); ok, line = rec("BG " + d); p2, q2 = wb.get("shadow")
    if not ok or math.dist(p, p2) > .002 or math.dist(q, q2) > .001: print("BACKGROUND PROBLEM", d, line, math.dist(p, p2))
    wb.set_xy_yaw(od, *s["node"], s["yaw"], 0); time.sleep(.25)
for s in S:
    if (s["kind"] == "dev") != dev or os.path.exists(f"{out}/{s['id']}/scene.json"): continue
    for d, p in STASH.items(): wb.set_xy_yaw(d, *p, 0, 0)
    od = OBJ[s["cls"]]; rng = np.random.default_rng(sum(ord(c)*(i+7) for i, c in enumerate(s["id"]))); views = []; last = None
    first = True
    for l in s["looks"]:
        for r in l["dist"]:
            a = s["yaw"] + math.radians(l["bearing"]); cam = (s["x"] + r*math.cos(a), s["y"] + r*math.sin(a))
            yaw = math.atan2(s["y"]-cam[1], s["x"]-cam[0]) - math.pi/2; x, y = body_xy(cam, yaw)
            if first: robot_to(x, y, yaw, .1); wb.set_xy_yaw(od, *s["node"], s["yaw"], 0); time.sleep(.5); first = False
            p, q, e, da = robot_to(x, y, yaw)
            if e > .05 or da > math.radians(3): print(s["id"], l["bearing"], r, f"robot pushed {e:.2f} m {math.degrees(da):.0f} deg"); continue
            n = f"look{len(views)}"; ok, line = rec(f"{out}/{s['id']}/{n}"); p, q = wb.get("shadow")
            if not ok: print(line); continue
            op, oq = wb.get(od); background(od, s, f"{out}/{s['id']}/{n}", p, q)
            views.append(dict(name=n, bearing=l["bearing"], dist=r, robot_pos=p, robot_quat=q, obj_pos=op, obj_yaw=yaw_of(oq), bad=0)); last = (x, y, yaw, cam); break
    # look 6: same place, turned until the image border cuts half of the object's bearing span
    x, y, yaw, cam = last; w, d = SIZE[s["cls"]]; c, sn = math.cos(s["yaw"]), math.sin(s["yaw"])
    b = [math.remainder(math.atan2(s["y"]+sn*i*d+c*j*w-cam[1], s["x"]+c*i*d-sn*j*w-cam[0]) - math.pi/2 - yaw, 2*math.pi) for i in (-.5, .5) for j in (-.5, .5)]
    lo, hi = min(b), max(b); half = math.atan(640/F); mid = lo + .5*(hi-lo)
    yb = yaw + (mid - half if rng.random() < .5 else mid + half); bx, by = body_xy(cam, yb); p, q, e, da = robot_to(bx, by, yb)
    ok, line = rec(f"{out}/{s['id']}/bad"); p, q = wb.get("shadow"); op, oq = wb.get(od); background(od, s, f"{out}/{s['id']}/bad", p, q)
    if e > .05 or not ok: print(s["id"], "BAD LOOK PROBLEM", e, line)
    views.append(dict(name="bad", bearing=views[-1]["bearing"], dist=views[-1]["dist"], robot_pos=p, robot_quat=q, obj_pos=op, obj_yaw=yaw_of(oq), bad=1))
    if sum(1 - v["bad"] for v in views) < 4 or views[0]["bearing"] != 0: print(s["id"], "TOO FEW LOOKS", [v["bearing"] for v in views])
    json.dump(dict(id=s["id"], cls=s["cls"], kind=s["kind"], where=s["where"], views=views), open(f"{out}/{s['id']}/scene.json", "w"), indent=0)
    print(s["id"], "looks", [(v["bearing"], v["dist"]) for v in views], flush=True)
for d in STASH: wb.set_xy_yaw(d, *STASH[d], 0, 0)
