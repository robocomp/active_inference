"""True and YOLOE masks for every recorded look. usage: masks.py REC_DIR [SCENE_PREFIX...]   Writes mask_true.png, mask_yoloe.png, masks.json"""
import sys, json, math, glob, os, ast, numpy as np, cv2, onnxruntime as ort
W, H = 1280, 720; F = 640/math.tan(1.9198/2); CX, CY = (W-1)/2, (H-1)/2
GT = "/home/pbustos/replay_tapes/box_detectors/gt"
MODEL = "/home/pbustos/robocomp/components/active_inference/retina/models/yolo26/yoloe-26x-seg-household-v5.onnx"
MATCH = dict(sofa=("sofa", "armchair"), armchair=("sofa", "armchair"), chair=("chair",))
def quat_R(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def camera(v):
    R = quat_R(v["robot_quat"]); return np.array(v["robot_pos"]) + R @ [0, -0.075, 0.945 + 0.0325], np.stack([R @ [1, 0, 0], -(R @ [0, 0, 1]), R @ [0, 1, 0]], 1)
def render(V, T, C, R):
    """Exact z-buffer: 1/z is linear in the image over a triangle. Triangles crossing the near plane are clipped."""
    P = (V - C) @ R; z = np.full((H, W), np.inf, np.float32); near = .05
    for t in T:
        p = P[t]; b = p[:, 2] > near
        if not b.any(): continue
        poly = []
        for i in range(3):
            a, c = p[i], p[(i+1) % 3]
            if a[2] > near: poly.append(a)
            if (a[2] > near) != (c[2] > near): poly.append(a + (c-a)*(near-a[2])/(c[2]-a[2]))
        for k in range(1, len(poly)-1):
            q = np.array([poly[0], poly[k], poly[k+1]]); u = CX + F*q[:, 0]/q[:, 2]; v = CY + F*q[:, 1]/q[:, 2]
            x0, x1 = max(0, math.ceil(u.min())), min(W-1, math.floor(u.max())); y0, y1 = max(0, math.ceil(v.min())), min(H-1, math.floor(v.max()))
            if x0 > x1 or y0 > y1: continue
            d = (u[1]-u[0])*(v[2]-v[0]) - (v[1]-v[0])*(u[2]-u[0])
            if abs(d) < 1e-9: continue
            X, Y = np.meshgrid(np.arange(x0, x1+1), np.arange(y0, y1+1))
            s = ((X-u[0])*(v[2]-v[0]) - (Y-v[0])*(u[2]-u[0]))/d; r = ((u[1]-u[0])*(Y-v[0]) - (v[1]-v[0])*(X-u[0]))/d
            iz = 1/q[0, 2] + s*(1/q[1, 2] - 1/q[0, 2]) + r*(1/q[2, 2] - 1/q[0, 2]); zz = np.where((s >= 0) & (r >= 0) & (s+r <= 1), 1/iz, np.inf)
            z[y0:y1+1, x0:x1+1] = np.minimum(z[y0:y1+1, x0:x1+1], zz)
    return z
so = ort.SessionOptions(); so.intra_op_num_threads = 4; sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
NAMES = ast.literal_eval(sess.get_modelmeta().custom_metadata_map["names"])
def yoloe(bgr):
    """retina yolo_seg_detector.cpp (end-to-end head) + YoloProcessor's label step and chair erosion (2 iterations, 3x3)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); sc = 640/W; nh = round(H*sc); pt = (640-nh)//2
    lb = np.full((640, 640, 3), 114, np.uint8); lb[pt:pt+nh] = cv2.resize(rgb, (640, nh), interpolation=cv2.INTER_LINEAR)
    det, proto = sess.run(None, {"images": (lb.astype(np.float32)/255).transpose(2, 0, 1)[None]}); out = []
    for r in det[0]:
        if r[4] < .25: continue
        x = np.clip([r[0]/sc, r[2]/sc], 0, W-1); y = np.clip([(r[1]-pt)/sc, (r[3]-pt)/sc], 0, H-1)
        if x[1] <= x[0] or y[1] <= y[0]: continue
        m = 1/(1+np.exp(-np.tensordot(r[6:38], proto[0], 1))); m = cv2.resize(cv2.resize(m, (640, 640))[pt:pt+nh], (W, H))
        x0, y0 = int(x[0]), int(y[0]); x1, y1 = x0 + int(x[1]-x[0]), y0 + int(y[1]-y[0])
        b = np.zeros((H, W), np.uint8); b[y0:y1, x0:x1] = m[y0:y1, x0:x1] > .5; l = NAMES[int(r[5])].lower()
        if l == "chair": b = cv2.erode(b, None, iterations=2)
        out.append((l, float(r[4]), b))
    return out
def boundary_px(a, b):
    """signed distance of b's outline to a's outline, px, outward positive, away from the image border: mean, sd"""
    d = np.where(a > 0, -cv2.distanceTransform(a, cv2.DIST_L2, 5), cv2.distanceTransform(1-a, cv2.DIST_L2, 5)); e = b - cv2.erode(b, None); e[:4] = 0; e[-4:] = 0; e[:, :4] = 0; e[:, -4:] = 0
    v = d[e > 0]; return (float(v.mean()), float(v.std())) if len(v) else (0., 0.)
if __name__ == "__main__":
    mesh = {}
    for n in ("sofa", "armchair", "chair"): m = np.load(f"{GT}/{n}_mesh.npz"); mesh[n] = (m["V"], m["F"])
    for d in sorted(glob.glob(f"{sys.argv[1]}/*/scene.json")):
        s = json.load(open(d)); d = os.path.dirname(d)
        if len(sys.argv) > 2 and not s["id"].startswith(tuple(sys.argv[2:])): continue
        res = []
        for v in s["views"]:
            L = f"{d}/{v['name']}"; C, R = camera(v); c, sn = math.cos(v["obj_yaw"]), math.sin(v["obj_yaw"]); V, T = mesh[s["cls"]]
            z = render(V @ np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]]).T + v["obj_pos"], T, C, R)
            dep = cv2.imread(f"{L}/depth.tiff", -1); on = np.isfinite(z) & (dep > 0); bg = cv2.imread(f"{L}/depth_bg.tiff", -1)
            true = ((dep > 0) & ((bg == 0) | (bg - dep > .005))).astype(np.uint8)          # what the object's removal uncovers
            n, lab = cv2.connectedComponents(true)                                          # far-range depth flicker also "changes": keep only
            keep = np.unique(lab[(on > 0) & (true > 0)]); true = np.isin(lab, keep[keep > 0]).astype(np.uint8)   # parts touching the object's render
            mesh_px = (on & (abs(dep-z) < .08)).astype(np.uint8)
            D = yoloe(cv2.imread(f"{L}/rgb.png")); best = None
            for l, p, m in D:
                if l not in MATCH[s["cls"]]: continue
                i = int((m & true).sum())
                if i and (best is None or i/((m | true).sum()) > best[0]): best = (i/int((m | true).sum()), l, p, m)
            cv2.imwrite(f"{L}/mask_true.png", true*255); cv2.imwrite(f"{L}/mask_yoloe.png", (best[3] if best else np.zeros_like(true))*255)
            q = dict(name=v["name"], depth_err_m=float(np.median((dep-z)[on & (true > 0)])) if true.any() else None, px=int(true.sum()), outside_mesh=float((true & ~cv2.dilate(on.astype(np.uint8), None, iterations=2) & 1).sum()/max(1, true.sum())), mesh_mask_share=float(mesh_px.sum()/max(1, true.sum())), found=bool(best))
            if best: bm, bs = boundary_px(true, best[3]); q.update(iou=best[0], label=best[1], conf=best[2], edge_mean_px=bm, edge_sd_px=bs)
            res.append(q)
            print(s["id"], v["name"], {k: (round(x, 3) if isinstance(x, float) else x) for k, x in q.items() if k != "name"}, flush=True)
        json.dump(res, open(f"{d}/masks.json", "w"), indent=0)
