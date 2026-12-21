"""CuTR RGB-D on the recorded views (comparison only). usage: run_cutr_test.py dev|score OUT.json"""
import sys, types, time, json, math
import numpy as np, torch, cv2
from common import *
sys.path.insert(0, f"{MODELS}/cutr")
from cubifyanything.cubify_transformer import make_cubify_transformer
from cubifyanything.measurement import ImageMeasurementInfo, DepthMeasurementInfo
from cubifyanything.sensor import SensorArrayInfo, PosedSensorInfo
from cubifyanything.preprocessor import Augmentor, Preprocessor

ck = torch.load(f"{MODELS}/cutr/ckpts/cutr_rgbd.pth", map_location="cpu", weights_only=True)["model"]
net = make_cubify_transformer(dimension=ck["backbone.0.patch_embed.proj.weight"].shape[0], depth_model=True).eval()
net.load_state_dict(ck); net = net.cuda(); aug, pre = Augmentor(("wide/image", "wide/depth")), Preprocessor()

def infer(v):
    """v: a 960x720 window. The camera is level, so its gravity alignment is the identity."""
    k = 1024/960; f, cx, cy = F*k, (v.cx + .5)*k - .5, (v.cy + .5)*k - .5
    K = torch.tensor([[f, 0, cx], [0, f, cy], [0, 0, 1.]]); Kd = torch.tensor([[f/4, 0, (cx+.5)/4-.5], [0, f/4, (cy+.5)/4-.5], [0, 0, 1.]])
    s = PosedSensorInfo(); s.RT = torch.eye(4)[None]; s.T_gravity = torch.eye(3)[None]
    s.image = ImageMeasurementInfo(size=(1024, 768), K=K[None]); s.depth = DepthMeasurementInfo(size=(256, 192), K=Kd[None])
    a = SensorArrayInfo(); a.wide = s
    img = torch.from_numpy(cv2.resize(v.rgb, (1024, 768), interpolation=cv2.INTER_LINEAR)).permute(2, 0, 1)
    dep = torch.from_numpy(cv2.resize(v.depth, (256, 192), interpolation=cv2.INTER_NEAREST).copy())
    x = aug.package(dict(sensor_info=a, wide=dict(image=img[None], depth=dep[None]), meta={}))
    x = {n: {m: t.to(torch.device("cuda")) for m, t in q.items()} for n, q in x.items()}
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad(): p = net(pre.preprocess([x]))[0]
    torch.cuda.synchronize(); ms = 1e3*(time.perf_counter() - t0)
    b = p.pred_boxes_3d; sc = p.scores.cpu().numpy(); D = b.dims.cpu().numpy(); C = b.gravity_center.cpu().numpy(); Q = b.corners.cpu().numpy()
    g = v.box2d(); best = None
    for i in np.nonzero(sc >= .25)[0]:
        q = Q[i]
        if (q[:, 2] < .05).any(): continue
        u, w = v.cx + F*q[:, 0]/q[:, 2], v.cy + F*q[:, 1]/q[:, 2]
        e = [max(u.min(), 0), min(u.max(), 959), max(w.min(), 0), min(w.max(), 719)]
        I = max(0, min(e[1], g[1]) - max(e[0], g[0]))*max(0, min(e[3], g[3]) - max(e[2], g[2]))
        iou = I/((e[1]-e[0])*(e[3]-e[2]) + (g[1]-g[0])*(g[3]-g[2]) - I)
        if best is None or iou > best[0]: best = (iou, i)
    n = int((sc >= .25).sum())
    if best is None or best[0] < .5: return dict(view=v.key, cls=v.cls, miss=1, n=n, iou=0. if best is None else float(best[0]), ms=ms)
    iou, i = best; q = Q[i] @ v.R.T + v.C; c = C[i] @ v.R.T + v.C
    # box axes from its corners: the three edge directions, whatever the corner order
    e = sorted({tuple(np.round(q[j] - q[0], 4)) for j in range(1, 8)}, key=np.linalg.norm)
    ax = [np.array(e[0])]
    for t in e[1:]:
        if len(ax) < 3 and all(abs(np.dot(t, a)) < 1e-2*np.linalg.norm(t)*np.linalg.norm(a) + 1e-4 for a in ax): ax.append(np.array(t))
    up = int(np.argmax([abs(a[2])/np.linalg.norm(a) for a in ax])); hor = [a for j, a in enumerate(ax) if j != up]
    r = match(v, c[0], c[1], c[2], np.linalg.norm(hor[0]), np.linalg.norm(hor[1]), np.linalg.norm(ax[up]), math.atan2(hor[0][1], hor[0][0]))
    return dict(r, miss=0, n=n, iou=float(iou), score=float(sc[i]), ms=ms, up=float(abs(ax[up][2])/np.linalg.norm(ax[up])))

dev = sys.argv[1] == "dev"; rows = []
for v in views():
    if ((v.folder, v.name) == DEV) != dev: continue
    x0, x1 = v.box2d()[:2]; a = int(np.clip(round((x0+x1)/2 - 480), 0, W - 960)); c = v.window(a, a + 960)
    infer(c); rows.append(dict(cond="cutr", **infer(c)))
json.dump(dict(rows=rows, gpu_mb=torch.cuda.max_memory_allocated()/2**20), open(sys.argv[2], "w"), indent=0, default=float)
if dev: print(rows)
print(len(rows), "rows, GPU MB", torch.cuda.max_memory_allocated()/2**20)
