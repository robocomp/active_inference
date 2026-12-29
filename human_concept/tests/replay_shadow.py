"""Feed the recorded Webots orientation benchmark into the native comparison engine."""
from pathlib import Path
import sys
import cv2
import numpy as np

root = Path(sys.argv[1])
data = np.load(root / "inputs.npz")
atlas = np.load(root / "features.npy")
# First depth hypothesis, transformed from forward/left/up to right/forward/up.
points = data["rays"] * data["cand"][:, :, :1]
points = points[:, :, [1, 0, 2]] * [-1, 1, 1]
points[:, 1] = (points[:, 2] + points[:, 5]) / 2
conf = data["conf"]
conf[:, 1] = np.minimum(conf[:, 2], conf[:, 5])
for n, (i, j, *_) in enumerate(data["ids"]):
    depth = cv2.imread(str(root / f"frames/{i:02}_{j:02}d.png"), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.shape != (384, 640) or depth.dtype != np.uint16:
        raise ValueError(f"Invalid depth frame {i}, {j}")
    out = sys.stdout.buffer
    out.write(np.array([i, j], np.int32).tobytes())
    out.write(points[n].astype(np.float32).tobytes(order="F"))
    out.write(conf[n].astype(np.float32).tobytes())
    out.write(atlas[n, 1:385].astype(np.float32).tobytes())
    out.write((depth * .001).astype(np.float32).tobytes())
