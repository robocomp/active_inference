"""Day 4: draw a sample of the mask's pixels as the points the chair agent fits.

Reads figures/d4_chair_overlay.png (the retina's chair mask in orange, the belief box in blue), recovers the mask
region from the image (pink seat and back, wooden legs, orange outline; blue lines bridged), and draws every
STEP-th pixel inside it as a dot: each of these pixels, with its depth from the ZED, is one 3-D point.
No depths are invented: the dots are drawn in one colour.
Writes figures/d4_chair_overlay_pts.png (cropped to the chair).
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
img = Image.open(HERE / "d4_chair_overlay.png").convert("RGB")
a = np.asarray(img).astype(int)
R, G, B = a[..., 0], a[..., 1], a[..., 2]
box = np.zeros(R.shape, bool)
box[505:980, 1135:1500] = True                       # the chair's neighbourhood
pink = (R > 180) & (G < 170) & (B > 110) & (B < 200) & (R - G > 60)
wood_or_orange = (R > 150) & (G > 90) & (G < 200) & (B < 110) & (R - B > 90)
blue = (B > 180) & (R < 120)
m = box & (pink | wood_or_orange)
m = ndi.binary_closing(m | (box & blue & ndi.binary_dilation(m, iterations=6)), iterations=4)
m = ndi.binary_fill_holes(m)
m &= ~(box & blue & ~ndi.binary_erosion(m, iterations=3))   # keep blue only where it crosses the inside
m = ndi.binary_opening(m, iterations=2)
lab, n = ndi.label(m)
sizes = ndi.sum(m, lab, range(1, n + 1))
m = lab == (1 + int(np.argmax(sizes)))
inner = ndi.binary_erosion(m, iterations=5)           # stay off the outline
STEP = 16
ys, xs = np.mgrid[0:m.shape[0]:STEP, 0:m.shape[1]:STEP]
keep = inner[ys, xs]
out = img.copy()
d = ImageDraw.Draw(out)
for x, y in zip(xs[keep], ys[keep]):
    d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(25, 25, 25), outline=(255, 255, 255))
print("points drawn:", int(keep.sum()), " mask pixels:", int(m.sum()))
out.crop((960, 440, 1880, 1080)).save(HERE / "d4_chair_overlay_pts.png")   # the chair, close up
