# SAM 3D Objects on Webots sofa frames vs the true mesh (2026-12-20, first calibration)

Setup: Webots threerooms-piso-living, SOFA_0 (Webots Sofa proto, inline mesh: 1.80 W × 1.00 D × 0.805 H, front = +x).
Robot teleported (Webots2Robocomp.setObjectPose "shadow") to 5 views: d ∈ {1.8, 2.6} m × bearing {0, ±30, -60}° from
the sofa front; views that put the robot inside the armchair/TV stand skipped, one view facing a wall dropped.
Frames: utils/frame_grab raw (PNG + float32 depth). Camera model: hfov 1.9198, 1280×720, ZED at robot (0, −0.075,
0.945 + 0.0325 body) looking along robot +y; check: measured depth − rendered mesh depth median −0.001 m.
SAM 3D: staged PyTorch (~/software/sam3d-staged), ZED depth given as the point map (no MoGe), GT mask = mesh pixels the
camera sees (depth within 8 cm), 3 seeds per view. Scripts: ~/software/sam3d-staged/{wb,capture,eval_view}.py.
Metrics in the sofa frame; extents = 1–99 % percentiles of opacity>0.5 Gaussian centres; acc = pred→GT surface,
seen/hidden = GT→pred for GT points the camera saw / did not see.

| view | w | d | H | centre x | acc p50 | seen p50 | hidden p50 / p90 | notes |
|---|---|---|---|---|---|---|---|---|
| d1.8 a+0 (3 seeds) | 1.82–1.91 | 0.98–1.16 | 0.82–0.88 | +0.09…+0.17 | 0.08 | 0.02–0.04 | 0.04–0.08 / 0.13–0.19 | robot tray hides the base |
| d1.8 a−30 | 1.81–1.84 | 0.90–0.96 | 0.88–0.94 | +0.22…+0.26 | 0.08–0.09 | 0.03 | 0.08–0.10 / 0.28–0.30 | |
| d1.8 a−60 (cut L+B) | 1.92–2.30 | 0.86–0.88 | 1.01–1.05 | +0.25…+0.27 | 0.11–0.13 | 0.08–0.11 | 0.24–0.28 / 0.36–0.38 | border-cut: worst |
| d2.6 a+30 (armchair occludes) | 1.62–1.67 | 0.84 | 0.76–0.82 | +0.12…+0.13 | 0.04 | 0.02–0.03 | 0.05 / 0.22–0.24 | |
| d2.6 a−30 | 1.68–1.73 | 0.91–0.99 | 0.79–0.86 | +0.11…+0.14 | 0.05–0.06 | 0.03 | 0.05–0.07 / 0.17–0.21 | |

Findings
- Visible surface: 2–4 cm (seen p50) on uncut views — the ZED depth is used well; but the ZED already gives that.
- Shape bias: every view puts the sofa 0.09–0.27 m toward its FRONT (seat front protrudes, back too shallow). A
  translation-only ICP of the shape onto the masked ZED points moves it only 0–7 cm ⇒ it is the SHAPE, not the pose.
- Hidden extents: p50 4–10 cm, p90 13–30 cm uncut; 24–28 / 36–38 cm on the border-cut view.
- Seed spread: w ±0.02–0.2 m, d ±0.05–0.1 m — smaller than the bias ⇒ seed spread alone would UNDERSTATE σ.
- Meta's layout post-optimisation does nothing with a supplied point map (render-compare IoU 0.000 → 0.000).
Consequence for a channel: SAM 3D as a prior on HIDDEN extents/parts with σ ≈ 0.1–0.3 m plus a per-class bias latent;
not as a measurement of visible geometry; border-cut views need the larger σ (or exclusion by the same cut model).
Open: other classes (chair, armchair, table) to see whether the front bias is sofa-specific; a cut-aware mask.

## Armchair and dining chair (12-20, same harness, 3 seeds per view)

GT (proto meshes): armchair 1.10 × 1.00 × 0.805; dining chair 0.50 × 0.534 × 0.999. `chair_open` = CHAIR_0 teleported to open
floor at (−1.6, 0.7) yaw 150° (restored afterwards to (−6.7027, 1.6688) yaw 60°); `chair` = CHAIR_2/3 area behind the dining table
(cluttered, 46–56 % of the GT surface occluded). Full per-view table: `/tmp/sam3d/summary_all.txt` (`/tmp/sam3d/summary.py`).

| object | views | rel. err w | d | H | front shift (m), mean [min, max] | hidden p50 (m) |
|---|---|---|---|---|---|---|
| sofa | 5 | +2 % | −7 % | +10 % | +0.18 [+0.12, +0.26] | 0.106 |
| armchair | 5 | −4 % | −3 % | +2 % | +0.09 [−0.01, +0.22] | 0.104 |
| chair (open floor) | 6 | +20 % | +17 % | +7 % | +0.05 [−0.03, +0.11] | 0.034 |
| chair (cluttered) | 3 | +24 % | +20 % | +9 % | −0.01 [−0.03, +0.02] | 0.028 |

Findings
- The FRONT bias is a property of the deep upholstered classes (sofa +0.18, armchair +0.09 and +0.22 on the frontal view) and
  vanishes on the open-backed chair. It is view-dependent: oblique/side views (armchair a+60) show none. A per-class bias latent is
  the right form, not a global offset.
- The chair is OVERSIZED by ~20 % in footprint (w 0.56–0.74 for 0.50; d 0.55–0.85 for 0.534), worst on the frontal close view
  (d1.2 a+0: +0.31 m depth) and the cluttered a+30 (+0.24) — thin legs/back are fattened. Its hidden error is small (3 cm p50) because
  the chair is small and mostly seen.
- Armchair size is good (≤ 15 % per view; mean −4/−3/+2 %), hidden p50 ~10 cm like the sofa.
- Seed spread stays below the bias on every class (w ±0.01–0.16).
Consequence: a per-class (bias, σ) calibration is needed before SAM 3D sizes enter as a prior; for chairs the bias is in SIZE
(+20 %), for sofa/armchair in POSITION (front shift) with size near unbiased.
