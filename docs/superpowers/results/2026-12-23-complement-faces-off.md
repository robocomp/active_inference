# Complement on/off with face terms OFF (corrected P2), 2026-12-23

Why: every recorded tape has `Model.FaceObservations = true`, so P2's "D0" never contained the complement (camera_points_off → face term only).
This rerun puts the complement really in the objective. Arms (`tools/frontdiag/run_arms.py`, probe replay 07798775):
- **N0** = `--no-face-obs` (points + footprint + complement);
- **N2** = `--no-face-obs --no-complement`.

Both arms run with `--front-diag` on S1/W/F/MPB. 152/152 jobs ran with rc 0. Scored once with P2's paired rule (`score_arms.py N0 N2`); the verbatim output is in `.score.txt`.

| Set | depth |err| N0 / N2 | camera depth @T* N0 / N2 | complement's effect (N0 vs N2) |
|---|---|---|---|
| S1 sofas | 0.6 / 0.2 cm | −0.9 / −0.0 cm | hurts H, w (+3.3 cm, 20/20), h; no 30 cm pull |
| W Webots | 8.8 / 6.5 cm | −9.9 / −5.9 cm | hurts H, w (+5.2 cm), h (+2.0 cm) |
| F fridges | 30.7 / 30.8 cm | +32.1 / +29.5 cm | neutral-to-hurts; fridge depth is bad in BOTH |
| MPB backrest-less | 24.4 / 3.4 cm | −45.2 / −1.1 cm | catastrophic: yaw flips 180° in 20/20, H +25.7 cm |

Readings:
1. With the complement really in the objective, it never helps on any set or DOF that matters, and it is catastrophic on masks with a missing part.
2. The sofa's 30 cm shallow pull (P2's D0) belongs to the FACE-TERM path; the legacy point path puts the camera depth within 1 cm on S1.
3. The fridge's good depth in P2's D0 (−0.1 cm) also belongs to the face term. The legacy point path, with or without the complement, leaves the fridge about 30 cm deep.
4. So no current camera configuration is right on both classes: faces give a good fridge and a bad sofa, while points without the complement give a good sofa and a bad fridge.
