# Orientation-aware human pose in Retina

In `retina/etc/config.toml`, set `[HumanPose]` → `orientation_hz = 10` and restart Retina.
Set it to 0 for the upright-only detector. Older configs default to 0.
The existing HumanPose enable flag and decimation still apply. The frequency is an
upper target on capture timestamps, subject to input rate and inference time.

A persistent worker runs a second ONNX session on a quarter-turn image while the
primary detector runs on the original. It alternates directions on misses and
keeps a direction that recovers a horizontal box. Only one job may be outstanding.
Retina waits up to 8 ms after primary inference. It discards late results so
keypoints always use depth from their own capture. Boxes and joints are rotated
back into camera coordinates before duplicate suppression and association.

Track IDs are local to the detector. Bounded image velocity predicts overlap for
matching only. Tracks expire after 400 ms or two applicable misses. A horizontal
track can survive an upright-only frame or overlap with a standing person.
The viewer may hold a pose across misses. A processed frame with no detections
publishes an empty observation. Downstream posture and identity shadow settings
are independent. No new posture is automatically promoted.

### Contradicted upright skeletons

The rotated pass covers only some captures. In between, the upright detector can
return a weak, wrong skeleton for a person lying on their side. Both used to be
published on one track, so the person appeared to jump.

`reject_contradicted` in `[HumanPose]` is on by default. When both passes see one
horizontal body in the same capture, with nearly equal boxes, and the stronger
rotated skeleton places a shoulder or hip elsewhere, that upright reading is
withheld while it keeps repeating. Nothing is published for the capture. A stored
pose is compared and never replayed. The rule ends when the box moves, the joints
agree, another lying person touches the box, or 400 ms pass without a new
contradiction. The person keeps their track ID. The box, joint and time limits
are the ones already used for split fragments. Set the key to `false` for the
earlier behaviour. See the
[side-lying repeat](../docs/experiments/attentive-robot/results/2026-12-29-side-lying-repeat.md).

## Regression check

From the repository root with the local ONNX Runtime installation, run

```bash
g++ -std=c++23 -Iretina/src -I/usr/local/onnxruntime/include \
  retina/tests/test_pose_tracks.cpp $(pkg-config --cflags --libs opencv4) \
  -L/usr/local/onnxruntime/lib -Wl,-rpath,/usr/local/onnxruntime/lib \
  -lonnxruntime -o /tmp/test_pose_tracks
/tmp/test_pose_tracks
```

This covers both inverse transforms, duplicate removal, ID continuity, misses,
expiry and absence of extrapolated measurements.

## Webots live comparison, 2026-12-28

The Webots supervisor fed live 640 × 384 RGB and metric depth at a nominal
40 Hz through DDS to the native Retina, human_concept and lthm_agent binaries.
The test used a fixed camera, a private graph with robot transforms, CUDA
without TensorRT, and isolated SQLite databases. The supervisor placed rigid
avatars in a test world. This exercises the live perception chain but does
not test walking, autonomous missions or the furnished apartment.

Both modes started with 240 empty warm-up frames. Each then saw nine
120-frame scenes in order. The table counts human_concept readings labeled
`lying` by capture timestamp. A scene counts as detected if at least one
reading qualifies. Repeated readings are correlated. The two runs sample
different frames, so these counts cannot establish frame-level recall.

| Scene | Upright only | Rotation at 10 Hz |
|---|---:|---:|
| Standing | 0 | 0 |
| Face down | 0 | 10 |
| Face up | 0 | 14 |
| On side | 0 | 8 |
| Empty | 0 | 0 |
| Face down + standing | 0 | 15 |
| Face up + standing | 0 | 11 |
| On side + standing | 0 | 0 |
| Empty | 0 | 0 |

Rotation recovered 5 of 6 floor scenes. The side-lying avatar beside a standing
person was missed in the paired run and yielded just one reading in an earlier
run. The shadow rules proposed supine 10 times and never proposed prone.
General lying detection is useful here. Specific orientation remains unresolved.

The control had 213 sampled WM updates after warm-up versus 383 with rotation.
Maximum gaps reached 3.05 s and 1.18 s respectively. The control had only three
updates in the initial standing scene and missed it. Both saw the standing companion.
Recorded pose-stage p95 including warm-up was 9.4 ms and 13.0 ms respectively.

With rotation, all 163 recorded readings agreed on the current and shadow
labels. LTHM matched 100 valid shadow fits with depth and zero DINO descriptors.
One update contained three skeletons for two avatars, and a single standing
avatar received four track IDs. Treat identity and encounter continuity as
unverified. Keep identity in shadow mode.
