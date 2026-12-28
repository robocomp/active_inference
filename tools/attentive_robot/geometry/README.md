# Stage 1 room geometry

Turns ZED depth into the geometry JSONL read by the [evidence observer](../evidence/README.md). Clear floor means that depth hit that patch of floor directly, in this trial, at most 5 s before the posture capture. Anything else stays unknown.

| File | Role |
|---|---|
| `depth_tap.cpp`, `wire.h` | C++ reader for the private CORTEX graph and media plane, writes a record stream |
| `producer.py` | estimator, no DDS or graph access |
| `test_geometry.py` | ray-cast depth through the producer and the real observer |
| `check_recorded.py` | optional check on recorded Webots range-finder frames |

## Run

```bash
# Offline tests, from the repository root
python3 tools/attentive_robot/geometry/test_geometry.py

# Saved stream
python3 tools/attentive_robot/geometry/producer.py --trial-start-ms EPOCH_MS --out geometry.jsonl < frames.tap

# Build the tap (4 jobs: this machine can run out of memory at high -j)
cmake -S tools/attentive_robot/geometry -B tools/attentive_robot/geometry/build
make -C tools/attentive_robot/geometry/build -j4

# Live, only by the operator, in the isolated session. NEVER RUN SO FAR.
tools/attentive_robot/geometry/build/depth_tap --graph-domain N --agent-id UNIQUE_ID | tee OUT/frames.tap |
  python3 tools/attentive_robot/geometry/producer.py --zero-mono-ms MS --out OUT/geometry.jsonl
```

Give `producer.py` and `evidence/run.py follow` the same `--zero-mono-ms`. Start one producer per trial. A saved 1280×720 stream takes about 18 MB/s at the default 5 Hz, so leave out `tee` unless the frames are needed. Stop the tap with SIGTERM.

## Live inputs

| Input | Source | Used for |
|---|---|---|
| Depth, `stamp_ms`, `frame_id` | media stream `depth` advertised on node `zed` (`ImageFrame`, F32 or Z16) | floor, clear cells, support height |
| Intrinsics | `cam_depth_focalx/y` and `cam_depth_width/height` on `zed` | deprojection. Another image size is rejected |
| Robot pose | RT room←robot, interpolated at the capture stamp | room frame. The gap to the nearest pose is recorded |
| Camera mount | RT robot←`zed`, static | room frame |
| Object footprints | `object` nodes whose parent is the current room: pose, `width_m`, `depth_m`, `object_subtype` | conflicts with floor, bed and sofa outlines |
| Labels | `masks_zed`, `mask_timestamp_ms` | confirms bed or sofa, excludes people |

The graph gives no observation time for furniture. A bed or sofa can therefore support someone only when a mask with the same label falls inside its footprint **and** depth shows one dominant level surface there. Its stamp is the older of the two. Otherwise it is emitted with a null stamp and height, which blocks floor and never supports.

## Rules

- **Floor:** a trimmed plane fit to returns near room z = 0. It must agree with that datum within 0.10 m. `sigma` combines the fit residual with the tilt across the emitted cells.
- **Clear cell (5 cm):** at least 3 returns within 3 cm of the plane in one frame, and nothing else up to 2 m above it within 15 cm. Person mask points also block cells.
- **Occlusion:** a hidden cell keeps the stamp of the frame that last saw its floor. It is dropped after 5000 ms by the producer and again by the observer.
- **Holes:** rectangles cover exactly the observed cells with one stamp.
- **Time:** a repeated or older stamp or `frame_id` is ignored. So are frames from the future, before the trial or received over 5 s late.
- **Camera pose:** all evidence is dropped if the camera moves over 2 cm, or if movement plus rotation could shift a point at 5 m by more than one cell. Drift is measured from the first pose. A missing pose, or one over 500 ms from the capture, makes that snapshot abstain.
- **Furniture list:** unavailable is never treated as empty. The snapshot then abstains.

These limits are engineering choices for the pilot. The 5 s age, 0.10 m datum and 2 cm displacement come from the Stage 1 contracts.

## Assumptions

- Depth is distance along the camera's forward axis, with camera x right, y forward and z up. Radial depth would bend the floor and fail the plane fit.
- The principal point is the image centre, as in `human_concept`. On the recorded frames the floor came out about 4 mm high, consistent with a half-pixel offset. `sigma` does not include such a bias.
- Capture stamps and the host clock share one epoch.
- An object placed in the last 5 s over floor that was just seen is indistinguishable from an occluding body unless the graph lists it.
