# Code History: `retina/src/specificworker.cpp`

Historical comments removed from `retina/src/specificworker.cpp`, preserved verbatim under their enclosing function or member.

### `SpecificWorker::initialize`

```cpp
// Poll granularity for the pull loop, NOT a rate limit — a cycle that finds a frame runs at its
// own cost and never sleeps. At 15 ms this WAS the limiter once SAM2 came off: 25.3 ms of work
// against a 25 ms camera still gave a 49 ms loop, because a near-miss cost a full 15 ms sleep.
```

```cpp
// Selective pass over the panorama. The 360 seg is this component's single largest GPU
// block (32 ms measured, 52% of the ricoh worker) and most of what it re-describes each
// frame has not changed. Round-robin keeps every direction on a guaranteed revisit period.
```

```cpp
// ── ADE20K on the SAME scheduled strip (Ricoh.semantic_enabled) ───────────────────────────
// ★THIS IS WHAT GIVES cabinet_concept AND hood_concept A PERIPHERAL CHANNEL AT ALL. Their labels
// come from YOLO-sem (class_id = 1000 + ade_id), and the ricoh's YOLO-seg accepted_labels holds
// neither "cabinet" nor "hood" — so gather() could never match a slice for them and their ricoh
// code, shared or not, was unable to fire once. Affordable because the round-robin freed ~20 ms:
// seg went 32.0 -> 12.2 ms measured, leaving ~38 of the 50 ms budget.
// Order matters: seg ADVANCES the shared strip window, this READS it, BearingStage runs last and
// turns every mask — YOLO-seg's and the semantic ones alike — into an azimuth.
```

```cpp
// Perception-rate regulator: floor = the user-configured pose decimation, ceiling =
```

```cpp
// Decoupled render timer: only worth running when the 3D viewer exists. 50 ms (20 Hz) matches the
// viewer's repaint throttle, giving a stable 20 Hz refresh without re-running perception faster.
// Created stopped; started in Operating (so graph reads happen only after the join completes).
// Was gated on the 3-D GL widget existing; that widget now lives in the `viewer3d` agent, but this
// timer also drives the ricoh popup, the ZED window and the publish-hold watchdog — so it is
// unconditional. Gating it on a widget that moved out would have silently stopped all three.
```

```cpp
// ── WHAT THIS AGENT IS ACTUALLY RUNNING ────────────────────────────────────────────────────
//
// ★PUBLISHED AT THE END OF initialize(), NOT WHERE THE CONFIG IS PARSED. This agent's own keys
// are settled much earlier, but the SHARED presence unit reads its sixteen [Presence.*]/[Owns.*]
// keys when the coordinator is configured, further down this same function. Publishing before
// that armed the unread sweep on a registry those sixteen had not reached yet, and named every
// one of them "in the file, read by nothing" - confident false positives from the one check whose
// whole value is that it does not cry wolf. The rule is general: publish when the LAST reader has
// run, which is the end of startup, not the end of parsing.
//
// Prints only the DELTAS - values differing from the code default, plus every A/B arm even at its
// default - and writes the full table to etc/config_effective.csv, this run's own record of which
// arm it was. Config is read once at startup, so a file's mtime never says which run used it.
//
// declare_complete() CLAIMS that every config key this agent reads goes through a Reader, and it
// ARMS the unread sweep; check_registry_complete.sh retina is the grep that keeps the claim
// honest. Re-run it whenever a config read is added.
```

### `SpecificWorker::on_render_tick`

```cpp
// FIX 2026-09-07: ricoh_scene_.room_T_ricoh was resolved by process_scene_frame()
// at frame_ts_ms=0 ("latest" — see its comment), decoupled from when THIS
// panorama (rres->frame.stamp) was actually captured. That mismatch is exactly
// the offset reported between the projected model/lidar wireframe and the
// panorama during motion. Recompute at the panorama's own capture stamp instead
// (same forward pose-extrapolation the ZED masks path already gets); fall back
// to the cached "latest" pose only if that resolution fails.
```

```cpp
// TEST 2026-09-07: quantify (a) whether the at-stamp resolution is actually firing
// or silently falling back to the stale "latest" pose, (b) how far apart the two
// poses are (the fix's actual effect size), and (c) the pipeline latency between
// the panorama's OWN capture stamp and wall-clock "now" -- if THAT is large, the
// remaining offset may be decode/DDS lag baked into ricoh_omni_dds's stamp_ms
// itself, which no pose-interpolation fix downstream can correct.
```

```cpp
// Monocular-depth ramp UNDER the seg silhouettes: it is a dense full-band layer, so
// drawing it last would bury the detections. Per-strip normalised with the seam
// lines drawn — see depth_processor.h for why it must not be read across a seam.
// ★The RoomΔ overlay below is NOT part of this block. The room envelope is a purely
// geometric prediction — it needs the polygon and the ricoh pose, and nothing from
// the monocular model — so nesting it under the Depth toggle (as it was) made the
// button silently inert whenever Depth was OFF or the LiDAR anchor was missing,
// while the ZED window's identical button kept working. Only mode 2 (DIFF) has a
// real dependency on the model, and it states it for itself.
```

```cpp
// ★Offset INTERPOLATED across azimuth, not applied per-view as a step.
// b is fitted per view but the ROOM is continuous, so a piecewise
// constant correction puts a discontinuity at every seam whose size is
// exactly |b_i − b_{i+1}| — measured ~0.10 log ≈ a 10% depth step, which
// is what survives after the big per-view jumps are removed. Treating
// each b as SAMPLED AT ITS VIEW CENTRE and lerping circularly between
// neighbours makes the field continuous by construction while still
// reproducing the fitted value at each centre. This is display
// smoothing over a quantity that is genuinely per-image, so it belongs
// here at compose time and NOT in anything that feeds a belief.
```

```cpp
// CameraAPI carries the node's projection model AND its azimuth
// sign/offset, so ray_from_pixel() is correct for whichever model the
// ricoh declares, and it declares EQUIRECTANGULAR (shadow.json:520,
// p3bot.json:1320), so that is the map used here. ⚠ The SIMULATOR does not
// agree: webots-p3bot/protos/P3Bot.proto and webots-shadow/protos/
// Shadow.proto render the 360 cameras with projection "cylindrical", whose
// rows go as tan(elevation) instead of the angle. Azimuth is identical, so
// the corner channel works either way and nobody noticed; elevation is not.
// On the real Theta it is equirectangular — a cylindrical fit was tried and
// did not work — so the mismatch is simulation-only, and anything that
// depends on ELEVATION must settle it before trusting a bench result.
// (This comment previously asserted the node declares cylindrical: it does
// not. Corrected 2026-09-03.)
```

```cpp
// Hover readout = WHATEVER IS ON SCREEN, in metres, or nothing. The room envelope
// is metric by construction; the monocular field is metric only once anchored
// (uncorrected it is a per-view relative scale, and printing "3.4 m" off it would
// be inventing a measurement). ★Must be reached on EVERY path, including the ones
// that draw no depth at all — it is what CLEARS the readout. Left unreached (as it
// was, being nested under the Depth toggle) the viewer kept its last cloned field
// and went on reporting frozen metres with Depth OFF.
// ★The MODEL side is offered only when ANCHORED. Handing over an uncorrected
// field would print a per-view relative number next to a genuine metre reading
// and invite subtracting one from the other — the Δ line would then be pure
// fiction. Unanchored, the hover shows the room alone and says nothing about
// the model, which is exactly what is known.
```

```cpp
// ★ONE compose over everything, at ONE strength. Splitting this into a dimmed
// "echo" pass and a solid "fresh" pass is what made the first version still
// flicker: each box then pulsed bright→dim→dim→bright at the strip period. A
// detection now looks the same for its whole life and simply disappears when it
// goes unrefreshed for a full revolution.
// pano is BGR; SegStage::compose is base-order-preserving and the popup viewer
// converts BGR→RGB on display, so keep everything BGR. (The old BGR2RGB pre-swap
// here double-converted once the producer began tagging its true RGB order.)
```

### `SpecificWorker::compute`

```cpp
// Cache the scene the Ricoh-360 overlays need (they render in on_render_tick, a different timer).
// Only when a toggle is on, to avoid per-frame copies otherwise. Same thread → no lock.
// ★RoomΔ is a THIRD consumer of this cache, not just Models/Lidar: it ray-casts poly_x/poly_y/
// room_height through room_T_ricoh. Leaving it out of this condition left `valid` false whenever
// Models and Lidar were both off, so RoomΔ silently fell through to the plain depth ramp — the
// same class of bug as nesting it under the Depth toggle. Every field it reads is gathered here.
```

```cpp
// ★Log the 360 side too. The first run of detect_drops.csv came back with `source` = zed
// on all 34 832 semantic rows, because the only call sat on the ZED drain path — leaving
// the ONE camera whose drop behaviour we already know is defective (the min_area-over-the-
// full-canvas bug that was deleting the hood) unlogged. Placed on the PUBLISH path, not in
// the viewer block, so it records every frame rather than only while a popup is open.
```

```cpp
// (The homeostatic rate regulator lived here and was REMOVED — see specificworker.h for why.
//  Its one sound output, the source cadence, is now StreamRateMonitor::feed_hz(name).)
```

### `SpecificWorker::process_scene_frame`

```cpp
// ── ONE QUERY: INTERPOLATE IN THE RING, EXTRAPOLATE PAST ITS EDGE (2026-09-09) ──────
// TimeQuery::Extrapolated walks the pose along the twist room_concept publishes in the
// same ring slot, replacing the rc::media::extrapolate_room_T_robot call that used to
// follow this — one of FOUR copies of that SE(2) step in this fleet, three of which had
// to have the same axis-assignment bug fixed on 2026-09-04.
// ★NO-OP WHEN THE ROBOT IS STATIC (twist ~ 0 => zero correction). The ~90 ms clamp only
// shifts the cloud when MOVING, worst under rotation.
// ★The 0.25 s horizon the old call carried is enforced here: cortex reports how far it
// walked and refuses to invent a cap, so past it we take the interpolated pose rather
// than predict across a stalled producer.
```

### `SpecificWorker::log_ricoh_depth_lidar_correlation`

```cpp
// ★t must come along now. It used to be irrelevant (base() ignored it), but once enrichment
// gives ct*t^2 support the anchor's b = mean(log_range) − mean(base) is WRONG unless base()
// sees the same t the map was fitted with. Same expression as the recorded sample below.
```

```cpp
// STRIDE the recorded samples. A frame yields ~20k LiDAR hits and they are heavily redundant
// (neighbouring returns on one surface say the same thing), so keeping all of them cost 635 MB
// for 406 frames without adding information the fit can use. The correlation above still uses
// every hit — only what is WRITTEN is thinned.
```

### `SpecificWorker::rebuild_depth_fit_map`

```cpp
// ★Do NOT dedup a set built by the information selector. Pose novelty was the ADMISSION rule back
// when frames were taken on distance; with info_select on, every stored frame already earned its
// place by sharpening the parameters, and a second pass keyed on distance actively undoes that —
// measured 2026-08-06: it discarded 7 of 11 information-selected frames, 64% of the set, because
// the robot had not moved 10 cm between two genuinely informative views. Two admission criteria
// that disagree is one too many; the information one is strictly better informed.
```

```cpp
// ★Report BOTH residuals. `resid_rms` is the pooled fit (b constant per view) and is the
// PESSIMISTIC number — it charges the map for per-frame scale drift that the runtime's LiDAR
// anchor cancels. `resid_anchored` is what the system actually delivers. Showing only the first
// made the map look like it had not improved when the fix had already landed.
```
