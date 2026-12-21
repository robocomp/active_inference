# Task 4 report — accumulate_lidar_faces through the override hook, Model.LidarFaceObservations

## Status
DONE_WITH_CONCERNS: implemented; 6/7 test cases pass; `lshape_backrest_does_not_pin_depth` FAILS by 13 nats (reported, model and bound untouched per ruling).

## Implementation
- `countable_belief.h`: param `lidar_face_observations` (default false); public `lidar_faces_apply`, `lidar_q`, `accumulate_lidar_faces`, `last_lidar_face_diag()`. `FaceDiagOut` gained `top_share`, `q_sum`, `seq` (appended, defaulted). Mutable once-flag for the no-SensorModel log.
- `countable_belief.cpp`:
  - `lidar_q`: beam.q, else max(0,(m-eps)/(1-2eps)) for eps in (0,.5), else empty.
  - `lidar_faces_apply`: flag, beam non-empty, q_sum>0, `lidar_sensor.ok()`, labels present (allocation-free, it is the engine's readiness probe). Flag on + sensor not ok logs once to stderr: "LiDAR faces requested but no SensorModel on the frame: the beam term is used".
  - `accumulate_lidar_faces`: points=endpoints, weights=q, cam=beam.origin, q=clutter_frac/4, sigma_s2=model_sigma_m^2, sigma_yaw/sigma_H from covariance() as accumulate_faces. `measured` = ranger overload of visible_part with `labeller_camera(f,in)` (all-zero when complement absent/not ok), stores top_share at the iterate. `noise(k,at)`: rho=|at-o|, sig_lat=rho*sqrt(s_k*gap(el)^2+(1-s_k)*az^2)/sqrt12 (gap via detail::local_gap on detail::sorted_rings), sig_rng=hypot(floor,k_rel*rho).
  - override (l. ~1500): first-crossing hook unchanged, else if `lidar_faces_apply` accumulate into Id/bd (local zeros if null) and E, return true; else false. No tempering (engine's FX2 wraps it).
- Config `Model.LidarFaceObservations` (countable_config.h/.cpp, countable_belief_params.h), dump field (countable_replay.h), replay: `--lidar-face-obs`, `--lidar-face-diag FILE` (t,upd,k,e,r,m,sigma,top_share,sum_q,n_rays; 4 rows per update that used the face term), missing-allowed list.
- Test `countable_concept/tests/lidar_face_test.cpp` + CMake target (existence_tape_test's block).

## Numerical guard (no thresholds)
noise never returns sig_lat = 0 for a point off the sensor: rho>0, az_step>0 (sensor.ok()), and the mix s*gap^2+(1-s)*az^2 > 0 unless s_k = 1 AND two duplicate rings (gap 0). No floor added; that duplicate-ring case is the only way to 0 (ok() only requires >= 2 ring entries). Say if you want ok() to demand strictly distinct rings.

## TDD
RED was NOT run as a separate step: the implementation was written before the test file (honest deviation); the test could not have compiled without it. GREEN:
`make -C build -j8 lidar_face_test; LANG=es_ES.UTF-8 ./build/lidar_face_test` -> 6 of 7 cases pass:
flag_off_beam_unchanged, zero_q_no_term, no_sensor_falls_back, q_reconstructed_from_m, no_labeller_all_censored (E(h=0.9)=0.6383 >= E(h=1.3)=0.6382-1e-9), energy_only_equals_full (bit-equal) PASS. lshape FAILS.

## lshape numbers (truth: seat H .45 over y 0..0.92, back H .81 at y .67..0.92, w 1.8; 1769 rays, sum q 1592; ranger rings -20..+6 deg step 2, az .2 deg, floor .01, k_rel .005; complement camera at (0,-3,1.2); box H .81, front y=0)
E_face(0.92)=14.345, E_face(1.06)=1.138 -> assertion E(0.92) <= E(1.06)+0.5 fails by 12.7 nats. E_beam(0.92)=11095.33, E_beam(1.06)=11086.58 (info only).
Faces (k: +x -x +y -y; e relative to centre, half, r, m, sigma, top_share):
- h=0.92: k0/k1 e .891 half .900 r +.339 m .909 sig .0265 ts .581; k2 (+y, rear) e +.6007 half .460 r -5.128 m .877 sig .0274 ts .678; k3 (-y) e .4297 half .460 r +1.440 m .910 sig .0210 ts .567
- h=1.06: k0/k1 same (r +.340); k2 e .5291 half .530 r +.032 m .883 sig .0272 ts .656; k3 e .4997 half .530 r +1.441 m .911 sig .0210 ts .564
Reading: the rear plane estimate is at y ~ 1.06 in both (0.14 past the farthest hit y=0.919) and m~0.88 (the top is "seen" since the LiDAR z 1.075 > H; FaceResolved is off). So the face term treats the rear as MEASURED at 1.06 and the 0.92 box sits at r=-5.1. Cause is in the shared estimator (sparse tail along the axis -> EDGE branch extrapolates u*sigma ~ 5 sigma) plus the renderer saying the top reaches the rear, not in the hook wiring. Not changed.

## Full ctest
`/usr/bin/ctest --test-dir countable_concept/tests/build -j16`: only the 5 known failures + lidar_face_test (lshape). Agent `countable_concept/build` builds; `replay` target built.

## Smoke run
sofa_25_1797777913_0001.bin, --face-obs with and without --lidar-face-obs: stdout CSV byte-identical (cmp), stderr gains exactly the one-line note "LiDAR faces requested but no SensorModel on the frame: the beam term is used". `--lidar-face-diag` file has header only (no frame went through the face term). The dump has a single update.

## Self-review / concerns
1. lshape fails (above); needs an owner/controller decision (resolved flag? edge extrapolation? the test's expectation).
2. lidar_faces_apply logs from a const method via a mutable flag (once per belief instance, not per process).
3. The hook ignores f.lidar_extra etc. (as the beam does); test uses the hook directly, not a full engine update with flag on (not exercised end to end beyond the replay smoke, which has no SensorModel).
4. Debug print of endpoint y-range left in the lshape test (information).

---
# Fix round 1 (A2 resolved per lattice axis + A1 spacing projected on the surface)

## Changes
- `countable_visible_part.h`: per band (face j, plane k) the renderer now records the span of its samples on the two lattice axes (each sample counting its own patch's bounding extent = sum of the two edge-vector extents): ranger = elevation and azimuth (azimuth about the face centre's azimuth, wrapped with remainder, so +-pi is safe); camera with `resolved` = projected row and column. resolved_jk = (1-exp(-span_a/gap_a))*(1-exp(-span_b/gap_b)); ranger gap_a = local_gap at the band's centre elevation, gap_b = az step; camera both = stride_px. The 2-D Poisson `band_N` is gone. Camera path with resolved=false is untouched (res = 1): all legacy pin tests in visible_part_test pass unchanged.
- `VisiblePart::across_spacing_m` (ranger only; camera 0): sqrt(sum_j w_jk s_jk^2), s_jk = rho*dang/max(|sin beta|,1e-6) (floor NUMERICAL), rho, beta at the band's mean sample position, dang = local ring gap for the top / az step for vertical faces, w_jk = j's share of plane k's measurement (term_j/sum); sum = 0 -> equal weights over the faces whose band exists (comment in code).
- `accumulate_lidar_faces`: sig_lat = across_spacing_m[k]/sqrt(12) at the iterate (set by `measured`, like top_share; `at` ignored for sig_lat, stated in a comment); sig_rng unchanged. Without a labeller the renderer is still called (default Camera labels nothing) so the spacing exists while every m_k = 0. `FaceDiagOut` gained `across`.
- Tests (visible_part_test): new `lattice_thin_band`: far-edge column of a top, 0.3 ring gaps x ~100 azimuth steps, m_py = 0.2596 vs 1-e^-0.3 = 0.2592 (tolerance 0.03: the renderer bounds each patch by its two edge extents, slightly wider than a dense footprint's span); < 0.5; camera overload across = 0. back_needs_resolution gets a direction-only check that across_spacing_m[py] grows as the ranger descends to the top. Two Task-2 assertions (`ranger front` m_ny > .95, `labeller cut` m_nx > .95) had relied on the thin top near-edge counting as resolved while the -15 deg table cut the front face (z 1.075 sees it from -19.7 deg): the fixture table now starts at -25 deg (assertions unchanged). lidar_face_test unchanged except printing `across`.

## Results
- `visible_part_test`: all passed. `lidar_face_test`: ALL PASS, lshape assertion unchanged and now holding.
- Full ctest: only the 5 known failures. Agent builds; replay smoke on sofa_25 still byte-identical with and without --lidar-face-obs.
- lshape numbers (rear k=2 / front k=3; e, half, r, m, sigma, top_share, across):
  - h=0.92 E_face 1.2811: k2 e .4072 half .460 r +.386 m .503 sig .1368 ts .387 across .4637; k3 e .4044 half .460 r +.839 m .759 sig .0662 ts .444 across .2193; k0/1 e .7453 half .900 r +.892 m .833 sig .1735 across .4338
  - h=1.06 E_face 1.4887: k2 e .3387 half .530 r +1.323 m .519 sig .1446 ts .350 across .4906; k3 e .4738 half .530 r +.838 m .766 sig .0671 across .2222; k0/1 e .7338 r +.900 m .845 sig .1846 across .4617
  - E(0.92) <= E(1.06)+0.5 holds (1.28 vs 1.49). E_beam 11095.33 / 11086.58 (info).
- Concern: the x planes (k0/1) now carry sigma .17-.18 (across .43 m): a vertical face's spacing is projected by 1/|sin beta| of the ARM faces seen near edge-on from the LiDAR; per the amendment, honest "little information", but worth a look in the replays.
