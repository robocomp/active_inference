# SC2 report (2026-12-04): world-agnostic object scorers, base world only

Commits on feat/shared-engine: 313d5771 (world_truth.py + the two registry files, copied unmodified from feat/world-truth 9877a699
by `git checkout 9877a699 -- <paths>` because the index held another agent's staged deletion and cherry-pick refuses a dirty index;
not imported by path), 5e138653 (SC2 itself). Nothing pushed. Never read worlds/heldout/.

## Step 1: regression of the OLD code (before any change)
- first-visit: first_visit_nees.py AS AT f2d456a3 (git archive), all 7 classes, S01..S12, with each dump's cached batch-binary run
  (~/.cache/first_visit_nees, rc 0, written 11-26): table lines 2..193 BYTE-IDENTICAL to crossing/g1x_tour_nees.txt. Line 1 (the
  binary's identity line) cannot match: that path now holds a later build.
  One subtlety: S12 chair_68 reads "no full P" in the committed table because its original run has dth_live != 0 in a row; picking
  the cache by the gate alone gave a different line, picking the batch binary's run by date reproduces it.
- last-visit: last_visit_nees.py + the f2d456a3 scorer + scratchpad/lastvisit/replay_base + its cache: BYTE-IDENTICAL, header included
  (cmp), and the scratchpad last.txt is identical to the committed file.
- g1x_aba_scores.txt: sbs_compare.py run over the 12 g1x_aba_* dirs: BYTE-IDENTICAL.

## Replay binary identity (item 1)
- first-visit table: header names g1x/shared-engine worktree build 2026-11-26 19:54, "HEAD 2e99e74e": overwritten by later builds; its
  engine source was the working tree that became b2068830 (the scorer + replay --theta-cov commit, 20:06).
- last-visit table: scratchpad/lastvisit/replay_base, built 2026-11-27 09:57:14 (header says "HEAD ?" because the tool looked in a non-git dir).
- Pinned: replay_base's rows are byte-identical to the 11-26 batch cache on all 75 dumps they share (the other 13 of its 88 are
  last-visit-only dumps); git diff b2068830..474eb11e (the commit before F1 e12fe6a2, 10:27, the first engine-arithmetic change)
  is empty for countable_concept/src, countable_concept/tools/replay, common/ai_belief, common/concept_manifest. So both binaries
  are the engine at b2068830. Recipe in regress_batch1.sh (`build`, `first`, `last`): archive b2068830, cmake countable_concept/tests,
  `make replay` (-O3 from the target, empty build type, no -march=native).
- UNCERTAIN: I did not rebuild (brief: no engine builds), so "a fresh build is bit-for-bit the old binary" is not demonstrated; the scorer's
  dth_live = dP_live = 0 gate will show it on first use. replay_base's exact commit is inferred from the source equality above, not recorded.
- The cache in scratchpad/lastvisit/cache (88 runs, 5.6 MB) is not committed; regress_batch1.sh regenerates one.

## Step 2: changes (all with tests in test_world_agnostic_truth.py: 22 checks, synthetic worlds written to a temp dir)
a. FRONT/BACK: the nearest-wall rule is gone from object_truth. back = world_truth.front_axes(wbt)[defn] (room's registry, keyed by
   DEF with the Webots name as alias), taken to the world with the node's yaw. Missing file or key -> FrontAxisError (a LookupError,
   not caught by first_visit_nees's `except ValueError`). Truth no longer has `wall_gap`; it has `back_local`.
b. CHAIR BOX: chair_geometry(node, wbt) reads the PROTO the node's type names in the world's EXTERNPROTO lines (cache URL or local path),
   scaled by the node's scale; no node -> the Webots default. The seat layer likewise (mesh_extents.layer uses proto_path per node).
c. SCALE (mesh_extents): route 1 node `scale` (vec3 or float; a PROTO's declared `field SFFloat scale d` default when omitted),
   route 2 nested Transform scales composed down to the mesh/IndexedFaceSet, route 3 the PROTO-internal Transform scale (toilet,
   existing, now read from the node's own PROTO). Non-positive scale is refused. Unit scale gives 1.0 exactly: all 14 base-world
   layer boxes + the default chair + known_extents are equal (==) to the old module's.
d. ROOMS: aba_geometry.world_rooms(wbt) is the one call site, now world_truth.rooms(wbt) (array-equal to wbt_rooms on the base world).
e. sbs_compare.py --wbt W: recomputes the plan's truth from W through the same object_truth (aba_runlog.plan_of(run, defn, wbt));
   without the flag it reads the stored plan as before (byte-identical, above).
Tests: test_world_agnostic_truth.py 22/22; test_aba_model OK; test_first_visit_nees ALL PASS (56); test_mesh_extents 0 failed.

## Step 3: re-grade, base world, batch 1, bit-identical replay rows
- Truth, old code (HEAD before SC2) vs new code with the registry: 28 keys, every field equal (except wall_gap -> back_local). The
  registry's back_local equals its own old_nearest_wall_rule on all 14 objects (asserted in the test).
- First-visit and last-visit tables, new truth vs old truth (f2d456a3 scorer in both, so the only difference is the truth code):
  ZERO changed lines (193 and 194 lines). So no visit's number changed. The HEAD scorer (94a61e6d+) cannot be run on the batch-1 binary's
  rows: it needs the `cycle` column those rows lack, which is why the f2d456a3 scorer is the comparison.
- sbs_compare --wbt on the 12 aba dirs: 7 of 48 lines differ in the last printed digit (d2 1.78->1.79, e/sigma -0.41->-0.40, ...).
  Cause: the stored plans were written with --live (Webots pose, 4-5 decimals); the recompute reads the .wbt: |dcx|,|dcy| <= 4.0e-5 m,
  |dyaw| <= 1.2e-6 rad, w/h/H identical, back identical. Not the SC2 change.

## Item 6 (numbers only; scorer and A3 not touched)
Base world BED_1 mattress layer box (object frame): 1.97104 x 1.57119, z 0.3614 .. 0.60868, centre (0.0, -0.00046); back = local -x
(registry), so h (depth) = 1.9710, w = 1.5712, H = z + top = 0.6087.
A3 references: w 1.766, h 2.09..2.12, H 0.72. Differences (mesh - A3): w -0.195, h -0.119 .. -0.149, H -0.111.
The scorer still grades the bed against the A3 constants (BED_A3 in aba_geometry), unchanged.

## Concerns
- yaw_symmetry registry (TABLE_1, TABLE_1B: 180) is not consumed by anything in SC2; truth['symmetry'] still comes from the class manifest.
- crossing/g1x_tour_last_nees.txt (main checkout) still carries "HEAD ?"; I did not edit it. regress_batch1.sh carries the pinned recipe.
- The base world file is the uncommitted working copy (sha e6982bb5...); not touched.
