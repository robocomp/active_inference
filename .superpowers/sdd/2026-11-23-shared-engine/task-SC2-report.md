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

# SC2 follow-up (auro, 2026-12-04): A3 as a registered override, sbs_compare cause, yaw symmetry from the registry

## 1. Bed reference = registered override
- File: room_concept/estimation_scripts/truth/threerooms-piso_extent_overrides.json, sha256
  48cbf9181cdb804ead8b8ae66e642391383a43a4ffaaf2eb9826127f5b784593. One entry: BED_1 (alias bed(1)): w 1.766, h [2.09, 2.12], H 0.72.
- Reader: world_truth.extent_overrides(wbt) (added to this worktree's copy of world_truth.py; it sits beside front_axes, same lookup
  <world_dir>/registry/ then truth/, same DEF + name alias, missing file raises FileNotFoundError). NOTE this edits the file I copied
  from feat/world-truth: room must take the same function (or tell me to move it) so the two do not diverge.
- BED_A3 is deleted. aba_geometry.OVERRIDE_CLASSES = ('bed',): only a class in that tuple opens the file. A bed with no file or no
  entry is an ExtentOverrideError (a LookupError, never caught by the scorers); any other class never reads it, so a world without
  the file is fine unless it contains a bed. footprints() takes the bed box from the same entry (by the node's name alias).
  The h interval rule is unchanged (graded_errors, h inside [lo, hi] is zero error).
- Did batch 1 already use A3? YES. aba_geometry used BED_A3 {w 1.766, h (2.09, 2.12), H 0.72} for every bed since 11-25 and the
  batch-1 scorer imports it, so the override formalises it. Check: the first/last-visit tables through the new path are
  byte-identical to the committed ones (0 changed lines each, bed rows included), and all 28 truth keys are equal field by field.
- Registered verdict, bed, test (a), batch-1 replays, through the override: first visit n = 11 graded of 12 (1 no full P):
  mean NEES/DOF 3.060, 95% CI [2.171, 4.066]; last visit n = 11: 2.620, CI [1.823, 3.585]. FAIL on both (registered band for
  n = 11 is [0.688, 1.369]; also one visit has no full P). Per-DOF e^2/P: first cx 0.978 cy 2.454 H 3.241 w 2.467 h 1.476 yaw 7.641;
  last cx 0.972 cy 2.147 H 3.718 w 1.399 h 0.863 yaw 6.734.
- Beside it, the same visits graded against the mattress LAYER box (w 1.5712, h 1.9710 as a point, H 0.6087), same code with the
  override replaced: first 10.802 (CI [7.244, 14.877]), last 11.156 (CI [7.601, 15.133]); per-DOF first H 6.849 w 10.769 h 34.880,
  last H 5.568 w 12.086 h 38.861. The A3 box is the rule; the layer box is shown for the comparison auro asked for.
- Tests (test_world_agnostic_truth.py): a bed with no file is an error; a second bed with no entry is an error and does not get the
  first bed's numbers; a nightstand never opens the override file.

## 2. sbs_compare: 7 of 48 lines, identified (not attributed)
Both directions, byte for byte:
- NEW code, stored plans (no --wbt): identical to g1x_aba_scores.txt (cmp).
- OLD code (HEAD before SC2, old aba_geometry with the nearest-wall rule), plans' truth recomputed from the .wbt: identical to the NEW
  code's --wbt output (cmp), and shows the same 7 differing lines against g1x_aba_scores.txt.
So the difference does not come from SC2. Cause: the stored plans were written `--live`; their origin is the Webots read rounded to 4
decimals (BED_1: x -5.1825, yaw -1.5707941172651394) while the .wbt holds x -5.18246, yaw -1.5707953071795862: |dx| up to 4e-5 m, |dyaw|
up to 1.2e-6 rad (table in the earlier numbers); w/h/H and the back are identical. That moves d2 by 0.01 and e/sigma by 0.01 in
7 lines.

## 3. Yaw symmetry from the registry
aba_geometry.yaw_symmetry_of(wbt, defn, nm): world_truth.yaw_symmetry(wbt) ({DEF: period}); period 180 -> 'c2v', absent -> 'none',
any other period or a missing file -> YawSymmetryError. The object is looked up under its key, its Webots name and the DEF of the node
with that name (so the name key 'Table1' finds TABLE_1). The class-manifest read (tomllib) is removed.
Base world: all 28 keys have identical truth (every value) before and after; only the bed `source` text differs (it now says
"registered extent override"). The tables are unchanged: 0 changed lines in the first- and last-visit tables. So the registry gives
c2v to Table1/Table1(1)/TABLE_1/TABLE_1B and 'none' to everything else, exactly what the manifest gave in effect (the hood manifest's
c2v line is not under [shape], so it never applied). Tests: period 180 -> c2v with the manifest not read, period 90 -> error, no file -> error.
Tests after the follow-up: test_world_agnostic_truth 0 failed, test_aba_model OK, test_first_visit_nees ALL PASS, test_mesh_extents 0 failed.
