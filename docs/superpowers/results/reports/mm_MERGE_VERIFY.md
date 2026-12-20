# Merge verify: integ/main-merge-1209 (b3aa84ee)

Builds (all via mem_make, foreground/serial, all rc=0):
- countable_concept/tests (all targets): OK
- agents countable_concept, table_concept, door_concept, controller, ltsm_agent: OK
- door_concept/tests, table_concept/tests: OK
- controller/tests and ltsm_agent/tests have no CMakeLists.txt (no ctest project), nothing to build.

ctest (LANG=es_ES.UTF-8):
- countable_concept/tests: 73/75 pass. engine_golden_test PASSES (no golden mismatch, nothing re-recorded). tb1_table_test, face_on_extent_test pass.
  Failures: motion_weight_spin_known_failing, motion_weight_rho0_known_failing — both labelled known_failing (expected; BB2 notes in CMakeLists).
- door_concept/tests: 82/84 pass. Failures: test_door_core_existence (4 FAIL lines: existence.cpp:1031,1275,1276,1313), test_door_core_tracker (5 FAIL lines: tracker.cpp:293,296,315,352,424).
  Same tests and same assertion lines fail on integ/int7 (9a1b52e3, rebuilt+rerun). door_concept/ is byte-identical between 9a1b52e3 and the merge, so ec1 cannot affect it. => PRE-EXISTING (inherited from int7), not merge-introduced. Not run on ec1 (ec1 has no door tests build and does not change door_concept).
- table_concept/tests: 1/1 pass.
Merge-introduced failures: none.
