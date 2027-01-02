# Retired programs: chair, table, hood, refrigerator (2027-01-02)

Each of these four classes had its own program before the shared engine (`countable_concept`) could run it. The engine has run
all four in the tours since December 2026, so the old programs were removed. The folders stay: `etc/countable.toml` (settings),
`meshes/`, and two links to the engine, `bin/<agent>` and `countable/<agent>`. `etc/config.toml` is a link to `countable.toml`.

The last commit with the old sources is b56383ac: `git show b56383ac:chair_concept/src/chair_belief.cpp`.

What only the old programs could do:
- chair: its own choice of viewpoint when it is not clear which way the chair faces;
- table: a tilt of the table top, and the choice between a round and a square table;
- all four: comparing the engine with the old program in the same scene.

Comments elsewhere that name `table_existence.cpp`, `refrigerator_belief.h` and similar files refer to that commit.

Three of their tests checked shared code and moved there: `common/instance_tracker/tests/tracker_defer_test.cpp`,
`common/detectability/tests/blind_spot_test.cpp`, `ltom_agent/tests/recall_candidates_test.cpp`.
