# The countable table — default since TB1 (2026-12-08)

`table_concept/countable/table_concept` (a link to `countable_concept`, run with `table_concept/etc/countable.toml`) is the
table `concept_agents.sh` starts by default, like the hood and the refrigerator. `LEGACY_AGENTS=table_concept` is the way back
to the legacy table (`bin/table_concept` + `etc/config.toml`).

History: it was CUT from shared-engine part 1 (owner ruling 2026-11-26) after K2c live on TABLE_1 (1.80 x 0.80 m): table_2
d² 263, depth +0.77 m, centre +0.505 m along the short axis, a removal + rebirth duplicate. The diagnosis
(`task-K2c-live-diagnosis.md`) was that the short side is never seen, a c2v square size prior plus `AI2DepthUnobsPrecision`
pinned h ≈ 1.45 m, and an unmodelled central panel latched near the legs.

What TB1 changed (no table-specific code; all of it is in the manifest and in generic engine machinery):
1. **Size prior = a type x swap mixture** (`[[prior.size_mixture]]` in `common/concept_manifest/table.concept.toml`, four
   types: dining rect, dining square/round, coffee, desk; each with a Student-t predictive from sourced catalogue samples,
   `tools/tb1_table_size_mixture.py`). For a c2v class each type enters with its w/h swap at half weight. The engine adds
   −log mix − (−log N(moments)) to the class prior at the first update (`common/concept_manifest/size_mixture_math.h`).
   `countable.toml`'s AI2Prior* values must equal the mixture's moments (the loader checks).
2. **Depth not pinned**: `AI2DepthUnobsPrecision = 0`; an unseen extent keeps the mixture's spread (σ_h ≈ 0.12 m in the
   long-side-only test, against 0.035 m before).
3. **Top-only solid + base support region**: the legs are gone from `[[shape.part]]`; the base under the top is a
   `kind = "region"` part — it explains a point inside it (distance 0) and claims no solid (no beam part, no carve).

Tests: `countable_concept/tests/tb1_table_test.cpp` (synthetic, truth ≠ prior): (a) 1.80 x 0.80 seen from its long side and
(c) a 1.2 x 0.6 desk against a wall pass with NEES d² 1.5 / 1.6 (were 89 / 804 at engine-v2.1). (b) a 0.95 m ROUND table is a
recorded known failure (`tb1_table_known_failure_round`): the countable model has no round top. See
`.superpowers/sdd/2026-11-23-shared-engine/task-TB1-report.md` (shared-engine worktree).
