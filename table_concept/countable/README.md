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
   The engine's Gaussian AI2Prior* values are DERIVED from the mixture by the loader (round 1); `countable.toml` must not set
   them. Type weights (round 1) are household ownership shares — dining 0.409, coffee 0.435, desk 0.155 (desk a proxy); dining
   split equally rect : square/round (uncited). Order-of-magnitude, sources on each manifest row.
2. **Depth not pinned**: `AI2DepthUnobsPrecision = 0`; an unseen extent keeps the mixture's spread. The birth seed's unseen
   extent is the mixture's conditional mean given what is seen (round 1, review I1), not the seen minor extent.
3. **Top-only solid + base support region**: the legs are gone from `[[shape.part]]`; the base under the top is a
   `kind = "region"` part — it explains a point inside it (distance 0) and claims no solid (no beam part, no carve).

4. **Camera free space** (round 1, review C1; `Model.CameraVisibility = true`): the ray from the camera to each camera point is
   empty, so the length of it the model's solid occupies is a residual. A top-only slab grown past the seen edge would cut the
   rays to the legs seen under it — this is what locates the near face.

Tests: `countable_concept/tests/tb1_table_test.cpp` (synthetic, truth ≠ prior, hidden points removed): dining 1.80 x 0.80 from
its long side with and without the panel, at H 0.75 and 0.73; a 1.80 x 0.90 dining table end-on; a coffee table; an off-mean
desk against a wall; a round table. Each asserts NEES d² ≤ χ²(0.999), the near face located (σ below the prior's, error within
3.29 σ) and the unseen extent not pinned. See `.superpowers/sdd/2026-11-23-shared-engine/task-TB1-report.md` (shared-engine
worktree), "Round 1".

## Which binary runs (review M4)
The countable table is `table_concept/countable/table_concept`, a link committed in this checkout. A checkout WITHOUT it (an
older branch, or a copy that drops links) cannot start the countable table; `concept_agents.sh` then resolves the table to the
LEGACY binary (phase 0 falls back to `bin/table_concept` + `etc/config.toml`) — check the resolver's mode line
(`countable|legacy|missing|none`) before reading a run as the countable table's.
