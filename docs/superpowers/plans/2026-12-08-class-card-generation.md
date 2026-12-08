# Class-card generation (pilot) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate a countable object class from its name, in three steps:
- Gemma drafts the manifest structure;
- web-sourced measurements become cited Student-t priors;
- schema and synthetic-fit checks gate the result before the owner approves it.

The pilot classes are potted plant and monitor.

**Architecture:** Python tools in `tools/class_gen/`, plus one C++ ctest in `countable_concept/tests/`.
- Stage 1, `draft_structure.py`: asks local ollama (gemma4:26b) for a JSON skeleton constrained to the manifest's enums.
- Stage 2: a sources TSV. In the pilot the CONTROLLER (the Claude Code session) collects it with its own web search.
- Stage 3:
  - `predictive.py` turns the TSV into numbers;
  - `assemble_manifest.py` writes `staging/<cls>/` (manifest + config + countable.toml);
  - two ctests check the result.

Nothing is written into `common/concept_manifest/` or a `<cls>_concept/` folder; the owner moves approved files.

**Tech Stack:** Python 3 (`python3 -I`, scipy, tomllib, urllib only; no new pip packages), ollama HTTP API on
localhost:11434, C++23 ctest against `common/concept_manifest/` headers and `countable_concept`'s test scene.

**Spec:** `docs/superpowers/specs/2026-12-08-class-card-generation-design.md` (owner-approved 2026-12-08, fdae8934)

## Global Constraints

**Worktree and branch**
- Worktree `/home/pbustos/robocomp/components/active_inference.worktrees/classgen`, branch `feat/class-gen`, off tag
  `engine-v2.1` (37fc7f76). Main does not contain the countable engine.

**Builds and tests**
- Builds only via `~/.local/bin/mem_make -C <dir> [targets]`, one at a time, in the foreground.
- `/usr/bin/ctest`.
- Python tests: `python3 -I -m pytest tools/class_gen/tests -q`.

**Commits**
- Commit by explicit paths, never `.superpowers/`.
- Each message ends with:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_019DrdF9mYWK8PSUvLWeSAW1`.

**Model rules**
- No thresholds or fitted values. Any unavoidable one is flagged in a comment saying why.
- The minimum source count `N_MIN = 4` is a design CHOICE and is labelled as one.
- Priors are generic and never measured on graded objects.
- **Refused sources:**
  - any URL whose host contains `cyberbotics` or `webots`;
  - any source value within 0.001 m of a dimension of the Webots PROTO of the same class.
- **Blindness:** NEVER read anything under `worlds/heldout/`, its gt json, its `SEAL.md`, or any report about it.
- Predictive formulas, verbatim from PR1c:
  - mean = sample mean;
  - t-scale = s·√(1+1/n);
  - engine sd = t-scale·√(ν/(ν−2)), with ν = n−1, finite only for ν > 2;
  - band top = mean + t_{ν,0.999}·t-scale. The 0.999 is a CHOSEN coverage level.

**Data files**
- Parse numbers with `float()` on point-decimal text in Python. C++ uses `std::from_chars` only.
- Write data files locale-neutral.

**Gemma**
- `gemma4:26b`, `temperature 0`, `num_ctx` as in `language_agent/etc/config.toml`.
- Never call it while a fleet is starting: if `pgrep -x retina` shows a retina younger than 60 s, wait.
- Owner GPU-order ruling 12-08: retina first, Gemma after.

**C++ style**
- `and`/`or`/`not`.
- Type-attributed DSR only (no DSR is used here).

**Agent ids**
- Agent ids come from the registry in `CONCEPT_AGENT_RECIPE.md` §"Agent-ID registry". The next free id is taken,
  and the registry row is written only on owner approval (not in this plan).

## Review Focus

1. **Gemma returns invalid JSON, an unknown enum, or extra prose.** `draft_structure.py` must reject it with the
   offending field named, never pass a guessed value. Test: Task 2 `test_rejects_unknown_support`,
   `test_rejects_non_json`.
2. **A quantity has fewer than 4 sources, or only 2–3, where ν ≤ 2 makes the t variance infinite.** It must take the
   family hyperprior and say so in the file. Test: Task 1 `test_n3_falls_back_flagged`.
3. **A source copied from the simulator** (a Webots page, or a value equal to the PROTO's) must be refused and logged.
   Test: Task 1 `test_refuses_webots_host`, `test_refuses_proto_match`.
4. **A placeholder left unfilled in the assembled manifest.** The assembler must fail with its name; it must never
   write `nan` or `0`. Test: Task 3 `test_unfilled_placeholder_fails`.
5. **Run under the Spanish locale** (`LANG=es_ES.UTF-8`, comma decimal). The staged manifest must load in C++ with the
   same values. Test: Task 3 `staged_manifest_test` with `setlocale(LC_ALL,"")`.

---

### Task 1: Predictive numbers from a sources table

**Files:**
- Create: `tools/class_gen/predictive.py`, `tools/class_gen/family_hyperpriors.toml`, `tools/class_gen/proto_dims.py`
- Create: `tools/class_gen/tests/test_predictive.py`, `tools/class_gen/tests/fixtures/toilet_pr1c.tsv`

**Interfaces:**
- Produces:
  - **Sources TSV** columns (tab-separated, header row): `quantity  value_m  maker  product  url  note`.
    `quantity` is a key such as `H`, `w`, `h`, `seat_top_over_H`. A ratio is unitless and goes in the `value_m` column all the same.
  - `predict(values: list[float]) -> dict` with keys
    `n, mean, s, t_scale, sd, band_top_999` (`sd` and `band_top_999` are `None` when ν ≤ 2).
  - `numbers_for(sources_tsv: Path, cls: str, family: str, proto_dims: list[float]) -> dict[str, dict]`. One entry per
    quantity, with `predict`'s keys plus:
    - `from`: `"sources"` or `"hyperprior"`;
    - `cited`: a list of `"maker product url"` strings;
    - `refused`: a list of `(row, reason)`.
  - `family_hyperpriors.toml`: `[<family>.<quantity>] lo_m, hi_m, source`. The hyperprior is mean = (lo+hi)/2 and
    sd = (hi−lo)/√12, a uniform over the family range.
  - Families: `floor_furniture`, `on_furniture`, `floor_plant`.
  - `proto_dims.py <ProtoName>`: prints every numeric `size`/`height`/`radius` field value (metres) found in that
    PROTO file under `$WEBOTS_HOME/projects/**` and `webots-shadow/protos/**`.

- [ ] **Step 1: Write the failing tests** in `tools/class_gen/tests/test_predictive.py`:
  - `test_reproduces_pr1c_toilet_lid`: the 7 lid heights `.775 .814 .781 .729 .790 .794 .794` must give
    n 7, mean 0.7824±1e-4, sd 0.0348±1e-4 and band_top_999 0.930±1e-3.
  - `test_n3_falls_back_flagged`: 3 rows for `H` must give `from == "hyperprior"`, with the reason naming n 3 < N_MIN 4.
  - `test_refuses_webots_host`: a row with url `https://cyberbotics.com/doc/...` must appear in `refused` and not be
    counted in n.
  - `test_refuses_proto_match`: a row with value 0.6000 and proto_dims `[0.6005]` must be refused (|Δ| ≤ 0.001).
  - `test_comma_decimal_rejected`: a row `0,775` must raise ValueError naming the row (the locale trap: never
    silently parse).
- [ ] **Step 2:** Run `python3 -I -m pytest tools/class_gen/tests/test_predictive.py -q`. Expected: FAIL (no module).
- [ ] **Step 3: Implement.** `predictive.py` uses scipy `stats.t.ppf`, with formulas exactly as in Global Constraints.
  - `family_hyperpriors.toml` ranges come from furniture-standard sources, each cited in `source`; these ranges are
    the implementer's research.
  - Write `tools/class_gen/tests/fixtures/toilet_pr1c.tsv` from the PR1c lid values.
- [ ] **Step 4:** Run the tests again. Expected: 5 passed.
- [ ] **Step 5: Commit** the five files.

### Task 2: Structure draft by Gemma

**Files:**
- Create: `tools/class_gen/draft_structure.py`, `tools/class_gen/skeleton_schema.json`
- Create: `tools/class_gen/tests/test_draft.py`, `tools/class_gen/tests/fixtures/gemma_toilet_ok.json`,
  `tools/class_gen/tests/fixtures/gemma_bad_support.json`

**Interfaces:**
- Produces: a **skeleton JSON** that validates against `skeleton_schema.json`:
  ```
  { "class": str, "family": "floor_furniture"|"on_furniture"|"floor_plant",
    "model": {"shape": "solid_box"|"hollow_plate", "support": "floor_anchored"|"leg_supported"|"hangs"|"counter_top"|"resolved",
              "symmetry": "none"|"2fold"|"4fold", "opens": "front"|"none"},
    "attachment": {"kind": "wall_flush"|"none", "face": "back"|"none"},
    "alignment_fold": 2|4, "clearance_face": "front"|"none",
    "parts": [{"name": str, "x_f": "<ph>", "y_f": "<ph>", "w_f": "<ph>", "h_f": "<ph>", "z0_f": "<ph>", "z1_f": "<ph>"}],
    "measurements": [{"quantity": str, "meaning": str, "used_by": [str]}],
    "rationale": str }
  ```
  - Every `<ph>` is a placeholder string `"{quantity}"`, or a ratio expression of quantities such as `"{tank_d}/{h}"`.
  - Numbers are not allowed anywhere except `alignment_fold`.
- `draft_structure(cls: str, examples: list[Path]) -> dict`, which raises `SkeletonError(field, reason)`.
- CLI: `python3 -I tools/class_gen/draft_structure.py <cls> --out staging/<cls>/skeleton.json`.

- [ ] **Step 1: Write the failing tests.**
  - `test_accepts_recorded_toilet`: the fixture validates.
  - `test_rejects_unknown_support`: the fixture with `"support": "wall_mounted"` raises SkeletonError(field
    `model.support`).
  - `test_rejects_number_in_part`: `"w_f": 0.73` raises.
  - `test_rejects_non_json`: the text `"Sure! Here is..."` raises.
  - All are offline: the HTTP call is injected.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - The prompt includes: the schema; the existing manifests of toilet, chair, bed, nightstand, refrigerator, hood
    and table, read from `common/concept_manifest/` (structure only); and the instruction to write no numbers.
  - Use ollama `/api/chat` with `"format": <schema>`, temperature 0.
  - Validate with a hand-written validator (no jsonschema package). Use the Gemma wait rule in Global Constraints.
- [ ] **Step 4:** Run the tests. Expected: 4 passed.
- [ ] **Step 5: Live smoke.** Run `draft_structure.py toilet`. Report field-by-field agreement with the hand-made
  `toilet.concept.toml` (shape, support, attachment, opens, fold, part names) in the task report. Do not assert on it.
- [ ] **Step 6: Commit.**

### Task 3: Assemble and load the staged class

**Files:**
- Create: `tools/class_gen/assemble_manifest.py`, `tools/class_gen/tests/test_assemble.py`
- Create: `countable_concept/tests/staged_manifest_test.cpp`; modify `countable_concept/tests/CMakeLists.txt`

**Interfaces:**
- Consumes: the skeleton JSON from Task 2 and `numbers_for(...)` from Task 1.
- Produces `staging/<cls>/` (git-ignored, under the worktree root) containing:
  - `<cls>.concept.toml`, in the same sections as `toilet.concept.toml`: `[concept] [model] [model.geometry]`
    `[prior.footprint] [prior.height] [prior.attachment] [prior.alignment] [prior.clearance]`
    `[prior.permanence] [prior.class] [sensing] [shape] [[shape.part]]`. Every number carries a `why`/`source`
    with its citations or `"FLAG: family hyperprior <family>.<q>"`.
  - `etc/config.toml` and `etc/countable.toml`, copied from `toilet_concept/etc/`, with:
    - the class name and `subtype`;
    - `agent_id` = the first id not in the registry table;
    - `[Owns] nodes = ["<cls>_concept <id>", "<cls>_*"]`.
  - `numbers.json` and `REVIEW.md` (a diff-ready summary for the owner).
- Classes copy these non-measurable model constants from toilet (`[prior.depth_observability]`, `[prior.top]`,
  `[prior.identity]`, `[prior.explaining_away]`) with `why = "box-model constant copied from toilet"`.
- `[prior.permanence]` and `[prior.class]` take the family's values from `family_hyperpriors.toml`, flagged.
- C++: `staged_manifest_test <path-to-manifest>` must:
  - run `rc::manifest::parse_manifest`, `load_geometry` and `adopt_span`, and the shape-parts and class-prior
    readers, as `manifest_load_test.cpp` does;
  - run with `std::setlocale(LC_ALL, "")`;
  - exit non-zero with the reason.

- [ ] **Step 1: Write the failing tests.**
  - `test_toilet_roundtrip`: assemble from `gemma_toilet_ok.json` plus `toilet_pr1c.tsv`. The lid height mean and
    sd in the output equal 0.7824 / 0.0348 at 4 decimals.
  - `test_unfilled_placeholder_fails`: a skeleton quantity with no sources and no family entry raises, naming it.
  - C++: register `staged_manifest_toilet` in ctest, running the test on the toilet roundtrip output under
    `LANG=es_ES.UTF-8`.
- [ ] **Step 2:** Run the tests. Expected: FAIL.
- [ ] **Step 3: Implement.** Write TOML with point decimals (Python `repr` of float); never use the locale.
- [ ] **Step 4:** Run the pytest suite, then `mem_make -C countable_concept/tests/build staged_manifest_test`, then
  `ctest -R staged_manifest`. Expected: all pass.
- [ ] **Step 5: Commit.**

### Task 4: Synthetic-fit gate

**Files:**
- Create: `countable_concept/tests/staged_class_fit_test.cpp`; modify `countable_concept/tests/CMakeLists.txt`

**Interfaces:**
- Consumes: a staged manifest path (Task 3).
- `staged_class_fit_test <manifest> [--offset-sd 1.5]`:
  - builds a synthetic instance whose every graded size dim (w, h, H) is prior mean + 1.5·sd, using
    `countable_concept/tests/test_scene.h`, the same harness the furniture/toilet tests use;
  - feeds the engine ≥ 30 synthetic views around it;
  - prints the final NEES per dim and the overall NEES with its χ² 95 % band;
  - prints the number of births of that object.
  - Pass: births == 1 and the NEES is inside the χ² 95 % band for its dof. The band is a coverage choice; flag it
    as one.

- [ ] **Step 1: Write the test, then run it on the hand-made `toilet.concept.toml` FIRST.** It must pass there; if
  it does not, the harness is wrong, not the class. Then register `staged_fit_toilet` on the Task 3 toilet roundtrip
  output.
- [ ] **Step 2:** `mem_make` the target, then `ctest -R staged_fit`. Expected: pass for both.
- [ ] **Step 3: Commit.**

### Task 5: Pilot class: potted plant

**Files:**
- Create: `docs/superpowers/results/2026-12-08-class-gen-potted-plant.md`, `tools/class_gen/sources/potted_plant.tsv`

**Interfaces:**
- Consumes: Tasks 1–4. The sources TSV is supplied by the CONTROLLER (Claude Code web search, pilot option 4)
  before dispatch, at `tools/class_gen/sources/potted_plant.tsv`, built from the measurement list in
  `staging/potted_plant/skeleton.json`. The class directory name is `potted_plant`.

- [ ] **Step 1:** Run `draft_structure.py "potted plant" --out staging/potted_plant/skeleton.json` and commit the skeleton to the results doc.
  - The controller then collects sources for each listed measurement: planter-plus-plant heights and footprints
    from distinct retailers or makers.
  - Webots PottedTree's dims come from `proto_dims.py PottedTree`.
- [ ] **Step 2:** `assemble_manifest.py` → `staging/potted_plant/`. Then `staged_manifest_test` and
  `staged_class_fit_test` on it. Expected: both pass. If a gate fails, report it; do not hand-edit numbers.
- [ ] **Step 3:** In the results doc, write:
  - the skeleton;
  - the source table with the refused rows;
  - the numbers;
  - gate outputs (NEES);
  - the count of fields where the skeleton differs from what a person writing it by hand would choose, each with
    a one-line reason.
- [ ] **Step 4: Commit** the results doc and the sources TSV (staging stays uncommitted for owner review).

### Task 6: Pilot class: monitor

**Files:**
- Create: `docs/superpowers/results/2026-12-08-class-gen-monitor.md`, `tools/class_gen/sources/monitor.tsv`

**Interfaces:** as Task 5. The class is `monitor` (retina normalises `tv` → `monitor`). The family is `on_furniture`.

- [ ] **Step 1:** Run as Task 5, Step 1. Webots dims come from `proto_dims.py Monitor`. The controller supplies the
  sources.
- [ ] **Step 2: Support check first.** Grep `countable_concept/src` for how it uses `Support::counter_top` and
  `Support::resolved`. Today only `common/concept_manifest/z_span_test.cpp` exercises them.
  - If the countable engine does not place a box on a non-floor support, STOP after `staged_manifest_test`.
  - Report "engine lacks on-furniture support: needs its own task" with the file:line evidence. Do not change the
    engine in this plan.
- [ ] **Step 3:** Otherwise run the gates as in Task 5, then write the results doc and commit as in Task 5.

---

After Task 6, the gate in the spec is OWNER APPROVAL of `staging/*`. Not in this plan:
- the Brave search backend (after the pilot, needs a key);
- registering ids;
- moving files into `common/concept_manifest/`;
- the live run.
