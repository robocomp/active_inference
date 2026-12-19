# Concept Creation Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** In one live session, turn an unexplained residual cluster into a new countable concept agent: the LA asks the owner, asks Gemma "what is that?", has a card generated (Gemma search + quote check, Claude fallback), reviewed by Claude, installed, and started live.

**Architecture:** The language agent (C++/Qt) owns the conversation and the state machine; the card is produced by the Python `tools/class_gen` pipeline (brought onto main from `feat/card-bench`), driven as one subprocess (`create_concept.py`) and installed by a second (`install_concept.py`). The new agent is a folder + symlink onto the existing `countable_concept` binary, started with the LA's existing fleet tools. No engine code changes.

**Tech Stack:** C++23 / Qt6 / DSR (language_agent), Python 3 (class_gen, pytest), ollama gemma4:26b, Anthropic Python SDK (Claude, web search tool), SearxNG in Docker.

**Spec:** `docs/superpowers/specs/2026-12-19-concept-creation-loop-design.md`

## Global Constraints

- Engine frozen at `engine-v2.6.1`: no file under `countable_concept/src`, `common/` (except new files this plan names), `retina/`, `residual_concept/`, `controller/` changes. Tests may be added under `countable_concept/tests`.
- **Plan-time change to the spec's v2.6.2 call:** the `[Concept] Label` commit (f261220a) is NOT merged. The prototype's class equals retina's label (`sofa`, `armchair`), so `Concept.Class` alone is enough. A label whose slug differs from it (`potted plant`) ends the loop with "label needs the Label engine change". The owner confirms this when reviewing the plan.
- Only generic queries and the card + sources table leave the machine (privacy, spec "Constraints").
- Language models never write a number into the card: numbers come from a verified quote (parsed by script) or `predictive.py`.
- Parse numbers locale-independently (`std::from_chars` in C++; Python `float()` on point-decimal text). C++ data files written with `imbue(std::locale::classic())`.
- C++ style: C++23 containers/algorithms, `and`/`or`/`not` keywords; DSR attrs type-attributed only (`get_attrib_by_name<x_att>`), never `runtime_checked_*`; check every `std::optional` from `get_transformation_matrix`.
- Builds `-j8` (`cbuild`); never two big builds at once (`pgrep cc1plus` first).
- Stop agents with SIGTERM only.
- Residual stability rule comes from the node's own posterior, not a size cutoff (spec step 1; CLAUDE.md no-thresholds).
- Budgets (not model terms, spec "Left to the builder"): review rounds `kMaxReviewRounds = 3`; confirmation window `ConceptLoop.ConfirmTimeoutS = 180`; agent start uses `fleet::kStartWaitMs`.
- The minimum number of sources for a sourced prior is `predictive.N_MIN` (= 4); never duplicate the constant.

## Review Focus

1. **A page that changes between Gemma's read and the verifier's fetch, or blocks bots (403/JS-only).** Expect: that source is dropped with reason `fetch_failed`/`quote_absent`, the loop continues, and Claude fallback triggers if too few remain. Test in Task 3 (`test_fetch_failure_drops_source`).
2. **Quotes in mixed units / fractions / unicode quotes** (`84 ½"`, `213 cm`, `2,13 m`, `″`). Expect: parsed to metres or rejected, never silently mis-scaled; a comma decimal is parsed as decimal only inside a quote that has no thousands separators. Test in Task 3 (`test_parse_dims_units`).
3. **The owner answers "yes" in the SAME message as the LA's question (model self-confirm) or after 60 s.** Expect: no loop start; the LA re-asks. Test in Task 8 (`test_yes_must_be_new_message`).
4. **An agent id that is free in the tree but live in the graph** (a leaked node from a SIGKILLed run). Expect: the id is skipped. Test in Task 6 (`test_live_ids_are_skipped`).
5. **The new agent starts but never births (robot turned away, masks absent).** Expect: after `ConfirmTimeoutS` the LA reports "agent running, no sofa node yet" and leaves the agent running (not stopped, not rolled back). Test in Task 8 (`test_confirm_timeout_reports_and_keeps_agent`).

---

### Task 1: Bring the card generator onto main (tools only)

**Files:**
- Create: `tools/class_gen/**` — checked out verbatim from `feat/card-bench` (`git checkout feat/card-bench -- tools/class_gen`)
- Create: `countable_concept/tests/staged_manifest_test.cpp`, `countable_concept/tests/staged_class_fit_test.cpp`, `countable_concept/tests/staged_comma_control.sh` — from `feat/class-gen`
- Modify: `countable_concept/tests/CMakeLists.txt` — add the two targets exactly as on `feat/class-gen` (lines ~70–80 there)

**Interfaces:**
- Produces: `python3 -I tools/class_gen/draft_structure.py <cls> --out <dir> [--claude-fallback] [--raw-log f]`; `python3 -I tools/class_gen/assemble_manifest.py <skeleton.json> <sources.tsv> --out <dir> [--proto-dims m ...]` (writes `<dir>/<cls>.concept.toml`, `<dir>/etc/config.toml`, `numbers.json`, `REVIEW.md`); `assemble_manifest.next_free_agent_id(repo: Path) -> int`; binaries `countable_concept/tests/build/staged_manifest_test <manifest>` and `staged_class_fit_test <manifest> [--offset-sd 1.5]` (exit 0 = pass).

- [ ] **Step 1:** Check out the files above; build `countable_concept/tests` (`cmake -B build && make -C build -j8 staged_manifest_test staged_class_fit_test`). If the fit test does not compile against main because it relies on `mask_label`, replace its uses with `concept_class` in the TEST only (no engine change) and note it in the commit.
- [ ] **Step 2:** Run `python3 -m pytest tools/class_gen/tests -q` → all pass; `LANG=es_ES.UTF-8 countable_concept/tests/build/staged_class_fit_test common/concept_manifest/toilet.concept.toml` → exit 0 (the hand card passes its own gate); `staged_comma_control.sh` → its documented pass line.
- [ ] **Step 3:** Commit `class_gen: bring the card generator onto main (tools + staged tests, no engine change)`.

### Task 2: SearxNG search service

**Files:**
- Create: `tools/class_gen/searxng/docker-compose.yml` (image `searxng/searxng`, bound to `127.0.0.1:8888`, restart `unless-stopped`)
- Create: `tools/class_gen/searxng/settings.yml` (`search.formats: [html, json]`, `server.limiter: false`, a random `secret_key` generated by `up.sh` on first run, engines: duckduckgo, bing, brave, google)
- Create: `tools/class_gen/searxng/up.sh` (start or reuse the container; wait until `/search?q=test&format=json` answers; exit non-zero after 60 s)
- Test: `tools/class_gen/tests/test_searxng_live.py` (marked `live`, skipped unless `CLASS_GEN_LIVE=1`)

**Interfaces:**
- Produces: `SEARX_URL = "http://127.0.0.1:8888"` (constant in `tools/class_gen/find_sources.py`, Task 4).

- [ ] **Step 1:** Write `test_searxng_live.py::test_json_results`: GET `/search?q=3-seat sofa dimensions&format=json` → status 200 and `len(results) >= 5`, each with `url`.
- [ ] **Step 2:** `bash tools/class_gen/searxng/up.sh && CLASS_GEN_LIVE=1 python3 -m pytest tools/class_gen/tests/test_searxng_live.py -q` → PASS.
- [ ] **Step 3:** Commit.

### Task 3: Quote verification

**Files:**
- Create: `tools/class_gen/verify_sources.py`
- Test: `tools/class_gen/tests/test_verify_sources.py`, fixtures `tools/class_gen/tests/fixtures/pages/*.html`

**Interfaces:**
- Produces:
  - `@dataclass Candidate: url: str; maker: str; product: str; quote: str; quantity: str; found_by: str` (`found_by` ∈ {"gemma", "claude"})
  - `@dataclass Verdict: candidate: Candidate; ok: bool; reason: str; value_m: float | None` (`reason` ∈ {"ok", "fetch_failed", "quote_absent", "no_dimension", "ambiguous_unit"})
  - `parse_dims(quote: str) -> dict[str, float]` — keys among `W`, `D`, `H` (and `L` mapped to `W`), metres
  - `fetch_text(url: str, timeout_s: float = 15.0) -> str` — urllib with a generic browser User-Agent (no project/contact data), HTML → visible text, whitespace collapsed, unicode quotes/primes normalised to `"`/`'`
  - `verify(c: Candidate, fetch=fetch_text) -> Verdict` — `ok` iff the normalised quote is a substring of the normalised page AND `parse_dims` yields the candidate's `quantity`
  - `to_tsv_rows(verdicts: list[Verdict], today: str) -> list[dict]` — columns `quantity value_m maker product url note` (the existing sources TSV format); note = `"quote verified <today> (<found_by>): <quote>"`

- [ ] **Step 1: Write the failing tests**

```python
def test_parse_dims_units():
    assert parse_dims('84" W x 36" D x 34" H') == pytest.approx({"W": 2.1336, "D": 0.9144, "H": 0.8636})
    assert parse_dims("Dimensions: 213 x 95 x 85 cm (W x D x H)") == pytest.approx({"W": 2.13, "D": 0.95, "H": 0.85})
    assert parse_dims('Width 84 ½"') == pytest.approx({"W": 2.1463})
    assert parse_dims("Ancho: 2,13 m") == pytest.approx({"W": 2.13})
    assert parse_dims("Seats 3 people") == {}

def test_quote_must_be_on_page():          # fixture page contains the quote with curly quotes and extra spaces
    v = verify(Candidate(url="f://sofa_a", maker="A", product="P", quote='84" W x 36" D x 34" H', quantity="W", found_by="gemma"), fetch=fixture_fetch)
    assert v.ok and v.value_m == pytest.approx(2.1336)

def test_invented_quote_rejected():
    v = verify(Candidate(url="f://sofa_a", maker="A", product="P", quote='90" W', quantity="W", found_by="gemma"), fetch=fixture_fetch)
    assert not v.ok and v.reason == "quote_absent"

def test_fetch_failure_drops_source():
    v = verify(Candidate(url="f://403", maker="A", product="P", quote='84" W', quantity="W", found_by="gemma"), fetch=raising_fetch)
    assert not v.ok and v.reason == "fetch_failed"
```

- [ ] **Step 2:** `python3 -m pytest tools/class_gen/tests/test_verify_sources.py -q` → FAIL (module missing).
- [ ] **Step 3:** Implement. Order inside `parse_dims`: labelled triples (`A x B x C <unit> (W x D x H)`), then `<num><unit> <W|D|H|width|depth|height|ancho|fondo|alto>` pairs, then labelled `Width: <num> <unit>`. A bare triple with no W/D/H labels yields `{}` (ambiguous axis order), not a guess.
- [ ] **Step 4:** Tests PASS.
- [ ] **Step 5:** Commit.

### Task 4: Source finding (Gemma + SearxNG, Claude fallback)

**Files:**
- Create: `tools/class_gen/find_sources.py`
- Test: `tools/class_gen/tests/test_find_sources.py`

**Interfaces:**
- Consumes: `verify_sources.Candidate/verify/to_tsv_rows` (Task 3); `predictive.N_MIN`; `proto_dims` refusal as `assemble_manifest` already applies it (do not re-implement).
- Produces:
  - `searx_search(query: str, base_url: str = SEARX_URL, n: int = 10) -> list[dict]` (`url`, `title`, `content`)
  - `gemma_candidates(cls: str, quantities: list[str], pages: list[dict], chat=ollama_chat) -> list[Candidate]` — Gemma gets each page's fetched text (trimmed) and must answer JSON `[{"url","maker","product","quote","quantity"}]` (ollama `format` = JSON schema). Prompt says: copy the quote character for character; never compute or convert.
  - `claude_candidates(cls: str, quantities: list[str], client=None, log_path=None) -> list[Candidate]` — one Anthropic Messages call with the server web search tool, structured output of the same shape; uses `claude_fallback._make_client()` and its `CLAUDE_MODEL`. **Load the `claude-api` skill before writing this function** (web search tool name/version, structured output).
  - `find_sources(cls: str, quantities: list[str], out_tsv: Path, log_path: Path, search=searx_search, gemma=gemma_candidates, claude=claude_candidates, fetch=fetch_text) -> dict[str, int]` — returns verified count per quantity; writes `out_tsv`; appends every query/candidate/verdict to `log_path` (JSONL).
- Algorithm (pins the decision the tests check): queries are generic (`f"{cls} dimensions"`, `f"{cls} overall width depth height"`, one per quantity name); Gemma pass over the top pages; verify; for every quantity with fewer than `N_MIN` verified rows, ONE Claude pass for those quantities only; verify; dedupe by (url, quantity); write.

- [ ] **Step 1: Failing tests** (all with fakes, no network):
  - `test_gemma_enough_no_claude`: fake Gemma returns 4 verifiable candidates per quantity → `claude` fake never called; TSV has 4 rows per quantity.
  - `test_claude_fallback_only_for_short_quantities`: Gemma verifies 4 for `W` and 1 for `H` → Claude called once with `["H"]`.
  - `test_queries_are_generic`: every query string passed to `search` contains only `cls` and dimension words (assert no path, hostname, "robot", "shadow", "webots").
  - `test_log_records_rejections`: a rejected candidate appears in the JSONL with its `reason`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS.
- [ ] **Step 5:** Live smoke (manual, needs Task 2 + ollama + credentials): `python3 -I tools/class_gen/find_sources.py sofa --quantities W D H --out /tmp/sofa.tsv --log /tmp/sofa.jsonl` → prints counts; inspect 3 rows by opening their URLs.
- [ ] **Step 6:** Commit.

### Task 5: Claude card review

**Files:**
- Create: `tools/class_gen/review_card.py`
- Test: `tools/class_gen/tests/test_review_card.py`

**Interfaces:**
- Produces: `@dataclass Objection: step: str; text: str` (`step` ∈ {"structure", "sources", "numbers"}); `@dataclass Review: approve: bool; objections: list[Objection]`; `review(staged_dir: Path, sources_tsv: Path, client=None, log_path=None) -> Review` — sends ONLY `<cls>.concept.toml`, `numbers.json`, `REVIEW.md` and the sources TSV; structured output `{approve: bool, objections: [{step, text}]}`; `approve=True` with objections is coerced to `approve=False`.

- [ ] **Step 1: Failing tests:** `test_payload_is_card_and_sources_only` (fake client captures the request; assert no other file content, no absolute paths); `test_parses_objections`; `test_approve_with_objections_is_not_approval`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit.

### Task 6: create_concept and install_concept drivers

**Files:**
- Create: `tools/class_gen/create_concept.py`, `tools/class_gen/install_concept.py`
- Test: `tools/class_gen/tests/test_create_concept.py`, `tools/class_gen/tests/test_install_concept.py`

**Interfaces:**
- `create_concept.py <label> --run-dir <dir> [--description-file f]` → stages in `<dir>/staging/<cls>/`, runs: `draft_structure` (with `--claude-fallback`) → `find_sources` (quantities = the skeleton's measurement list) → `assemble_manifest` → `staged_manifest_test` → `staged_class_fit_test` → `review` loop (≤ `kMaxReviewRounds = 3`; an objection's `step` reruns that stage and everything after it). Prints ONE final JSON line on stdout: `{"status": "ok"|"failed", "stage": str, "reason": str, "staged_dir": str, "class": str}`; exit 0 iff ok. Refuses (status failed, stage "label") a label whose slug differs from the label text.
- `install_concept.py <staged_dir> --live-ids <comma list>` → id = `max(next_free_agent_id(repo) - 1, max(live_ids)) + 1`; writes id into `[Agent] id` and `[Owns]`; creates `<cls>_concept/bin/<cls>_concept -> ../../countable_concept/bin/countable_concept`, `<cls>_concept/etc/config.toml`; copies the manifest to `common/concept_manifest/<cls>.concept.toml`; appends a row to the registry table in `CONCEPT_AGENT_RECIPE.md`. Refuses if `<cls>_concept/` or the manifest already exists. Prints `{"status","agent","agent_id","reason"}`.
- Both take a `--repo` override (tests run on a temp copy).

- [ ] **Step 1: Failing tests:** `test_stage_failure_stops_pipeline` (fit gate fake fails → status failed, stage "fit_gate", review never called); `test_review_reruns_from_objected_step` (objection step "sources" → find_sources and later stages rerun, draft not); `test_review_budget` (3 rejecting reviews → failed, stage "review", last objections in reason); `test_label_slug_mismatch_refused`; `test_live_ids_are_skipped` (registry max 31, live ids {32, 33} → 34); `test_install_layout` (symlink target, ids in config, manifest copied, registry row present); `test_install_refuses_existing`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit.

### Task 7: LA residual watch (pure) + graph reader

**Files:**
- Create: `language_agent/src/residual_watch.h` (pure, std + Eigen)
- Create: `language_agent/src/residual_facts.h/.cpp` (graph → `ResidualObs`; main thread)
- Test: `language_agent/tests/test_residual_watch.cpp` (add to `tests/run_tests.sh` with the `-isystem /usr/include/eigen3` flags)

**Interfaces:**
- `struct ResidualObs { std::uint64_t id; std::string name; std::uint64_t room_id; std::string room_name; float x, y, w, d, h; Eigen::Matrix2f pos_cov; std::int64_t stamp_ms; };`
- `class ResidualWatch { public: void update(const std::vector<ResidualObs>&, std::int64_t now_ms); [[nodiscard]] std::optional<ResidualObs> candidate() const; void park(std::uint64_t id); void set_busy(bool); };`
- Rule (the stability decision, from the node's own posterior): a node is a candidate when its position standard deviation `sqrt(max eigenvalue of pos_cov)` is smaller than half its smaller box side (the cluster is localised to within itself) in two consecutive updates; never while busy; never a parked id; the oldest qualifying node first.
- `std::vector<ResidualObs> read_residuals(DSR::DSRGraph&, DSR::InnerEigenAPI&)` in `residual_facts.cpp`: `obstacle` nodes named `residual_*`, sizes from `width_m_att/depth_m_att/height_m_att`, pose and `rt_covariance_att` from the parent room RT edge.

- [ ] **Step 1: Failing tests:** `test_localised_twice_is_candidate`, `test_spread_is_not_candidate` (std 0.6 m on a 0.5 m box), `test_parked_never_raised`, `test_busy_suppresses`, `test_oldest_first`.
- [ ] **Step 2–4:** `bash language_agent/tests/run_tests.sh` FAIL → implement → PASS.
- [ ] **Step 5:** Commit.

### Task 8: LA concept loop state machine (pure)

**Files:**
- Create: `language_agent/src/concept_loop.h` (pure, std only)
- Test: `language_agent/tests/test_concept_loop.cpp` (add to `run_tests.sh`)

**Interfaces:**
- `enum class Stage { idle, asked, looking, vlm, creating, installing, starting, confirming, done, failed };`
- `struct VlmAnswer { std::string label; std::string description; };` and `std::expected<VlmAnswer, std::string> parse_vlm_answer(std::string_view json)` — requires non-empty `label`, lower-cased and trimmed.
- `class ConceptLoop` with events returning the next action as `struct Action { enum Kind { none, say, look, ask_vlm, run_create, run_install, start_agent, report } kind; std::string text; };`:
  `on_candidate(const ResidualObs&, now)`, `on_owner_message(std::string_view, bool is_new_message, now)`, `on_look_done(bool ok, std::string why)`, `on_vlm(std::expected<VlmAnswer,std::string>, const std::vector<std::string>& accepted_labels)`, `on_create(json line)`, `on_install(json line)`, `on_agent_started(bool)`, `on_graph(bool object_covers_centre, bool residual_gone, now)`, `on_tick(now)`.
- Confirmation reuses `fleet::kConfirmWindowMs` and the rule that the yes must be a NEW owner message.

- [ ] **Step 1: Failing tests:** `test_yes_must_be_new_message`; `test_label_not_accepted_fails_with_message`; `test_happy_path_sequence` (actions in order: say → look → ask_vlm → run_create → run_install → start_agent → report "done"); `test_create_failure_reports_stage_and_reason`; `test_confirm_timeout_reports_and_keeps_agent` (no stop action emitted; report text names what is missing); `test_done_needs_both_object_and_dissolve`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Commit.

### Task 9: Wire the loop into the LA

**Files:**
- Modify: `language_agent/src/chat_session.h/.cpp` (own a `ResidualWatch`, a `ConceptLoop`, one `QProcess` for the drivers, the run folder)
- Modify: `language_agent/src/specificworker.cpp` (config keys `ConceptLoop.Enabled` (default false), `ConceptLoop.ConfirmTimeoutS` (180), `ConceptLoop.RunsDir` ("etc/concept_runs"), `ConceptLoop.Python` ("python3"))
- Modify: `language_agent/src/CMakeLists.txt` (add `residual_facts.cpp`)
- Modify: `language_agent/etc/config.toml` (the keys above, `Enabled = true` only in the live test)

**Interfaces:**
- Consumes: Tasks 6–8; `CameraGrabber::grab(Camera::front)`; `prepare_image`; the existing move_relative path to turn in place toward the cluster centre; `fleet_policy_` (append the new agent name at runtime) and the existing start path with its heartbeat wait.
- Run folder `<RunsDir>/<YYYYmmdd_HHMMSS>_<label>/`: `residual.json`, `crop.jpg`, `frame.jpg`, `vlm.json`, `create.log` (driver stdout/stderr), `install.json`, `verdict.json`.
- Crop: project the residual box's 8 corners into the ZED image with the `zed` media descriptor's intrinsics and the `zed <- room` transform at ts=0 on the main thread (check the optional); crop = their bounding rectangle grown 20 % and clipped; if no corner projects, send the full frame only.
- VLM prompt (Gemma, image + crop): asks for JSON `{"label": "<retina vocabulary word>", "description": "<one paragraph>"}` and lists retina's `accepted_labels` as the allowed vocabulary.
- Confirmation poll (on the existing digest tick): an `object` node of the new class whose footprint contains the original residual centre, and the original residual id absent from the graph.

- [ ] **Step 1:** Implement the wiring; `cbuild` the LA (`-j8`); `bash language_agent/tests/run_tests.sh` still passes.
- [ ] **Step 2: Dry run without installing** (fleet up in Webots or MuJoCo, `ConceptLoop.Enabled = true`): confirm the LA raises the sofa cluster, waits for a new-message yes, looks, and the run folder has `crop.jpg` showing the sofa and `vlm.json` with label `sofa`. Stop it before install by answering the run's create step with a fake driver (`ConceptLoop.Python` pointing at a stub that prints a failed line).
- [ ] **Step 3:** Commit.

### Task 10: Live end-to-end run and record

**Files:**
- Create: `docs/superpowers/results/2026-12-19-concept-loop-sofa.md`

- [ ] **Step 1:** Preconditions: fleet up (robot_concept, room, retina, residual, controller, the usual concepts, LA last — GPU order); `tools/class_gen/searxng/up.sh`; no `sofa_concept/` and no `common/concept_manifest/sofa.concept.toml`; robot in room_1 with SOFA_0 in view range.
- [ ] **Step 2:** Run the loop; answer yes in a new message. Pass = the spec's success: `sofa_concept` heartbeat, a `sofa` object node covering the cluster centre, residual_concept log `[dissolve] id=<original>`, fleet never stopped (no agent restarted: compare `pgrep -a` before/after).
- [ ] **Step 3:** Write the results doc from the run folder: each stage's outcome, Gemma structure errors vs the Claude review's objections, sources (verified/rejected, Gemma vs Claude), agent id, time per stage, and what failed if anything. Do not commit `sofa_concept/` or the generated manifest (owner decides).
- [ ] **Step 4:** Commit the results doc.
