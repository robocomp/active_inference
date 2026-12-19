# Task 6 report: create_concept.py and install_concept.py

Status: DONE_WITH_CONCERNS.

Files: tools/class_gen/create_concept.py, install_concept.py, tests/test_create_concept.py, tests/test_install_concept.py.
Tests: 188 passed (live deselected); tests were red first (collection errors), then green.

Design: run_pipeline(label, run_dir, stages=...) with stages draft, sources, assemble, manifest_gate, fit_gate, review, all injectable.
Review objections: structure reruns draft onward, sources reruns find_sources onward, numbers reruns assemble onward.
kMaxReviewRounds = 3; after the 3rd rejection it fails at stage "review" with the last objections in reason. A stage exception becomes a failed
stage with the final JSON line. Gate binaries are located via --test-bin-dir or the repo and main-checkout build dirs
(countable_concept/tests/build is where they are actually built); missing binary fails at "manifest_gate"; fit gate uses --half-arc.
Install: id = max(next_free_agent_id-1, max(live))+1; rewrites [Agent] id, [Owns] node and the manifest agent_id; symlink, config, manifest copy;
registry: fills the empty trailing pair of the last row if there is one, else appends a row, and updates "Next free".

Concerns:
1. find_sources.main passes envelope_names(sk) as `names`, whose keys are H/w/d, but find_sources maps TSV rows by W/D/H.
   The driver builds {"W": en["w"], "D": en["d"], "H": en["H"]} instead; find_sources' own main looks buggy for a skeleton whose w/d are not named w/d.
2. Objection texts are only logged (pipeline_log.jsonl) and passed to the stage callables; draft/find_sources/assemble accept no hint, so the real stages ignore them.
3. --description-file is only logged; draft_structure takes no description.
4. The real stages and gates were not run end to end (no Gemma/Claude/network here).
5. The label check requires slug(label) == label, so any capitalised or spaced label is refused, per the brief.
