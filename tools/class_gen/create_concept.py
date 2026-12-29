"""Create a staged concept card from a label: draft -> sources -> assemble -> C++ gates -> Claude review loop.

    create_concept.py <label> --run-dir <dir> [--description-file f] [--repo R] [--test-bin-dir D]

Stages in <run-dir>/staging/<cls>/. Prints ONE final JSON line {"status","stage","reason","staged_dir","class"}; exit 0 iff ok.
Every stage is an injectable callable (run_pipeline(stages=...)) so tests run without Gemma, Claude, C++ or network.
A review objection reruns its step and everything after it: structure -> draft, sources -> find_sources, numbers -> find_sources (assemble alone would be a no-op).
A "size" remark reruns nothing: it is carried to the developer as "size_note".
"""
import argparse
import functools
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from assemble_manifest import envelope_names, next_free_agent_id, search_names, slug  # noqa: E402
from predictive import N_MIN  # noqa: E402

REPO = HERE.parents[1]
MAIN_CHECKOUT = Path("/home/pbustos/robocomp/components/active_inference")
kMaxReviewRounds = 3          # budget on Claude review rounds (not a model term)
GATE_TIMEOUT_S = 1800
ORDER = ("draft", "sources", "assemble", "manifest_gate", "fit_gate", "review")
# assemble is deterministic on its inputs, so a "numbers" objection can only change the sources it reads
RERUN_FROM = {"structure": "draft", "sources": "sources", "numbers": "sources"}


def _bin_dirs(repo: Path) -> list[Path]:
    return [r / sub for r in (repo, MAIN_CHECKOUT) for sub in ("countable_concept/build/tests", "countable_concept/tests/build")]


def find_test_bin(bin_dir, name: str):
    """bin_dir: a directory, or None to search the repo and the main checkout. Returns the executable's path or None."""
    dirs = [Path(bin_dir)] if bin_dir else _bin_dirs(REPO)
    for d in dirs:
        p = d / name
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def _run_gate(name: str, args: list, bin_dir):
    exe = find_test_bin(bin_dir, name)
    if exe is None:
        return False, f"{name} binary not found (build countable_concept/tests first; the driver does not build)"
    env = {**os.environ, "LANG": "es_ES.UTF-8"}
    p = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True, env=env, timeout=GATE_TIMEOUT_S)
    tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-8:])
    return p.returncode == 0, f"{name} exit {p.returncode}: {tail}"


def real_manifest_gate(manifest, bin_dir=None):
    return _run_gate("staged_manifest_test", [manifest], bin_dir)


def real_fit_gate(manifest, bin_dir=None):
    # half-arc is THE gate (ledger Ruling 4); the full orbit is a known engine failure
    return _run_gate("staged_class_fit_test", [manifest, "--half-arc"], bin_dir)


def _log(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def real_stages(cls: str, repo: Path, bin_dir, ollama_url: str = None, model: str = None, llm: str = "gemma") -> dict:
    import assemble_manifest
    import class_knowledge
    import claude_fallback
    import draft_structure
    import find_sources
    import review_card

    kw = {k: v for k, v in (("ollama_url", ollama_url), ("model", model)) if v}

    def draft(cls_, description, objections, staged):
        fb = functools.partial(claude_fallback.claude_chat, log_path=Path(staged) / "fallback_log.jsonl")
        if llm == "claude":   # owner 12-19: the agent runs on Claude and Gemma is unloaded; the description came from Claude
            schema = json.loads(draft_structure.SCHEMA_PATH.read_text())
            return draft_structure.draft_structure(cls_, chat=lambda p: fb(p, schema), wait=lambda: None, fallback=fb,
                                                   raw_log=Path(staged) / "draft_raw.jsonl", context=description or None,
                                                   objections=objections, model=claude_fallback.CLAUDE_MODEL)
        return draft_structure.draft_structure(cls_, fallback=fb, raw_log=Path(staged) / "draft_raw.jsonl",
                                               context=description or None, objections=objections, **kw)

    def sources(cls_, sk, tsv, log, feedback):
        # only the envelope is searched; part ratios fall back to the family hyperprior
        if llm == "claude":   # no Gemma page reading: Claude's web search finds the sources
            return find_sources.find_sources(cls_, ["W", "D", "H"], tsv, log, names=search_names(sk), feedback=feedback,
                                             gemma=lambda *a, **k: [])
        draft_structure.wait_for_retina()
        return find_sources.find_sources(cls_, ["W", "D", "H"], tsv, log, names=search_names(sk), feedback=feedback, **kw)

    def assemble(sk, tsv, staged, prov):
        # owner 12-19: the class's own typical size (Claude, label only) is the fallback before the family hyperprior.
        # A failed call leaves the hyperprior in place and says so; it never stops the card.
        try:
            fb = Path(staged) / "class_prior_feedback.json"
            cp = class_knowledge.class_size_prior(cls, cache=Path(staged) / "class_prior.json",
                                                  support=sk["model"]["support"],
                                                  objections=json.loads(fb.read_text(encoding="utf-8")) if fb.exists() else (),
                                                  log_path=Path(staged) / "class_prior_log.jsonl")
        except Exception as e:
            print(f"[class prior] unavailable ({type(e).__name__}: {e}); family hyperprior only", file=sys.stderr)
            cp = None
        return assemble_manifest.assemble(sk, tsv, staged, agent_id=next_free_agent_id(repo), provenance=prov, class_prior=cp)

    def review(staged, tsv, log):
        return review_card.review(staged, tsv, log_path=log)

    return dict(draft=draft, sources=sources, assemble=assemble,
                manifest_gate=lambda m: real_manifest_gate(m, bin_dir),
                fit_gate=lambda m: real_fit_gate(m, bin_dir), review=review)


def _part_quantities(sk: dict) -> set[str]:
    if not sk.get("parts"):
        return set()
    return {m["quantity"] for m in sk.get("measurements", [])} - set(envelope_names(sk).values())


def parts_sourced(sk: dict, tsv) -> bool:
    """Every size the parts need beyond the envelope has enough verified rows to be fitted. (The search covers the envelope only, so a
    drafted card with parts normally answers no.)"""
    rows = [l.split("\t")[0] for l in Path(tsv).read_text(encoding="utf-8").splitlines()[1:]]
    return all(rows.count(q) >= N_MIN for q in _part_quantities(sk))


BOX_NOTE = ("\n## Shape: one solid box\n\nThe sizes of the drafted parts have no source, so they were replaced by one solid box over the whole "
            "envelope. This is the rule for such a card, not a test. [shape].layer_spread_m carries how far the real object departs from the box.\n")


def box_skeleton(sk: dict) -> dict:
    """The draft with its parts replaced by ONE solid box over the envelope (spec 2026-12-27). The envelope keeps the names the draft gave
    it: sources.tsv is written under them. w_f / h_f divide the envelope by itself, which is how envelope_names reads it."""
    en = envelope_names(sk)
    body = {"name": "body", "x_f": "{centre}", "y_f": "{centre}", "w_f": f"{{{en['w']}}}/{{{en['w']}}}",
            "h_f": f"{{{en['d']}}}/{{{en['d']}}}", "z0_f": "{zero}", "z1_f": "{full}"}
    out = dict(sk)
    out["parts"] = [body]
    sides = {en["w"]: "envelope width (m)", en["d"]: "envelope depth (m)"}   # H is always the family quantity
    if en["w"] == en["d"]:   # a round thing (a plant) is drafted with one quantity for both sides
        sides = {en["w"]: "envelope width and depth (m)"}
    out["measurements"] = [{"quantity": q, "meaning": m, "used_by": ["body"]} for q, m in sides.items()]
    out["rationale"] = "one solid box, the drafted parts have no sourced sizes; " + str(sk.get("rationale", ""))
    return out


# The cards for such classes are written and checked (assemble_manifest.rests_on_block); the engine is what is missing. Remove with the
# next engine version that passes docs/superpowers/results/2026-12-29-one-summary-for-all-supports.md.
kNoRestingClass = ("a {} that stands on other objects cannot be learned yet: this engine version does not decide reliably which surface "
                   "an object stands on")


def run_pipeline(label: str, run_dir, stages: dict | None = None, repo: Path = REPO, bin_dir=None,
                 description_file=None, ollama_url: str | None = None, model: str | None = None,
                 llm: str = "gemma") -> dict:
    cls = slug(label)
    staged = Path(run_dir) / "staging" / cls
    res = {"status": "failed", "stage": "", "reason": "", "staged_dir": str(staged), "class": cls}

    def fail(stage, reason):
        res.update(stage=stage, reason=reason)
        return res

    if not cls or cls.replace("_", " ") != label:   # the folder is the slug; the detector's label must be readable back from it
        return fail("label", f"label {label!r} is not lower-case words with single spaces (slug {cls!r})")
    try:
        stages = stages or real_stages(cls, Path(repo), bin_dir, ollama_url, model, llm)
        staged.mkdir(parents=True, exist_ok=True)
        log = staged / "pipeline_log.jsonl"
        description = Path(description_file).read_text(encoding="utf-8").strip() if description_file else ""
    except Exception as e:
        return fail("setup", f"{type(e).__name__}: {e}")
    tsv = staged / "sources.tsv"
    st: dict = {"objections": {"draft": [], "sources": []}}
    start = 0
    last_objs: list[str] = []
    for round_ in range(1, kMaxReviewRounds + 1):
        for name in ORDER[start:]:
            obj = st["objections"].get(name, [])
            try:
                if name == "draft":
                    # the description (VLM free text) never reaches Claude: draft gets it apart from the objections
                    _log(log, {"round": round_, "stage": "draft", "description": description or None, "objections": obj})
                    st["sk"], st["prov"] = stages["draft"](label, description or None, list(obj), staged)
                    (staged / "skeleton.json").write_text(json.dumps(st["sk"], indent=2) + "\n", encoding="utf-8")
                    if st["sk"].get("model", {}).get("support") == "rests_on":
                        return fail("support", kNoRestingClass.format(label))
                elif name == "sources":
                    feedback = " | ".join(obj) or None
                    _log(log, {"round": round_, "stage": "sources", "feedback": feedback})
                    st["counts"] = stages["sources"](label, st["sk"], tsv, staged / "sources_log.jsonl", feedback)
                elif name == "assemble":
                    boxed = not parts_sourced(st["sk"], tsv)
                    sk = box_skeleton(st["sk"]) if boxed else st["sk"]
                    res["shape"] = "box" if boxed else "parts"
                    (staged / "skeleton.json").write_text(json.dumps(sk, indent=2) + "\n", encoding="utf-8")
                    st["manifest"] = stages["assemble"](sk, tsv, staged, st["prov"])
                    if boxed:
                        with open(staged / "REVIEW.md", "a", encoding="utf-8") as f:
                            f.write(BOX_NOTE)
                elif name in ("manifest_gate", "fit_gate"):
                    ok, why = stages[name](st["manifest"])
                    _log(log, {"round": round_, "stage": name, "ok": ok, "reason": why})
                    if not ok:
                        return fail(name, why)
                    if name == "fit_gate":   # the engine's calibration on this card: reported to the developer, never a gate (owner 12-28)
                        m = re.search(r"^worst error ratio (\d+\.\d+)$", why, re.M)
                        res["error_ratio"] = m[1] if m else ""
                        (staged / "fit_gate.json").write_text(json.dumps({"error_ratio": res["error_ratio"]}) + "\n", encoding="utf-8")
                else:
                    rv = stages["review"](staged, tsv, staged / "review_log.jsonl")
                    last_objs = [f"{o.step}: {o.text}" for o in rv.objections]
                    _log(log, {"round": round_, "stage": "review", "approve": rv.approve, "objections": last_objs})
                    if rv.approve:
                        res["size_note"] = " ".join(" ".join(o.text for o in rv.objections if o.step == "size").split())
                        (staged / "review_note.json").write_text(json.dumps({"size_note": res["size_note"]}) + "\n", encoding="utf-8")
                        res.update(status="ok", stage="review", reason=f"approved in round {round_}")
                        return res
                    if round_ == kMaxReviewRounds:
                        return fail("review", f"not approved after {kMaxReviewRounds} rounds; last objections: " + " | ".join(last_objs))
                    steps = [RERUN_FROM[o.step] for o in rv.objections if o.step in RERUN_FROM] or ["sources"]
                    if wrong := [o.text for o in rv.objections if o.step == "numbers"]:   # without sources the sizes are the class prior's: ask again
                        if (cp := staged / "class_prior.json").exists():
                            cp.rename(staged / f"class_prior_round{round_}.json")
                        (staged / "class_prior_feedback.json").write_text(json.dumps(wrong) + "\n", encoding="utf-8")
                    start = min(ORDER.index(s) for s in steps)
                    st["objections"] = {s: [o.text for o in rv.objections if RERUN_FROM.get(o.step) == s] for s in ("draft", "sources")}
            except Exception as e:   # a stage crash is a failed stage, never a traceback with no final line
                return fail(name, f"{type(e).__name__}: {e}")
    return fail("review", "no rounds ran")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("label")
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--description-file", type=Path)
    ap.add_argument("--ollama-url", default=None, help="Ollama base URL for the draft and source stages (default: draft_structure.OLLAMA)")
    ap.add_argument("--model", default=None, help="Ollama model for the draft and source stages (default: draft_structure.MODEL)")
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--test-bin-dir", type=Path, default=None,
                    help="dir holding staged_manifest_test and staged_class_fit_test (default: the repo's and the main checkout's test build dirs)")
    ap.add_argument("--llm", choices=["gemma", "claude"], default="gemma",
                    help="the model for the draft and source stages: local Gemma (default) or Claude (when Gemma is unloaded)")
    a = ap.parse_args(argv)
    res = run_pipeline(a.label, a.run_dir, repo=a.repo, bin_dir=a.test_bin_dir, description_file=a.description_file,
                       ollama_url=a.ollama_url, model=a.model, llm=a.llm)
    print(json.dumps(res, ensure_ascii=False))   # the chat's reader does not decode \\uXXXX
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
