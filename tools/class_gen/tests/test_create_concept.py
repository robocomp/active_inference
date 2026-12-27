import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import create_concept as cc  # noqa: E402
from review_card import Objection, Review  # noqa: E402

SK = {"class": "sofa", "parts": []}


class Fakes:
    def __init__(self, reviews, fit=(True, "ok")):
        self.calls, self.reviews, self.fit, self.objs = [], list(reviews), fit, {}

    def stages(self):
        def draft(cls, description, objections, staged):
            self.calls.append("draft"); self.objs.setdefault("draft", []).append((description, objections))
            return SK, {"drafted_by": "fake"}

        def sources(cls, sk, tsv, log, feedback):
            self.calls.append("sources"); self.objs.setdefault("sources", []).append(feedback)
            Path(tsv).write_text("quantity\tvalue_m\n")
            return {"W": 4}

        def assemble(sk, tsv, staged, prov):
            self.calls.append("assemble")
            p = Path(staged) / "sofa.concept.toml"
            p.write_text("x")
            return p

        def manifest_gate(manifest):
            self.calls.append("manifest_gate"); return True, "ok"

        def fit_gate(manifest):
            self.calls.append("fit_gate"); return self.fit

        def review(staged, tsv, log):
            self.calls.append("review"); return self.reviews.pop(0)
        return dict(draft=draft, sources=sources, assemble=assemble, manifest_gate=manifest_gate,
                    fit_gate=fit_gate, review=review)


OK = Review(True, [])


def run(tmp_path, f, label="sofa", **kw):
    return cc.run_pipeline(label, tmp_path, stages=f.stages(), **kw)


def test_ok_path(tmp_path):
    f = Fakes([OK])
    r = run(tmp_path, f)
    assert r["status"] == "ok" and r["class"] == "sofa"
    assert f.calls == ["draft", "sources", "assemble", "manifest_gate", "fit_gate", "review"]
    assert Path(r["staged_dir"]) == tmp_path / "staging" / "sofa"


def test_stage_failure_stops_pipeline(tmp_path):
    f = Fakes([OK], fit=(False, "H outside band"))
    r = run(tmp_path, f)
    assert r["status"] == "failed" and r["stage"] == "fit_gate" and "H outside" in r["reason"]
    assert "review" not in f.calls


def test_review_reruns_from_objected_step(tmp_path):
    f = Fakes([Review(False, [Objection("sources", "quote does not say 0.9")]), OK])
    r = run(tmp_path, f)
    assert r["status"] == "ok"
    assert f.calls.count("draft") == 1 and f.calls.count("sources") == 2 and f.calls.count("fit_gate") == 2
    assert f.objs["sources"] == [None, "quote does not say 0.9"]


def test_review_numbers_reruns_from_sources(tmp_path):
    f = Fakes([Review(False, [Objection("numbers", "H too low")]), OK])
    run(tmp_path, f)
    assert f.calls.count("draft") == 1 and f.calls.count("sources") == 2 and f.calls.count("assemble") == 2
    assert f.objs["sources"] == [None, "H too low"]


def test_structure_objection_and_description_reach_draft(tmp_path):
    d = tmp_path / "desc.txt"
    d.write_text("a three-seat sofa\n")
    f = Fakes([Review(False, [Objection("structure", "no armrests")]), OK])
    run(tmp_path, f, description_file=d)
    first, second = f.objs["draft"]
    assert first == ("a three-seat sofa", [])
    assert second == ("a three-seat sofa", ["no armrests"])


def test_setup_failure_is_a_failed_result(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise ImportError("no anthropic")
    monkeypatch.setattr(cc, "real_stages", boom)
    r = cc.run_pipeline("sofa", tmp_path)
    assert r["status"] == "failed" and r["stage"] == "setup" and "no anthropic" in r["reason"]
    monkeypatch.setattr(sys, "argv", ["x"])
    assert cc.main(["sofa", "--run-dir", str(tmp_path)]) == 1
    assert len(capsys.readouterr().out.strip().splitlines()) == 1


def test_review_budget(tmp_path):
    rej = [Review(False, [Objection("numbers", f"bad {i}")]) for i in range(3)]
    f = Fakes(rej)
    r = run(tmp_path, f)
    assert r["status"] == "failed" and r["stage"] == "review" and "bad 2" in r["reason"]
    assert f.calls.count("review") == cc.kMaxReviewRounds == 3


def test_label_slug_mismatch_refused(tmp_path):
    f = Fakes([OK])
    r = run(tmp_path, f, label="potted plant")
    assert r["status"] == "failed" and r["stage"] == "label" and f.calls == []


def test_missing_gate_binaries(tmp_path):
    r = cc.find_test_bin(tmp_path / "nope", "staged_manifest_test")
    assert r is None
    ok, why = cc.real_manifest_gate(tmp_path / "x.toml", tmp_path / "nope")
    assert not ok and "staged_manifest_test" in why


def test_ollama_url_and_model_reach_the_stage_calls(tmp_path, monkeypatch):
    import draft_structure, find_sources
    seen = {}

    def fake_draft(cls, **kw):
        seen["draft"] = (kw["ollama_url"], kw["model"]); return SK, {}

    def fake_find(cls, q, tsv, log, **kw):
        seen["sources"] = (kw["ollama_url"], kw["model"]); return {}
    monkeypatch.setattr(draft_structure, "draft_structure", fake_draft)
    monkeypatch.setattr(find_sources, "find_sources", fake_find)
    monkeypatch.setattr(draft_structure, "wait_for_retina", lambda: None)
    st = cc.real_stages("sofa", tmp_path, None, "http://h:1", "m1")
    st["draft"]("sofa", "d", [], tmp_path)
    st["sources"]("sofa", {"class": "sofa", "parts": []}, tmp_path / "t.tsv", tmp_path / "l", None)
    assert seen == {"draft": ("http://h:1", "m1"), "sources": ("http://h:1", "m1")}
    # standalone: nothing forced
    seen.clear()
    st = cc.real_stages("sofa", tmp_path, None)
    monkeypatch.setattr(draft_structure, "draft_structure", lambda cls, **kw: seen.update(kw) or (SK, {}))
    st["draft"]("sofa", "d", [], tmp_path)
    assert "ollama_url" not in seen and "model" not in seen


def test_accept_failed_fit_carries_on_and_flags(tmp_path):
    """TEST ONLY flag (owner 12-19): a failed fit gate is flagged in REVIEW.md and the pipeline reaches the review."""
    f = Fakes([OK], fit=(False, "ANEES H 4.901 OUTSIDE"))
    staged = tmp_path / "staging" / "sofa"
    staged.mkdir(parents=True)
    (staged / "REVIEW.md").write_text("# REVIEW\n", encoding="utf-8")
    r = run(tmp_path, f, accept_failed_fit=True)
    assert r["status"] == "ok" and r.get("fit_gate") == "failed_accepted" and "review" in f.calls
    assert "synthetic-fit gate FAILED" in (staged / "REVIEW.md").read_text(encoding="utf-8")
