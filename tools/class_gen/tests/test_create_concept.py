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
        def draft(cls, objections, staged):
            self.calls.append("draft"); self.objs["draft"] = objections
            return SK, {"drafted_by": "fake"}

        def sources(cls, sk, tsv, log, objections):
            self.calls.append("sources"); self.objs["sources"] = objections
            Path(tsv).write_text("quantity\tvalue_m\n")
            return {"W": 4}

        def assemble(sk, tsv, staged, prov, objections):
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


def run(tmp_path, f, label="sofa"):
    return cc.run_pipeline(label, tmp_path, stages=f.stages())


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
    assert f.objs["sources"] == ["quote does not say 0.9"]


def test_review_numbers_reruns_assemble_only(tmp_path):
    f = Fakes([Review(False, [Objection("numbers", "H too low")]), OK])
    run(tmp_path, f)
    assert f.calls.count("sources") == 1 and f.calls.count("assemble") == 2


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
