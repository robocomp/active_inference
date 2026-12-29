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


def test_the_calibration_is_reported_and_does_not_block(tmp_path):
    """Owner 12-28: the gate blocks on what the card controls; the engine's calibration is a number for the developer."""
    r = run(tmp_path, Fakes([OK], fit=(True, "exit 0: ANEES h 1.844 OUTSIDE\nworst error ratio 1.36\nstaged_class_fit_test OK")))
    assert r["status"] == "ok" and r["error_ratio"] == "1.36"
    assert json.loads((tmp_path / "staging/sofa/fit_gate.json").read_text()) == {"error_ratio": "1.36"}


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
    for label in ("Potted Plant", "tv2", "a  b", ""):
        r = run(tmp_path, f, label=label)
    assert r["status"] == "failed" and r["stage"] == "label" and f.calls == []


def test_a_label_of_two_words_keeps_its_words(tmp_path):
    """The folder and the class are the slug; the draft and the search are asked with the words, and the card's class is what Label is written from."""
    f, seen = Fakes([OK]), []
    st = f.stages()
    draft, sources = st["draft"], st["sources"]
    st["draft"] = lambda cls, *a: (seen.append(cls), draft(cls, *a))[1]
    st["sources"] = lambda cls, *a: (seen.append(cls), sources(cls, *a))[1]
    r = cc.run_pipeline("bathroom vanity", tmp_path, stages=st)
    assert r["status"] == "ok" and r["class"] == "bathroom_vanity" and seen == ["bathroom vanity"] * 2
    assert r["staged_dir"] == str(tmp_path / "staging/bathroom_vanity")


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


PARTS_SK = {"class": "bathtub", "rationale": "r", "measurements": [{"quantity": q, "meaning": q, "used_by": ["rim"]} for q in ("tub_w", "tub_d", "basin_w")],
            "parts": [{"name": "rim", "x_f": "{centre}", "y_f": "{centre}", "w_f": "{tub_w}/{tub_w}", "h_f": "{tub_d}/{tub_d}", "z0_f": "{zero}", "z1_f": "{full}"},
                      {"name": "basin", "x_f": "{centre}", "y_f": "{centre}", "w_f": "{basin_w}/{tub_w}", "h_f": "{full}", "z0_f": "{zero}", "z1_f": "{half}"}]}


def _tsv(path, **n):
    path.write_text("quantity\tvalue_m\n" + "".join(f"{q}\t0.5\n" * k for q, k in n.items()))
    return path


def test_parts_sourced(tmp_path):   # the envelope is not a part: only basin_w decides
    assert not cc.parts_sourced(PARTS_SK, _tsv(tmp_path / "a", tub_w=9, tub_d=9, H=9))
    assert not cc.parts_sourced(PARTS_SK, _tsv(tmp_path / "b", basin_w=cc.N_MIN - 1))
    assert cc.parts_sourced(PARTS_SK, _tsv(tmp_path / "c", basin_w=cc.N_MIN))
    assert cc.parts_sourced(cc.box_skeleton(PARTS_SK), _tsv(tmp_path / "d"))


def test_box_keeps_the_envelope_names():   # sources.tsv is written under them
    from assemble_manifest import search_names
    box = cc.box_skeleton(PARTS_SK)
    assert [p["name"] for p in box["parts"]] == ["body"] and search_names(box) == search_names(PARTS_SK)
    assert {m["quantity"] for m in box["measurements"]} == {"tub_w", "tub_d"}


def test_unsourced_parts_become_a_box_before_assembling(tmp_path):
    f, seen = Fakes([OK]), {}
    st = f.stages()
    st["draft"] = lambda *a: (PARTS_SK, {})
    base = st["assemble"]

    def assemble(sk, tsv, staged, prov):
        seen["parts"] = [p["name"] for p in sk["parts"]]
        (staged / "REVIEW.md").write_text("# REVIEW\n")
        return base(sk, tsv, staged, prov)
    st["assemble"] = assemble
    r = cc.run_pipeline("sofa", tmp_path, stages=st)
    staged = Path(r["staged_dir"])
    assert r["status"] == "ok" and r["shape"] == "box" and seen["parts"] == ["body"]
    assert "one solid box" in (staged / "REVIEW.md").read_text()
    assert [p["name"] for p in json.loads((staged / "skeleton.json").read_text())["parts"]] == ["body"]


def test_no_flag_lets_a_failed_gate_through(tmp_path):
    import inspect
    assert not {"accept_failed_fit", "box_only"} & set(inspect.signature(cc.run_pipeline).parameters)


def test_a_numbers_objection_reopens_the_class_size_question(tmp_path):
    """12-28: the bathtub's height came from the cached class prior, so three rounds could not change it."""
    f = Fakes([Review(False, [Objection("numbers", "H too high"), Objection("structure", "no rim")]), OK])
    d = tmp_path / "staging" / "sofa"
    d.mkdir(parents=True)
    (d / "class_prior.json").write_text("{}")
    assert run(tmp_path, f)["status"] == "ok"
    assert not (d / "class_prior.json").exists() and (d / "class_prior_round1.json").exists()
    assert json.loads((d / "class_prior_feedback.json").read_text()) == ["H too high"]


def test_a_sources_objection_keeps_the_class_size_answer(tmp_path):
    f = Fakes([Review(False, [Objection("sources", "bad quote")]), OK])
    d = tmp_path / "staging" / "sofa"
    d.mkdir(parents=True)
    (d / "class_prior.json").write_text("{}")
    run(tmp_path, f)
    assert (d / "class_prior.json").exists() and not (d / "class_prior_feedback.json").exists()


def test_a_size_doubt_is_reported_and_does_not_rerun(tmp_path):
    f = Fakes([Review(True, [Objection("size", "0.47 m is too high \u2013 most are 0.40 m."), Objection("size", "Too deep.")])])
    r = run(tmp_path, f)
    note = "0.47 m is too high \u2013 most are 0.40 m. Too deep."
    assert r["status"] == "ok" and f.calls.count("review") == 1 and r["size_note"] == note
    assert json.loads((tmp_path / "staging/sofa/review_note.json").read_text())["size_note"] == note


def test_an_approved_card_without_doubts_has_an_empty_note(tmp_path):
    assert run(tmp_path, Fakes([OK]))["size_note"] == ""


def test_a_size_doubt_beside_a_real_objection_does_not_choose_the_step(tmp_path):
    f = Fakes([Review(False, [Objection("size", "too high"), Objection("sources", "bad quote")]), OK])
    r = run(tmp_path, f)
    assert r["status"] == "ok" and f.objs["sources"] == [None, "bad quote"] and r["size_note"] == ""


def test_the_result_line_is_plain_utf8(tmp_path, monkeypatch, capsys):
    """The chat's reader does not decode \\uXXXX."""
    monkeypatch.setattr(cc, "run_pipeline", lambda *a, **k: {"status": "ok", "size_note": "0.36\u20130.41"})
    cc.main(["sofa", "--run-dir", str(tmp_path)])
    assert "0.36\u20130.41" in capsys.readouterr().out


def test_the_box_rationale_is_not_cut():
    long = "a reason " * 100
    assert cc.box_skeleton(PARTS_SK | {"rationale": long})["rationale"].endswith(long)


def test_a_round_draft_names_one_quantity_for_width_and_depth(tmp_path):
    """Live 12-29, potted plant: both envelope sides are "footprint", and the box listed it twice, which the validator refuses."""
    import draft_structure as ds
    full = PARTS_SK | {"class": "potted plant", "family": "floor_plant", "mobility": "movable", "alignment_fold": 4, "clearance_face": "none",
                       "model": {"shape": "solid_box", "support": "floor_anchored", "symmetry": "c2v", "opens": "none"},
                       "attachment": {"kind": "none", "face": "none"}}
    box = cc.box_skeleton(json.loads(json.dumps(full).replace("tub_w", "footprint").replace("tub_d", "footprint")))
    assert [(m["quantity"], m["used_by"]) for m in box["measurements"]] == [("footprint", ["body"])]
    ds.validate(box)
