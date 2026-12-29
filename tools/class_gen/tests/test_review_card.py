import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import assemble_manifest as am  # noqa: E402
import review_card as rc  # noqa: E402

SKELETON = Path(__file__).parent / "fixtures" / "gemma_toilet_ok.json"
SOURCES = Path(__file__).parent / "fixtures" / "toilet_roundtrip.tsv"
FORBIDDEN = ("/home", "pbustos", "robocomp", "SECRET_CONFIG", "SECRET_OTHER")


class FakeClient:
    def __init__(self, reply):
        self.kw = None
        r = types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=json.dumps(reply))],
                                  stop_reason="end_turn", stop_details=None, usage=None)
        self._r = r
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.kw = kw
        return self._r


def staged(tmp_path):
    d = tmp_path / "stage"
    (d / "etc").mkdir(parents=True)
    (d / "sofa.concept.toml").write_text("CARD_TOML sofa\n")
    (d / "numbers.json").write_text('{"W": 0.9}')
    (d / "REVIEW.md").write_text("REVIEW_TEXT")
    (d / "etc" / "config.toml").write_text("SECRET_CONFIG")
    (d / "other.txt").write_text("SECRET_OTHER")
    t = tmp_path / "sources.tsv"
    t.write_text("quantity\tquote\nW\tWidth 90 cm\n")
    return d, t


def test_payload_is_card_and_sources_only(tmp_path):
    d, t = staged(tmp_path)
    c = FakeClient({"approve": True, "objections": []})
    rc.review(d, t, client=c)
    p = c.kw["messages"][0]["content"]
    for ok in ("CARD_TOML sofa", '"W": 0.9', "REVIEW_TEXT", "Width 90 cm"):
        assert ok in p
    for bad in FORBIDDEN:
        assert bad not in p
    assert str(tmp_path) not in p


def test_a_real_card_sends_no_rationale_and_no_local_file(tmp_path):
    """The rationale may repeat what the picture shows, and the notes on what was not generated name files of this project."""
    sk = json.loads(SKELETON.read_text())
    sk["rationale"] = "RATIONALE beside a blue towel"
    am.assemble(sk, SOURCES, tmp_path / "out", agent_id=99)
    c = FakeClient({"approve": True, "objections": []})
    rc.review(tmp_path / "out", SOURCES, client=c)
    p = c.kw["messages"][0]["content"]
    for bad in ("RATIONALE", "blue towel", "concept_agents.sh", "config.toml", "object_priors", "tools/", ".py", "countable_concept"):
        assert bad not in p, bad
    notes = (tmp_path / "out" / "NOTES.md").read_text(encoding="utf-8")   # kept here, for the developer
    assert "RATIONALE beside a blue towel" in notes and "concept_agents.sh" in notes


def test_parses_objections(tmp_path):
    d, t = staged(tmp_path)
    c = FakeClient({"approve": False, "objections": [{"step": "numbers", "text": "too wide"}]})
    r = rc.review(d, t, client=c)
    assert r == rc.Review(False, [rc.Objection("numbers", "too wide")])


def test_approve_with_objections_is_not_approval(tmp_path):
    d, t = staged(tmp_path)
    c = FakeClient({"approve": True, "objections": [{"step": "sources", "text": "x"}]})
    assert rc.review(d, t, client=c).approve is False


def test_unknown_step_fails_fast(tmp_path):
    d, t = staged(tmp_path)
    c = FakeClient({"approve": False, "objections": [{"step": "colour", "text": "x"}]})
    with pytest.raises(ValueError, match="colour"):
        rc.review(d, t, client=c)


def test_main_exit_codes(tmp_path, monkeypatch, capsys):
    d, t = staged(tmp_path)
    monkeypatch.setattr(rc, "review", lambda *a, **k: rc.Review(True, []))
    assert rc.main([str(d), str(t)]) == 0
    monkeypatch.setattr(rc, "review", lambda *a, **k: rc.Review(False, [rc.Objection("numbers", "x")]))
    assert rc.main([str(d), str(t)]) == 1
    assert '"numbers"' in capsys.readouterr().out


def test_the_reviewer_knows_the_box_rule(tmp_path):
    assert "replaced by one solid box" in rc.INSTRUCTIONS and "layer_spread_m may also come from model knowledge" in rc.INSTRUCTIONS


def test_a_size_doubt_does_not_block_but_is_kept(tmp_path):
    """Owner 12-28: the review blocks on structure, sources and other numbers; a doubt about the typical size goes to the developer."""
    d, t = staged(tmp_path)
    c = FakeClient({"approve": False, "objections": [{"step": "size", "text": "0.47 m is too high."}]})
    r = rc.review(d, t, client=c)
    assert r.approve is True and r.objections == [rc.Objection("size", "0.47 m is too high.")]


@pytest.mark.parametrize("step", ["structure", "sources", "numbers"])
def test_every_other_objection_still_blocks_beside_a_size_doubt(tmp_path, step):
    d, t = staged(tmp_path)
    c = FakeClient({"approve": True, "objections": [{"step": "size", "text": "a"}, {"step": step, "text": "b"}]})
    assert rc.review(d, t, client=c).approve is False


def test_a_refusal_without_a_reason_is_not_approval(tmp_path):
    d, t = staged(tmp_path)
    assert rc.review(d, t, client=FakeClient({"approve": False, "objections": []})).approve is False


def test_the_reviewer_is_told_what_a_size_doubt_is():
    assert "- size:" in rc.INSTRUCTIONS and "size" in rc.SCHEMA["properties"]["objections"]["items"]["properties"]["step"]["enum"]
