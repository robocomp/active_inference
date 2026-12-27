import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review_card as rc  # noqa: E402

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


def test_box_only_note_reaches_the_reviewer_only_when_set(tmp_path):
    d, t = staged(tmp_path)
    assert "BOX-ONLY TEST CARD" not in rc._payload(d, t)
    assert "BOX-ONLY TEST CARD" in rc._payload(d, t, box_only=True)
