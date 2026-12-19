import copy
import json
import re
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import claude_fallback as cf  # noqa: E402
import draft_structure as ds  # noqa: E402

FX = Path(__file__).parent / "fixtures"
EX = [ds.MANIFEST_DIR / "chair.concept.toml"]
OK = (FX / "gemma_toilet_ok.json").read_text()


class FakeClient:
    def __init__(self, text=OK, stop_reason="end_turn", stop_details=None):
        self.kw, self.calls = None, 0
        self._r = types.SimpleNamespace(
            content=[types.SimpleNamespace(type="text", text=text)], stop_reason=stop_reason,
            stop_details=stop_details, usage=types.SimpleNamespace(input_tokens=11, output_tokens=22))
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.kw, self.calls = kw, self.calls + 1
        return self._r


def bad(p):
    return "not json"


def schema():
    return json.loads(ds.SCHEMA_PATH.read_text())


def fb_for(client, log=None):
    return lambda prompt, sch: cf.claude_chat(prompt, sch, client=client, log_path=log)


def test_fallback_used_after_gemma_exhausted(tmp_path):
    n, c = [], FakeClient()
    def gemma(p):
        n.append(p)
        return "bad"
    log = tmp_path / "fallback_log.jsonl"
    sk, prov = ds.draft_structure("toilet", EX, chat=gemma, fallback=fb_for(c, log))
    assert len(n) == 3 and c.calls == 1
    assert prov == {"drafted_by": "claude-opus-5-5", "gemma_attempts": 3} and "_drafted_by" not in sk
    rec = json.loads(log.read_text())
    assert rec["ok"] and rec["usage"]["output_tokens"] == 22 and "prompt" not in rec


def test_fallback_not_used_when_gemma_ok():
    c = FakeClient()
    sk, prov = ds.draft_structure("toilet", EX, chat=lambda p: OK, fallback=fb_for(c))
    assert c.calls == 0 and prov == {"drafted_by": "gemma4:26b"}


def test_fallback_output_still_validated():
    d = json.loads(OK)
    d["parts"][0]["w_f"] = 0.73
    with pytest.raises(ds.SkeletonError) as e:
        ds.draft_structure("toilet", EX, chat=bad, fallback=fb_for(FakeClient(json.dumps(d))))
    assert e.value.field == "parts[0].w_f"


def test_refusal_raises(tmp_path):
    c = FakeClient("", "refusal", types.SimpleNamespace(category="x", explanation="no"))
    log = tmp_path / "l.jsonl"
    with pytest.raises(cf.FallbackRefused, match="category='x'"):
        ds.draft_structure("toilet", EX, chat=bad, fallback=fb_for(c, log))
    assert json.loads(log.read_text())["ok"] is False


def test_max_tokens_raises():
    with pytest.raises(cf.FallbackError):
        cf.claude_chat("p", schema(), client=FakeClient("{", "max_tokens"))


def test_missing_sdk_or_credential_raises_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # import raises ImportError
    with pytest.raises(cf.FallbackUnavailable, match="not installed"):
        cf.claude_chat("p", schema())
    def boom():
        raise RuntimeError("secret-looking detail")
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(__version__="2.18.0", Anthropic=boom))
    with pytest.raises(cf.FallbackUnavailable, match="credential") as e:
        cf.claude_chat("p", schema())
    assert "secret-looking" not in str(e.value)


def test_request_shape():
    c = FakeClient()
    cf.claude_chat("hello", schema(), client=c)
    kw = c.kw
    assert kw["model"] == "claude-opus-5-5" and kw["max_tokens"] == 16000
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["output_config"]["effort"] == "low"
    assert "$comment" not in kw["output_config"]["format"]["schema"]
    assert "properties" in kw["output_config"]["format"]["schema"]
    assert kw["betas"] == ["server-side-fallback-2026-07-01"] and kw["fallbacks"] == "default"
    assert not {"thinking", "tools", "tool_choice", "stream"} & set(kw)


def test_prompt_has_no_world_paths():
    p = ds.build_prompt("toilet", [ds.MANIFEST_DIR / f"{c}.concept.toml" for c in ds.EXAMPLE_CLASSES if c != "toilet"])
    assert "worlds/" not in p and ".wbt" not in p
    assert not re.search(r"room_\d|\bShadow\b|/home/", p)


def test_review_provenance_line():
    import assemble_manifest as am
    assert am._drafted_by(None) == "gemma4:26b"
    assert am._drafted_by({"drafted_by": "claude-opus-5-5", "gemma_attempts": 3}) == \
        "gemma4:26b | claude-opus-5-5 (fallback after 3 Gemma attempts)"


def test_comment_stripped_at_every_level():
    sch = {"$comment": "a", "properties": {"x": {"$comment": "b", "type": "string"}, "l": [{"$comment": "c", "k": 1}]}}
    assert cf.request_schema(sch) == {"properties": {"x": {"type": "string"}, "l": [{"k": 1}]}}


def test_other_type_error_propagates_and_old_sdk_maps():
    class C:
        def __init__(self, msg):
            def create(**kw):
                raise TypeError(msg)
            self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=create))
    with pytest.raises(TypeError, match="boom"):
        cf.claude_chat("p", schema(), client=C("boom"))
    with pytest.raises(cf.FallbackUnavailable):
        cf.claude_chat("p", schema(), client=C("create() got an unexpected keyword argument 'output_config'"))


def _sdk_errors():
    """Real SDK exception instances when anthropic is importable, else look-alike fakes (installed into sys.modules)."""
    try:
        import anthropic
        import httpx2 as httpx
    except ImportError:
        try:
            import anthropic
            import httpx
        except ImportError:
            anthropic = None
    if anthropic is None:
        return None, None
    req = httpx.Request("POST", "https://example.invalid/v1/messages")
    resp = httpx.Response(429, request=req)
    return anthropic, [anthropic.APIConnectionError(request=req),
                       anthropic.RateLimitError("rate", response=resp, body=None),
                       anthropic.APIStatusError("status", response=resp, body=None)]


def _client_raising(exc):
    def create(**kw):
        raise exc
    return types.SimpleNamespace(beta=types.SimpleNamespace(messages=types.SimpleNamespace(create=create)))


def test_typed_sdk_errors_map_to_fallback_error(monkeypatch):
    sdk, errs = _sdk_errors()
    if sdk is None:  # import failed: fakes only
        class RateLimitError(Exception):
            pass
        fake = types.SimpleNamespace(APIConnectionError=type("APIConnectionError", (Exception,), {}),
                                     RateLimitError=RateLimitError, APIStatusError=type("APIStatusError", (Exception,), {}))
        monkeypatch.setitem(sys.modules, "anthropic", fake)
        errs = [RateLimitError("x")]
    for e in errs:
        with pytest.raises(cf.FallbackError, match=type(e).__name__):
            cf.claude_chat("p", schema(), client=_client_raising(e))
    with pytest.raises(ValueError):
        cf.claude_chat("p", schema(), client=_client_raising(ValueError("y")))


def test_old_sdk_major_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(__version__="0.37.1", Anthropic=lambda: 1 / 0))
    with pytest.raises(cf.FallbackUnavailable, match="too old"):
        cf.claude_chat("p", schema())
