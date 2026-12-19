import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import find_sources as fs  # noqa: E402
import predictive  # noqa: E402
from verify_sources import Candidate  # noqa: E402

QUOTE = "Width 90 cm, Depth 85 cm, Height 80 cm"
FORBIDDEN = ("robot", "shadow", "webots", "/home", "localhost", "pbustos", "robocomp", "http")


def urls(n, tag="a"):
    return [f"https://shop{i}.example.com/{tag}" for i in range(n)]


def fake_search(rs):
    qs = []

    def search(query, **kw):
        qs.append(query)
        return [{"url": u, "title": "t", "content": "c"} for u in rs]
    search.queries = qs
    return search


def fake_fetch(page_urls):
    return lambda url, timeout_s=15.0: QUOTE + " end" if url in page_urls else (_ for _ in ()).throw(OSError("x"))


def cand(u, q, by="gemma"):
    return Candidate(u, "Maker", "Prod", QUOTE, q, by)


def make_gemma(per_q):
    """per_q: {quantity: number of urls it gets verifiable candidates from}."""
    calls = []

    def gemma(cls, quantities, pages, **kw):
        calls.append(list(quantities))
        return [cand(p["url"], q) for q, n in per_q.items() for p in pages[:n] if q in quantities]
    gemma.calls = calls
    return gemma


def make_claude(rs):
    calls = []

    def claude(cls, quantities, **kw):
        calls.append(list(quantities))
        return [cand(u, q, "claude") for q in quantities for u in rs]
    claude.calls = calls
    return claude


def run(tmp_path, gemma, claude, rs=None, quantities=("W", "D", "H"), names=None, search=None):
    rs = rs or urls(6)
    extra = urls(6, "claude")
    search = search or fake_search(rs)
    out = fs.find_sources("sofa", list(quantities), tmp_path / "o.tsv", tmp_path / "l.jsonl", search=search,
                          gemma=gemma, claude=claude, fetch=fake_fetch(set(rs) | set(extra)), names=names)
    return out, search


def rows(tmp_path):
    lines = (tmp_path / "o.tsv").read_text().splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, ln.split("\t"))) for ln in lines[1:]]


def test_gemma_enough_no_claude(tmp_path):
    claude = make_claude(urls(6, "claude"))
    out, _ = run(tmp_path, make_gemma({"W": 4, "D": 4, "H": 4}), claude)
    assert out == {"W": 4, "D": 4, "H": 4}
    assert claude.calls == []
    r = rows(tmp_path)
    assert len(r) == 12
    for q in "WDH":
        assert sum(x["quantity"] == q for x in r) == 4


def test_claude_fallback_only_for_short_quantities(tmp_path):
    claude = make_claude(urls(6, "claude"))
    out, _ = run(tmp_path, make_gemma({"W": 4, "D": 4, "H": 1}), claude)
    assert claude.calls == [["H"]]
    assert out["W"] == 4 and out["D"] == 4 and out["H"] == 1 + 6
    assert predictive.N_MIN == 4


def test_names_map_applied_to_tsv(tmp_path):
    claude = make_claude([])
    out, _ = run(tmp_path, make_gemma({"W": 4, "D": 4, "H": 4}), claude, names={"W": "w_seat", "D": "d_seat", "H": "H"})
    assert {x["quantity"] for x in rows(tmp_path)} == {"w_seat", "d_seat", "H"}
    assert set(out) == {"W", "D", "H"}


def test_candidates_for_unrequested_quantity_dropped(tmp_path):
    g = make_gemma({"W": 4, "D": 4, "H": 4})
    out, _ = run(tmp_path, lambda c, q, p, **kw: g(c, ["W", "D", "H"], p) , make_claude([]), quantities=("W",))
    assert {x["quantity"] for x in rows(tmp_path)} == {"W"}


def test_queries_are_generic(tmp_path):
    _, search = run(tmp_path, make_gemma({"W": 4, "D": 4, "H": 4}), make_claude([]))
    assert search.queries
    for q in search.queries:
        assert q.startswith("sofa")
        for bad in FORBIDDEN:
            assert bad not in q.lower()
    assert any("width" in q for q in search.queries) and any("height" in q for q in search.queries)


def test_log_records_rejections(tmp_path):
    rs = urls(6)

    def gemma(cls, quantities, pages, **kw):
        return [Candidate(pages[0]["url"], "M", "P", "Width 91 cm, Depth 1 cm", "W", "gemma")]
    run(tmp_path, gemma, make_claude([]), rs=rs)
    recs = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text().splitlines()]
    verdicts = [r for r in recs if r.get("kind") == "verdict" and not r["ok"]]
    assert verdicts and verdicts[0]["reason"] == "quote_absent"
    assert any(r.get("kind") == "query" for r in recs)
    assert any(r.get("kind") == "candidate" for r in recs)


def test_dedupe_by_url_and_quantity(tmp_path):
    def gemma(cls, quantities, pages, **kw):
        return [cand(pages[0]["url"], "W")] * 3
    out, _ = run(tmp_path, gemma, make_claude([]), quantities=("W",))
    assert out["W"] == 1


def test_claude_failure_does_not_abort(tmp_path):
    def claude(cls, quantities, **kw):
        raise fs.FallbackError("boom")
    out, _ = run(tmp_path, make_gemma({"W": 4, "D": 4, "H": 1}), claude)
    assert out["H"] == 1


# ---- gemma_candidates / claude_candidates with fakes
def test_gemma_candidates_prompt_and_schema():
    seen = []

    def chat(prompt, schema):
        seen.append((prompt, schema))
        return json.dumps({"candidates": [{"url": "u", "maker": "m", "product": "p", "quote": "W 1 cm", "quantity": "W"}]})
    pages = [{"url": "u", "title": "t", "text": "x" * 50000}]
    out = fs.gemma_candidates("sofa", ["W"], pages, chat=chat)
    assert out == [Candidate("u", "m", "p", "W 1 cm", "W", "gemma")]
    prompt, schema = seen[0]
    assert "character for character" in prompt and "never compute" in prompt.lower()
    assert len(prompt) < 20000  # page text trimmed
    assert schema["type"] == "object"
    for bad in FORBIDDEN[:3]:
        assert bad not in prompt.lower()


def test_gemma_candidates_bad_json_is_skipped():
    out = fs.gemma_candidates("sofa", ["W"], [{"url": "u", "title": "t", "text": "x"}], chat=lambda p, s: "not json")
    assert out == []


class FakeClient:
    def __init__(self, text):
        self.kw = []
        r = types.SimpleNamespace(
            content=[types.SimpleNamespace(type="server_tool_use"), types.SimpleNamespace(type="web_search_tool_result"),
                     types.SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn", stop_details=None, usage=types.SimpleNamespace(input_tokens=1, output_tokens=2))
        self._r = r
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.kw.append(kw)
        return self._r


def test_claude_candidates_generic_request(tmp_path):
    text = json.dumps({"candidates": [{"url": "u", "maker": "m", "product": "p", "quote": "H 80 cm", "quantity": "H"}]})
    c = FakeClient(text)
    out = fs.claude_candidates("sofa", ["H"], client=c, log_path=tmp_path / "c.jsonl")
    assert out == [Candidate("u", "m", "p", "H 80 cm", "H", "claude")]
    kw = c.kw[0]
    assert kw["tools"][0]["type"] == "web_search_20260318" and kw["tools"][0]["name"] == "web_search"
    assert kw["output_config"]["format"]["type"] == "json_schema"
    blob = json.dumps(kw["messages"]).lower() + json.dumps(kw.get("system", "")).lower()
    assert "sofa" in blob
    for bad in FORBIDDEN:
        assert bad not in blob, bad


# ---- fix round 1
def test_claude_prompt_asks_for_shortfall_and_distinct_makers():
    c = FakeClient(json.dumps({"candidates": []}))
    fs.claude_candidates("sofa", ["H", "D"], client=c, have={"H": 1, "D": 3})
    prompt = c.kw[0]["messages"][0]["content"]
    assert f"at least {predictive.N_MIN}" in prompt
    assert "at least 3 more (already have 1)" in prompt and "at least 1 more (already have 3)" in prompt
    assert "distinct makers" in prompt and "own page" in prompt
    assert "Width 89 3/8 in" in prompt


def test_find_sources_passes_counts_to_claude(tmp_path):
    seen = {}

    def claude(cls, quantities, **kw):
        seen.update(kw)
        return []
    run(tmp_path, make_gemma({"W": 4, "D": 4, "H": 1}), claude)
    assert seen["have"] == {"H": 1}


def test_gemma_prompt_requires_labelled_quote():
    seen = []
    fs.gemma_candidates("sofa", ["W", "H"], [{"url": "u", "title": "t", "text": "x"}],
                        chat=lambda p, s: seen.append(p) or '{"candidates": []}')
    p = seen[0]
    assert "label word immediately next to its number" in p and "Skip unlabelled triples" in p
    assert "width" in p and "height" in p  # label words come from verify_sources


def test_round_robin_and_domain_cap():
    qa = [{"url": f"https://a.com/{i}", "title": "", "content": ""} for i in range(5)]
    qb = [{"url": "https://b.com/0", "title": "", "content": ""}, {"url": "https://c.com/0", "title": "", "content": ""}]
    pages = fs._fetch_pages([qa, qb], lambda u: "t")
    got = [p["url"] for p in pages]
    assert got[:3] == ["https://a.com/0", "https://b.com/0", "https://a.com/1"]
    assert sum("a.com" in u for u in got) == fs.PER_DOMAIN
    assert "https://c.com/0" in got


def test_rejected_gemma_candidate_does_not_block_claude(tmp_path):
    rs = urls(6)

    def gemma(cls, quantities, pages, **kw):
        return [Candidate(rs[0], "M", "P", "not on the page", "W", "gemma")]

    def claude(cls, quantities, **kw):
        return [cand(rs[0], "W", "claude")]
    out, _ = run(tmp_path, gemma, claude, quantities=("W",))
    assert out["W"] == 1


def test_window_text_keeps_late_dimension_line():
    text = "filler " * 3000 + "Overall Width 89 3/8 in" + " tail" * 3000
    w = fs.window_text(text)
    assert "Width 89 3/8 in" in w and len(w) <= fs.PAGE_CHARS + 10
    assert fs.window_text("nothing here " * 1000) == ("nothing here " * 1000)[:fs.PAGE_CHARS]


def test_failed_fetch_not_refetched_and_ollama_down_logged_once(tmp_path):
    n = {"c": 0}

    def fetch(url, timeout_s=15.0):
        n["c"] += 1
        raise OSError("down")

    fs.find_sources("sofa", ["W"], tmp_path / "o.tsv", tmp_path / "l.jsonl", search=fake_search(["https://x.com/a"]),
                    gemma=lambda c, q, p, **kw: (_ for _ in ()).throw(fs.GemmaUnavailable("ollama unreachable: URLError")) if p == [] else
                    [cand("https://x.com/a", "W")], claude=lambda c, q, **kw: [cand("https://x.com/a", "W", "claude")], fetch=fetch)
    assert n["c"] == 1
    recs = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text().splitlines()]
    assert sum(r["kind"] == "gemma_failed" for r in recs) == 1


# ---- fix round 2
def test_claude_prompt_has_no_one_per_quantity_and_counts_makers_once():
    c = FakeClient(json.dumps({"candidates": []}))
    fs.claude_candidates("sofa", ["H"], client=c, have={"H": 0})
    p = c.kw[0]["messages"][0]["content"]
    assert "One candidate per quantity" not in p
    assert "same maker count once" in p


def test_gemma_prompt_asks_every_labelled_dimension():
    seen = []
    fs.gemma_candidates("sofa", ["W"], [{"url": "u", "title": "t", "text": "x"}],
                        chat=lambda p, s: seen.append(p) or '{"candidates": []}')
    assert "every labelled dimension the page states" in seen[0]


def test_http_error_skips_page_and_continues():
    import urllib.error
    n = {"i": 0}

    def chat(prompt, schema):
        n["i"] += 1
        if n["i"] == 1:
            raise urllib.error.HTTPError("u", 500, "boom", {}, None)
        return json.dumps({"candidates": [{"url": "v", "maker": "m", "product": "p", "quote": "W 1 cm", "quantity": "W"}]})
    pages = [{"url": "u", "title": "", "text": "x"}, {"url": "v", "title": "", "text": "x"}]
    out = fs.gemma_candidates("sofa", ["W"], pages, chat=chat)
    assert [c.url for c in out] == ["v"]


def test_connection_refused_still_raises_unavailable():
    import urllib.error

    def chat(prompt, schema):
        raise urllib.error.URLError("refused")
    with pytest.raises(fs.GemmaUnavailable):
        fs.gemma_candidates("sofa", ["W"], [{"url": "u", "title": "", "text": "x"}], chat=chat)


def test_feedback_reaches_claude_prompt_only():
    c = FakeClient(json.dumps({"candidates": []}))
    fs.claude_candidates("sofa", ["H"], client=c, feedback="quote does not say 0.9")
    assert "A reviewer objected: quote does not say 0.9" in c.kw[0]["messages"][0]["content"]
    c2 = FakeClient(json.dumps({"candidates": []}))
    fs.claude_candidates("sofa", ["H"], client=c2)
    assert "reviewer objected" not in c2.kw[0]["messages"][0]["content"]


def test_find_sources_passes_feedback_to_claude(tmp_path):
    seen = {}

    def claude(cls, quantities, **kw):
        seen.update(kw)
        return []
    out = fs.find_sources("sofa", ["W", "D", "H"], tmp_path / "o.tsv", tmp_path / "l.jsonl", search=fake_search(urls(6)),
                          gemma=make_gemma({"W": 4, "D": 4, "H": 1}), claude=claude, fetch=fake_fetch(set(urls(6))), feedback="bad")
    assert seen["feedback"] == "bad"


def test_main_maps_envelope_letters_to_skeleton_names(tmp_path, monkeypatch):
    sk = json.loads((Path(__file__).parent / "fixtures" / "gemma_toilet_ok.json").read_text())
    skp = tmp_path / "sk.json"
    skp.write_text(json.dumps(sk))
    got = {}
    monkeypatch.setattr(fs.ds, "wait_for_retina", lambda: None)
    monkeypatch.setattr(fs, "find_sources", lambda *a, **k: got.update(k) or {})
    fs.main(["toilet", "--out", str(tmp_path / "o.tsv"), "--log", str(tmp_path / "l"), "--skeleton", str(skp)])
    from assemble_manifest import envelope_names
    en = envelope_names(sk)
    assert got["names"] == {"W": en["w"], "D": en["d"], "H": en["H"]}


def test_ollama_url_and_model_reach_gemma_chat(tmp_path, monkeypatch):
    seen = {}

    def gemma(cls, quantities, pages, chat=None, **kw):
        seen["chat"] = chat; return []
    rs = urls(2)
    fs.find_sources("sofa", ["W"], tmp_path / "o.tsv", tmp_path / "l.jsonl", search=fake_search(rs), gemma=gemma,
                    claude=make_claude(rs), fetch=fake_fetch(set(rs)), ollama_url="http://h:9", model="m9")
    bodies = []

    class R:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return b'{"message": {"content": "x"}}'
    monkeypatch.setattr(fs.urllib.request, "urlopen", lambda req, timeout: bodies.append((req.full_url, json.loads(req.data)["model"])) or R())
    monkeypatch.setattr(fs.ds, "_find_num_ctx", lambda: 1)
    seen["chat"]("p", {})
    assert bodies == [("http://h:9/api/chat", "m9")]
