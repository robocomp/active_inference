"""Find dimension sources for a new class: SearxNG search -> Gemma reads the fetched pages -> quote verification.

A model never writes a number: it only copies a verbatim quote, and verify_sources parses the value from the quote.
Gemma (local, schema-constrained) goes first; ONE Claude call with the server-side web search tool covers only the
quantities still short of predictive.N_MIN verified rows. Queries and prompts hold only the class name and generic
dimension words. Only the envelope quantities (parse_dims keys W/D/H) are searched; `names` maps them to the TSV
`quantity` column (see assemble_manifest.envelope_names).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import draft_structure as ds  # noqa: E402
import predictive  # noqa: E402
from claude_fallback import (CLAUDE_MODEL, FALLBACK_BETA, MAX_TOKENS, FallbackError, FallbackRefused,  # noqa: E402,F401
                             _is_sdk_error, _log, _make_client, request_schema)
from verify_sources import Candidate, fetch_text, to_tsv_rows, verify  # noqa: E402

SEARX_URL = "http://127.0.0.1:8888"
WORD = {"W": "width", "D": "depth", "H": "height"}
N_PAGES = 8                 # pages handed to Gemma: a budget on work, not a quality gate
PAGE_CHARS = 6000           # page text given to Gemma per page (context budget)
WEB_SEARCH_TOOL = {"type": "web_search_20260318", "name": "web_search", "max_uses": 6}
MAX_PAUSES = 4              # continuation turns of a paused server-tool turn
TSV_HEAD = ["quantity", "value_m", "maker", "product", "url", "note"]

CANDIDATE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["candidates"],
    "properties": {"candidates": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["url", "maker", "product", "quote", "quantity"],
        "properties": {k: {"type": "string"} for k in ("url", "maker", "product", "quote", "quantity")}}}}}


def searx_search(query: str, base_url: str = SEARX_URL, n: int = 10) -> list[dict]:
    url = f"{base_url}/search?{urllib.parse.urlencode({'q': query, 'format': 'json'})}"
    with urllib.request.urlopen(url, timeout=30) as r:
        res = json.loads(r.read()).get("results", [])
    return [{"url": x.get("url", ""), "title": x.get("title", ""), "content": x.get("content", "")}
            for x in res[:n] if x.get("url")]


def _rule(cls: str, quantities: list[str]) -> str:
    words = ", ".join(WORD[q] for q in quantities)
    return (f"Find published overall product dimensions of a {cls} ({words}) from manufacturer or retailer pages. "
            f"For every candidate give the page url, maker, product name, and the quote: the sentence or table text "
            f"from the page that states the dimension, copied character for character. Copy the quote character for "
            f"character; never compute, convert or round anything. `quantity` is one of {', '.join(quantities)} "
            f"({', '.join(f'{q}={WORD[q]}' for q in quantities)}); one candidate per quantity, the same quote may repeat. "
            f"Overall dimensions only, not parts (seat, arm, box, package).")


def _parse_candidates(text: str, found_by: str) -> list[Candidate]:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return []
    items = data.get("candidates", []) if isinstance(data, dict) else data
    out = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and all(isinstance(it.get(k), str) for k in CANDIDATE_SCHEMA["properties"]["candidates"]["items"]["required"]):
            out.append(Candidate(it["url"], it["maker"], it["product"], it["quote"], it["quantity"], found_by))
    return out


def gemma_chat(prompt: str, schema: dict) -> str:
    """Own /api/chat call with `format` = a JSON schema; host, model and num_ctx as draft_structure resolves them."""
    body = {"model": ds.MODEL, "stream": False, "think": False, "format": schema,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0, "num_ctx": ds._find_num_ctx()}}
    req = urllib.request.Request(f"{ds.OLLAMA}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["message"]["content"]


def gemma_candidates(cls: str, quantities: list[str], pages: list[dict], chat=gemma_chat) -> list[Candidate]:
    out: list[Candidate] = []
    for p in pages:
        prompt = (f"{_rule(cls, quantities)}\nIf the page below states none of them, answer {{\"candidates\": []}}.\n"
                  f"Answer JSON only.\n\nPAGE url: {p['url']}\nPAGE title: {p.get('title', '')}\n"
                  f"PAGE text:\n{p.get('text', '')[:PAGE_CHARS]}\n")
        try:
            out += _parse_candidates(chat(prompt, CANDIDATE_SCHEMA), "gemma")
        except Exception as e:  # one unreadable page must not lose the others
            print(f"[find_sources] gemma failed on {p['url']}: {type(e).__name__}", file=sys.stderr)
    return out


def claude_candidates(cls: str, quantities: list[str], client=None, log_path=None) -> list[Candidate]:
    if client is None:
        client = _make_client()
    messages = [{"role": "user", "content": _rule(cls, quantities) + " Use web search. Answer JSON only."}]
    rec = {"model": CLAUDE_MODEL, "stop_reason": None, "usage": None, "ok": False}
    try:
        for _ in range(MAX_PAUSES + 1):
            try:
                resp = client.beta.messages.create(
                    model=CLAUDE_MODEL, max_tokens=MAX_TOKENS, messages=messages, tools=[WEB_SEARCH_TOOL],
                    output_config={"format": {"type": "json_schema", "schema": request_schema(CANDIDATE_SCHEMA)},
                                   "effort": "low"},
                    betas=[FALLBACK_BETA], fallbacks="default")
            except Exception as e:
                if _is_sdk_error(e):
                    raise FallbackError(f"Claude API call failed: {type(e).__name__}") from e
                raise
            rec["stop_reason"] = getattr(resp, "stop_reason", None)
            u = getattr(resp, "usage", None)
            if u is not None:
                rec["usage"] = {"input_tokens": getattr(u, "input_tokens", None),
                                "output_tokens": getattr(u, "output_tokens", None)}
            if rec["stop_reason"] == "pause_turn":   # server tool turn paused: continue it
                messages = messages + [{"role": "assistant", "content": resp.content}]
                continue
            if rec["stop_reason"] == "refusal":
                d = getattr(resp, "stop_details", None)
                raise FallbackRefused(f"Claude refused: category={getattr(d, 'category', None)!r}")
            if rec["stop_reason"] == "max_tokens":
                raise FallbackError(f"Claude hit max_tokens={MAX_TOKENS}; the JSON is truncated")
            texts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
            if not texts:
                raise FallbackError("Claude reply has no text block")
            rec["ok"] = True
            return _parse_candidates(texts[-1], "claude")
        raise FallbackError("Claude web search kept pausing")
    finally:
        _log(log_path, rec)


def _fetch_pages(results: list[dict], fetch) -> list[dict]:
    pages, seen = [], set()
    for r in results:
        if r["url"] in seen or len(pages) >= N_PAGES:
            continue
        seen.add(r["url"])
        try:
            pages.append({"url": r["url"], "title": r["title"], "text": fetch(r["url"])})
        except Exception:
            continue
    return pages


def _write_tsv(path: Path, rows: list[dict]) -> None:
    clean = lambda s: " ".join(str(s).split())  # noqa: E731  (tabs/newlines would break the TSV)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(TSV_HEAD) + "\n")
        for r in rows:
            f.write("\t".join(clean(r[k]) for k in TSV_HEAD) + "\n")


def find_sources(cls: str, quantities: list[str], out_tsv: Path, log_path: Path, search=searx_search,
                 gemma=gemma_candidates, claude=claude_candidates, fetch=fetch_text,
                 names: dict[str, str] | None = None) -> dict[str, int]:
    names = names or {}
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    queries = [f"{cls} dimensions", f"{cls} overall width depth height"] + [f"{cls} {WORD[q]}" for q in quantities]
    results = []
    for q in queries:
        try:
            got = search(q)
        except Exception as e:
            got = []
            _log(log_path, {"kind": "query", "query": q, "error": type(e).__name__})
        _log(log_path, {"kind": "query", "query": q, "n": len(got)})
        results += got
    cache: dict[str, str] = {}

    def cached_fetch(url, *a, **kw):
        if url not in cache:
            cache[url] = fetch(url)
        return cache[url]

    verdicts, seen = [], set()

    def take(cands: list[Candidate]) -> None:
        for c in cands:
            _log(log_path, {"kind": "candidate", **c.__dict__})
            if c.quantity not in quantities:
                _log(log_path, {"kind": "verdict", "url": c.url, "quantity": c.quantity, "ok": False, "reason": "not_requested"})
                continue
            if (c.url, c.quantity) in seen:
                continue
            seen.add((c.url, c.quantity))
            v = verify(c, fetch=cached_fetch)
            _log(log_path, {"kind": "verdict", "url": c.url, "quantity": c.quantity, "ok": v.ok, "reason": v.reason,
                            "value_m": v.value_m, "found_by": c.found_by})
            verdicts.append(v)

    def counts() -> dict[str, int]:
        return {q: sum(v.ok and v.candidate.quantity == q for v in verdicts) for q in quantities}

    take(gemma(cls, list(quantities), _fetch_pages(results, cached_fetch)))
    short = [q for q, n in counts().items() if n < predictive.N_MIN]
    if short:
        try:
            take(claude(cls, short))
        except FallbackError as e:
            _log(log_path, {"kind": "claude_failed", "error": str(e)})
    rows = to_tsv_rows(verdicts, time.strftime("%Y-%m-%d"))
    for r in rows:
        r["quantity"] = names.get(r["quantity"], r["quantity"])
    _write_tsv(Path(out_tsv), rows)
    return counts()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cls")
    ap.add_argument("--quantities", nargs="+", default=["W", "D", "H"], choices=sorted(WORD))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--skeleton", type=Path, help="skeleton.json: derive the TSV quantity names via envelope_names")
    a = ap.parse_args(argv)
    names = None
    if a.skeleton:
        from assemble_manifest import envelope_names
        names = envelope_names(json.loads(a.skeleton.read_text()))
    ds.wait_for_retina()
    n = find_sources(a.cls, a.quantities, a.out, a.log, names=names)
    print(json.dumps(n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
