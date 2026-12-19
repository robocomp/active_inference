"""Claude fallback for the structure draft, used only when the local Gemma draft fails validation.

Same prompt, same JSON schema, and the answer goes through the SAME validate() as Gemma's. Importing this module needs
neither the `anthropic` package nor a credential: the client is built lazily inside claude_chat.
Needs the `anthropic` SDK, major version 2 or newer (verified on 2.18.0: client.beta.messages.create accepts `betas`,
`fallbacks` and `output_config`). Below major 2 the client builder raises FallbackUnavailable; no older floor was verified.
Credentials resolve the SDK's normal way; this module never reads, prints or logs a key.

Refusals: the request asks for the server-side fallback (betas=["server-side-fallback-2026-07-01"], fallbacks="default")
through client.beta.messages.create. FallbackRefused is raised only when the FINAL response is still a refusal.
"""
import json
from pathlib import Path

CLAUDE_MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MIN_SDK_MAJOR = 2


class FallbackError(Exception):
    pass


class FallbackUnavailable(FallbackError):
    pass


class FallbackRefused(FallbackError):
    pass


def request_schema(schema: dict) -> dict:
    """The schema minus every `$comment`, at any depth."""
    if isinstance(schema, dict):
        return {k: request_schema(v) for k, v in schema.items() if k != "$comment"}
    if isinstance(schema, list):
        return [request_schema(v) for v in schema]
    return schema


def _log(path, rec: dict) -> None:
    if path is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _make_client():
    try:
        import anthropic
    except ImportError as e:
        raise FallbackUnavailable("the `anthropic` package is not installed") from e
    major = str(getattr(anthropic, "__version__", "0")).split(".")[0]
    if not major.isdigit() or int(major) < MIN_SDK_MAJOR:
        raise FallbackUnavailable(f"anthropic SDK {getattr(anthropic, '__version__', '?')} is too old (need major >= {MIN_SDK_MAJOR})")
    try:
        return anthropic.Anthropic()
    except Exception as e:  # missing credential surfaces here; the message may not be trusted to omit secrets
        raise FallbackUnavailable("no Anthropic credential (set ANTHROPIC_API_KEY or run `ant auth login`)") from e


def _is_sdk_error(e: Exception) -> bool:
    """APIConnectionError / RateLimitError / APIStatusError (and subclasses) of the anthropic SDK."""
    try:
        import anthropic
    except ImportError:
        return False
    types_ = tuple(t for n in ("APIConnectionError", "RateLimitError", "APIStatusError")
                   if isinstance(t := getattr(anthropic, n, None), type))
    return bool(types_) and isinstance(e, types_)


def claude_chat(prompt: str, schema: dict, client=None, log_path=None) -> str:
    """One structured-output call. Returns the first text block (valid JSON for the schema)."""
    if client is None:
        client = _make_client()
    rec = {"model": CLAUDE_MODEL, "stop_reason": None, "usage": None, "ok": False}
    try:
        try:
            resp = client.beta.messages.create(
                model=CLAUDE_MODEL, max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}],
                output_config={"format": {"type": "json_schema", "schema": request_schema(schema)}, "effort": "low"},
                betas=[FALLBACK_BETA], fallbacks="default")
        except TypeError as e:
            if "output_config" in str(e):  # the SDK's create() does not know the keyword: SDK too old
                raise FallbackUnavailable(f"installed anthropic SDK does not support output_config: {e}") from e
            raise
        except Exception as e:
            if _is_sdk_error(e):
                raise FallbackError(f"Claude API call failed: {type(e).__name__}") from e
            raise
        rec["stop_reason"] = getattr(resp, "stop_reason", None)
        u = getattr(resp, "usage", None)
        if u is not None:
            rec["usage"] = {"input_tokens": getattr(u, "input_tokens", None),
                            "output_tokens": getattr(u, "output_tokens", None)}
        if rec["stop_reason"] == "refusal":
            d = getattr(resp, "stop_details", None)
            cat, why = getattr(d, "category", None), getattr(d, "explanation", None)
            raise FallbackRefused(f"Claude refused: category={cat!r} explanation={why!r}")
        if rec["stop_reason"] == "max_tokens":
            raise FallbackError(f"Claude hit max_tokens={MAX_TOKENS}; the JSON is truncated")
        for block in resp.content:
            if getattr(block, "type", None) == "text":
                rec["ok"] = True
                return block.text
        raise FallbackError("Claude reply has no text block")
    finally:
        _log(log_path, rec)
