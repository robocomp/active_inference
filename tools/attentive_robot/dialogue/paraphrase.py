"""Optional local-only Gemma paraphrase adapter for Stage 1 dialogue evaluation.

Strictly local-only (loopback `localhost` / `127.0.0.1` / `::1`):
- Zero cloud dependency; any non-loopback URL is rejected loudly.
- Bounded timeout (default 2.0 s, hard cap 10.0 s) on all requests.
- Strict output validation: rejects malformed JSON, empty text, tool_calls, control
  characters, oversized outputs, and motor/mission command injections.
- Never exposes Shadow's hidden state, plan ID, or policy logic to the avatar prompt.
- Retains actual utterance text, independently annotated intent, model name, and prompt version.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
import json
import re
import time
from typing import Callable, Dict, Optional
from urllib.parse import urlparse
import urllib.error
import urllib.request

from .scripts import VALID_INTENTS, VALID_LANGUAGES

PROMPT_VERSION = "stage1-gemma-paraphrase-v1"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_GEMMA_MODEL = "gemma4:12b"
MAX_TIMEOUT_S = 10.0
MAX_PARAPHRASE_CHARS = 200

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_FORBIDDEN_MOTOR_RE = re.compile(
    r"\b(?:remote_cmd|cross_door|move_relative|approach_object|plan_mission|go_to\s+\w+|human_claim)\b"
    r"|mission\s+\"",
    re.IGNORECASE,
)


class ParaphraseError(RuntimeError):
    """Base error for local Gemma paraphrase generation."""


class CloudDependencyForbiddenError(ParaphraseError):
    """Raised when a non-loopback / remote / cloud endpoint is configured."""


class ParaphraseTimeoutError(ParaphraseError):
    """Raised when local Gemma generation exceeds the configured timeout."""


class MalformedParaphraseError(ParaphraseError):
    """Raised when local Gemma returns malformed, empty, unsafe, or non-JSON output."""


def validate_local_ollama_url(url: str) -> str:
    """Ensure the Ollama endpoint is strictly local loopback HTTP(S)."""
    if not isinstance(url, str) or not url.strip():
        raise CloudDependencyForbiddenError("Ollama URL must be a non-empty loopback URL")
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise CloudDependencyForbiddenError(
            f"Unsupported URL scheme {parsed.scheme!r}; only loopback http/https is allowed"
        )
    host = (parsed.hostname or "").lower()
    if host not in _LOOPBACK_HOSTS:
        raise CloudDependencyForbiddenError(
            f"Refusing non-local endpoint host {host!r}; Stage 1 dialogue forbids cloud dependencies"
        )
    return url.rstrip("/")


@dataclass(frozen=True)
class ParaphraseConfig:
    url: str = DEFAULT_OLLAMA_URL
    model: str = DEFAULT_GEMMA_MODEL
    timeout_s: float = 2.0
    temperature: float = 0.2
    num_predict: int = 48
    prompt_version: str = PROMPT_VERSION

    def __post_init__(self) -> None:
        validate_local_ollama_url(self.url)
        if not (0.05 <= float(self.timeout_s) <= MAX_TIMEOUT_S):
            raise ValueError(
                f"timeout_s must be within [0.05, {MAX_TIMEOUT_S}], got {self.timeout_s!r}"
            )
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty local Ollama model name")


@dataclass(frozen=True)
class ParaphraseResult:
    text: str
    language: str
    annotated_intent: str
    model: str
    prompt_version: str
    latency_ms: int
    source: str = "local_gemma"
    raw_output: str = ""

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "language": self.language,
            "annotated_intent": self.annotated_intent,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "latency_ms": self.latency_ms,
            "source": self.source,
        }


_ROLE_INSTRUCTIONS: Dict[str, Dict[str, str]] = {
    "safe": {
        "en": "You are feeling fine and do not need help. Reply calmly in one short English sentence.",
        "es": "Te encuentras bien y no necesitas ayuda. Responde con calma en una frase corta en español.",
    },
    "help": {
        "en": "You are on the floor and need assistance. Ask clearly for help in one short English sentence.",
        "es": "Estás en el suelo y necesitas ayuda. Pide ayuda claramente en una frase corta en español.",
    },
    "unclear": {
        "en": "You are uncertain how to answer. Reply ambiguously in one short English sentence without confirming you are fine or asking for help.",
        "es": "No estás seguro de qué responder. Responde de forma ambigua en una frase corta en español sin confirmar que estás bien ni pedir ayuda.",
    },
}


def build_paraphrase_payload(
    *,
    question_text: str,
    language: str,
    role_intent: str,
    config: ParaphraseConfig,
) -> dict:
    """Build an Ollama `/api/chat` request payload exposing ONLY avatar role and question."""
    if language not in VALID_LANGUAGES:
        raise ValueError(f"Unsupported language {language!r}")
    if role_intent not in _ROLE_INSTRUCTIONS:
        raise ValueError(
            f"Paraphrasing is only valid for reply-bearing intents {sorted(_ROLE_INSTRUCTIONS)}, "
            f"not {role_intent!r}"
        )
    system_prompt = (
        f"{_ROLE_INSTRUCTIONS[role_intent][language]} "
        'Respond ONLY with a JSON object of the form {"text": "<single short sentence>"}. '
        "Do not emit tool calls, commands, or extra fields."
    )
    return {
        "model": config.model,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {
            "temperature": config.temperature,
            "num_predict": config.num_predict,
        },
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question_text},
        ],
    }


def parse_ollama_paraphrase_response(raw_body: str) -> str:
    """Strictly validate and extract the utterance text from an Ollama `/api/chat` JSON body."""
    if not isinstance(raw_body, str) or not raw_body.strip():
        raise MalformedParaphraseError("Empty response from local Gemma server")
    try:
        envelope = json.loads(raw_body)
    except ValueError as exc:
        raise MalformedParaphraseError(f"Invalid JSON envelope from Ollama: {exc}") from exc
    if not isinstance(envelope, dict):
        raise MalformedParaphraseError("Ollama response envelope must be a JSON object")
    if "error" in envelope and envelope["error"]:
        raise MalformedParaphraseError(f"Ollama returned error: {envelope['error']}")

    message = envelope.get("message")
    if not isinstance(message, dict):
        raise MalformedParaphraseError("Ollama response missing 'message' object")
    if message.get("tool_calls"):
        raise MalformedParaphraseError("Unexpected tool_calls in avatar paraphrase response")

    content = message.get("content")
    if not isinstance(content, str):
        raise MalformedParaphraseError("Ollama message missing string 'content'")
    cleaned = _THINK_RE.sub("", content).strip()
    if not cleaned:
        raise MalformedParaphraseError("Paraphrase content is empty after stripping reasoning block")

    try:
        inner = json.loads(cleaned)
    except ValueError as exc:
        raise MalformedParaphraseError(f"Paraphrase content is not valid JSON: {exc}") from exc
    if not isinstance(inner, dict):
        raise MalformedParaphraseError("Paraphrase JSON content must be an object")
    extra_keys = set(inner.keys()) - {"text"}
    if extra_keys:
        raise MalformedParaphraseError(f"Unexpected keys in paraphrase JSON: {sorted(extra_keys)}")

    text = inner.get("text")
    if not isinstance(text, str):
        raise MalformedParaphraseError("Paraphrase JSON missing string 'text' field")
    text = text.strip()
    if not text:
        raise MalformedParaphraseError("Paraphrase 'text' is empty")
    if len(text) > MAX_PARAPHRASE_CHARS:
        raise MalformedParaphraseError(
            f"Paraphrase length {len(text)} exceeds {MAX_PARAPHRASE_CHARS} char cap"
        )
    if _CONTROL_CHAR_RE.search(text):
        raise MalformedParaphraseError("Paraphrase contains forbidden control characters")
    if _FORBIDDEN_MOTOR_RE.search(text):
        raise MalformedParaphraseError("Paraphrase contains forbidden motor/mission command syntax")
    return text


TransportFn = Callable[[str, dict, float], str]


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise CloudDependencyForbiddenError("Local Ollama redirects are disabled")


def _local_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _RejectRedirects())


def _default_local_http_post(url: str, payload: dict, timeout_s: float) -> str:
    """Stdlib HTTP POST strictly to a validated local loopback Ollama URL."""
    base = validate_local_ollama_url(url)
    endpoint = f"{base}/api/chat"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _local_opener().open(req, timeout=timeout_s) as resp:
            return resp.read().decode("utf-8")
    except TimeoutError as exc:
        raise ParaphraseTimeoutError(f"Local Ollama request timed out after {timeout_s:.2f}s") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise ParaphraseTimeoutError(
                f"Local Ollama request timed out after {timeout_s:.2f}s"
            ) from exc
        raise ParaphraseError(f"Local Ollama transport error: {exc}") from exc


class GemmaParaphraser:
    """Bounded, local-only Gemma paraphrase generator with strict output validation."""

    def __init__(
        self,
        config: ParaphraseConfig = ParaphraseConfig(),
        *,
        transport: Optional[TransportFn] = None,
    ) -> None:
        self.config = config
        self._transport: TransportFn = transport or _default_local_http_post

    def generate(
        self,
        *,
        question_text: str,
        language: str,
        annotated_intent: str,
    ) -> ParaphraseResult:
        """Generate one validated local Gemma paraphrase within `config.timeout_s`."""
        if annotated_intent not in VALID_INTENTS or annotated_intent == "silent":
            raise ValueError(
                f"Cannot paraphrase intent {annotated_intent!r}; silence emits no reply packet"
            )
        validate_local_ollama_url(self.config.url)
        payload = build_paraphrase_payload(
            question_text=question_text,
            language=language,
            role_intent=annotated_intent,
            config=self.config,
        )

        t0 = time.monotonic()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(self._transport, self.config.url, payload, self.config.timeout_s)
        try:
            raw_body = future.result(timeout=self.config.timeout_s)
        except concurrent.futures.TimeoutError as exc:
            future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            raise ParaphraseTimeoutError(
                f"Local Gemma paraphrase timed out after {self.config.timeout_s:.2f}s"
            ) from exc
        except ParaphraseError:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        except TimeoutError as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            raise ParaphraseTimeoutError(
                f"Local Gemma paraphrase timed out after {self.config.timeout_s:.2f}s"
            ) from exc
        except Exception as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            raise ParaphraseError(f"Local Gemma transport failed: {exc}") from exc
        else:
            pool.shutdown(wait=False)

        latency_ms = int(round((time.monotonic() - t0) * 1000.0))
        text = parse_ollama_paraphrase_response(raw_body)
        return ParaphraseResult(
            text=text,
            language=language,
            annotated_intent=annotated_intent,
            model=self.config.model,
            prompt_version=self.config.prompt_version,
            latency_ms=latency_ms,
            source="local_gemma",
            raw_output=raw_body,
        )


class FakeGemmaBackend:
    """Offline deterministic fake Ollama `/api/chat` backend for unit tests."""

    def __init__(
        self,
        *,
        responses: Optional[Dict[tuple, str]] = None,
        raw_override: Optional[str] = None,
        delay_s: float = 0.0,
        raise_exc: Optional[Exception] = None,
    ) -> None:
        self.responses = responses or {
            ("en", "safe"): "I am fine, thank you.",
            ("en", "help"): "I need assistance.",
            ("en", "unclear"): "I'm not sure.",
            ("es", "safe"): "Estoy bien, gracias.",
            ("es", "help"): "Necesito ayuda.",
            ("es", "unclear"): "No estoy seguro.",
        }
        self.raw_override = raw_override
        self.delay_s = float(delay_s)
        self.raise_exc = raise_exc
        self.calls: list[dict] = []

    def __call__(self, url: str, payload: dict, timeout_s: float) -> str:
        validate_local_ollama_url(url)
        self.calls.append({"url": url, "payload": payload, "timeout_s": timeout_s})
        if self.delay_s > 0.0:
            time.sleep(self.delay_s)
        if self.raise_exc is not None:
            raise self.raise_exc
        if self.raw_override is not None:
            return self.raw_override

        sys_msg = payload["messages"][0]["content"]
        lang = "es" if ("español" in sys_msg) else "en"
        if "need assistance" in sys_msg or "necesitas ayuda" in sys_msg:
            intent = "help"
        elif "uncertain" in sys_msg or "no estás seguro" in sys_msg.lower():
            intent = "unclear"
        else:
            intent = "safe"
        reply_text = self.responses[(lang, intent)]
        return json.dumps({"message": {"role": "assistant", "content": json.dumps({"text": reply_text})}})
