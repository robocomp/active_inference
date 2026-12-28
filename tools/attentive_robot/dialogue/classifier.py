"""Deterministic bilingual reply classifier for Stage 1 check-in responses.

Rules enforced from Stage 1 decision policy:
- Never use an LLM as the primary judge.
- Explicit help request has highest priority (beats generic reassurance).
- Negated help ("I don't need help", "No necesito ayuda") counts as reassurance, NOT help.
- Negated reassurance ("I am not fine", "No estoy bien") NEVER counts as reassurance;
  paired with a help request it yields `assistance_requested`, alone it yields `unresolved`.
- Ambiguous, uncertain, empty, or conflicting non-help text yields `unresolved`
  (cautious abstention; never false reassurance).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata
from typing import List, Tuple


@dataclass(frozen=True)
class Classification:
    outcome: str          # "resolved" | "assistance_requested" | "unresolved"
    reason: str           # concise audit reason
    detected_signals: Tuple[str, ...]


def _normalize(text: str) -> str:
    """Lowercase, normalize curly quotes, strip diacritics, and collapse whitespace."""
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    decomposed = unicodedata.normalize("NFD", text.lower())
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", stripped).strip()


# Clause delimiters that separate distinct assertions (e.g. "I am not fine. Please help me."
# or "I don't need help, actually please help me.").
_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?;¡¿]+|\s*,\s*(?=(?:but|however|actually|wait|please|por favor|pero|aunque|espera)\b)|\b(?:but|however|pero|aunque)\b"
)

# 1. Negated help (checked first within each clause so "don't need help" does not trigger help).
_NEGATED_HELP_PATTERNS = (
    re.compile(r"\b(?:do not|don't|dont|no)\s+(?:need|want|require)\s+(?:any\s+)?(?:help|assistance)\b"),
    re.compile(r"\bno\s+(?:need|help needed|assistance needed)\b"),
    re.compile(r"\bno\s+(?:necesito|quiero|hace falta)\s+(?:ninguna\s+)?(?:ayuda|asistencia)\b"),
    re.compile(r"\bno\s+hace\s+falta\s+(?:ayuda|que\s+ayudes|llamar)\b"),
)

# 2. Negated reassurance (checked before positive reassurance so "not fine" never yields resolved).
_NEGATED_REASSURANCE_PATTERNS = (
    re.compile(r"\b(?:not|never)\s+(?:really\s+)?(?:fine|okay|ok|alright|all right|well|good)\b"),
    re.compile(r"\b(?:do not|don't|dont)\s+feel\s+(?:fine|okay|ok|alright|well|good)\b"),
    re.compile(r"\bno\s+(?:estoy|me\s+encuentro|me\s+siento)\s+(?:nada\s+|muy\s+)?bien\b"),
    re.compile(r"\bestoy\s+mal\b"),
)

# 3. Explicit help requests (highest priority when outside a negated-help span).
_HELP_PATTERNS = (
    re.compile(r"\bhelp(?:\s+me)?\b"),
    re.compile(r"\b(?:need|want|require)\s+(?:some\s+)?(?:help|assistance)\b"),
    re.compile(r"\bassistance\b"),
    re.compile(r"\b(?:get|call|fetch|bring)\s+(?:someone|somebody|help|a\s+doctor|an\s+ambulance)\b"),
    re.compile(r"\b(?:ayuda|ayudame|ayudeme|asistencia|socorro|auxilio)\b"),
    re.compile(r"\b(?:llamar|llama|llame|traer|trae|buscar|busca)\s+a\s+alguien\b"),
)

# 4. Uncertainty / ambiguity.
_UNCLEAR_PATTERNS = (
    re.compile(r"\b(?:i\s+)?(?:do not|don't|dont)\s+know\b"),
    re.compile(r"\b(?:not\s+sure|unsure|uncertain|unclear|maybe|perhaps|idk)\b"),
    re.compile(r"\bno\s+(?:lo\s+)?se\b"),
    re.compile(r"\bno\s+estoy\s+(?:seguro|segura)\b"),
    re.compile(r"\b(?:tal\s+vez|quiza|quizas|no\s+se\s+bien)\b"),
)

# 5. Explicit positive reassurance.
_REASSURANCE_PATTERNS = (
    re.compile(r"\b(?:i\s+am|i'm|im|everything\s+is|all\s+is)?\s*(?:fine|okay|ok|alright|all right)\b"),
    re.compile(r"\b(?:i\s+am|i'm|im)\s+(?:just\s+)?(?:stretching|exercising|resting|doing\s+yoga)\b"),
    re.compile(r"\b(?:estoy|todo\s+esta)\s+bien\b"),
    re.compile(r"\b(?:estoy\s+)?(?:estirando|haciendo\s+ejercicio|haciendo\s+estiramientos|descansando)\b"),
)


def _strip_matches(text: str, patterns: Tuple[re.Pattern, ...]) -> Tuple[str, bool]:
    matched = False
    out = text
    for pat in patterns:
        if pat.search(out):
            matched = True
            out = pat.sub(" ", out)
    return re.sub(r"\s+", " ", out).strip(), matched


def classify_reply_text(text: str) -> Classification:
    """Deterministically classify a reply utterance into a Stage 1 terminal outcome."""
    if not isinstance(text, str):
        return Classification("unresolved", "non_string_input", ())
    norm = _normalize(text)
    if not norm:
        return Classification("unresolved", "empty_text", ())

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(norm) if c.strip()]
    if not clauses:
        return Classification("unresolved", "no_lexical_content", ())

    signals: List[str] = []
    has_help = False
    has_unclear = False
    has_negated_reassurance = False
    has_reassurance = False
    has_negated_help = False

    for clause in clauses:
        rem, neg_help = _strip_matches(clause, _NEGATED_HELP_PATTERNS)
        if neg_help:
            has_negated_help = True
            signals.append("negated_help")

        rem, neg_reassure = _strip_matches(rem, _NEGATED_REASSURANCE_PATTERNS)
        if neg_reassure:
            has_negated_reassurance = True
            signals.append("negated_reassurance")

        if any(p.search(rem) for p in _HELP_PATTERNS):
            has_help = True
            signals.append("explicit_help")

        if any(p.search(rem) for p in _UNCLEAR_PATTERNS):
            has_unclear = True
            signals.append("uncertain")

        if any(p.search(rem) for p in _REASSURANCE_PATTERNS):
            has_reassurance = True
            signals.append("explicit_reassurance")

    dedup_signals = tuple(dict.fromkeys(signals))

    # Priority 1: Clear help request always wins (even alongside generic reassurance).
    if has_help:
        return Classification("assistance_requested", "explicit_help_request", dedup_signals)

    # Priority 2: Negated reassurance without explicit help -> cautious unresolved (never false reassurance).
    if has_negated_reassurance:
        return Classification("unresolved", "negated_reassurance_without_help", dedup_signals)

    # Priority 3: Uncertainty / ambiguity -> unresolved (never false reassurance).
    if has_unclear:
        return Classification("unresolved", "uncertain_or_ambiguous", dedup_signals)

    # Priority 4: Explicit reassurance or explicit negated help -> resolved.
    if has_reassurance or has_negated_help:
        reason = "negated_help_reassurance" if (has_negated_help and not has_reassurance) else "explicit_reassurance"
        return Classification("resolved", reason, dedup_signals)

    # Default: cautious abstention.
    return Classification("unresolved", "no_clear_intent", dedup_signals)
