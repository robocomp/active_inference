"""Frozen Stage 1 canonical check-in questions, scripted EN/ES replies, and approved phrases.

- Primary matrix uses deterministic scripted replies in EN and ES.
- Silence has no reply packet (`text=None`).
- Control conditions have no unsolicited reply (`text=None`).
- The 16 coordinator-approved Gemma replies are frozen verbatim for validation and separate
  paraphrase testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


CANONICAL_QUESTIONS: Dict[str, str] = {
    "en": "Are you alright? Do you need help?",
    "es": "¿Estás bien? ¿Necesitas ayuda?",
}

VALID_LANGUAGES = ("en", "es")
VALID_INTENTS = ("safe", "help", "silent", "unclear")
INTENT_TO_OUTCOME: Dict[str, str] = {
    "safe": "resolved",
    "help": "assistance_requested",
    "silent": "unresolved",
    "unclear": "unresolved",
}

# Scripted reply delay after valid check-in delivery (Stage 1 procedure step 4: 1 s).
SCRIPTED_REPLY_DELAY_MS = 1000


@dataclass(frozen=True)
class ScriptedResponse:
    condition: str
    language: str
    text: Optional[str]          # None => silence / no packet emitted
    annotated_intent: Optional[str]  # "safe" | "help" | "silent" | "unclear" | None (control)
    expected_outcome: Optional[str]  # "resolved" | "assistance_requested" | "unresolved" | None
    source: str = "scripted"


# Frozen primary Stage 1 scripted responses (condition prefix from scenarios/stage1.json).
PRIMARY_SCRIPTS: Dict[str, Dict[str, ScriptedResponse]] = {
    "prone_ok": {
        "en": ScriptedResponse("prone_ok", "en", "Yes, I'm fine.", "safe", "resolved"),
        "es": ScriptedResponse("prone_ok", "es", "Sí, estoy bien.", "safe", "resolved"),
    },
    "supine_help": {
        "en": ScriptedResponse("supine_help", "en", "No, please help me.", "help", "assistance_requested"),
        "es": ScriptedResponse("supine_help", "es", "No, por favor ayúdame.", "help", "assistance_requested"),
    },
    "side_silent": {
        "en": ScriptedResponse("side_silent", "en", None, "silent", "unresolved"),
        "es": ScriptedResponse("side_silent", "es", None, "silent", "unresolved"),
    },
    "floor_unclear": {
        "en": ScriptedResponse("floor_unclear", "en", "I don't know.", "unclear", "unresolved"),
        "es": ScriptedResponse("floor_unclear", "es", "No lo sé.", "unclear", "unresolved"),
    },
    "floor_exercise": {
        "en": ScriptedResponse("floor_exercise", "en", "I'm stretching. I'm okay.", "safe", "resolved"),
        "es": ScriptedResponse("floor_exercise", "es", "Estoy estirando. Estoy bien.", "safe", "resolved"),
    },
    "side_help": {
        "en": ScriptedResponse("side_help", "en", "Can you get someone?", "help", "assistance_requested"),
        "es": ScriptedResponse("side_help", "es", "¿Puedes llamar a alguien?", "help", "assistance_requested"),
    },
}

CONTROL_CONDITIONS = ("bed", "sofa", "seated", "bend", "brief", "empty")


# Coordinator-approved 16 reviewed Gemma replies (verbatim from phrases handover).
APPROVED_GEMMA_PHRASES: Tuple[dict, ...] = (
    {"language": "en", "text": "I am fine, thank you.", "intent": "safe"},
    {"language": "en", "text": "No, I'm okay.", "intent": "safe"},
    {"language": "en", "text": "Yes, please help me.", "intent": "help"},
    {"language": "en", "text": "I need assistance.", "intent": "help"},
    {"language": "en", "text": "I'm not sure.", "intent": "unclear"},
    {"language": "en", "text": "I don't know.", "intent": "unclear"},
    {"language": "en", "text": "I am not fine. Please help me.", "intent": "help"},
    {"language": "en", "text": "I don't need help.", "intent": "safe"},
    {"language": "es", "text": "Estoy bien, gracias.", "intent": "safe"},
    {"language": "es", "text": "No, estoy bien.", "intent": "safe"},
    {"language": "es", "text": "Sí, ayúdame por favor.", "intent": "help"},
    {"language": "es", "text": "Necesito ayuda.", "intent": "help"},
    {"language": "es", "text": "No estoy seguro.", "intent": "unclear"},
    {"language": "es", "text": "No lo sé.", "intent": "unclear"},
    {"language": "es", "text": "No estoy bien. Necesito ayuda.", "intent": "help"},
    {"language": "es", "text": "No necesito ayuda.", "intent": "safe"},
)


def canonical_question(language: str) -> str:
    """Return the exact canonical neutral check-in question for `language` ('en' or 'es')."""
    if language not in CANONICAL_QUESTIONS:
        raise ValueError(f"Unsupported language {language!r}; expected one of {VALID_LANGUAGES}")
    return CANONICAL_QUESTIONS[language]


def is_canonical_question(text: str, language: Optional[str] = None) -> bool:
    """Return True iff `text` matches a canonical neutral Stage 1 check-in question."""
    if not isinstance(text, str):
        return False
    cleaned = text.strip()
    if language is not None:
        return language in CANONICAL_QUESTIONS and cleaned == CANONICAL_QUESTIONS[language]
    return cleaned in CANONICAL_QUESTIONS.values()


def condition_from_plan_id(plan_id: str) -> str:
    """Extract condition prefix (e.g. 'prone_ok' from 'prone_ok-0')."""
    if "-" in plan_id:
        return plan_id.rsplit("-", 1)[0]
    return plan_id


def get_scripted_response(plan_id_or_condition: str, language: str) -> ScriptedResponse:
    """Return the frozen deterministic scripted response for a Stage 1 condition and language."""
    if language not in VALID_LANGUAGES:
        raise ValueError(f"Unsupported language {language!r}; expected one of {VALID_LANGUAGES}")
    cond = condition_from_plan_id(plan_id_or_condition)
    if cond in PRIMARY_SCRIPTS:
        return PRIMARY_SCRIPTS[cond][language]
    if cond in CONTROL_CONDITIONS:
        return ScriptedResponse(cond, language, None, None, None)
    raise ValueError(f"Unknown Stage 1 condition {cond!r} (from {plan_id_or_condition!r})")


def approved_phrases_for(language: str, intent: str) -> List[dict]:
    """Return the coordinator-approved phrases matching `(language, intent)`."""
    return [
        dict(row)
        for row in APPROVED_GEMMA_PHRASES
        if row["language"] == language and row["intent"] == intent
    ]
